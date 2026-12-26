"""Paired, label-free ShapeNet-C adaptation using frozen CloudFixer and Point-MAE."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from classifier_backbones import FrozenClassifier
from cloudfixer_diffusion import sample, verify_gamma
from cloudfixer_rotation import OutputPose, SURFACE_ARM
from scripts.run_cloudfixer_point2vec import CF_OPTIONS, POLICIES, deterministic_proximal
from scripts.run_cloudfixer_surface_four import predictions
from scripts.run_pointda10_scannet_t50 import input_hash
from scripts.shapenet_assets import AUDIT, MAE, ROOT, XYZ
from scripts.verify_multibackbone_pointmae_parity import load_pinned_legacy_checkpoint

POLICY = POLICIES["proximal_pm"]
VIEWS = ("source", "aligned", "CF9", "CF30", "XYZ20", "XYZ10", "XYZ0")
METHODS = (*VIEWS[:4], "XYZ_t0", "XYZ_PM")


class SingleDevice(torch.nn.Module):
    """CloudFixer expects model.module for coefficients. Keep CPU runs on CPU on CUDA hosts too."""

    def __init__(self, prior: torch.nn.Module):
        super().__init__()
        self.module = prior

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


def chamfer(a: torch.Tensor, b: torch.Tensor) -> tuple:
    if a.is_cuda:
        from extensions.chamfer_dist import ChamferFunction
        left, right = ChamferFunction.apply(a.contiguous(), b.contiguous())
    else:
        dist = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square()
        left, right = dist.min(2).values, dist.min(1).values
    return left, right, None, None


def load_models(assets: Path, official: Path, device: torch.device) -> SimpleNamespace:
    """Call only after verifying the release inventory. Use the same prior in both arms."""
    from knowledge.evidence.scan_gap_20261202.prior_probe import author_definitions
    from models_mate.Point_MAE import Point_MAE
    from utils_mate.config import cfg_from_yaml_file

    sys.path.insert(0, str(official))
    try:
        from diffusion.build_model import get_model
        for name in ("diffusion", "diffusion.build_model", "diffusion.diffusion", "diffusion.transformer"):
            if Path(sys.modules[name].__file__).resolve().parent != official / "diffusion":
                raise RuntimeError("CloudFixer import does not match the verified directory")
    finally:
        sys.path.pop(0)

    args = SimpleNamespace(model="transformer", probabilistic_model="diffusion",
                           diffusion_steps=CF_OPTIONS["diffusion_steps"],
                           diffusion_noise_schedule=CF_OPTIONS["diffusion_noise_schedule"],
                           diffusion_noise_precision=1e-5, diffusion_loss_type="l2")
    prior = get_model(args, torch.device("cpu"))
    gamma = prior.gamma.gamma.detach().clone()
    state = torch.load(assets / XYZ, map_location="cpu", weights_only=True)
    prior.load_state_dict(state, strict=True)
    schedule = verify_gamma(prior.gamma.gamma.detach(), gamma)
    prior.eval().requires_grad_(False).to(device)

    config = cfg_from_yaml_file(str(ROOT / "cfgs/tta_shapenet.yaml"))
    if (config.model.cls_dim, config.model.num_group, config.model.group_size, config.npoints) != (55, 64, 32, 1024):
        raise ValueError("Unexpected ShapeNet Point-MAE configuration")
    model = Point_MAE(config.model, build_loss=False)
    saved = load_pinned_legacy_checkpoint(assets / MAE, AUDIT["files"][MAE]["sha256"])["base_model"]
    model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in saved.items()}, strict=True)
    head = FrozenClassifier(model, "pointmae", 55, input_layout="bnc").to(device)

    helpers = author_definitions(official / "utils/pc_utils.py", (
        "knn", "normalize_vector", "cross_product", "compute_rotation_matrix_from_ortho6d",
        "scale", "rotate_pc", "rotate_shape", "rotate_shape_tensor", "scale_to_unit_cube_torch",
        "farthest_point_sample_np"), dict(torch=torch, np=np, chamfer_dist_fn=chamfer))
    cf = author_definitions(official / "adapt.py", ("cloudfixer",), helpers)["cloudfixer"]
    return SimpleNamespace(prior=prior, wrapped=SingleDevice(prior).eval(), head=head,
                           ops=SimpleNamespace(**helpers), cf=cf, schedule=schedule, device=device)


def prepare(raw: np.ndarray, kind: str, ops: SimpleNamespace) -> tuple:
    """CloudFixer ModelNet40C geometry, without labels or a pairs-by-pairs allocation."""
    if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all() or np.ptp(raw, axis=0).max() == 0:
        raise ValueError("Invalid XYZ cloud")
    mask = np.ones(len(raw), dtype=bool)
    index = np.arange(len(raw))
    if kind in ("occlusion", "lidar", "density_inc"):
        dist = np.power(raw[None] - raw[:, None], 2).sum(-1)
        row, col = np.nonzero(np.triu(dist < 1e-8, k=1))
        # Equivalent to testing that each row occurs zero times in col, even for 295,033 pairs.
        keep = ~np.isin(row, col)
        index[col[keep]] = row[keep]
        mask[col[keep]] = False
    x = ops.rotate_pc(ops.scale(raw, "unit_std"))
    limit = CF_OPTIONS["subsample"]
    if mask.sum() > limit:
        valid = np.flatnonzero(mask)
        chosen, _, _ = ops.farthest_point_sample_np(x[valid].T[None], None, limit)
        mask[:] = False
        mask[valid[chosen[0]]] = True
    if not np.isfinite(x).all() or not mask.any():
        raise ValueError("Invalid diffusion input")
    return x, mask, index


def decisions(logits: np.ndarray) -> np.ndarray:
    if logits.shape != (len(VIEWS), 55) or not np.isfinite(logits).all():
        raise ValueError("Expected seven finite 55-class logit vectors")
    pm, terminal = predictions(logits[None, 4:])
    return np.concatenate((logits[:4].argmax(-1), terminal, pm))


@torch.no_grad()
def infer(env: SimpleNamespace, raw: np.ndarray, kind: str, key: int) -> tuple:
    from utils_mate.misc import fps

    np.random.seed(key)
    points, mask, indices = prepare(raw, kind, env.ops)
    x, valid, idx = (torch.as_tensor(a, device=env.device)[None] for a in (points, mask, indices))
    unit = env.ops.scale_to_unit_cube_torch

    def frame(cloud):
        return env.ops.rotate_shape_tensor(unit(cloud), "x", np.pi / 2)

    def read(cloud):
        # Keep the same full-cardinality alignment and final 1,024-point FPS for every arm.
        aligned = unit(fps(unit(cloud).contiguous(), len(raw)))
        return env.head(fps(aligned.contiguous(), 1024))

    def now():
        if x.is_cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    original = torch.tensor(raw, device=env.device)[None]
    torch.testing.assert_close(frame(x), unit(original), atol=3e-5, rtol=3e-5)
    times = [now()]
    scores = [env.head(fps(original, 1024))]
    times.append(now())
    scores.append(read(original))
    times.append(now())
    for updates in (9, 30):
        torch.manual_seed(key)
        args = SimpleNamespace(**dict(CF_OPTIONS, n_update=updates))
        fixed = env.cf(args, env.wrapped, x, valid[..., None].float(), idx).detach()
        if not torch.isfinite(fixed).all():
            raise FloatingPointError(f"CF{updates} returned nonfinite XYZ")
        scores.append(read(frame(fixed)))
        times.append(now())

    pose = OutputPose(x, valid, idx, SURFACE_ARM)
    with deterministic_proximal():
        views, meta = sample(env.prior, x, valid, torch.zeros_like(x), output_rotation=pose.update, **POLICY)
    if meta["candidate_indices"] != [20, 10, 0] or meta["denoiser_calls"] != 9 or len(pose.updates) != 1:
        raise RuntimeError("Unexpected zero-start XYZ trajectory")
    meta["input_sha256"] = input_hash(points, mask, indices)
    scores.extend(read(frame(v)) for v in views[0].split(1))
    times.append(now())
    logits = torch.cat(scores).cpu().numpy()
    # t0 is read from the same trajectory. Both times include all three classifier calls.
    elapsed = np.diff(times)
    return logits, decisions(logits), meta, pose.updates[0], np.append(elapsed, elapsed[-1])
