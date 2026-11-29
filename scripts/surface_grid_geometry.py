"""Configurable, gradient-free XYZ surface pilot on the frozen four-head runtime."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import random

import numpy as np
import torch

from cloudfixer_diffusion import grid, sample
from cloudfixer_rotation import OutputPose, pca_basis
from knowledge.evidence.cloudfixer_rotation_refocus_20261122.frame_check import normal_patches, select
from scripts.cloudfixer_surface_four_runtime import (
    MODELS, PROBES, SurfaceRuntime, devices, host_rng, pm_decision, tensor_hash,
)
from scripts.run_cloudfixer_point2vec import deterministic_proximal


@dataclass(frozen=True)
class GridConfig:
    """max_angle gates PCA proposals; the historical applied-rotation cap is 30 degrees."""
    steps: int = 8
    start: int = 80
    tau: float = .1
    retained: float = .95
    pose_index: int = 50
    min_angle: float = 5.
    max_angle: float = 30.
    min_gap: float = .05
    half_disagreement: float = 10.
    normal_centers: int = 256
    normal_neighbors: int = 16
    min_margin: float = .015

    def __post_init__(self):
        schedule = grid(steps=self.steps, start=self.start)
        if type(self.pose_index) is not int or self.pose_index not in schedule[:-1]:
            raise ValueError('pose_index must be an actual nonterminal native timestep')
        if not (math.isfinite(self.tau) and self.tau >= 0 and 0 < self.retained <= 1):
            raise ValueError('Invalid proximal strength or retained fraction')
        if not (0 <= self.min_angle <= self.max_angle <= 180 and 0 <= self.min_gap <= 1
                and 0 <= self.half_disagreement <= 180 and 0 <= self.min_margin <= 1):
            raise ValueError('Invalid angle, eigengap, half disagreement or normal score margin')
        if (type(self.normal_centers) is not int or self.normal_centers < 2
                or type(self.normal_neighbors) is not int or self.normal_neighbors < 3):
            raise ValueError('Need at least two patch centers and three neighbors per patch')


def native_probes(config: GridConfig | dict) -> tuple[int, ...]:
    """Save the last four pre-correction native estimates and the actual t0 terminal."""
    if isinstance(config, dict):
        config = GridConfig(**config)
    return tuple(grid(steps=config.steps, start=config.start)[-5:])


def _patches(observed, config):
    if (config.normal_centers, config.normal_neighbors) == (256, 16):
        return normal_patches(observed)
    points = np.unique(observed.astype(np.float64), axis=0)
    order = np.random.default_rng(20261122).permutation(len(points))
    centers = order[:config.normal_centers]
    distances = ((points[None] - points[centers, None]) ** 2).sum(axis=-1)
    distances[np.arange(len(centers)), centers] = np.inf
    k = config.normal_neighbors
    nearest = np.argpartition(distances, k - 1, axis=1)[:, :k]
    patches = points[nearest]
    patches -= patches.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(patches.transpose(0, 2, 1) @ patches)
    weights = np.maximum(values[:, 1] - values[:, 0], 0.) / np.maximum(values[:, 2], 1e-12)
    return vectors[:, :, 0], weights


def _surface_accepts(normals, weights, candidate, margin):
    options = np.stack((np.eye(3), candidate))
    if margin == .015:
        return bool(select(normals, weights, options))
    # With two choices and a nonnegative margin, both halves must prefer that same pose.
    fitted = np.abs(normals @ options).max(axis=-1) ** 2
    for half in np.array_split(np.arange(len(normals)), 2):
        if weights[half].sum() <= 0:
            return False
        base, proposed = np.average(fitted[:, half], axis=1, weights=weights[half])
        if proposed - base <= margin:
            return False
    return True


class GridPose(OutputPose):
    def __init__(self, observed, mask, indices, config: GridConfig):
        # The caller supplies the native schedule. The inherited update applies the historical cap.
        super().__init__(observed, mask, indices, 'pose_pca_all')
        self.observed = observed
        self.config = config

    def update(self, index, q, reference):
        if index == self.config.pose_index:
            return super().update(index, q, reference)
        return None

    def pca(self, q, row):
        cfg = self.config
        points = q[0, self.valid].double().cpu().numpy()
        row['reason'] = 'unstable'
        if len(points) < 6:
            return None
        matrix, gap = pca_basis(points)
        degrees = np.rad2deg(np.arccos(np.clip((matrix.trace() - 1) / 2, -1, 1)))
        if gap < cfg.min_gap or not cfg.min_angle <= degrees <= cfg.max_angle:
            return None
        left, right = (pca_basis(points[h])[0] for h in self.halves)
        if np.trace(left.T @ right) < 1 + 2 * math.cos(math.radians(cfg.half_disagreement)):
            return None
        candidate = torch.as_tensor(matrix, device=q.device, dtype=q.dtype)
        observed = self.observed[0].detach().cpu().numpy()
        if len(np.unique(observed, axis=0)) <= cfg.normal_neighbors:
            row['reason'] = 'surface_support'
            return None
        normals, weights = _patches(observed, cfg)
        if not _surface_accepts(normals, weights, candidate.cpu().double().numpy(), cfg.min_margin):
            row['reason'] = 'surface_veto'
            return None
        return candidate


def _items(runtime, condition, ids, seed):
    if (not len(ids) or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                            or not 0 <= i < len(runtime.labels) for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('Expected distinct original ModelNet40-C object IDs')
    if type(seed) is not int or not 0 <= seed * 100_003 + int(max(ids)) < 2**32 or seed < 0:
        raise ValueError('Invalid object-addressed seed')
    if 'data_' + condition + '_5.npy' not in runtime.identity['dataset_files']:
        raise ValueError('Unknown ModelNet40-C corruption')
    if runtime.condition != condition:
        runtime.dataset = runtime._dataset(runtime.options, condition)
        runtime.condition = condition
    for i in ids:
        # Match the historical dataset, noise and per-probe FPS seed contract for each original ID.
        rng = seed * 100_003 + int(i)
        with host_rng():
            np.random.seed(rng)
            points, target, valid, indices = runtime.dataset[int(i)]
        if np.asarray(target).item() != runtime.labels[i]:
            raise ValueError('Original object label changed during dataset preprocessing')
        x = torch.from_numpy(points)[None].cuda().float()
        mask = torch.from_numpy(valid).reshape(1, -1).cuda().bool()
        yield rng, x, mask, torch.from_numpy(indices).reshape(1, -1).cuda()


@torch.no_grad()
def predict_grid(runtime: SurfaceRuntime, condition: str, ids, config: GridConfig | dict, seed: int) -> dict:
    """Return B1-generated unnormalized logits in [object, head, native probe, class] order."""
    if isinstance(config, dict):
        config = GridConfig(**config)
    probes = native_probes(config)
    rows = []
    for rng, x, mask, indices in _items(runtime, condition, ids, seed):
        with deterministic_proximal(), host_rng(), torch.random.fork_rng(devices=devices(x)):
            torch.manual_seed(rng)
            noise = torch.randn_like(x)
            seeds = torch.randint(2**31, (501,), device='cpu').tolist()
            pose = GridPose(x, mask, indices, config)
            clouds, meta = sample(runtime.model, x.contiguous(), mask.contiguous(), noise.contiguous(),
                                  steps=config.steps, start=config.start,
                                  tau=config.tau, retained=config.retained, probe_indices=probes,
                                  output_rotation=pose.update)
            if (tuple(meta['candidate_indices']) != probes or meta['denoiser_calls'] != config.steps + 1
                    or len(pose.updates) != 1):
                raise ValueError('Unexpected native probe, denoiser or pose update schedule')
            heads = []
            for name in MODELS:
                values = []
                for index, cloud in zip(probes, clouds[0]):
                    random.seed(seeds[index])
                    np.random.seed(seeds[index])
                    torch.manual_seed(seeds[index])
                    logits = runtime._forward(name, cloud[None].contiguous())
                    if logits.shape != (1, 40):
                        raise ValueError('Expected one 40-class prediction per head and native probe')
                    values.append(logits[0])
                heads.append(torch.stack(values))
            scores = torch.stack(heads).cpu().numpy()
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite frozen-head logits')
        update = pose.updates[0]
        saved = clouds[0].cpu()
        rows.append(dict(logits=scores, pose=update['pose'], reason=update['reason'],
                         angle_degrees=update['applied_degrees'], accepted=update['reason'] == 'accepted',
                         input_sha256=tensor_hash(x, mask, indices), trajectory_sha256=tensor_hash(saved),
                         late3_trajectory_sha256=tensor_hash(saved[-3:])))
    ids = np.asarray(ids, dtype=np.int64)
    return dict(ids=ids, labels=runtime.labels[ids], probe_indices=np.asarray(probes),
                **{k: np.asarray([row[k] for row in rows]) for k in rows[0]})


def verify_baseline(runtime: SurfaceRuntime, condition: str, ids) -> dict:
    """Fail the smoke if a historical seed-0 B1 input, pose, late cloud, logit or decision changes."""
    measured = predict_grid(runtime, condition, ids, GridConfig(), 0)
    if tuple(measured['probe_indices'][-3:]) != PROBES:
        raise ValueError('The canonical readout schedule changed')
    objects = []
    for i, ident in enumerate(ids):
        ref = runtime.predict(condition, [ident])
        logits = measured['logits'][i, :, -3:]
        if (not np.array_equal(ref['logits'][0], logits)
                or not np.array_equal(ref['terminal'][0], logits[:, -1].argmax(-1))
                or not np.array_equal(ref['pm'][0], pm_decision(logits))
                or measured['late3_trajectory_sha256'][i] != ref['trajectory_sha256'][0]
                or any(not np.array_equal(measured[key][i], ref[key][0])
                       for key in ('reason', 'angle_degrees', 'pose', 'input_sha256'))):
            raise ValueError(f'Canonical surface grid parity failed for {condition} ID {ident}')
        accepted = bool(measured['accepted'][i])
        if condition == 'rotation' and ident in (321, 1146) and accepted != (ident == 321):
            raise ValueError(f'Historical Rotation acceptance changed for ID {ident}')
        objects.append(dict(id=int(ident), label=int(measured['labels'][i]), accepted=accepted,
                            reason=str(measured['reason'][i]), angle_degrees=float(measured['angle_degrees'][i]),
                            pose=measured['pose'][i].tolist(), input_sha256=str(measured['input_sha256'][i]),
                            trajectory_sha256=str(measured['late3_trajectory_sha256'][i]),
                            logits_sha256=sha256(np.ascontiguousarray(logits).tobytes()).hexdigest()))
    return dict(condition=condition, seed=0, probe_indices=list(PROBES), exact=True, objects=objects)
