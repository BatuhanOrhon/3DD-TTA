"""Paired local Scan diagnostic, validated against archived A100 classifier calls."""

import argparse
import ast
import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from prior_probe import SEED, author_definitions, author_prior, chamfer, checked, read_scan, scan_archive
from archive_probe import historical, T50_SHA
from classifier_backbones import FrozenClassifier
from cloudfixer_diffusion import sample
from cloudfixer_rotation import OutputPose, SURFACE_ARM
from scripts import eval_multibackbone_source as source, report_scan_t50 as report
from scripts.run_cloudfixer_point2vec import POLICIES

CONDITIONS = ("impulse", "rotation", "gaussian", "lidar")


def head_from_archive(z, spec):
    name = "model_probe_sources/study_svwa/model.py"
    raw = checked(z.read(name), spec["files"][name]["sha256"]).decode()
    tree = ast.parse(raw)
    defs = [
        d
        for d in tree.body
        if isinstance(d, (ast.ClassDef, ast.FunctionDef))
        and d.name in ("DGCNN_cls", "get_graph_feature", "knn")
    ]
    assert len(defs) == 3 and raw.count("device = torch.device('cuda')") >= 1
    for d in defs:
        if d.name == "get_graph_feature":
            text = ast.get_source_segment(raw, d)
            assert text.count("device = torch.device('cuda')") == 1
            defs[defs.index(d)] = ast.parse(
                text.replace("device = torch.device('cuda')", "device = x.device")
            ).body[0]
    ns = dict(torch=torch, nn=torch.nn, F=torch.nn.functional)
    exec(compile(ast.Module(body=defs, type_ignores=[]), name, "exec"), ns)
    model = ns["DGCNN_cls"](
        SimpleNamespace(
            k=20,
            cls_dim=15,
            emb_dims=1024,
            dropout=0.5,
            transformer_config=SimpleNamespace(dataset_name="modelnet"),
        )
    )
    name = "checkpoints/svwa_dgcnn_scanobjectnn.pth"
    state = torch.load(
        io.BytesIO(checked(z.read(name), spec["files"][name]["sha256"])),
        map_location="cpu",
        weights_only=True,
    )["base_model"]
    clean = {k.removeprefix("module."): v for k, v in state.items()}
    assert len(clean) == len(state)
    model.load_state_dict(clean, strict=True)
    head = FrozenClassifier(model, "dgcnn", 15, input_layout="bnc")
    assert source.state_hash(head) == spec["states"]["dgcnn"]
    return head


def fps(x, n=1024):
    # Port the PointNet++ kernel's first index and near-origin exclusion.
    # Float tie-breaking can differ across devices; the A100 parity panel quantifies this.
    out = np.empty(n, dtype=int)
    out[0] = 0
    dist = np.full(len(x), 1e10, dtype=np.float32)
    dist[np.einsum("ij,ij->i", x, x) <= 1e-3] = -1
    for i in range(1, n):
        dif = x - x[out[i - 1]]
        np.minimum(dist, np.einsum("ij,ij->i", dif, dif), out=dist)
        out[i] = np.argmax(dist)
    return x[out]


def scores(head, clouds):
    xyz = np.stack([fps(v) for v in clouds])
    with torch.inference_mode():
        return head(torch.from_numpy(xyz)).numpy()


def classify(head, clouds, label):
    logits = scores(head, clouds)
    p = torch.from_numpy(logits).double().softmax(-1).mean(0).numpy()
    return int(p.argmax()), float(p[label])


def official_item(official):
    ops = author_definitions(
        official / "utils/pc_utils.py", ("rotate_pc", "rotate_shape", "scale"), {"np": np}
    )
    tree = ast.parse((official / "datasets/dataloader.py").read_bytes())
    m = next(
        m
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == "ModelNet40C"
        for m in c.body
        if isinstance(m, ast.FunctionDef) and m.name == "__getitem__"
    )
    exec(compile(ast.Module(body=[m], type_ignores=[]), "dataloader.py", "exec"), ops)
    return ops["__getitem__"]


def frame(cloud):
    points = cloud - cloud.mean(0)
    return points / np.linalg.norm(points, axis=1).max()


class HostSampler:
    """Geometry stays on CPU; only the official denoiser forward uses Metal."""

    def __init__(self, model, device):
        self.model = model
        self.T = model.T
        self.gamma = model.gamma.to("cpu")
        self.alpha, self.sigma = model.alpha, model.sigma
        self.device = device

    def phi(self, x, t, mask):
        return self.model.phi(x.to(self.device), t.to(self.device), mask.to(self.device)).cpu()


def forward_frame(cloud, ops):
    return ops["rotate_shape"](frame(cloud), "x", np.pi / 2)


def parity(head, prod, source_zip):
    modes = {name: [] for name in ("t50", "frame", "cf")}
    for condition in CONDITIONS:
        g = np.load(
            io.BytesIO(report.checked_object(prod.read, "store/smoke_" + condition + ".npz")[0]),
            allow_pickle=False,
        )
        ids = g["ids"]
        assert np.array_equal(ids, np.arange(4))
        b = np.load(
            io.BytesIO(report.checked_object(prod.read, "store/dgcnn_" + condition + "_0000.npz")[0]),
            allow_pickle=False,
        )
        live = scores(head, g["clouds"].reshape(-1, *g["clouds"].shape[2:])).reshape(4, 3, 15)
        modes["t50"].append((live, b["logits"][:4]))
        ref = historical(source_zip, "dgcnn_" + condition + "_0000")["dgcnn"]
        geo = historical(source_zip, "geo_" + condition + "_0000")
        for name, idx, field in (("frame", 1, "frame"), ("cf", 2, "repaired")):
            modes[name].append((scores(head, geo[field]), ref[:, idx]))
    result = {}
    for mode, batches in modes.items():
        x = np.concatenate([v.reshape(-1, 15) for v, _ in batches])
        y = np.concatenate([v.reshape(-1, 15) for _, v in batches])
        agreement = int((x.argmax(1) == y.argmax(1)).sum())
        result[mode] = dict(
            n=len(x),
            agree=agreement,
            median_abs_logit=float(np.median(abs(x - y))),
            max_abs_logit=float(abs(x - y).max()),
        )
    return result


@torch.no_grad()
def run(a):
    torch.set_num_threads(4)
    z, spec = scan_archive(a.assets)
    assert report.file_sha(a.t50) == T50_SHA and report.file_sha(a.plain) == report.CF_ARCHIVE_SHA
    old = ZipFile(a.plain)
    prod = ZipFile(a.t50)
    head = head_from_archive(z, spec)
    quality = parity(head, prod, old)
    print("parity", quality, flush=True)
    a.parity.write_text(json.dumps(quality, indent=2) + "\n")
    # On the same stored 3D inputs the portable head must reproduce at least 95% of historical top-1 calls.
    if sum(v["agree"] for v in quality.values()) < 0.95 * sum(v["n"] for v in quality.values()):
        raise RuntimeError("Insufficient A100 classification parity")
    prior = HostSampler(author_prior(a.official, z, spec, a.device), a.device)
    item = official_item(a.official)
    ops = author_definitions(a.official / "utils/pc_utils.py", ("rotate_shape",), {"np": np})
    labels = read_scan(z, spec, "label.npy").reshape(-1)
    clean = read_scan(z, spec, "data_original.npy")
    ids = np.sort(np.random.default_rng(SEED).choice(len(labels), 32, replace=False))
    with a.output.open("x") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            (
                "condition",
                "id",
                "label",
                "accepted",
                "angle_deg",
                "arm",
                "pred",
                "true_prob",
                "cd_to_clean",
                "cd_to_input",
            )
        )
        for c in CONDITIONS:
            raw = read_scan(z, spec, f"data_{c}_5.npy")
            assert raw.shape[1] <= 2048
            ds = SimpleNamespace(
                pc_list=raw,
                label_list=labels,
                corruption=c,
                rotate=True,
                jitter=False,
                random_rotation=False,
                subsample=2048,
            )
            for ix in ids:
                ident = int(ix)
                obs = raw[ident].copy()
                ref_clean = frame(clean[ident])
                obs_unit = frame(obs)
                x, y, mask, index = item(ds, ident)
                assert y == labels[ident]
                np.testing.assert_allclose(forward_frame(x, ops), obs_unit, atol=3e-5, rtol=3e-5)
                x = torch.from_numpy(x[None])
                mask = torch.from_numpy(mask.reshape(1, -1)).bool()
                idx = torch.from_numpy(index.reshape(1, -1))
                noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(ident))
                pose = OutputPose(x, mask, idx, SURFACE_ARM)

                def update(t, pre, ref):
                    return pose.update(t, pre, ref) if t == 50 else None

                on, _ = sample(prior, x, mask, noise, output_rotation=update, **POLICIES["proximal_pm"])
                rec = pose.updates[0]
                accepted = rec["reason"] == "accepted"
                # If the selector returns None all nine inputs and outputs are identical by construction.
                if accepted or ident == ids[0]:
                    off, _ = sample(prior, x, mask, noise, **POLICIES["proximal_pm"])
                    if not accepted:
                        torch.testing.assert_close(on, off, rtol=0, atol=0)
                else:
                    off = on
                framed = lambda arr: np.stack([forward_frame(v, ops) for v in arr[0].numpy()])
                t50 = framed(on)
                no_pose = framed(off)
                geo = historical(old, f"geo_{c}_{ident // 4 * 4:04d}")
                pos = int(np.flatnonzero(geo["ids"] == ident).item())
                center = obs.mean(0)
                radius = np.linalg.norm(obs - center, axis=1).max()
                g = prior.gamma(torch.tensor([[80 / 500.0]], dtype=x.dtype))
                noisy = x + prior.sigma(g, target_tensor=x) / prior.alpha(g, target_tensor=x) * noise
                arms = {
                    "raw": obs[None],
                    "frame": obs_unit[None],
                    "noise80": forward_frame(noisy[0].numpy(), ops)[None],
                    "cf": geo["repaired"][pos : pos + 1],
                    "no_pose": no_pose,
                    "t50": t50,
                    "scale_restore": t50 * radius + center,
                }
                if a.noise_control:
                    zero, _ = sample(prior, x, mask, torch.zeros_like(noise), **POLICIES["proximal_pm"])
                    arms["zero_noise_no_pose"] = framed(zero)
                for name, points in arms.items():
                    pred, prob = classify(head, points, y)
                    terminal = frame(points[-1]) if name in ("raw", "scale_restore") else points[-1]
                    writer.writerow(
                        (
                            c,
                            ident,
                            int(y),
                            int(accepted),
                            rec["applied_degrees"],
                            name,
                            pred,
                            prob,
                            chamfer(terminal, ref_clean),
                            chamfer(terminal, obs_unit),
                        )
                    )
                out.flush()
            print("completed", c, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "official", "plain", "t50", "output", "parity"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--noise-control", action="store_true")
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    run(p.parse_args())
