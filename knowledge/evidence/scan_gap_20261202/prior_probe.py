"""Class-matched clean-object denoising with a known corruption and frozen author weights."""

import argparse
import ast
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch
from scipy.spatial import cKDTree

SEED = 20261202
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from cloudfixer_diffusion import verify_gamma

CLASSES = ("bed", "chair", "desk", "door", "sink", "sofa", "table", "toilet")
SCAN_MANIFEST = "718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97"
MODELNET_FILES = {
    "points": "8aa5000d74a7ee7c3f827d9e80a1b325a12544a01b23aa2c76f990c0109a260c",
    "labels": "97b6e660820103074ab192f10b6d9c33aa0446f1547ddb6ad2ca35a029a63b31",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(data, expected):
    if digest(data) != expected:
        raise ValueError("Input SHA-256 mismatch")
    return data


def scan_archive(path):
    z = ZipFile(path)
    m = json.loads(checked(z.read("manifest.json"), SCAN_MANIFEST))
    return z, m


def author_definitions(path, names, namespace):
    tree = ast.parse(path.read_bytes())
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {d.name for d in defs} == set(names)
    space = dict(namespace)
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), "exec"), space)
    return space


def read_scan(z, spec, filename):
    name = "datasets/scanobjectnn_c/" + filename
    return np.load(io.BytesIO(checked(z.read(name), spec["files"][name]["sha256"])), allow_pickle=False)


def author_prior(official, z, spec, device):
    for f in (
        "diffusion/__init__.py",
        "diffusion/transformer.py",
        "diffusion/build_model.py",
        "diffusion/diffusion.py",
        "diffusion/utils.py",
        "utils/pc_utils.py",
        "datasets/dataloader.py",
    ):
        checked((official / f).read_bytes(), spec["official_files"][f])
    sys.path.insert(0, str(official.resolve()))
    from diffusion.build_model import get_model

    options = SimpleNamespace(
        model="transformer",
        probabilistic_model="diffusion",
        diffusion_steps=500,
        diffusion_noise_schedule="polynomial_2",
        diffusion_noise_precision=1e-5,
        diffusion_loss_type="l2",
    )
    model = get_model(options, torch.device("cpu"))
    expected = model.gamma.gamma.detach().clone()
    name = "checkpoints/diffusion_model_transformer_modelnet40.npy"
    weights = torch.load(
        io.BytesIO(checked(z.read(name), spec["files"][name]["sha256"])),
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(weights, strict=True)
    print("Schedule", verify_gamma(model.gamma.gamma.detach(), expected), flush=True)
    return model.eval().requires_grad_(False).to(device)


def chamfer(a, b):
    return (np.mean(cKDTree(a).query(b)[0] ** 2) + np.mean(cKDTree(b).query(a)[0] ** 2)) / 2


def label_names(z, spec, official):
    path = "openpoints/dataset/scanobjectnn/scanobjectnn.py"
    tree = ast.parse(checked(z.read(path), spec["files"][path]["sha256"]))
    scans = [
        ast.literal_eval(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "classes" for t in n.targets)
        and isinstance(n.value, ast.List)
    ]
    dataloader = ast.parse((official / "datasets/dataloader.py").read_bytes())
    lists = [
        ast.literal_eval(v)
        for v in ast.walk(dataloader)
        if isinstance(v, ast.List)
        and len(v.elts) == 40
        and all(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in v.elts)
    ]
    assert scans and lists and all(s == scans[0] for s in scans) and all(s == lists[0] for s in lists)
    return {"scan": scans[0], "modelnet": lists[0]}


@torch.no_grad()
def run(args):
    torch.set_num_threads(4)
    z, spec = scan_archive(args.assets)
    dev = args.device
    model = author_prior(args.official, z, spec, dev)
    ops = author_definitions(
        args.official / "utils/pc_utils.py", ("scale", "rotate_pc", "rotate_shape"), {"np": np}
    )
    names = label_names(z, spec, args.official)
    pts = {
        "scan": read_scan(z, spec, "data_original.npy"),
        "modelnet": np.load(io.BytesIO(checked(args.modelnet.read_bytes(), MODELNET_FILES["points"]))),
    }
    labels = {
        "scan": read_scan(z, spec, "label.npy").reshape(-1),
        "modelnet": np.load(
            io.BytesIO(checked(args.labels.read_bytes(), MODELNET_FILES["labels"]))
        ).reshape(-1),
    }
    rng = np.random.default_rng(SEED)
    members = []
    for c in CLASSES:
        pools = {d: np.flatnonzero(labels[d] == names[d].index(c)) for d in pts}
        n = min(16, *map(len, pools.values()))
        ids = {d: rng.choice(pool, size=n, replace=False) for d, pool in pools.items()}
        for k in range(n):
            members.append((c, {d: int(ids[d][k]) for d in pts}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            ["dataset", "class", "id", "pair", "t", "noise_mse", "pred_mse", "noisy_cd", "pred_cd"]
        )
        for pair, (cls, ids) in enumerate(members):
            noise = torch.randn((1, 1024, 3), generator=torch.Generator().manual_seed(SEED + pair)).to(
                dev
            )
            pair_points = np.stack(
                [ops["rotate_pc"](ops["scale"](pts[d][ids[d]].copy(), "unit_std")) for d in pts]
            )
            assert pair_points.shape == (2, 1024, 3) and np.isfinite(pair_points).all()
            x = torch.from_numpy(pair_points).to(dev)
            for idx in (80, 50, 20):
                t = torch.full((2, 1), idx / 500, device=dev)
                g = model.gamma(t)
                alpha = model.alpha(g, target_tensor=x)
                sigma = model.sigma(g, target_tensor=x)
                latent = alpha * x + sigma * noise
                y = model.phi(latent, t, torch.ones_like(x[:, :, :1]))
                assert y.shape == x.shape and torch.isfinite(y).all()
                hat = ((latent - sigma * y) / alpha).cpu().numpy()
                uncorrected = (latent / alpha).cpu().numpy()
                error = (y - noise).square().mean(dim=(1, 2)).cpu().numpy()
                noise_power = float(noise.square().mean().item())
                for i, d in enumerate(pts):
                    w.writerow(
                        (
                            d,
                            cls,
                            ids[d],
                            pair,
                            idx,
                            noise_power,
                            float(error[i]),
                            chamfer(uncorrected[i], pair_points[i]),
                            chamfer(hat[i], pair_points[i]),
                        )
                    )
            if pair % 8 == 0:
                out.flush()
                print("matched pairs", pair + 1, "of", len(members), flush=True)
    print("COMPLETE", len(members), "pairs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "official", "modelnet", "labels", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    run(p.parse_args())
