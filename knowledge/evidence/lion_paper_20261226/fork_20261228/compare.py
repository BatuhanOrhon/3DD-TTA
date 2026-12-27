"""Replay upstream CPU geometry on pinned arrays. Stop before FPS, never predict a class."""

import ast
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from scipy.spatial import KDTree
from torch.utils.data import Dataset

from research_artifacts import CORRUPTIONS
from scripts.eval_multibackbone_guidance import decoded_to_geometry
from scripts.prepare_scan_development import TEST
from scripts.run_terminal_logit_pilot import prepare
from scripts.shapenet_assets import AUDIT

UPSTREAM = "107305fd7baf40b359f31c07d235599198be7324"
SCAN = json.loads(
    Path("knowledge/evidence/cloudfixer_scan_20261128/preparation.json").read_bytes()
)["scan_data"]["files"]


def geometry(rev):
    assert rev in (None, UPSTREAM)
    # Load only the dataset and geometry code, without importing the CUDA training stack.
    env = {
        "os": os,
        "np": np,
        "torch": torch,
        "Dataset": Dataset,
        "KDTree": KDTree,
        "tqdm": lambda x, **_: x,
    }
    names = {
        "PointDataset",
        "normalize",
        "unnormalize_data",
        "interpolate_point_cloud",
        "upsample",
        "upsample_all",
        "rotate_pointcloud",
        "rotateback_pointcloud",
    }
    files = ["utilities_3dd_tta.py"]
    if rev:
        names.add("process_batches")
        files.append("main_3dd_tta.py")
    for f in files:
        src = (
            subprocess.check_output(["git", "show", rev + ":" + f])
            if rev
            else Path(f).read_bytes()
        )
        for obj in ast.parse(src).body:
            if isinstance(obj, (ast.FunctionDef, ast.ClassDef)) and obj.name in names:
                exec(compile(ast.Module(body=[obj], type_ignores=[]), f, "exec"), env)  # noqa: S102 - reviewed repository functions only
    return SimpleNamespace(**{k: env[k] for k in names})


def check(ds, root, hashes):
    up, local = geometry(UPSTREAM), geometry(None)
    args = SimpleNamespace(
        dataset_name=ds.replace("_", "-"),
        device="cpu",
        gamma=0.01,
        eta=0.01,
        lambdaa=0.95,
    )
    labels = root / "label.npy"
    assert (
        hashlib.sha256(labels.read_bytes()).hexdigest() == hashes[labels.name]["sha256"]
    )
    y = np.load(labels, allow_pickle=False)
    assert y.shape == ((581,) if ds == "scanobjectnn_c" else (10261, 1))

    class BeforeFPS(Exception):
        pass

    def replay(x, *_):
        assert torch.equal(x, prepared)
        return decoded.clone()

    def inspect(x, n):
        assert n == 1024 and torch.equal(x, expected) and torch.isfinite(x).all()
        raise BeforeFPS

    up.process_batches.__globals__.update(
        tta_reconstruct=replay, misc=SimpleNamespace(fps=inspect)
    )
    for j, c in enumerate(CORRUPTIONS):
        path = root / f"data_{c}_5.npy"
        with path.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest()
                == hashes[path.name]["sha256"]
            )
        a, b = [o.PointDataset(root, labels, c) for o in (up, local)]
        assert len(a) == len(b) == len(y) and a.data.dtype == b.data.dtype == np.float32
        try:
            a[0]
        except TypeError as error:
            assert ds == "scanobjectnn_c" and "numpy.int64" in str(error)
            a.labels = y[:, None]  # Original from_numpy needs rows, not NumPy scalars.
            repair = "reshape_N_to_Nx1"
        else:
            assert ds == "shapenet_c"
            repair = "none"
        checked = 0
        for start in range(0, len(y), 32):
            rows = range(start, min(start + 32, len(y)))
            old, now = [
                tuple(torch.stack(v) for v in zip(*(d[i] for i in rows), strict=True))
                for d in (a, b)
            ]
            assert torch.equal(old[0], now[0]) and torch.equal(
                old[1].flatten(), now[1].flatten()
            )
            seed = [20261228, j, start]
            np.random.seed(seed)
            prepared, center, scale = prepare(now[0].numpy(), None, local, device="cpu")
            decoded = prepared.roll(1, dims=-1) * 0.75 + 0.125
            expected = decoded_to_geometry(decoded, ds, scale, center, local)
            np.random.seed(seed)
            try:
                up.process_batches([old], None, None, args, 5)
            except BeforeFPS:
                checked += len(rows)
        assert checked == len(y)
        yield [ds, c, a.data.shape[1], repair, checked]
        del a, b


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    scan, shape, h5, out = map(Path, sys.argv[1:])
    assert hashlib.sha256(h5.read_bytes()).hexdigest() == TEST
    with h5py.File(h5, "r") as f:
        np.testing.assert_array_equal(
            f["label"][:], np.load(scan / "label.npy", allow_pickle=False)
        )
    shape_files = {
        Path(k).name: v
        for k, v in AUDIT["files"].items()
        if k.startswith("data/shapenet_c/")
    }
    rows = []
    for args in [("scanobjectnn_c", scan, SCAN), ("shapenet_c", shape, shape_files)]:
        for row in check(*args):
            print(*row, flush=True)
            rows.append(row)
    assert len(rows) == 30 and sum(r[-1] for r in rows) == 162630
    with out.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "dataset",
                "corruption",
                "input_points",
                "upstream_label_adapter",
                "equal_raw_label_input_pre_fps",
            ]
        )
        w.writerows(rows)
