"""Replay the released Scan reader and compare physically matched diffusion frames."""
import argparse
import ast
import csv
import io
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scan_gap_20261202"))
from paired_probe import (HostSampler, OutputPose, POLICIES, SURFACE_ARM, T50_SHA, author_definitions,
                          author_prior, checked, forward_frame, frame, head_from_archive, historical,
                          official_item, parity, read_scan, report, sample, scan_archive, scores)

LOADER_SHA = "fa9822d4bde9aab13ee130008435ef3af266c1ef31c04bbd55a4f1a9e556d888"


def reader_definitions(path, sha, class_name, function_name):
    source = checked(path.read_bytes(), sha)
    defs = [n for n in ast.parse(source).body if getattr(n, "name", "") in (function_name, class_name)]
    assert len(defs) == 2
    ns = dict(np=np, os=os, torch=torch, Dataset=torch.utils.data.Dataset)
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), "exec"), ns)
    return ns[class_name]


def check_reader(args, z, manifest):
    cf_reader = reader_definitions(args.official / "datasets/tta_datasets.py", LOADER_SHA,
                                   "ScanObjectNN", "load_data")
    bftt_reader = reader_definitions(args.bftt_reader, "10aeb1f364209a23fd912717619f0a4a59dbd2117d6e3ce49c70bb82197f7d9f",
                                     "ScanObjectNNC", "load_data_c")
    labels = read_scan(z, manifest, "label.npy")
    results = {}
    with TemporaryDirectory() as root:
        np.save(Path(root) / "label.npy", labels, allow_pickle=False)
        for condition in ("clean", *report.CORRUPTIONS):
            name = "data_original.npy" if condition == "clean" else f"data_{condition}_5.npy"
            key = "datasets/scanobjectnn_c/" + name
            dst = Path(root) / ("clean.npy" if condition == "clean" else name)
            dst.write_bytes(checked(z.read(key), manifest["files"][key]["sha256"]))
            raw = read_scan(z, manifest, name)
            if condition == "clean":
                os.link(dst, Path(root) / name)
            ds = cf_reader(SimpleNamespace(split="test", corruption=condition, severity=5), root)
            bftt = bftt_reader(test_data_path=root, corruption="original" if condition == "clean" else condition,
                               severity=5)
            assert len(ds) == len(bftt) == len(raw) == len(labels) == 581 and raw.dtype == np.float32
            for ident in range(len(ds)):
                xyz, y = ds[ident]
                assert xyz.dtype == torch.float32 and xyz.shape == raw[ident].shape
                original, label = bftt[ident]
                assert original.shape == xyz.shape and original.dtype == np.float32
                assert xyz.numpy().tobytes() == raw[ident].tobytes() == original.tobytes()
                assert int(y) == labels.reshape(-1)[ident] == np.asarray(label).item()
            results[condition] = dict(objects=len(ds), byte_identical_both_readers=len(ds), points=raw.shape[1], original_dtype=str(raw.dtype))
            dst.unlink()
    (args.out / "reader.json").write_text(json.dumps(results, indent=2) + "\n")


def native_axes(x):
    return torch.stack((x[..., 0], x[..., 2], -x[..., 1]), dim=-1)


@torch.inference_mode()
def run_probe(args, z, manifest):
    assert report.file_sha(args.t50) == T50_SHA and report.file_sha(args.plain) == report.CF_ARCHIVE_SHA
    labels = read_scan(z, manifest, "label.npy").reshape(-1)
    previous = np.random.default_rng(20261202).choice(len(labels), 32, replace=False)
    ids = np.sort(np.random.default_rng(20261204).choice(np.setdiff1d(np.arange(len(labels)), previous), 32, replace=False))
    head = head_from_archive(z, manifest)
    item = official_item(args.official)
    ops = author_definitions(args.official / "utils/pc_utils.py", ("rotate_shape",), {"np": np})
    with ZipFile(args.plain) as plain, ZipFile(args.t50) as prod:
        quality = parity(head, prod, plain)
        assert all(v["agree"] == v["n"] for v in quality.values()), quality
        prior = HostSampler(author_prior(args.official, z, manifest, "mps"), "mps")
        parity_file = "direct_parity.json" if args.phase == "direct" else "parity.json"
        (args.out / parity_file).write_text(json.dumps(quality, indent=2) + "\n")
        filename = "direct.csv" if args.phase == "direct" else "axis.csv"
        with (args.out / filename).open("x") as output:
            rows = csv.writer(output, lineterminator="\n")
            rows.writerow(("condition", "id", "label", "axis", "raw", "frame", "cf", "a100_pm",
                           "pose_accepted", "t80", "t50_pre", "t20", "t10", "t0", "pm"))
            for kind in report.CORRUPTIONS:
                raw = read_scan(z, manifest, f"data_{kind}_5.npy")
                ds = SimpleNamespace(pc_list=raw, label_list=labels, corruption=kind, rotate=True,
                                     jitter=False, random_rotation=False, subsample=2048)
                for i in ids:
                    ident = int(i)
                    x, y, mask, index = item(ds, ident)
                    assert y == labels[i]
                    x = torch.from_numpy(x[None])
                    idx = torch.from_numpy(index.reshape(1, -1))
                    mask = torch.from_numpy(mask.reshape(1, -1)).bool()
                    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(ident))
                    original = native_axes(x)
                    np.testing.assert_allclose(frame(original[0].numpy()), frame(raw[i]), atol=3e-5, rtol=3e-5)
                    np.testing.assert_allclose(forward_frame(x[0].numpy(), ops), frame(original[0].numpy()), atol=3e-6)
                    np.testing.assert_allclose(native_axes(noise).numpy(),
                                               ops["rotate_shape"](noise.numpy(), "x", np.pi / 2), atol=1e-7)
                    b = historical(plain, f"dgcnn_{kind}_{ident//4*4:04d}")
                    pos, = np.flatnonzero(b["ids"] == i)
                    assert b["labels"][pos] == y
                    old = b["dgcnn"][pos].argmax(-1)
                    block, _ = report.checked_object(prod.read, f"store/dgcnn_{kind}_{ident//32*32:04d}.npz")
                    with np.load(io.BytesIO(block), allow_pickle=False) as data:
                        assert data["ids"][ident % 32] == ident and data["labels"][ident % 32] == y
                        historical_pm = report.probabilities_and_terminal(data["logits"])[0][ident % 32]
                    native_noise = native_axes(noise)
                    if args.phase == "direct":
                        arms = (("direct", torch.from_numpy(raw[i:i+1]), native_noise),)
                    else:
                        arms = (("author", x, noise), ("native", original, native_noise))
                    for axis, obs, eps in arms:
                        pose = OutputPose(obs, mask, idx, SURFACE_ARM)
                        captures = {}

                        def observe(t, state, pre, clean, alpha, sigma):
                            if t in (80, 50):
                                captures[t] = pre[0]

                        def rotate(t, pre, ref):
                            return pose.update(t, pre, ref) if t == 50 else None

                        late, meta = sample(prior, obs, mask, eps, observe=observe, output_rotation=rotate,
                                            **POLICIES["proximal_pm"])
                        assert meta["candidate_indices"] == [20, 10, 0]
                        clouds = torch.stack([captures[80], captures[50], *late[0]]).numpy()
                        points = [forward_frame(v, ops) if axis == "author" else frame(v) for v in clouds]
                        logits = scores(head, points)
                        assert logits.shape == (5, 15) and np.isfinite(logits).all()
                        pm = torch.from_numpy(logits[2:]).double().softmax(-1).mean(0).argmax().item()
                        rows.writerow((kind, ident, y, axis, *old, historical_pm,
                                       int(pose.updates[0]["reason"] == "accepted"), *logits.argmax(1), pm))
                    output.flush()
                print("completed", kind, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reader", "probe", "direct"))
    for arg in ("assets", "plain", "t50", "official", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--bftt-reader", type=Path)
    args = parser.parse_args()
    if args.phase == "reader" and args.bftt_reader is None:
        parser.error("--bftt-reader is required for reader")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    archive, manifest = scan_archive(args.assets)
    with archive:
        (check_reader if args.phase == "reader" else run_probe)(args, archive, manifest)
