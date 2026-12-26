"""Run frozen ShapeNet-C controls and zero-start XYZ PM on the same rows, one object at a time."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import traceback

import numpy as np
import torch

from cloudfixer_rotation import SURFACE_ARM
from knowledge.evidence.paired_final_20261220.protocol import KINDS
from research_artifacts import (PER_COLUMNS, SUMMARY_COLUMNS, SUPPORTED_INPUTS, RunBundle,
                                corruption_row, summarize)
from scripts.eval_multibackbone_source import file_identity
from scripts.run_cloudfixer_point2vec import CF_OPTIONS, model_hash
from scripts.shapenet_assets import AUDIT, DRIVE_ZIP, LABEL, ROOT, data_file, inventory, stage_drive_zip
from scripts.shapenet_inference import METHODS, POLICY, VIEWS, infer, load_models

N = AUDIT["files"][LABEL]["shape"][0]
SOURCES = ("scripts/run_shapenet_c.py", "scripts/shapenet_inference.py", "scripts/shapenet_assets.py",
           "scripts/run_cloudfixer_point2vec.py", "scripts/run_cloudfixer_surface_four.py",
           "scripts/run_pointda10_scannet_t50.py", "scripts/verify_multibackbone_pointmae_parity.py",
           "scripts/eval_multibackbone_source.py", "cfgs/dataset_configs/ShapeNetCore.yaml",
           "knowledge/evidence/paired_final_20261220/protocol.py", "knowledge/evidence/shapenet_20261226/audit.json",
           "knowledge/evidence/shapenet_flow_20261226/smoke.json",
           "knowledge/evidence/scan_gap_20261202/prior_probe.py", "research_artifacts.py",
           "cfgs/tta_shapenet.yaml", "models_mate/Point_MAE.py", "utils_mate/misc.py",
           "cloudfixer_diffusion.py", "cloudfixer_rotation.py", "pointcloud_proximal.py",
           "classifier_backbones.py", "knowledge/evidence/cloudfixer_rotation_refocus_20261122/frame_check.py")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="Local assets directory (default with --drive-zip: /content/shapenet_c)")
    parser.add_argument("--drive-zip", nargs="?", type=Path, const=DRIVE_ZIP, metavar="PATH",
                        help=f"Stage the verified ShapeNet-C ZIP from mounted Drive (default: {DRIVE_ZIP})")
    parser.add_argument("--cloudfixer-root", type=Path, help="Default: <assets>/official")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--corruption", choices=SUPPORTED_INPUTS, default="gaussian")
    parser.add_argument("--start", type=int, default=0, help="Zero-based, inclusive")
    parser.add_argument("--count", type=int, default=1, help="0 selects all remaining rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--result-root", type=Path, default=ROOT / "result")
    args = parser.parse_args(argv)
    if args.drive_zip is not None:
        if args.cloudfixer_root is not None:
            parser.error("--drive-zip uses the bundled CloudFixer source")
        args.assets = args.assets or Path("/content/shapenet_c")
    elif args.assets is None:
        parser.error("Provide --assets or --drive-zip")
    if not 0 <= args.start < N or not 0 <= args.count <= N - args.start:
        parser.error(f"Range outside the {N} available rows")
    if not 0 <= args.seed < 2**32 // (N * len(KINDS)):
        parser.error("Seed outside supported row-key range")
    return args


def load_array(root: Path, name: str) -> np.ndarray:
    spec = AUDIT["files"][name]
    values = np.load(root / name, mmap_mode="r", allow_pickle=False)
    if list(values.shape) != spec["shape"] or values.dtype.str != spec["dtype"]:
        raise ValueError(f"Unexpected dtype or dimensions for {name}")
    return values


def evaluate(args: argparse.Namespace, bundle: RunBundle, config: dict) -> None:
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    root = args.assets.resolve()
    if args.drive_zip is not None:
        print("Verifying ShapeNet-C ZIP", args.drive_zip, flush=True)
        config["archive"] = stage_drive_zip(args.drive_zip, root)
        print("Verified archive", config["archive"], flush=True)
    official = (args.cloudfixer_root or root / "official").resolve()
    kind = args.corruption
    config["files"] = inventory(root, official, (kind,))
    config["sources"] = {f: file_identity(ROOT / f) for f in SOURCES}
    data = load_array(root, data_file(kind))
    labels = load_array(root, LABEL).reshape(-1)
    if not np.array_equal(np.unique(labels), np.arange(55)):
        raise ValueError("Expected ShapeNet-C labels 0..54")
    bundle.write_config(config)
    print("Verified", kind, data.shape, "loading Point-MAE and CloudFixer", flush=True)
    env = load_models(root, official, device)
    config["schedule"] = env.schedule
    models = (env.prior, env.head)
    config["frozen_states"] = [model_hash(m) for m in models]
    bundle.write_config(config)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ids = np.arange(args.start, config["stop"])
    logits = np.empty((len(ids), len(VIEWS), 55), dtype=np.float32)
    pred = np.empty((len(ids), len(METHODS)), dtype=np.int64)
    times = np.empty_like(pred, dtype=np.float64)
    offset = (args.seed * len(KINDS) + KINDS.index(kind)) * N
    with (bundle.path / "rows.jsonl").open("x") as log:
        for j, row in enumerate(ids):
            key = offset + int(row)
            logits[j], pred[j], meta, pose, times[j] = infer(env, data[row], kind, key)
            info = dict(id=int(row), key=key, pose=pose, xyz=meta, predictions=pred[j].tolist())
            print(json.dumps(info, allow_nan=False), file=log, flush=True)
            if j == 0 or (j + 1) % 32 == 0 or j + 1 == len(ids):
                print(kind, j + 1, "/", len(ids), "row", row, "pose", pose["reason"], flush=True)

    if [model_hash(m) for m in models] != config["frozen_states"]:
        raise RuntimeError("A frozen model changed during inference")
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0
    np.savez(bundle.path / "predictions.npz", ids=ids, labels=labels[ids], views=VIEWS, methods=METHODS,
             logits=logits, predictions=pred, seconds=times)
    coverage = "complete" if len(ids) == N else "partial"
    rows = [corruption_row(bundle.path.name, args.seed, kind, len(ids),
                           int((pred[:, i] == labels[ids]).sum()), float(times[:, i].sum()), peak,
                           coverage, method=method, dataset=config["dataset"], severity=config["severity"])
            for i, method in enumerate(METHODS)]
    for name, fields, values in (("per_corruption.csv", PER_COLUMNS, rows),
                                 ("summary.csv", SUMMARY_COLUMNS, [summarize([r]) for r in rows])):
        with (bundle.path / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(values)
    config.update(execution_status="complete", status=coverage)
    bundle.write_config(config)
    print("Frozen states unchanged. Coverage", coverage, flush=True)


def main() -> None:
    args = parse_args()
    if Path.cwd().resolve() != ROOT:
        raise SystemExit("Run from the 3DD-TTA repository root")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    config = dict(dataset="shapenet_c", method="pointmae_xyz_cf", seed=args.seed, batch_size=1,
                  device=args.device, corruption=args.corruption, severity=0 if args.corruption == "original" else 5,
                  start=args.start, stop=args.start + args.count if args.count else N, population=N,
                  methods=METHODS, views=VIEWS, classifier="Point-MAE", classes=55, classifier_points=1024,
                  policy=POLICY, initial_noise="zero", pose=SURFACE_ARM, cloudfixer=CF_OPTIONS,
                  cf_updates=[9, 30], official_commit=AUDIT["cloudfixer"], conditions=KINDS,
                  git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    cmd = shlex.join([sys.executable, "-m", "scripts.run_shapenet_c", *sys.argv[1:]])
    bundle = RunBundle.create(args.result_root, f"{args.corruption}_{args.start}_{config['stop']}", config, cmd)
    config.update(run_id=bundle.path.name, status="running", timestamp_timezone="UTC")
    print("Run directory", bundle.path, flush=True)
    (bundle.path / "environment.txt").write_text(
        f"{platform.platform()}\nPython {platform.python_version()}\nTorch {torch.__version__}\n"
        f"NumPy {np.__version__}\nCUDA {torch.version.cuda}\nDevice {args.device}\n")
    (bundle.path / "notes.md").write_text(
        "One condition, B1. Partial coverage is a flow check only. Labels are used after prediction.\n"
        "CPU uses PyTorch FPS, kNN and Chamfer. CUDA uses the native extensions.\n"
        "Times exclude shared preprocessing. XYZ t0 and PM share one measured path. "
        "GPU peak is for the entire paired run. These timings are diagnostic only.\n")
    with (bundle.path / "stdout.log").open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            evaluate(args, bundle, config)
        except BaseException:
            traceback.print_exc()
            config.update(execution_status="failed", status="failed")
            bundle.write_config(config)
            bundle.mark_failed()
            raise
    print("Completed", config["status"], "coverage", flush=True)


if __name__ == "__main__":
    main()
