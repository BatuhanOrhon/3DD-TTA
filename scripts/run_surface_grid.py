#!/usr/bin/env python3
"""Run object-disjoint Surface PCA development and locked validation on mounted Drive."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
import time
import traceback
from uuid import uuid4
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import MountStore, canonical, hard_deadline, sha
from research_artifacts import CORRUPTIONS
from scripts.run_cloudfixer_surface_four import MODELS, checked, disk_reader, file_sha, owned_writer, sealed, sidecar


def _unique(values, allowed):
    return isinstance(values, list) and bool(values) and all(allowed(v) for v in values) and len(set(values)) == len(values)


def iter_units(grid: dict, phase: str, shard: int = 0, shards: int = 1, selection: dict = None):
    """Yield stable membership. Original candidate index determines shard in both phases."""
    candidates = grid["candidates"]
    names = [c["id"] for c in candidates]
    if (grid["schema"] != 1 or grid["dataset"] != "modelnet40_c" or grid["models"] != list(MODELS)
            or not _unique(names, lambda s: isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", s))
            or names[0] != "baseline" or any(not isinstance(c["config"], dict) for c in candidates)
            or not all(_unique(grid[k], lambda c: c in CORRUPTIONS) for k in ("corruptions", "validation_corruptions"))
            or not all(_unique(grid[k], lambda i: type(i) is int and 0 <= i < 2468) for k in ("dev_ids", "validation_ids"))
            or set(grid["dev_ids"]) & set(grid["validation_ids"])
            or grid["development_seed"] != 0 or type(grid["development_seed"]) is not int
            or not _unique(grid["validation_seeds"], lambda s: type(s) is int and 0 <= s <= 42000)
            or type(grid["block_size"]) is not int or not 1 <= grid["block_size"] <= 2468
            or type(shards) is not int or shards not in (1, 2) or type(shard) is not int or not 0 <= shard < shards):
        raise ValueError("Invalid grid registration, candidate, split, seed or shard")
    active = names
    if phase == "development" and selection is None:
        ids, conditions, seeds = grid["dev_ids"], grid["corruptions"], [grid["development_seed"]]
    elif phase == "validation" and selection:
        winner = selection["winner"]["id"]
        active = ["baseline"] if winner == "baseline" else ["baseline", winner]
        if (selection.get("schema") != 1 or winner not in names or selection.get("candidate_ids") != active
                or selection["winner"].get("readout") not in grid["readouts"]):
            raise ValueError("Selection does not lock a registered candidate and readout")
        ids, conditions, seeds = grid["validation_ids"], grid["validation_corruptions"], grid["validation_seeds"]
    else:
        raise ValueError("Validation requires a locked selection and development accepts none")
    assigned = [name for index, name in enumerate(names) if index % shards == shard and name in active]
    # Complete each joint candidate across all corruptions before moving to the next one.
    if phase == "development" and "pm_policies" in grid:
        pairs = ((condition, name) for name in assigned for condition in conditions)
    else:
        pairs = ((condition, name) for condition in conditions for name in assigned)
    for condition, name in pairs:
        for seed in seeds:
            for start in range(0, len(ids), grid["block_size"]):
                yield dict(phase=phase, candidate=name, corruption=condition, seed=seed,
                           offset=start, ids=ids[start:start + grid["block_size"]])


def receipt_path(unit: dict) -> Path:
    return (Path("blocks") / unit["phase"] / unit["candidate"] / unit["corruption"]
            / ("seed-" + str(unit["seed"])) / f"{unit['offset']:04d}.json")


def _signature(unit, campaign, manifest_sha256, selection_sha256):
    if (campaign["manifest_sha256"] != manifest_sha256 or
            (unit["phase"] == "validation") != (selection_sha256 is not None)):
        raise ValueError("Block manifest or selection identity differs")
    return dict(unit, manifest_sha256=manifest_sha256, science_sha256=sha(canonical(campaign)),
                selection_sha256=selection_sha256)


def _validate(arrays, signature, campaign):
    ids = signature["ids"]
    n = len(ids)
    probes = campaign["probes"][signature["candidate"]]
    expected = dict(ids=ids, labels=[campaign["labels"][i] for i in ids], models=list(MODELS),
                    probe_indices=probes, signature_sha256=sha(canonical(signature)))
    for k, value in expected.items():
        if not np.array_equal(arrays[k], value):
            raise ValueError("Block identity differs for " + k)
    if any(arrays[k].dtype.kind not in "iu" for k in ("ids", "labels", "probe_indices")):
        raise ValueError("Object IDs, labels and probe indices must be integers")
    logits, flags, reasons, angles, pose = (arrays[k] for k in ("logits", "accepted", "reason", "angle_degrees", "pose"))
    if logits.shape != (n, len(MODELS), len(probes), 40) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError("Expected finite float32 logits for every head, probe and class")
    if (flags.shape != (n,) or flags.dtype != np.bool_ or reasons.shape != (n,) or reasons.dtype.kind != "U"
            or not np.isin(reasons, ["accepted", "unstable", "surface_support", "surface_veto"]).all()
            or not np.array_equal(flags, reasons == "accepted") or angles.shape != (n,)
            or not np.isfinite(angles).all() or np.any(angles < 0) or np.any(angles[~flags] != 0)
            or pose.shape != (n, 3, 3) or not np.isfinite(pose).all()):
        raise ValueError("Invalid pose flags, reasons, angles or rotations")
    for key in ("input_sha256", "trajectory_sha256"):
        if arrays[key].shape != (n,) or not all(re.fullmatch("[0-9a-f]{64}", str(v)) for v in arrays[key]):
            raise ValueError("Missing per-object " + key)
    if not re.fullmatch("[0-9a-f]{32}", str(arrays["attempt"].item())):
        raise ValueError("Invalid worker attempt")
    for key in ("wall_seconds", "peak_mib"):
        val = arrays[key]
        if val.shape != () or not math.isfinite(float(val)) or float(val) < 0:
            raise ValueError("Invalid block measurement " + key)


def _load_arrays(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as saved:
        if len(saved.files) != len(set(saved.files)):
            raise ValueError("Duplicate NPZ members")
        return dict(saved)


def _runtime_digest(root, attempt, science_sha256):
    if not re.fullmatch("[0-9a-f]{32}", attempt):
        raise ValueError("Invalid worker attempt")
    if (root / "attempts" / (attempt + ".invalid.json")).exists():
        raise ValueError("Block belongs to an invalid worker attempt")
    data = checked(disk_reader(root / "attempts"), attempt + ".runtime.json")
    segment = json.loads(data)
    if segment.get("attempt") != attempt or segment.get("science_sha256") != science_sha256:
        raise ValueError("Worker runtime segment identity differs")
    return sha(data)


def read_block(root: Path, unit: dict, *, manifest_sha256: str, selection_sha256: str = None,
               science_sha256: str = None, campaign: dict = None) -> dict:
    """Read one acknowledged unit, authenticating its exact data and scientific identity."""
    if campaign is None:
        campaign = json.loads(checked(disk_reader(root), "campaign.json"))
    signature = _signature(unit, campaign, manifest_sha256, selection_sha256)
    if science_sha256 is not None and signature["science_sha256"] != science_sha256:
        raise ValueError("Campaign science identity differs")
    path = root / receipt_path(unit)
    rec = json.loads(path.read_bytes())
    if (rec.get("schema") != 1 or rec.get("unit") != signature
            or not re.fullmatch("[0-9a-f]{64}", rec.get("sha256", ""))
            or rec.get("payload") != "data_" + rec["sha256"] + ".npz"):
        raise ValueError("Block receipt signature or payload identity differs: " + str(path))
    data = MountStore(path.parent).get(rec["payload"])
    if rec.get("bytes") != len(data) or rec["sha256"] != sha(data):
        raise ValueError("Block payload length or digest differs: " + str(path))
    arrays = _load_arrays(data)
    _validate(arrays, signature, campaign)
    digest = _runtime_digest(root, str(arrays["attempt"].item()), signature["science_sha256"])
    if arrays["runtime_sha256"].item() != digest:
        raise ValueError("Block attempt runtime digest differs")
    return arrays


def write_block(root: Path, unit: dict, result: dict, *, campaign: dict, attempt: str, wall_seconds: float,
                peak_mib: float, manifest_sha256: str, selection_sha256: str = None) -> dict:
    signature = _signature(unit, campaign, manifest_sha256, selection_sha256)
    fields = ("ids", "labels", "logits", "probe_indices", "accepted", "reason", "angle_degrees", "pose",
              "input_sha256", "trajectory_sha256")
    arrays = {k: np.asarray(result[k]) for k in fields}
    arrays.update(models=np.asarray(MODELS), signature_sha256=np.asarray(sha(canonical(signature))),
                  attempt=np.asarray(attempt), wall_seconds=np.asarray(wall_seconds), peak_mib=np.asarray(peak_mib))
    arrays["runtime_sha256"] = np.asarray(_runtime_digest(root, attempt, signature["science_sha256"]))
    _validate(arrays, signature, campaign)
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    data = stream.getvalue()
    digest = sha(data)
    rec = dict(schema=1, unit=signature, bytes=len(data), sha256=digest, payload="data_" + digest + ".npz")
    path = root / receipt_path(unit)
    store = MountStore(path.parent)
    store.put(rec["payload"], data)
    store.put(path.name, canonical(rec))
    read_block(root, unit, manifest_sha256=manifest_sha256, selection_sha256=selection_sha256, campaign=campaign)
    return rec


def run_blocks(*, grid, phase, shard, shards, selection, selection_sha256, manifest_sha256,
               campaign, runtime, predict, measure, root, attempt) -> dict:
    if selection is not None and selection.get("manifest_sha256") != manifest_sha256:
        raise ValueError("Locked selection refers to a different grid manifest")
    configs = {c["id"]: c["config"] for c in grid["candidates"]}
    counts = dict(written=0, reused=0)
    partial = phase == "development" and "pm_policies" in grid
    if partial:
        from scripts.analyze_surface_grid import readouts
        correct = np.zeros((len(grid["readouts"]), len(MODELS)), dtype=np.int64)
    for unit in iter_units(grid, phase, shard, shards, selection):
        path = receipt_path(unit)
        metadata = dict(campaign=campaign, manifest_sha256=manifest_sha256, selection_sha256=selection_sha256)
        if (root / path).exists():
            result = read_block(root, unit, **metadata)
            counts["reused"] += 1
        else:
            result, wall, peak = measure(lambda: predict(runtime, unit["corruption"], unit["ids"],
                                                         configs[unit["candidate"]], unit["seed"]))
            write_block(root, unit, result, attempt=attempt, wall_seconds=wall, peak_mib=peak, **metadata)
            counts["written"] += 1
            print("GRID_BLOCK_VERIFIED", str(path), counts, flush=True)
        if partial:
            conditions = grid["corruptions"]
            condition = unit["corruption"]
            if condition == conditions[0] and unit["offset"] == 0:
                correct.fill(0)
            predictions = readouts(result["logits"], grid["readouts"], grid["pm_policies"])
            labels = np.asarray(result["labels"])[:, None]
            for index, name in enumerate(grid["readouts"]):
                correct[index] += (predictions[name] == labels).sum(axis=0)
            if unit["offset"] + len(unit["ids"]) == len(grid["dev_ids"]):
                covered = conditions[:conditions.index(condition) + 1]
                record = dict(candidate=unit["candidate"], manifest_sha256=manifest_sha256,
                              science_sha256=sha(canonical(campaign)), seed=unit["seed"], models=list(MODELS),
                              conditions=covered, objects_per_model=len(grid["dev_ids"]) * len(covered),
                              complete_candidate=covered == conditions,
                              correct_by_policy_model=dict(zip(grid["readouts"], correct.tolist())))
                sealed(root / "progress" / unit["candidate"] / (condition + ".json"), canonical(record))
    return counts


def source_archive(runtime, historical_manifest):
    """Deterministic source ZIP can be compared across independent A100 segments."""
    from scripts import surface_grid_geometry
    if Path(surface_grid_geometry.__file__).resolve() != ROOT / "scripts/surface_grid_geometry.py":
        raise ValueError("Unexpected executed grid geometry module")
    expected = runtime.identity["source_files"]
    names = set(expected) | {"scripts/run_surface_grid.py", "scripts/surface_grid_geometry.py", "cloudfixer_store.py",
                             "scripts/run_cloudfixer_surface_four.py", "research_artifacts.py",
                             "scripts/prepare_surface_grid.py", "scripts/analyze_surface_grid.py",
                             "cfgs/cloudfixer_surface512.json", "scripts/prepare_surface_grid_joint.py",
                             "scripts/analyze_surface_grid_weights.py", "scripts/analyze_cloudfixer_surface_four.py",
                             "cfgs/surface_grid_20261129.json"}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as out:
        for key in sorted(names):
            data = (ROOT / key).read_bytes()
            if key in expected and expected[key] != sha(data):
                raise ValueError("Runtime source changed after model loading: " + key)
            out.writestr(zipfile.ZipInfo(key), data, compress_type=zipfile.ZIP_DEFLATED)
        out.writestr(zipfile.ZipInfo("historical_manifest.json"), historical_manifest,
                     compress_type=zipfile.ZIP_DEFLATED)
    return stream.getvalue()


def register_campaign(root, runtime, args, grid, raw_grid, parity, probes):
    archive = source_archive(runtime, args.manifest.read_bytes())
    ident = dict(runtime.identity)
    hardware = dict(ident.pop("hardware"))
    if "A100" not in hardware["gpu"]:
        raise ValueError("The grid requires its registered A100 accelerator")
    numeric_runtime = {key: value for key, value in hardware.items() if key not in ("gpu", "total_bytes")}
    labels = runtime.labels
    if labels.shape != (2468,) or labels.dtype.kind not in "iu" or set(labels.tolist()) != set(range(40)):
        raise ValueError("Historical class mapping differs")
    meta = dict(schema=1, manifest_sha256=sha(raw_grid), sources_sha256=sha(archive), runtime=ident,
                numeric_runtime=numeric_runtime, labels=labels.tolist(), native_parity_sha256=sha(canonical(parity)),
                probes={c["id"]: list(probes(c["config"])) for c in grid["candidates"]},
                geometry_batch_size=1, parity_condition="rotation", parity_ids=[321, 1146])
    # Keep registration identical even if the replacement A100 has a different memory capacity.
    sealed(root / "grid.json", raw_grid)
    sealed(root / "scientific_sources.zip", archive)
    sealed(root / "native_parity.json", canonical(parity))
    sealed(root / "campaign.json", canonical(meta))
    return meta, hardware


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("development", "validation"), required=True)
    for name in ("grid", "store", "manifest", "asset-root", "official-root", "diffusion", "dataset-root", "classifier"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--selection", type=Path)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--session", required=True)
    p.add_argument("--deadline-epoch", type=float, required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = cli(argv)
    for field, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, field, value.resolve())
    root = args.store
    drive = Path("/content/drive")
    if not drive.is_mount() or drive / "MyDrive" not in root.parents:
        raise ValueError("Scientific blocks require a mounted MyDrive destination")
    raw_grid = args.grid.read_bytes()
    grid = json.loads(raw_grid)
    raw_selection = args.selection.read_bytes() if args.selection else None
    selection = json.loads(raw_selection) if raw_selection is not None else None
    manifest_sha = sha(raw_grid)
    if selection is not None and selection.get("manifest_sha256") != manifest_sha:
        raise ValueError("Locked selection belongs to a different grid")
    pending = list(iter_units(grid, args.phase, args.shard, args.shards, selection))
    remaining = args.deadline_epoch - time.time()
    if not math.isfinite(remaining) or remaining <= 0:
        raise TimeoutError("Registered GPU deadline elapsed")
    attempt = uuid4().hex
    prefix = root / "attempts" / attempt
    started = time.time()
    lock = root / args.phase / ("shard-" + str(args.shard))
    with hard_deadline(remaining), owned_writer(lock):
        sealed(prefix.with_suffix(".start.json"), canonical(dict(schema=1, phase=args.phase, shard=args.shard,
               shards=args.shards, session=args.session, attempt=attempt, started_epoch=started,
               deadline_epoch=args.deadline_epoch, manifest_sha256=manifest_sha, units=len(pending),
               command=shlex.join(sys.argv))))
        status = dict(status="failed")
        try:
            if not pending:
                status = dict(status="complete", written=0, reused=0)
                return
            if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") != ":4096:8":
                raise ValueError("Historical baseline requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
            import torch
            from scripts.cloudfixer_surface_four_runtime import SurfaceRuntime
            from scripts.surface_grid_geometry import native_probes, predict_grid, verify_baseline
            runtime = SurfaceRuntime(args)
            parity = verify_baseline(runtime, "rotation", [321, 1146])
            if parity.get("exact") is not True:
                raise ValueError("Native baseline parity failed")
            campaign, hardware = register_campaign(root, runtime, args, grid, raw_grid, parity, native_probes)
            if raw_selection is not None:
                sealed(root / "selection.json", raw_selection)
            native = {name: file_sha(Path(module.__file__)) for name, module in list(sys.modules.items())
                      if str(getattr(module, "__file__", "") or "").endswith(".so") and any(
                          key in str(module.__file__) for key in ("pointnet2", "knn_cuda", "pytorch3d", "chamfer", "torch_extensions"))}
            free, total = torch.cuda.mem_get_info()
            sealed(prefix.with_suffix(".runtime.json"), canonical(dict(science_sha256=sha(canonical(campaign)),
                   native_sha256=native, hardware=hardware, free_bytes=free, total_bytes=total,
                   session=args.session, attempt=attempt, parity_sha256=sha(canonical(parity)))))
            def measure(call):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                result = call()
                torch.cuda.synchronize()
                return result, time.perf_counter() - start, torch.cuda.max_memory_allocated() / 2**20
            counts = run_blocks(grid=grid, phase=args.phase, shard=args.shard, shards=args.shards, selection=selection,
                                selection_sha256=sha(raw_selection) if raw_selection is not None else None,
                                manifest_sha256=manifest_sha, campaign=campaign, runtime=runtime, predict=predict_grid,
                                measure=measure, root=root, attempt=attempt)
            try:
                if runtime.verify_frozen() != campaign["runtime"]["frozen_states"]:
                    raise ValueError("Frozen classifier or prior changed")
            except Exception as error:
                sealed(prefix.with_suffix(".invalid.json"), canonical(dict(reason=str(error), attempt=attempt)))
                raise
            status = dict(status="complete", **counts, frozen_states=campaign["runtime"]["frozen_states"])
            print("GRID_SHARD_VERIFIED", args.phase, args.shard, counts, flush=True)
        except BaseException:
            status["traceback"] = traceback.format_exc()
            raise
        finally:
            sealed(prefix.with_suffix(".end.json"), canonical(dict(status, attempt=attempt, end_epoch=time.time(),
                                                                   elapsed_seconds=time.time() - started)))


if __name__ == "__main__":
    main()
