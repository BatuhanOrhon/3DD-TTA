"""Evaluate the three locked Point2Vec candidates on paired severity-five objects."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import MountStore, canonical, hard_deadline, sha
from research_artifacts import CORRUPTIONS
from scripts.run_cloudfixer_surface_four import checked, disk_reader, file_sha, owned_writer, sealed

CANDIDATES = ("only_steps", "joint_tau0p20_ret0p95_t40", "joint_tau0p20_ret0p95_t60")
PROBES = {CANDIDATES[0]: [27, 13, 0], CANDIDATES[1]: [20, 10, 0], CANDIDATES[2]: [20, 10, 0]}
OBJECTS, BLOCK_SIZE = 2468, 32
TIMING_IDS = frozenset(int(v) for v in np.linspace(0, OBJECTS - 1, 32).round())
GRID_SHA = "21920cc6aee304cd4a28f47978fc6218d3d18559c4483897d2041157c7df177c"
ARCHIVE_SHA = "8fdd16417fca413a83d4fcd869c1e8b54c8d1352ef02baf27dbb4b49899a29e3"
ALLOWED_REASONS = ("accepted", "unstable", "surface_support", "surface_veto")


def registration(source_sha, reference_sha, anchors_sha, asset_manifest):
    if (reference_sha != "0fe5df494afe24796a15843c377ef266ff0947fcc23e9e3c690c315d5d773286"
            or anchors_sha != "12e01e498e87ab546629714a4d7dc08552e5e1e9f7e113227234ba6dc2c6c7b6"
            or file_sha(asset_manifest) != "be2fa5aa47414af425d5196497d6d50925f35883076355c20d5181f25cd59f79"):
        raise ValueError("Historical Point2Vec reference or asset manifest differs")
    grid_path = ROOT / "cfgs/surface_grid_joint_20261129.json"
    if file_sha(grid_path) != GRID_SHA:
        raise ValueError("The registered development grid changed")
    grid = json.loads(grid_path.read_bytes())
    configs = {c["id"]: c["config"] for c in grid["candidates"] if c["id"] in ("baseline", *CANDIDATES)}
    return dict(schema=1, dataset="modelnet40_c", severity=5, classifier="point2vec", seed=2,
                objects=OBJECTS, block_size=BLOCK_SIZE, corruptions=list(CORRUPTIONS),
                candidates=list(CANDIDATES), configs=configs, probes=PROBES,
                policies={k: grid["pm_policies"][k] for k in ("late3", "late3_w9_1_0_T0p75")},
                primary={k: "late3" if k == CANDIDATES[0] else "late3_w9_1_0_T0p75" for k in CANDIDATES},
                baseline="N8/K80/t50 late3", baseline_archive_sha256=ARCHIVE_SHA,
                reference_sha256=reference_sha, anchors_sha256=anchors_sha,
                asset_manifest_sha256=file_sha(asset_manifest), source_sha256=source_sha,
                grid_sha256=GRID_SHA, paired_timing_ids=sorted(TIMING_IDS), batch_size=1)


def unit_path(root, corruption, candidate, start, stop):
    if (corruption not in CORRUPTIONS or candidate not in CANDIDATES or type(start) is not int
            or not 0 <= start < OBJECTS or start % BLOCK_SIZE or stop != min(start + BLOCK_SIZE, OBJECTS)):
        raise ValueError("Unregistered block")
    return root / "blocks" / corruption / candidate / f"{start:04d}.json"


def iter_blocks(root):
    """Yield (corruption, candidate, start, stop) for all registered units."""
    for c in CORRUPTIONS:
        for i in range(0, OBJECTS, BLOCK_SIZE):
            for candidate in CANDIDATES:
                yield c, candidate, i, min(i + BLOCK_SIZE, OBJECTS)


def validate_arrays(arrays, candidate, start, stop, campaign_sha):
    ids = np.arange(start, stop)
    n = len(ids)
    if (arrays["ids"].dtype.kind not in "iu" or not np.array_equal(arrays["ids"], ids)
            or arrays["labels"].dtype.kind not in "iu" or arrays["labels"].shape != (n,)
            or not ((arrays["labels"] >= 0) & (arrays["labels"] < 40)).all()
            or not np.array_equal(arrays["rng"], ids + 2 * 100_003)
            or not np.array_equal(arrays["probe_indices"], PROBES[candidate])
            or str(arrays["campaign_sha256"].item()) != campaign_sha
            or not re.fullmatch(r"[0-9a-f]{32}", str(arrays["attempt"].item()))):
        raise ValueError("Block IDs, labels, native times, RNG or campaign differ")
    logits = arrays["logits"]
    if logits.dtype != np.float32 or logits.shape != (n, 3, 40) or not np.isfinite(logits).all():
        raise ValueError("Expected three finite native float32 logits per object")
    for key in ("elapsed_ms", "peak_mib"):
        v = arrays[key]
        if v.shape != (n,) or not np.isfinite(v).all() or not (v > 0).all():
            raise ValueError("Invalid measurement: " + key)
    matched = np.isin(ids, sorted(TIMING_IDS))
    timing = arrays["baseline_elapsed_ms"]
    if (timing.shape != (n,) or not np.isfinite(timing).all() or not (timing[matched] > 0).all()
            or not (timing[~matched] == -1).all()):
        raise ValueError("Invalid matched baseline timings")
    flags, why, angle, pose = (arrays[k] for k in ("accepted", "reason", "angle_degrees", "pose"))
    if (flags.dtype != np.bool_ or flags.shape != (n,) or why.shape != (n,)
            or not np.isin(why, ALLOWED_REASONS).all() or not np.array_equal(flags, why == "accepted")
            or angle.shape != (n,) or not np.isfinite(angle).all() or not (angle >= 0).all()
            or pose.shape != (n, 3, 3) or not np.isfinite(pose).all()):
        raise ValueError("Invalid surface decisions")
    for key in ("input_sha256", "trajectory_sha256"):
        if arrays[key].shape != (n,) or any(not re.fullmatch(r"[0-9a-f]{64}", str(h)) for h in arrays[key]):
            raise ValueError("Invalid " + key)


def read_block(root, corruption, candidate, start, stop, campaign_sha256):
    path = unit_path(root, corruption, candidate, start, stop)
    receipt = json.loads(path.read_bytes())
    if any(receipt.get(k) != v for k, v in dict(candidate=candidate, corruption=corruption, start=start,
               stop=stop, campaign_sha256=campaign_sha256).items()):
        raise ValueError("Receipt does not identify its registered block")
    digest = receipt["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or receipt["payload"] != f"data_{digest}.npz":
        raise ValueError("Invalid content-addressed payload name")
    data = MountStore(path.parent).get(receipt["payload"])
    if len(data) != receipt["bytes"] or sha(data) != digest:
        raise ValueError("Block payload length or SHA differs")
    with np.load(io.BytesIO(data), allow_pickle=False) as az:
        arrays = dict(az)
    validate_arrays(arrays, candidate, start, stop, campaign_sha256)
    if str(arrays["corruption"].item()) != corruption or str(arrays["candidate"].item()) != candidate:
        raise ValueError("Wrong condition or geometry inside payload")
    attempt = str(arrays["attempt"].item())
    attempts = root / "attempts"
    start_record = json.loads(checked(disk_reader(attempts), attempt + ".start.json"))
    if start_record["campaign_sha256"] != campaign_sha256:
        raise ValueError("Attempt belongs to another campaign")
    if (attempts / (attempt + ".invalid.json")).exists():
        raise ValueError("An invalidated attempt produced this block")
    return arrays


def write_block(root, condition, candidate, start, stop, rows, timing, campaign_sha, attempt):
    fields = ("logits", "rng", "pose", "reason", "accepted", "angle_degrees", "input_sha256", "trajectory_sha256", "peak_mib")
    arrays = {key: np.asarray([r[key] for r in rows]) for key in fields}
    arrays.update(ids=np.asarray([r["id"] for r in rows]), labels=np.asarray([r["label"] for r in rows]),
                  elapsed_ms=np.asarray([1000*r["seconds"] for r in rows]), baseline_elapsed_ms=np.asarray(timing),
                  probe_indices=np.asarray(PROBES[candidate]), corruption=condition, candidate=candidate,
                  campaign_sha256=campaign_sha, attempt=attempt)
    if any(list(r["probe_indices"]) != PROBES[candidate] for r in rows):
        raise ValueError("Inference used a different native schedule")
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    validate_arrays(arrays, candidate, start, stop, campaign_sha)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    data = buf.getvalue()
    digest = sha(data)
    path = unit_path(root, condition, candidate, start, stop)
    store = MountStore(path.parent)
    name = f"data_{digest}.npz"
    store.put(name, data)
    store.put(path.name, canonical(dict(candidate=candidate, corruption=condition, start=start, stop=stop,
              campaign_sha256=campaign_sha, sha256=digest, bytes=len(data), payload=name)))
    return read_block(root, condition, candidate, start, stop, campaign_sha)


def run_blocks(root, runtime, reference, campaign_sha, attempt):
    from scripts.point2vec_candidate_geometry import readout_predictions

    for ci, condition in enumerate(CORRUPTIONS):
        reference_index = reference["conditions"].tolist().index(condition)
        baseline = reference["predictions"][reference_index]
        counts = {k: np.zeros(3, dtype=np.int64) for k in CANDIDATES}
        for start in range(0, OBJECTS, BLOCK_SIZE):
            stop = min(start + BLOCK_SIZE, OBJECTS)
            chunk = {}
            pending = {}
            for k in CANDIDATES:
                if unit_path(root, condition, k, start, stop).exists():
                    chunk[k] = read_block(root, condition, k, start, stop, campaign_sha)
                else:
                    pending[k] = []
            baseline_ms = []
            if pending:
                for ident in range(start, stop):
                    prepared = runtime.prepare(condition, ident)
                    arms = list(pending)
                    if ident in TIMING_IDS:
                        arms.append("baseline")
                    shift = (ident + ci) % len(arms)
                    elapsed = -1.0
                    for k in arms[shift:] + arms[:shift]:
                        row = runtime.predict_one(prepared, k)
                        if row["id"] != ident or row["label"] != reference["labels"][ident]:
                            raise ValueError("Inference ID or label differs from archived baseline")
                        if k == "baseline":
                            if int(readout_predictions(row["logits"])["late3"]) != baseline[ident]:
                                raise ValueError(f"Live baseline parity failed: {condition}/{ident}")
                            elapsed = 1000 * row["seconds"]
                        else:
                            pending[k].append(row)
                    baseline_ms.append(elapsed)
                for k, rows in pending.items():
                    chunk[k] = write_block(root, condition, k, start, stop, rows, baseline_ms, campaign_sha, attempt)
                print("P2V_BLOCK_VERIFIED", condition, start, stop, sorted(pending), flush=True)
            for k, a in chunk.items():
                if not np.array_equal(a["labels"], reference["labels"][start:stop]):
                    raise ValueError("Archived candidate label mismatch")
                preds = readout_predictions(a["logits"])
                counts[k] += [(preds["late3"] == a["labels"]).sum(),
                              (preds["late3_w9_1_0_T0p75"] == a["labels"]).sum(),
                              (a["logits"][:, -1].argmax(-1) == a["labels"]).sum()]
            if any(not np.array_equal(chunk[k]["input_sha256"], chunk[CANDIDATES[0]]["input_sha256"]) for k in CANDIDATES):
                raise ValueError("Candidates did not receive the same input")
        progress = dict(corruption=condition, objects=OBJECTS, campaign_sha256=campaign_sha,
                        baseline_correct=int((baseline == reference["labels"]).sum()),
                        columns=["late3", "late3_w9_1_0_T0p75", "terminal"],
                        correct={k: a.tolist() for k,a in counts.items()})
        sealed(root / "progress" / (condition + ".json"), canonical(progress))
        print("P2V_CORRUPTION_COMPLETE", json.dumps(progress), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("store", "manifest", "dataset-root", "official-root", "classifier", "diffusion", "reference", "anchors"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--session", required=True)
    p.add_argument("--source-sha256", required=True)
    p.add_argument("--deadline-epoch", required=True, type=float)
    args = p.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    if (not math.isfinite(args.deadline_epoch) or args.deadline_epoch <= time.time()
            or not re.fullmatch(r"[a-f0-9]{64}", args.source_sha256)):
        raise ValueError("Invalid source SHA or expired allocation")
    from scripts.point2vec_candidate_geometry import Point2VecCandidateRuntime
    from scripts.analyze_point2vec_candidates import verify_anchors
    root = args.store
    attempt = uuid4().hex
    meta = root / "attempts" / attempt
    with owned_writer(root), hard_deadline(args.deadline_epoch - time.time()):
        runtime = Point2VecCandidateRuntime(args)
        campaign = registration(args.source_sha256, file_sha(args.reference), file_sha(args.anchors), args.manifest)
        data = canonical(campaign)
        sealed(root / "campaign.json", data)
        with np.load(args.reference, allow_pickle=False) as ref:
            reference = dict(ref)
        if (not np.array_equal(runtime.labels, reference["labels"]) or
                not np.array_equal(reference["ids"], np.arange(OBJECTS)) or
                set(reference["conditions"].tolist()) != set(CORRUPTIONS) or
                reference["predictions"].shape != (len(CORRUPTIONS), OBJECTS)):
            raise ValueError("Historical reference does not match the runtime")
        parity = verify_anchors(runtime, args.anchors)
        sealed(meta.with_suffix(".start.json"), canonical(dict(
            session=args.session, utc=datetime.now(timezone.utc).isoformat(), environment=runtime.identity,
            campaign_sha256=sha(data), parity=parity, command=sys.argv, deadline_epoch=args.deadline_epoch)))
        print("P2V_ANCHORS_VERIFIED", json.dumps(parity), flush=True)
        try:
            run_blocks(root, runtime, reference, sha(data), attempt)
        finally:
            try:
                runtime.verify_frozen()
            except Exception as error:
                sealed(meta.with_suffix(".invalid.json"), canonical(dict(error=repr(error))))
                raise
        sealed(meta.with_suffix(".complete.json"), canonical(dict(session=args.session,
               campaign_sha256=sha(data), utc=datetime.now(timezone.utc).isoformat())))
        print("P2V_FULL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
