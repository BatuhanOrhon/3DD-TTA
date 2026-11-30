#!/usr/bin/env python3
"""Verify the full historical Point2Vec reference and recount paired candidate predictions."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import canonical, sha
from research_artifacts import CORRUPTIONS, corruption_row, summarize
from scripts.run_cloudfixer_surface_four import checked, disk_reader, file_sha, sealed

ARCHIVE_SHA = "8fdd16417fca413a83d4fcd869c1e8b54c8d1352ef02baf27dbb4b49899a29e3"
COMPARISON_ARCHIVE_SHA = "b2f0685cb1f0c3e0a053dff6e19f71503e9b793ba2ed340ff1eb0c6f6081e42d"
COMPARISON_PANEL_SHA = "64305cec5c05cd59ecd559e4b5f7d3e4ea63827a06f636a86020be6559fbafd4"
COMPARATORS = ("plain_cloudfixer", "xyz_n8")
HISTORICAL_RUN = "20261124-165747_feedback_surface_full"
ARM = "pose_pca_surface_t50"
SEED, OBJECTS = 2, 2468
# First ID of the previous 512-object pilot, known geometry controls, and ID zero.
ANCHORS = (("rotation", 262), ("rotation", 321), ("rotation", 1146),
           ("background", 0), ("background", 262), ("shear", 262), ("density", 262))
CANDIDATES = ("only_steps", "joint_tau0p20_ret0p95_t40", "joint_tau0p20_ret0p95_t60")
POLICIES = ("late3", "late3_w9_1_0_T0p75", "terminal")
N_BOOTSTRAP, BOOTSTRAP_SEED = 10000, 20261130


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pm(logits, temperature=1.0, weights=(1, 1, 1)):
    """Probability mixture over the three native probes, ordered earliest to terminal."""
    x = np.asarray(logits, dtype=np.float64) / temperature
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    return np.average(p, axis=-2, weights=weights)


def seal_npz(path, **arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    sealed(path, buf.getvalue())


def extract_reference(archive, out):
    require(file_sha(archive) == ARCHIVE_SHA, "Historical full ZIP digest differs")
    transfer = json.loads((ROOT / "cfgs/cloudfixer_transfer_assets.json").read_bytes())
    classifier = json.loads((ROOT / "cfgs/cloudfixer_point2vec_assets.json").read_bytes())
    labels = np.full((len(CORRUPTIONS), OBJECTS), -1, dtype=np.int16)
    preds = np.full_like(labels, -1)
    terminals = np.full_like(labels, -1)
    accepted = np.zeros(labels.shape, dtype=bool)
    seconds = np.zeros(labels.shape)
    peak_mib = np.zeros(labels.shape)
    reused = np.zeros(labels.shape, dtype=bool)
    anchors = {}
    max_pm_error = 0.
    with zipfile.ZipFile(archive) as z:
        prefix = HISTORICAL_RUN + "/"
        config = json.loads(z.read(prefix + "config.json"))
        env = json.loads(z.read(prefix + "environment.txt"))
        spec = config["spec"]
        require(config["run_id"] == HISTORICAL_RUN and config["phase"] == "feedback_surface_full"
                and config["execution_status"] == "complete"
                and config["decision"]["requested_full_from_sha256"] == "a273d78157fa9e45a2aa841c541ae8cfc4929b9d3c345aea3283ee3379bab807"
                and json.loads(z.read(prefix + "exit_status.json"))["returncode"] == 0
                and config["ids"] == list(range(OBJECTS)) and config["seeds"] == [SEED]
                and sorted(config["conditions"]) == sorted(CORRUPTIONS)
                and config["params"] == {ARM: {}} and config["blocks"] == 9255,
                "Historical registration differs")
        require(spec["classifier"] == classifier and spec["classifier_sha256"] == classifier["classifier_sha256"]
                and spec["diffusion_sha256"] == transfer["diffusion_sha256"]
                and spec["dataset_files"] == transfer["dataset_files"]
                and spec["author_commit"] == transfer["author_commit"]
                and sha(canonical(env)) == config["environment_sha256"], "Historical provenance differs")
        members = z.namelist()
        expected = {prefix + f"raw/block_{i:04d}.{ext}" for i in range(1, config["blocks"] + 1)
                    for ext in ("json", "npz")}
        require(len(members) == len(set(members)) and expected == {n for n in members if "/raw/" in n},
                "Historical block inventory differs")
        for index in range(1, config["blocks"] + 1):
            name = prefix + f"raw/block_{index:04d}"
            receipt = json.loads(z.read(name + ".json"))
            raw = z.read(name + ".npz")
            unit = receipt["unit"]
            require(receipt["bytes"] == len(raw) and receipt["sha256"] == sha(raw)
                    and unit["campaign"] == config["campaign"] and unit["seed"] == SEED,
                    f"Historical receipt differs at {name}")
            with np.load(io.BytesIO(raw), allow_pickle=False) as block:
                rows = json.loads(block["records"].tobytes())
            require(unit["ids"] == [r["id"] for r in rows] and len(rows) == 4, "Historical ID list differs")
            condition = unit["condition"]
            ci = CORRUPTIONS.index(condition)
            for row in rows:
                ident, label = row["id"], row["label"]
                require(0 <= ident < OBJECTS and 0 <= label < 40 and labels[ci, ident] == -1
                        and row["condition"] == condition and row["seed"] == SEED
                        and row["rng"] == 100_003 * SEED + ident and set(row["arms"]) == {ARM},
                        f"Historical ID/seed mismatch at {condition}/{ident}")
                arm = row["arms"][ARM]
                logits = np.asarray(arm["logits"], dtype=np.float32)
                require(logits.shape == (3, 40) and np.isfinite(logits).all(), "Invalid historical logits")
                probabilities = pm(logits)
                pred = int(probabilities.argmax())
                err = np.max(np.abs(probabilities - arm["probabilities"]))
                require(err < 1e-6 and pred == arm["prediction"], f"Native readout differs at {condition}/{ident}")
                max_pm_error = max(max_pm_error, float(err))
                diag = arm["diagnostics"]
                update, = diag["updates"]
                require(diag["denoiser_calls"] == 9 and diag["classifier_calls"] == 3
                        and update["index"] == 50, "Native N8/t50 schedule differs")
                require(arm.get("batch_size", 1) == 1 and np.isfinite(arm["seconds"]) and arm["seconds"] > 0
                        and np.isfinite(arm["peak_mib"]) and arm["peak_mib"] > 0, "Historical B1 timing differs")
                seconds[ci, ident], peak_mib[ci, ident] = arm["seconds"], arm["peak_mib"]
                reused[ci, ident] = "reused_from" in row
                labels[ci, ident], preds[ci, ident] = label, pred
                terminals[ci, ident] = logits[-1].argmax()
                accepted[ci, ident] = update["reason"] == "accepted"
                pair = (condition, ident)
                if pair in ANCHORS:
                    anchors[pair] = dict(corruption=condition, ids=ident, labels=label, rng=row["rng"],
                                         logits=logits, pose=arm["pose"], reason=update["reason"],
                                         accepted=accepted[ci, ident], angle_degrees=update["applied_degrees"],
                                         predictions=pred)
        summary = {r["group"]: r for r in csv.DictReader(io.StringIO(z.read(prefix + "summary.csv").decode()))}
    require((labels >= 0).all() and (labels == labels[0]).all() and set(anchors) == set(ANCHORS),
            "Incomplete or inconsistent original IDs/labels/anchors")
    for scope, indexes in (("all15", list(range(len(CORRUPTIONS)))),
                           ("other14", [i for i, c in enumerate(CORRUPTIONS) if c != "rotation"])):
        row = summary[scope]
        observed = [len(indexes) * OBJECTS, int((preds[indexes] == labels[indexes]).sum()),
                    int((terminals[indexes] == labels[indexes]).sum()), int(accepted[indexes].sum())]
        require(observed == [int(row[k]) for k in ("n", "candidate", "terminal", "accepted")],
                f"Historical {scope} published counts differ")
    label_file = io.BytesIO()
    np.save(label_file, labels[0].astype(np.uint8).reshape(OBJECTS, 1), allow_pickle=False)
    require(sha(label_file.getvalue()) == spec["dataset_files"]["label.npy"], "Original label.npy digest differs")
    seal_npz(out / "reference.npz", conditions=np.asarray(CORRUPTIONS), ids=np.arange(OBJECTS),
             labels=labels[0].astype(np.int64), predictions=preds.astype(np.uint8))
    fields = {k: np.asarray([anchors[p][k] for p in ANCHORS]) for k in anchors[ANCHORS[0]]}
    seal_npz(out / "anchors.npz", **fields, probe_indices=np.array([20, 10, 0]))
    audit = dict(archive_sha256=ARCHIVE_SHA, reference_sha256=file_sha(out / "reference.npz"),
                 anchors_sha256=file_sha(out / "anchors.npz"), config_sha256=sha(canonical(config)),
                 environment_sha256=config["environment_sha256"], campaign=config["campaign"],
                 classifier_sha256=spec["classifier_sha256"], diffusion_sha256=spec["diffusion_sha256"],
                 dataset_files=spec["dataset_files"], historical_summary=summary, raw_receipts=config["blocks"],
                 max_abs_recomputed_probability_error=max_pm_error,
                 correct_by_corruption={c: int((preds[i] == labels[i]).sum()) for i, c in enumerate(CORRUPTIONS)})
    pilot = json.loads((ROOT / "cfgs/cloudfixer_surface512.json").read_bytes())["ids"]
    require((reused == np.isin(np.arange(OBJECTS), pilot)).all() and len(pilot) == 512
            and np.isclose(seconds[~reused].sum(), float(summary["all15"]["batch_inference_seconds"]), atol=1e-7, rtol=0),
            "Historical fresh vs pilot B1 timings differ")
    historical_timing = dict(archive_sha256=ARCHIVE_SHA, reference_sha256=audit["reference_sha256"],
                             basis="all original historical B1 inference times including 512 reused IDs per corruption",
                             per_condition={c: dict(objects=OBJECTS, seconds=float(seconds[i].sum()),
                                                    peak_mib=float(peak_mib[i].max()))
                                            for i, c in enumerate(CORRUPTIONS)})
    sealed(out / "reference_timing.json", canonical(historical_timing))
    sealed(out / "reference_audit.json", canonical(audit))
    return audit


def extract_comparators(archive, reference_path, out):
    """Verify archived first plain-CF logits and unposed XYZ N8 late PM by original ID."""
    from scripts import analyze_cloudfixer_point2vec as historical

    require(file_sha(archive) == COMPARISON_ARCHIVE_SHA, "Historical comparison ZIP digest differs")
    with np.load(reference_path, allow_pickle=False) as ref:
        labels = ref["labels"]
    preds = np.full((2, len(CORRUPTIONS), OBJECTS), 255, dtype=np.uint8)
    seconds = np.zeros((2, len(CORRUPTIONS)))
    peak_mib = np.zeros_like(seconds)
    pairs = ("cloudfixer", "proximal_pm")
    cols = [historical.ARMS.index(k) for k in pairs]
    with zipfile.ZipFile(archive) as z:
        names = historical.members(z)
        prefix = "20261120-184955_full/"
        raw = prefix + "raw/"
        config = json.loads(z.read(prefix + "config.json"))
        env = json.loads(z.read(prefix + "environment.txt"))
        campaign, label_sha = historical.validate_config(config, env)
        label_bytes = io.BytesIO()
        np.save(label_bytes, labels.astype(np.uint8).reshape(OBJECTS, 1))
        require(sha(label_bytes.getvalue()) == label_sha, "Archived comparisons have different labels")
        per = {(r["method"], r["corruption"]): r for r in csv.DictReader(
            io.StringIO(z.read(prefix + "per_corruption.csv").decode()))}
        used, snr = set(), {}
        for ci, condition in enumerate(CORRUPTIONS):
            order = json.loads(z.read(prefix + condition + "_order.json"))
            previous = None
            for unit in historical.units_for(order, condition, campaign):
                data, paths = historical.read_receipt(z, raw, unit)
                used.update(paths)
                hits, elapsed, peak, _, previous = historical.recount_block(data, unit, labels, previous, snr)
                ids = unit["ids"]
                with np.load(io.BytesIO(data), allow_pickle=False) as x:
                    for i, (arm, col) in enumerate(zip(pairs, cols)):
                        pred = x["cloudfixer_logits"][:, 0].argmax(-1) if arm == "cloudfixer" else pm(x["proximal_pm_logits"]).argmax(-1)
                        require(np.all(preds[i, ci, ids] == 255) and np.array_equal(pred == labels[ids], hits[:, col]),
                                "Archive has a duplicate ID or different primary decision")
                        preds[i, ci, ids] = pred
                        seconds[i, ci] += elapsed[col]
                        peak_mib[i, ci] = max(peak_mib[i, ci], peak[col])
            for i, arm in enumerate(pairs):
                row = per[arm, condition]
                require(int(row["n_examples"]) == OBJECTS and int(row["n_correct"]) == (preds[i, ci] == labels).sum()
                        and np.isclose(float(row["runtime_seconds"]), seconds[i, ci], rtol=1e-12)
                        and np.isclose(float(row["peak_gpu_memory_mb"]), peak_mib[i, ci], rtol=1e-12),
                        "Archived accuracy/timing table differs")
        require(used == {n for n in names if n.startswith(raw)} and len(used) == 2340
                and (preds < 40).all(), "Incomplete archived comparison panel")
    path = out / "archived_comparators.npz"
    seal_npz(path, archive_sha256=COMPARISON_ARCHIVE_SHA, seed=SEED, methods=np.asarray(COMPARATORS),
             conditions=np.asarray(CORRUPTIONS), ids=np.arange(OBJECTS), labels=labels, predictions=preds,
             seconds=seconds, peak_mib=peak_mib)
    return dict(sha256=file_sha(path), correct=dict(zip(COMPARATORS, (preds == labels).sum((1, 2)).tolist())))


def paired_statistics(labels, baseline, prediction, family):
    """Resample original IDs; each sampled ID carries every selected corruption."""
    require(baseline.shape == prediction.shape and baseline.ndim == 2 and
            labels.shape == (baseline.shape[1],) and baseline.size > 0, "Unpaired observations")
    before = baseline == labels
    after = prediction == labels
    repaired = int((after & ~before).sum())
    harmed = int((before & ~after).sum())
    changes = int((baseline != prediction).sum())
    # A cluster's contribution is an integer in [-C,C]. Drawing counts by its empirical
    # frequency is exactly the distribution of drawing original IDs with replacement.
    contributions, multiplicities = np.unique(after.sum(axis=0) - before.sum(axis=0), return_counts=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    counts = rng.multinomial(len(labels), multiplicities / len(labels), size=N_BOOTSTRAP)
    deltas = 100 * (counts @ contributions) / baseline.size
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    adjusted = np.percentile(deltas, [2.5 / 3, 100 - 2.5 / 3]) if family else ("", "")
    return dict(original_ids=len(labels), observations=baseline.size, baseline_correct=int(before.sum()),
                candidate_correct=int(after.sum()), baseline_accuracy_pct=100 * before.mean(),
                candidate_accuracy_pct=100 * after.mean(), delta_pp=100 * (repaired - harmed) / baseline.size,
                changed_decisions=changes, wrong_to_right=repaired, right_to_wrong=harmed,
                changed_both_wrong=changes - repaired - harmed, ci95_low_pp=lo, ci95_high_pp=hi,
                three_primary_fwer95_low_pp=adjusted[0], three_primary_fwer95_high_pp=adjusted[1])


def timing_statistics(elapsed, peaks, archived_seconds):
    require(elapsed.shape == peaks.shape and elapsed.size and np.isfinite(elapsed).all() and (elapsed > 0).all()
            and np.isfinite(peaks).all() and (peaks > 0).all() and np.isfinite(archived_seconds)
            and archived_seconds > 0, "Invalid timing panel")
    seconds = elapsed.sum() / 1000
    return dict(objects=elapsed.size, inference_seconds=seconds, inference_objects_per_second=1000 / elapsed.mean(),
                median_ms=np.median(elapsed), p95_ms=np.percentile(elapsed, 95), peak_allocated_mib=peaks.max(),
                archived_t50_seconds=archived_seconds, archived_t50_objects_per_second=elapsed.size / archived_seconds,
                archived_t50_to_candidate_time_ratio=archived_seconds / seconds,
                comparison_basis="full B1 timings from separate runs")


def save_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    sealed(path, buf.getvalue().encode())



def archived_panels(complete, base, labels, reference_path, campaign):
    read = disk_reader(reference_path.parent)
    timing_bytes = checked(read, "reference_timing.json")
    hist = json.loads(timing_bytes)
    require(hist["archive_sha256"] == ARCHIVE_SHA and hist["reference_sha256"] == campaign["reference_sha256"]
            and set(hist["per_condition"]) == set(CORRUPTIONS), "Historical B1 timings differ")
    times = [hist["per_condition"][c] for c in complete]
    require(all(t["objects"] == OBJECTS for t in times), "Historical B1 coverage differs")
    panels = {"baseline": (base, np.asarray([t["seconds"] for t in times]),
                           np.asarray([t["peak_mib"] for t in times]), "late3", "historical_B1_including_pilot")}
    raw = checked(read, "archived_comparators.npz")
    require(sha(raw) == COMPARISON_PANEL_SHA, "Unregistered archived comparator panel")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        require(str(z["archive_sha256"]) == COMPARISON_ARCHIVE_SHA and int(z["seed"]) == SEED
                and z["methods"].tolist() == list(COMPARATORS) and z["conditions"].tolist() == list(CORRUPTIONS)
                and np.array_equal(z["ids"], np.arange(OBJECTS)) and np.array_equal(z["labels"], labels)
                and z["predictions"].shape == (2, len(CORRUPTIONS), OBJECTS) and z["predictions"].dtype == np.uint8
                and (z["predictions"] < 40).all(), "Archived comparator identities/decisions differ")
        idx = [CORRUPTIONS.index(c) for c in complete]
        for k, name in enumerate(COMPARATORS):
            panels[name] = (z["predictions"][k, idx], z["seconds"][k, idx], z["peak_mib"][k, idx],
                            ("plain_first_logits", "late3")[k], "archived_20261120_B1")
    return panels, sha(timing_bytes), sha(raw)


def canonical_tables(complete, panels, labels, predictions, elapsed, peaks, campaign):
    per_condition, summaries = [], []
    methods = [(k, *data, "baseline" if k == "baseline" else "archived_comparator") for k, data in panels.items()]
    for ki, candidate in enumerate(CANDIDATES):
        for pi, readout in enumerate(POLICIES):
            role = "primary" if readout == campaign["primary"][candidate] else "secondary"
            methods.append((candidate, predictions[ki, pi], elapsed[ki].sum(axis=1) / 1000, peaks[ki].max(axis=1),
                            readout, "live_B1_shared_within_geometry", role))
    for candidate, pred, seconds, peak_mib, readout, basis, role in methods:
        rows = []
        for ci, condition in enumerate(complete):
            row = corruption_row("p2v_candidates_20261130", SEED, condition, OBJECTS, int((pred[ci] == labels).sum()),
                                 float(seconds[ci]), float(peak_mib[ci]) * (2 ** 20 / 1e6), "complete",
                                 method=candidate + "__" + readout)
            row.update(candidate=candidate, readout=readout, role=role, timing_basis=basis)
            rows.append(row)
        per_condition.extend(rows)
        summary = summarize(rows, status="complete" if len(complete) == len(CORRUPTIONS) else "partial")
        summary.update(candidate=candidate, readout=readout, role=role, timing_basis=basis)
        summaries.append(summary)
    return per_condition, summaries


def analyze(store, reference_path, out, partial=False):
    from scripts import run_point2vec_candidates as worker

    read = disk_reader(store)
    registration = checked(read, "campaign.json")
    campaign_sha = sha(registration)
    camp = json.loads(registration)
    grid_path = ROOT / "cfgs/surface_grid_joint_20261129.json"
    require(camp["schema"] == 2 and camp["baseline_execution"] == "archived_only" and camp["dataset"] == "modelnet40_c" and camp["severity"] == 5
            and camp["classifier"] == "point2vec" and camp["seed"] == SEED and camp["objects"] == OBJECTS
            and camp["batch_size"] == 1 and camp["block_size"] == worker.BLOCK_SIZE
            and camp["corruptions"] == list(CORRUPTIONS) and camp["candidates"] == list(CANDIDATES)
            and camp["probes"] == worker.PROBES and camp["paired_timing_ids"] == []
            and camp["reference_sha256"] == file_sha(reference_path)
            and camp["baseline_archive_sha256"] == ARCHIVE_SHA and camp["grid_sha256"] == file_sha(grid_path),
            "Registration differs from the requested study")
    grid = json.loads(grid_path.read_bytes())
    require(camp["configs"] == {c["id"]: c["config"] for c in grid["candidates"] if c["id"] in ("baseline", *CANDIDATES)}
            and camp["policies"] == {k: grid["pm_policies"][k] for k in POLICIES[:2]}
            and camp["primary"] == {k: POLICIES[int(k != CANDIDATES[0])] for k in CANDIDATES},
            "Registered geometry or readout differs")
    with np.load(reference_path, allow_pickle=False) as f:
        ref = dict(f)
    require(np.array_equal(ref["ids"], np.arange(OBJECTS)) and ref["labels"].shape == (OBJECTS,)
            and sorted(ref["conditions"].tolist()) == sorted(CORRUPTIONS)
            and ref["predictions"].shape == (len(CORRUPTIONS), OBJECTS), "Incomplete historical baseline")
    complete = [c for c in CORRUPTIONS if (store / "progress" / (c + ".json.sha256")).is_file()]
    require(complete and (partial or complete == list(CORRUPTIONS)), "Awaiting signed corruption completions")
    base = np.stack([ref["predictions"][ref["conditions"].tolist().index(c)] for c in complete])
    labels = ref["labels"]
    panels, timing_sha, comparators_sha = archived_panels(complete, base, labels, reference_path, camp)
    predictions = np.full((len(CANDIDATES), len(POLICIES), len(complete), OBJECTS), -1, dtype=np.int16)
    panel_shape = (len(CANDIDATES), len(complete), OBJECTS)
    elapsed, peaks = np.zeros(panel_shape), np.zeros(panel_shape)
    input_hashes = np.zeros((len(complete), OBJECTS), dtype="S64")
    attempt_counts = {}
    receipts = []
    for c, k, start, stop in worker.iter_blocks(store):
        if c not in complete:
            continue
        ki, ci = CANDIDATES.index(k), complete.index(c)
        a = worker.read_block(store, c, k, start, stop, campaign_sha)
        s = slice(start, stop)
        require(np.array_equal(a["ids"], ref["ids"][s]) and np.array_equal(a["labels"], labels[s])
                and (predictions[ki, 0, ci, s] == -1).all(), f"Duplicate or unpaired ID in {c}/{k}/{start}")
        hashes = a["input_sha256"].astype("S64")
        if ki == 0:
            input_hashes[ci, s] = hashes
        else:
            require(np.array_equal(hashes, input_hashes[ci, s]), f"Unpaired candidate input in {c}/{k}/{start}")
        logits = a["logits"]
        predictions[ki, :, ci, s] = np.stack([pm(logits).argmax(-1),
                                               pm(logits, .75, (9, 1, 0)).argmax(-1),
                                               logits[:, -1].argmax(-1)])
        require((a["baseline_elapsed_ms"] == -1).all(), "Baseline timing must be archival only")
        elapsed[ki, ci, s], peaks[ki, ci, s] = a["elapsed_ms"], a["peak_mib"]
        attempt = str(a["attempt"].item())
        attempt_counts[attempt] = attempt_counts.get(attempt, 0) + 1
        path = worker.unit_path(store, c, k, start, stop)
        receipts.append([str(path.relative_to(store)), file_sha(path)])
    require((predictions >= 0).all(), "Incomplete candidate predictions")
    observed = {str(p.relative_to(store)) for c in complete for p in (store / "blocks" / c).rglob("*.json")}
    require(observed == {p for p, _ in receipts}, "Unexpected or missing block receipt in a completed condition")
    for ci, c in enumerate(complete):
        progress = json.loads(checked(read, "progress/" + c + ".json"))
        recomputed = {k: (predictions[i, :, ci] == labels).sum(axis=-1).tolist() for i, k in enumerate(CANDIDATES)}
        require(progress["columns"] == list(POLICIES) and progress["correct"] == recomputed and
                progress["baseline_correct"] == int((base[ci] == labels).sum()) and
                progress["corruption"] == c and progress["objects"] == OBJECTS and
                progress["campaign_sha256"] == campaign_sha, f"Signed progress disagrees in {c}")
    for attempt in attempt_counts:
        start_meta = json.loads(checked(read, "attempts/" + attempt + ".start.json"))
        require(start_meta["campaign_sha256"] == campaign_sha
                and start_meta["archived_reference"] == dict(reference_sha256=camp["reference_sha256"],
                                                            baseline_archive_sha256=ARCHIVE_SHA),
                "Attempt archival reference provenance differs")
    excluded = set(grid["dev_ids"]) | set(grid["validation_ids"])
    require(len(excluded) == 160 and min(excluded) >= 0 and max(excluded) < OBJECTS,
            "Previous grid's 160 original IDs differ")
    cohorts = {"all_original_ids": np.arange(OBJECTS),
               "excluding_160_prior_grid_ids": np.asarray(sorted(set(range(OBJECTS)) - excluded))}
    scopes = [(c, [i]) for i, c in enumerate(complete)]
    full = complete == list(CORRUPTIONS)
    if full:
        scopes += [("other14", [j for j, c in enumerate(complete) if c != "rotation"]),
                   ("all15", list(range(len(complete))))]
    accuracy, timings = [], []
    for scope, indexes in scopes:
        for ki, k in enumerate(CANDIDATES):
            timings.append(dict(scope=scope, candidate=k, **timing_statistics(
                elapsed[ki, indexes], peaks[ki, indexes], panels["baseline"][1][indexes].sum())))
            for pname, ids in cohorts.items():
                for pi, policy in enumerate(POLICIES):
                    primary = camp["primary"][k] == policy
                    if pname != "all_original_ids" and not primary:
                        continue
                    selection = np.ix_(indexes, ids)
                    for ref_name, (ref_pred, *_) in panels.items():
                        if ref_name != "baseline" and not primary:
                            continue
                        accuracy.append(dict(scope=scope, cohort=pname, candidate=k, readout=policy,
                                             primary=primary, reference=ref_name,
                                             **paired_statistics(labels[ids], ref_pred[selection],
                                                                 predictions[ki, pi][selection],
                                                                 primary and scope == "all15" and ref_name == "baseline")))
    if partial:
        out = out / "interim" / sha(canonical(complete))[:16]
    per_condition, summaries = canonical_tables(complete, panels, labels, predictions, elapsed, peaks, camp)
    save_csv(out / "per_corruption.csv", per_condition)
    save_csv(out / "summary.csv", summaries)
    save_csv(out / "accuracy.csv", accuracy)
    save_csv(out / "timing.csv", timings)
    audit = dict(complete=full, campaign_sha256=campaign_sha, reference_sha256=camp["reference_sha256"],
                 baseline_execution="archived_only", live_configurations=list(CANDIDATES), historical_archive_sha256=ARCHIVE_SHA,
                 comparison_archive_sha256=COMPARISON_ARCHIVE_SHA, archived_comparators_sha256=comparators_sha,
                 comparison_pairing="Original test ID, label and corruption. The 20261120 archive used its registered author RNG stream.",
                 conditions=complete, original_ids=OBJECTS, sensitivity_ids=OBJECTS - len(excluded),
                 verified_blocks=len(receipts), receipt_inventory_sha256=sha(canonical(receipts)),
                 attempts=attempt_counts, objects_per_candidate=base.size, policies=list(POLICIES),
                 bootstrap=dict(unit="original_id_paired_across_corruptions", draws=N_BOOTSTRAP,
                                seed=BOOTSTRAP_SEED, interval="percentile", primary_family="Bonferroni across 3"),
                 timing_definition="Live candidate B1 inference. The full timing reference comes from a separate historical run.",
                 reference_timing_sha256=timing_sha, summary_csv_sha256=file_sha(out / "summary.csv"),
                 per_corruption_csv_sha256=file_sha(out / "per_corruption.csv"),
                 accuracy_csv_sha256=file_sha(out / "accuracy.csv"), timing_csv_sha256=file_sha(out / "timing.csv"))
    sealed(out / "audit.json", canonical(audit))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    extract = sub.add_parser("extract")
    extract.add_argument("--archive", required=True, type=Path)
    extract.add_argument("--out", required=True, type=Path)
    comparators = sub.add_parser("extract-comparators")
    comparators.add_argument("--archive", required=True, type=Path)
    comparators.add_argument("--reference", required=True, type=Path)
    comparators.add_argument("--out", required=True, type=Path)
    report = sub.add_parser("analyze")
    report.add_argument("--store", required=True, type=Path)
    report.add_argument("--reference", required=True, type=Path)
    report.add_argument("--out", required=True, type=Path)
    report.add_argument("--partial", action="store_true", help="Only score fully signed corruptions")
    args = parser.parse_args()
    if args.action == "extract":
        result = extract_reference(args.archive, args.out)
    elif args.action == "extract-comparators":
        result = extract_comparators(args.archive, args.reference, args.out)
    else:
        result = analyze(args.store, args.reference, args.out, args.partial)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
