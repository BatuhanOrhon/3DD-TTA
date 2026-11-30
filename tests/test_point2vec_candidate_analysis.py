import csv
import json

import numpy as np
import pytest

from cloudfixer_store import canonical, sha
from scripts import analyze_point2vec_candidates as a
from scripts import run_point2vec_candidates as worker
from scripts.run_cloudfixer_surface_four import sealed


def test_paired_original_ids_and_decision_transitions():
    labels = np.array([0, 0, 0, 0])
    baseline = np.array([[1, 0, 1, 0], [0, 1, 1, 0]])
    pred = np.array([[0, 1, 2, 0], [1, 0, 2, 0]])
    result = a.paired_statistics(labels, baseline, pred, True)
    assert result["changed_decisions"] == 6
    assert result["wrong_to_right"] == result["right_to_wrong"] == result["changed_both_wrong"] == 2
    # Each original object's net delta is zero across conditions.
    assert result["ci95_low_pp"] == result["ci95_high_pp"] == 0
    assert result["three_primary_fwer95_low_pp"] == 0
    with pytest.raises(ValueError, match="Unpaired"):
        a.paired_statistics(labels[:-1], baseline, pred, False)


def test_full_and_inference_matched_timing_are_distinct():
    times = np.array([[10., 40., 30.]])
    result = a.timing_statistics(times, np.array([[20., -1., 60.]]), times * 10)
    assert result["matched_speedup"] == 2
    assert result["matched_latency_change_pct"] == -50
    assert result["matched_objects"] == 2 and result["objects"] == 3
    assert result["inference_objects_per_second"] == 37.5
    with pytest.raises(ValueError, match="matched"):
        a.timing_statistics(times, np.full(times.shape, -1), times * 10)


def test_archived_anchor_numerics_and_decisions_are_checked(tmp_path):
    path = tmp_path / "anchors.npz"
    n = len(a.ANCHORS)
    logits = np.random.default_rng(8).normal(size=(n, 3, 40)).astype(np.float32)
    ids = np.asarray([i for _, i in a.ANCHORS])
    a.seal_npz(path, corruption=[c for c, _ in a.ANCHORS], ids=ids, labels=np.zeros(n, int),
               rng=200006 + ids, logits=logits, probe_indices=[20, 10, 0], pose=np.tile(np.eye(3), (n, 1, 1)),
               reason=["unstable"] * n, accepted=np.zeros(n, bool), angle_degrees=np.zeros(n),
               predictions=a.pm(logits).argmax(-1))

    class Runtime:
        error = None

        def prepare(self, c, i):
            return c, i

        def predict_one(self, key, candidate):
            assert candidate == "baseline"
            i = a.ANCHORS.index(key)
            row = dict(id=key[1], label=0, rng=200006 + key[1], logits=logits[i].copy(),
                       probe_indices=[20, 10, 0], reason="unstable", accepted=False,
                       angle_degrees=0., pose=np.eye(3))
            if i == 0 and self.error == "logits":
                row["logits"] += 0.01  # Same decisions, materially different native logits.
            if i == 0 and self.error == "rng":
                row["rng"] += 1
            return row

    runtime = Runtime()
    assert a.verify_anchors(runtime, path)["n"] == n
    for error in ("logits", "rng"):
        runtime.error = error
        with pytest.raises(ValueError, match="parity"):
            a.verify_anchors(runtime, path)


def test_complete_condition_recount_and_incomplete_panel_refusal(tmp_path, monkeypatch):
    gridpath = a.ROOT / "cfgs/surface_grid_joint_20261129.json"
    grid = json.loads(gridpath.read_bytes())
    store, out = tmp_path / "store", tmp_path / "out"
    ref = tmp_path / "test_reference.npz"
    candidates = a.CANDIDATES
    # Keep all 2,468 original IDs but use a single block per geometry for this fixture.
    monkeypatch.setattr(worker, "BLOCK_SIZE", a.OBJECTS)
    labels = np.zeros(a.OBJECTS, dtype=np.uint8)
    baseline = np.zeros((15, a.OBJECTS), dtype=np.uint8)
    baseline[:, 0] = 1
    a.seal_npz(ref, ids=np.arange(a.OBJECTS), labels=labels, conditions=a.CORRUPTIONS, predictions=baseline)
    campaign = dict(schema=1, dataset="modelnet40_c", severity=5, classifier="point2vec", seed=2,
                    objects=a.OBJECTS, block_size=worker.BLOCK_SIZE, batch_size=1,
                    corruptions=list(a.CORRUPTIONS), candidates=list(candidates), probes=worker.PROBES,
                    paired_timing_ids=sorted(worker.TIMING_IDS), reference_sha256=a.file_sha(ref),
                    anchors_sha256="f"*64, baseline_archive_sha256=a.ARCHIVE_SHA, grid_sha256=a.file_sha(gridpath),
                    configs={v["id"]: v["config"] for v in grid["candidates"] if v["id"] in ("baseline", *candidates)},
                    policies={p: grid["pm_policies"][p] for p in a.POLICIES[:2]},
                    primary={k: a.POLICIES[int(k != candidates[0])] for k in candidates})
    history = dict(archive_sha256=a.ARCHIVE_SHA, reference_sha256=a.file_sha(ref),
                   per_condition={c: dict(objects=a.OBJECTS, seconds=700., peak_mib=525.) for c in a.CORRUPTIONS})
    sealed(ref.parent / "reference_timing.json", canonical(history))
    sealed(store / "campaign.json", canonical(campaign))
    camp = sha(canonical(campaign))
    attempt = "d"*32
    sealed(store / "attempts" / (attempt + ".start.json"), canonical(dict(campaign_sha256=camp,
           parity=dict(anchors_sha256=campaign["anchors_sha256"], n=len(a.ANCHORS)))))
    times = [250. if i in worker.TIMING_IDS else -1. for i in range(a.OBJECTS)]
    logits = np.zeros((3, 40), np.float32)
    logits[0, 1] = 2
    logits[1:, 0] = 2
    for k in candidates:
        rows = [dict(id=i, label=0, logits=logits, probe_indices=worker.PROBES[k],
                     seconds=.2, peak_mib=512., rng=200006+i, pose=np.eye(3), reason="unstable",
                     accepted=False, angle_degrees=0., input_sha256="a"*64, trajectory_sha256="b"*64)
                for i in range(a.OBJECTS)]
        worker.write_block(store, "rotation", k, 0, a.OBJECTS, rows, times, camp, attempt)
    progress = dict(corruption="rotation", objects=a.OBJECTS, campaign_sha256=camp,
                    baseline_correct=a.OBJECTS - 1, columns=list(a.POLICIES),
                    correct={k: [a.OBJECTS, 0, a.OBJECTS] for k in candidates})
    sealed(store / "progress/rotation.json", canonical(progress))
    with pytest.raises(ValueError, match="Awaiting"):
        a.analyze(store, ref, out)
    got = a.analyze(store, ref, out, partial=True)
    assert got["conditions"] == ["rotation"] and not got["complete"] and got["verified_blocks"] == 3
    report = list(csv.DictReader(next(out.rglob("accuracy.csv")).read_text().splitlines()))
    panel = list(csv.DictReader(next(out.rglob("summary.csv")).read_text().splitlines()))
    assert len(panel) == 10 and {r["status"] for r in panel} == {"partial"}
    baseline_row, = [r for r in panel if r["role"] == "baseline"]
    assert int(baseline_row["total_correct"]) == a.OBJECTS - 1 and float(baseline_row["total_runtime_seconds"]) == 700.
    assert {r["candidate_accuracy_pct"] for r in report if r["readout"] == a.POLICIES[1]} == {"0.0"}
    assert any(r["cohort"] == "excluding_160_prior_grid_ids" and r["original_ids"] == "2308" for r in report)
    assert set(r["scope"] for r in report) == {"rotation"}
    sealed(store / "blocks/rotation/unregistered/0000.json", b"{}")
    with pytest.raises(ValueError, match="block receipt"):
        a.analyze(store, ref, out, partial=True)
