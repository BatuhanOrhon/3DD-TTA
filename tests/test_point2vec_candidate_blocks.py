from pathlib import Path

import numpy as np
import pytest

from cloudfixer_store import canonical, sha
from scripts.run_cloudfixer_surface_four import sealed
from scripts import run_point2vec_candidates as run


def fixture(tmp_path):
    camp = sha(b"test registration")
    attempt = "e" * 32
    candidate = run.CANDIDATES[0]
    rows = []
    times = []
    for i in range(run.BLOCK_SIZE):
        rows.append(dict(id=i, label=3, logits=np.zeros((3, 40), np.float32),
                         probe_indices=run.PROBES[candidate], seconds=.2, peak_mib=778, rng=200006+i,
                         reason="unstable", accepted=False, angle_degrees=0, pose=np.eye(3),
                         input_sha256="e"*64, trajectory_sha256="f"*64))
        times.append(250.0 if i in run.TIMING_IDS else -1.0)
    sealed(tmp_path/"attempts"/(attempt+".start.json"), canonical(dict(campaign_sha256=camp)))
    return candidate, rows, times, camp, attempt


def test_round_trip_resume_and_reject_corrupt_payload(tmp_path):
    candidate, rows, times, camp, attempt = fixture(tmp_path)
    got = run.write_block(tmp_path, "rotation", candidate, 0, 32, rows, times, camp, attempt)
    assert np.array_equal(got["baseline_elapsed_ms"], times)
    again = run.read_block(tmp_path, "rotation", candidate, 0, 32, camp)
    np.testing.assert_equal(again["logits"], got["logits"])
    with pytest.raises(ValueError):
        run.read_block(tmp_path, "rotation", candidate, 0, 32, "0"*64)
    path = next((tmp_path/"blocks").rglob("data_*.npz"))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="SHA"):
        run.read_block(tmp_path, "rotation", candidate, 0, 32, camp)


def test_failed_attempt_and_native_schedule_gate(tmp_path):
    candidate, rows, times, camp, attempt = fixture(tmp_path)
    rows[0]["probe_indices"] = [20, 10, 0]
    with pytest.raises(ValueError, match="schedule"):
        run.write_block(tmp_path, "rotation", candidate, 0, 32, rows, times, camp, attempt)
    rows[0]["probe_indices"] = run.PROBES[candidate]
    run.write_block(tmp_path, "rotation", candidate, 0, 32, rows, times, camp, attempt)
    sealed(tmp_path/"attempts"/(attempt+".invalid.json"), b"{}")
    with pytest.raises(ValueError, match="invalidated"):
        run.read_block(tmp_path, "rotation", candidate, 0, 32, camp)


def test_full_panel_and_terminal_short_block():
    units = list(run.iter_blocks(Path(".")))
    assert len(units) == len(set(units)) == 3510
    assert sum(t-s for _, _, s, t in units) == 111060
    assert units[-1][2:] == (2464, 2468)
    assert len(run.TIMING_IDS) == 32


def test_restart_between_candidate_publications_only_recomputes_missing_arms(tmp_path, monkeypatch):
    from collections import Counter

    monkeypatch.setattr(run, "OBJECTS", 4)
    monkeypatch.setattr(run, "BLOCK_SIZE", 3)
    monkeypatch.setattr(run, "CORRUPTIONS", ("rotation",))
    monkeypatch.setattr(run, "TIMING_IDS", {0, 3})
    camp, attempt = sha(b"recovery test"), "f" * 32
    sealed(tmp_path / "attempts" / (attempt + ".start.json"), canonical(dict(campaign_sha256=camp)))
    calls = Counter()

    class Runtime:
        def prepare(self, condition, ident):
            return ident

        def predict_one(self, ident, name):
            calls[name, ident] += 1
            return dict(id=ident, label=0, logits=np.zeros((3, 40), np.float32),
                        probe_indices=run.PROBES.get(name, [20, 10, 0]), seconds=.1, peak_mib=512,
                        rng=200006+ident, pose=np.eye(3), reason="unstable", accepted=False,
                        angle_degrees=0, input_sha256="a"*64, trajectory_sha256="d"*64)

    ref = dict(conditions=np.array(["rotation"]), predictions=np.zeros((1, 4)), labels=np.zeros(4, dtype=int))
    saved = run.write_block

    def interrupt(root, condition, candidate, *args):
        if candidate == run.CANDIDATES[1]:
            raise TimeoutError("simulated disconnect")
        return saved(root, condition, candidate, *args)

    monkeypatch.setattr(run, "write_block", interrupt)
    with pytest.raises(TimeoutError):
        run.run_blocks(tmp_path, Runtime(), ref, camp, attempt)
    assert len(list((tmp_path/"blocks").rglob("*.json"))) == 1
    monkeypatch.setattr(run, "write_block", saved)
    calls.clear()
    run.run_blocks(tmp_path, Runtime(), ref, camp, attempt)
    first = run.CANDIDATES[0]
    assert all(calls[first, i] == 0 for i in range(3)) and calls[first, 3] == 1
    assert len(list((tmp_path/"blocks").rglob("*.json"))) == 6
    calls.clear()
    run.run_blocks(tmp_path, Runtime(), ref, camp, attempt)
    assert not calls
    progress = run.checked(run.disk_reader(tmp_path/"progress"), "rotation.json")
    assert b'"baseline_correct":4' in progress
