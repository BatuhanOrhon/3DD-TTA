import json

import numpy as np
import pytest

from scripts.analyze_surface_grid import choose, evaluate, readouts, save_json, main
from scripts.prepare_surface_grid import ROOT, make_manifest


def test_registered_grid_and_splits():
    grid = make_manifest()
    assert json.loads((ROOT / "cfgs/surface_grid_20261129.json").read_bytes()) == grid
    assert len(grid["candidates"]) == 32
    assert len(grid["dev_ids"]) == 64 and len(grid["validation_ids"]) == 96
    assert not set(grid["dev_ids"]) & set(grid["validation_ids"])
    for entry in grid["candidates"]:
        cfg = entry["config"]
        path = [round(cfg["start"] * (cfg["steps"] - i) / cfg["steps"]) for i in range(cfg["steps"])]
        assert cfg["pose_index"] in path and 0 < cfg["min_angle"] < cfg["max_angle"] <= 30


def test_winner_and_holdout_use_probabilities_and_separate_seed_objects(tmp_path):
    grid = make_manifest()
    logits = np.zeros((1, 4, 5, 40))
    logits[:, :, 1:4, 1] = 15
    logits[:, :, -1, 0] = 16
    p = readouts(logits, grid["readouts"])
    assert np.all(p["late3"] == 1) and np.all(p["late3_terminal2"] == 0)
    tie = np.ones((1, 6, 64, 4), dtype=np.int8)
    first = grid["candidates"][1]["id"]
    ranking = choose(grid, {(first, "late2"): tie, ("baseline", "late2"): tie, ("baseline", "late3"): tie})
    assert ranking[0] == ("baseline", "late3")
    result = np.zeros((2, 15, 96, 4), dtype=np.int8)
    challenger = result.copy()
    challenger[:, :, 0, :] = 1
    winner = {"id": first, "readout": "late2"}
    out = evaluate(grid, {"winner": winner}, {("baseline", "late3"): result, (first, "late2"): challenger})
    assert out["n_decisions"] == 11520 and out["winner_correct"] == 120
    assert len(out["per_corruption"]) == 120 and abs(out["delta_pp"] - 100 / 96) < 1e-10
    lock = tmp_path / "selection.json"
    assert save_json(lock, winner) == save_json(lock, winner)
    try:
        save_json(lock, {"id": "different"})
    except ValueError:
        pass
    else:
        raise AssertionError("Existing selection changed")


@pytest.mark.parametrize("joint", [False, True])
def test_analysis_from_durable_blocks(tmp_path, monkeypatch, joint):
    from cloudfixer_store import canonical, sha
    from scripts import run_surface_grid as worker
    import sys

    grid = make_manifest()
    grid.update(
        dev_ids=[1, 2],
        validation_ids=[3, 4],
        validation_corruptions=["rotation"],
        corruptions=["rotation"],
        candidates=grid["candidates"][:2],
    )
    if joint:
        from scripts.analyze_surface_grid import LEGACY_PM
        grid["pm_policies"] = dict(LEGACY_PM, weighted={"temperature": 1.5, "weights": [5, 4, 1]})
        grid["readouts"] = list(grid["pm_policies"])
    raw = canonical(grid)
    manifest = tmp_path / "grid.json"
    manifest.write_bytes(raw)
    campaign = dict(
        manifest_sha256=sha(raw),
        labels=[0] * 2468,
        probes={c["id"]: [40, 30, 20, 10, 0] for c in grid["candidates"]},
    )
    worker.sealed(tmp_path / "campaign.json", canonical(campaign))
    attempt = "a" * 32
    worker.sealed(
        tmp_path / "attempts" / (attempt + ".runtime.json"),
        canonical(dict(attempt=attempt, science_sha256=sha(canonical(campaign)))),
    )
    lock_path = tmp_path / "selection.json"
    for phase in ["development", "validation"]:
        lock = lock_path.read_bytes() if phase == "validation" else None
        for unit in worker.iter_units(grid, phase, selection=json.loads(lock) if lock else None):
            n = len(unit["ids"])
            logits = np.zeros((n, 4, 5, 40), np.float32)
            logits[:, :, :, int(unit["candidate"] == "baseline")] = 2
            result = dict(
                ids=unit["ids"],
                labels=[0] * n,
                models=grid["models"],
                logits=logits,
                pose=np.tile(np.eye(3), (n, 1, 1)),
                accepted=np.zeros(n, bool),
                reason=["unstable"] * n,
                angle_degrees=[0.0] * n,
                probe_indices=[40, 30, 20, 10, 0],
                input_sha256=["0" * 64] * n,
                trajectory_sha256=["1" * 64] * n,
            )
            worker.write_block(
                tmp_path,
                unit,
                result,
                campaign=campaign,
                attempt=attempt,
                wall_seconds=0.1,
                peak_mib=10,
                manifest_sha256=sha(raw),
                selection_sha256=sha(lock) if lock else None,
            )
        argv = ["analyze", phase, "--grid", str(manifest), "--store", str(tmp_path), "--out", str(tmp_path)]
        if lock:
            argv += ["--selection", str(lock_path)]
        monkeypatch.setattr(sys, "argv", argv)
        main()
        main()
    result = json.loads((tmp_path / "validation_results.json").read_bytes())
    assert result["winner"] == dict(id=grid["candidates"][1]["id"], readout="late3")
    assert result["n_decisions"] == 16 and result["delta_pp"] == 100
    assert all(
        (tmp_path / name).is_file() for name in ["development.csv", "summary.csv", "per_corruption.csv"]
    )


def test_joint_readout_temperatures_and_suffix_agree_with_independent_average():
    rng = np.random.default_rng(6)
    logits = rng.normal(size=(8, 4, 5, 40)).astype(np.float32) * 3
    policies = {
        "p1": {"temperature": 0.75, "weights": [0, 4, 1]},
        "p2": {"temperature": 1.5, "weights": [1, 0, 3, 2, 1]},
        "late3": {"temperature": 1.0, "weights": [1, 1, 1]},
    }
    result = readouts(logits, policies, policies)
    for key, policy in policies.items():
        weights = policy["weights"]
        raw = logits[:, :, -len(weights):].astype(np.float64) / policy["temperature"]
        probs = np.exp(raw - raw.max(axis=-1, keepdims=True))
        expected = np.average(probs / probs.sum(axis=-1, keepdims=True), axis=2, weights=weights)
        np.testing.assert_array_equal(result[key], expected.argmax(-1))
    np.testing.assert_array_equal(result["late3"], readouts(logits, ["late3"])["late3"])
    with pytest.raises(ValueError):
        readouts(logits, ["bad"], {"bad": {"temperature": 0, "weights": [1]}})
