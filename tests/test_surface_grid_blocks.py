import io
import json

import numpy as np
import pytest

from cloudfixer_store import canonical, sha
from scripts import run_surface_grid as worker


def manifest():
    return dict(schema=1, dataset="modelnet40_c", models=list(worker.MODELS),
                corruptions=["rotation"], validation_corruptions=["rotation", "uniform"],
                dev_ids=[11, 9, 1], validation_ids=[7, 5], development_seed=0,
                validation_seeds=[0, 1], block_size=2, readouts=["late3", "late2"],
                candidates=[{"id": name, "config": {}} for name in ("baseline", "fast", "slow")])


def select(grid, name):
    return {"schema": 1, "manifest_sha256": sha(canonical(grid)),
            "winner": {"id": name, "readout": "late3"},
            "candidate_ids": ["baseline", name] if name != "baseline" else ["baseline"]}


def test_two_shards_cover_disjoint_panels_and_locked_validation():
    grid = manifest()
    def units(phase, shard, selection=None):
        return list(worker.iter_units(grid, phase, shard, 2, selection))
    dev = units("development", 0) + units("development", 1)
    assert len({worker.receipt_path(u) for u in dev}) == len(dev) == 6
    assert {u["candidate"] for u in units("development", 1)} == {"fast"}
    assert [u["ids"] for u in dev[:2]] == [[11, 9], [1]]
    selection = select(grid, "slow")
    val = units("validation", 0, selection) + units("validation", 1, selection)
    assert {(u["candidate"], u["corruption"], u["seed"]) for u in val} == {
        (candidate, condition, seed) for candidate in ("baseline", "slow")
        for condition in ("rotation", "uniform") for seed in (0, 1)}
    assert all(u["ids"] == [7, 5] for u in val)
    assert len(units("validation", 0, select(grid, "baseline"))) == 4
    for bad in (dict(grid, dev_ids=[7]), dict(grid, candidates=[{"id": "../oops", "config": {}}])):
        with pytest.raises(ValueError):
            list(worker.iter_units(bad, "development"))
    with pytest.raises(ValueError):
        units("validation", 0, dict(selection, candidate_ids=["baseline", "fast"]))
    with pytest.raises(ValueError):
        units("validation", 0, dict(selection, winner={"id": "slow", "readout":"oops"}))


PROBES = [40, 30, 20, 10, 0]
LABELS = np.arange(2468) % 40


def sample(ids, probes=PROBES):
    n = len(ids)
    return dict(ids=np.array(ids), labels=LABELS[ids], logits=np.zeros((n, 4, len(probes), 40), np.float32),
                probe_indices=np.array(probes), accepted=np.zeros(n, bool), reason=np.array(["unstable"] * n),
                angle_degrees=np.zeros(n), pose=np.tile(np.eye(3), (n, 1, 1)), input_sha256=np.array(["a"*64]*n),
                trajectory_sha256=np.array(["b"*64]*n))


def setup_block(tmp_path):
    grid = manifest()
    manifest_sha = sha(canonical(grid))
    meta = dict(manifest_sha256=manifest_sha, labels=LABELS.tolist(),
                probes={c["id"]: PROBES for c in grid["candidates"]})
    worker.sealed(tmp_path / "campaign.json", canonical(meta))
    for attempt in ("1"*32, "2"*32):
        worker.sealed(tmp_path / "attempts" / (attempt + ".runtime.json"),
                      canonical(dict(attempt=attempt, science_sha256=sha(canonical(meta)))))
    unit = next(worker.iter_units(grid, "development"))
    return manifest_sha, meta, unit


def test_round_trip_replay_and_wrong_seed_or_content_rejected(tmp_path):
    manifest_sha, meta, unit = setup_block(tmp_path)
    common = dict(manifest_sha256=manifest_sha)
    receipt = worker.write_block(tmp_path, unit, sample(unit["ids"]), campaign=meta,
                                 attempt="1"*32, wall_seconds=1., peak_mib=50., **common)
    arr = worker.read_block(tmp_path, unit, **common)
    assert np.array_equal(arr["logits"], sample(unit["ids"])["logits"])
    assert arr["attempt"].item() == "1"*32
    assert receipt["unit"]["ids"] == unit["ids"] and receipt["bytes"] > 0
    with pytest.raises(ValueError, match="manifest|identity"):
        worker.read_block(tmp_path, unit, manifest_sha256="f"*64)
    with pytest.raises(ValueError, match="signature|identity"):
        worker.read_block(tmp_path, dict(unit, ids=list(reversed(unit["ids"]))), **common)
    path = tmp_path / worker.receipt_path(unit)
    rec = json.loads(path.read_bytes())
    rec["unit"]["seed"] = 1
    path.write_bytes(canonical(rec))
    with pytest.raises(ValueError, match="signature|identity"):
        worker.read_block(tmp_path, unit, **common)
    path.write_bytes(canonical(receipt))
    payload = path.parent / receipt["payload"]
    payload.write_bytes(payload.read_bytes()[:-2])
    with pytest.raises(ValueError, match="payload"):
        worker.read_block(tmp_path, unit, **common)


def test_orphan_payload_resumes_and_skips_only_semantically_valid_blocks(tmp_path, monkeypatch):
    manifest_sha, meta, first = setup_block(tmp_path)
    grid = manifest()
    units = list(worker.iter_units(grid, "development", 1, 2))
    calls = []
    def predict(runtime, condition, ids, config, seed):
        calls.append(ids)
        return sample(ids)
    kw = dict(grid=grid, phase="development", shard=1, shards=2, selection=None, selection_sha256=None,
              manifest_sha256=manifest_sha, campaign=meta, runtime=None, predict=predict, root=tmp_path,
              attempt="2"*32, measure=lambda func:(func(), .1, 42.))
    stop = worker.MountStore.put
    def fail_after_payload(self, key, data):
        if key == "0000.json":
            raise InterruptedError("VM ended")
        return stop(self, key, data)
    monkeypatch.setattr(worker.MountStore, "put", fail_after_payload)
    with pytest.raises(InterruptedError):
        worker.run_blocks(**kw)
    assert not (tmp_path / worker.receipt_path(units[0])).exists()
    monkeypatch.setattr(worker.MountStore, "put", stop)
    assert worker.run_blocks(**kw) == {"written": 2, "reused": 0}
    assert worker.run_blocks(**kw) == {"written": 0, "reused": 2}
    assert calls == [[11,9], [11,9], [1]]
    unit = units[0]
    path = tmp_path / worker.receipt_path(unit)
    receipt = json.loads(path.read_bytes())
    payload = path.parent / receipt["payload"]
    with np.load(payload, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["probe_indices"] = np.array([50,40,30,20,0])
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    data = stream.getvalue()
    receipt.update(sha256=sha(data), bytes=len(data), payload="data_"+sha(data)+".npz")
    (path.parent/receipt["payload"]).write_bytes(data)
    path.write_bytes(canonical(receipt))
    with pytest.raises(ValueError, match="probe"):
        worker.run_blocks(**kw)
    assert len(calls) == 3


def test_wrong_label_or_probe_order_never_committed(tmp_path):
    manifest_sha, meta, unit = setup_block(tmp_path)
    for field, value in (("labels",[0,0]),("probe_indices", [0,10,20,30,40]),
                         ("accepted", np.array([True, False])), ("logits", np.zeros((2,4,5,40)))):
        arrays = sample(unit["ids"])
        arrays[field] = np.array(value)
        with pytest.raises(ValueError):
            worker.write_block(tmp_path, unit, arrays, campaign=meta, attempt="1"*32,
                               wall_seconds=1., peak_mib=50., manifest_sha256=manifest_sha)
        assert not (tmp_path/worker.receipt_path(unit)).exists()


def test_unit_rejects_missing_or_substituted_runtime_segment(tmp_path):
    manifest_sha, meta, unit = setup_block(tmp_path)
    params = dict(manifest_sha256=manifest_sha)
    attempt = "1"*32
    worker.write_block(tmp_path, unit, sample(unit["ids"]), campaign=meta, attempt=attempt,
                       wall_seconds=1., peak_mib=50., **params)
    path = tmp_path / "attempts" / (attempt + ".runtime.json")
    raw = path.read_bytes()
    replacement = canonical(dict(attempt=attempt, science_sha256=sha(canonical(meta)), gpu="unrelated"))
    path.write_bytes(replacement)
    worker.sidecar(path).write_text(sha(replacement)+"\n")
    with pytest.raises(ValueError, match="attempt|runtime"):
        worker.read_block(tmp_path, unit, **params)
    path.write_bytes(raw)
    worker.sidecar(path).write_text(sha(raw)+"\n")
    worker.sealed(path.parent / (attempt + ".invalid.json"), canonical({"reason": "frozen drift"}))
    with pytest.raises(ValueError, match="invalid"):
        worker.read_block(tmp_path, unit, **params)


def test_replacement_a100_can_resume_only_identical_science_and_native_parity(tmp_path, monkeypatch):
    from types import SimpleNamespace

    grid = manifest()
    raw = canonical(grid)
    args = SimpleNamespace(manifest=tmp_path/"historical.json")
    args.manifest.write_bytes(b"historical bytes")
    segment = dict(gpu="NVIDIA A100 40GB", total_bytes=40, torch="locked")
    runtime = SimpleNamespace(identity=dict(hardware=segment, checkpoint_sha256={"prior": "a"*64}), labels=LABELS)
    monkeypatch.setattr(worker, "source_archive", lambda runtime, historical_manifest: historical_manifest)
    def register(parity):
        return worker.register_campaign(tmp_path, runtime, args, grid, raw, parity, lambda cfg: PROBES)[0]
    parity = {"exact":True, "objects":[{"logits_sha256":"b"*64}]}
    campaign = register(parity)
    segment.update(gpu="NVIDIA A100 80GB", total_bytes=80)
    assert register(parity) == campaign
    for field, value in (("torch","drift"), ("gpu","H100")):
        prior = segment[field]
        segment[field] = value
        with pytest.raises(ValueError):
            register(parity)
        segment[field] = prior
    with pytest.raises(ValueError):
        register(dict(parity, objects=[]))
    runtime.identity["checkpoint_sha256"]["prior"] = "c"*64
    with pytest.raises(ValueError):
        register(parity)
    assert json.loads((tmp_path/"campaign.json").read_bytes())["runtime"]["checkpoint_sha256"]["prior"]=="a"*64


def test_partial_joint_scores_survive_interruption_and_match_verified_blocks(tmp_path):
    grid = manifest()
    grid.update(corruptions=["rotation", "gaussian"], readouts=["late3", "terminal"],
                pm_policies={"late3": {"temperature": 1., "weights": [1,1,1]},
                             "terminal": {"temperature": 1., "weights": [1]}})
    manifest_sha = sha(canonical(grid))
    meta = dict(manifest_sha256=manifest_sha, labels=LABELS.tolist(),
                probes={c["id"]: PROBES for c in grid["candidates"]})
    worker.sealed(tmp_path / "campaign.json", canonical(meta))
    attempt = "1"*32
    worker.sealed(tmp_path / "attempts" / (attempt + ".runtime.json"),
                  canonical(dict(attempt=attempt, science_sha256=sha(canonical(meta)))))
    calls = []

    def predict(runtime, condition, ids, config, seed):
        calls.append((condition, ids))
        if len(calls) == 3:
            raise InterruptedError("VM lost after first condition")
        result = sample(ids)
        if condition == "rotation":
            for i, label in enumerate(result["labels"]):
                result["logits"][i, :, :, label] = 10
        return result

    args = dict(grid=grid, phase="development", shard=0, shards=1, selection=None,
                selection_sha256=None, manifest_sha256=manifest_sha, campaign=meta,
                runtime=None, predict=predict, measure=lambda f: (f(), 1., 1.), root=tmp_path, attempt=attempt)
    with pytest.raises(InterruptedError):
        worker.run_blocks(**args)
    def progress(condition):
        return json.loads(worker.checked(worker.disk_reader(tmp_path/"progress"/"baseline"), condition+".json"))
    first = progress("rotation")
    assert first["objects_per_model"] == 3 and not first["complete_candidate"]
    assert first["correct_by_policy_model"]["late3"] == [3]*4
    stats = worker.run_blocks(**args)
    assert stats["reused"] == 2 and progress("rotation") == first
    complete = progress("gaussian")
    assert complete["complete_candidate"] and complete["objects_per_model"] == 6
    assert complete["correct_by_policy_model"]["terminal"] == [3]*4
    from scripts.analyze_surface_grid import score
    all_scores = score(grid, manifest_sha, tmp_path, "development")
    assert all_scores["baseline","terminal"].sum((0,1,2)).tolist() == complete["correct_by_policy_model"]["terminal"]
