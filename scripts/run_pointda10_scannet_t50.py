#!/usr/bin/env python3
"""Run and independently recount the frozen PointDA-10 ScanNet transfer."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import MountStore, canonical, commit_unit, hard_deadline, load_units, sha, unit_key

LABELS = ("bathtub", "bed", "bookshelf", "cabinet", "chair", "lamp", "monitor", "plant", "sofa", "table")
DIRECTIONS = ("modelnet", "shapenet")
ASSET_MANIFEST = ROOT / "knowledge/evidence/pointda10_scannet_t50_20261201/official_assets.json"
PREPROCESS = "Official PointDA10 test: remove near-duplicates, rotate -90 degrees about X, FPS/pad to 1024, preserve mask and ind. Fresh dedup uses a list of cloud arrays to permit unequal lengths. No added input centering or scaling. XYZ cast to float32 for model input."
POLICY = dict(steps=8, start=80, tau=.1, retained=.95, probe_indices=[20, 10, 0])
SEED = 2
SIZE = 1769
BLOCK = 32
SOURCE_FILES = (
    "scripts/run_pointda10_scannet_t50.py", "cloudfixer_rotation.py", "cloudfixer_diffusion.py",
    "cloudfixer_background.py", "pointcloud_proximal.py", "cloudfixer_store.py",
    "scripts/run_cloudfixer_point2vec.py", "scripts/run_cloudfixer_transfer.py", "research_artifacts.py",
    str(ASSET_MANIFEST.relative_to(ROOT)),
)
OFFICIAL_FILES = ("datasets/dataloader.py", "utils/pc_utils.py", "classifier/models.py",
                  "diffusion/build_model.py", "diffusion/diffusion.py", "diffusion/transformer.py")


def digest(path: Path) -> str:
    with path.open("rb") as file:
        hash_state = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hash_state.update(chunk)
    return hash_state.hexdigest()


def input_hash(xyz: np.ndarray, mask: np.ndarray, indices: np.ndarray) -> str:
    state = hashlib.sha256()
    for array, dtype in ((xyz, "<f4"), (mask, "u1"), (indices, "<i8")):
        values = np.asarray(array, dtype=dtype, order="C")
        state.update(canonical(list(values.shape)))
        state.update(values.tobytes())
    return state.hexdigest()


def softmax_mean(probes: np.ndarray) -> np.ndarray:
    scores = probes.astype(np.float64)
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return (exp / exp.sum(axis=-1, keepdims=True)).mean(axis=1)


def evaluate(labels: np.ndarray, source: np.ndarray, probes: np.ndarray, seconds: np.ndarray) -> dict:
    predictions = dict(source=source.argmax(axis=-1), pm=softmax_mean(probes).argmax(axis=-1),
                       terminal=probes[:, -1].argmax(axis=-1))
    result = {}
    for method, pred in predictions.items():
        right = labels == pred
        recall = []
        for index, label in enumerate(LABELS):
            ids = labels == index
            n = int(ids.sum())
            if not n:
                raise ValueError(f"Missing test class {label}")
            correct = int(right[ids].sum())
            recall.append(dict(label=label, n=n, n_correct=correct, recall=correct / n))
        result[method] = dict(correct=int(right.sum()), n=len(labels), top1=float(right.mean()), recall=recall,
                              macro_recall=float(np.mean([row["recall"] for row in recall])))
    was_right = labels == predictions["source"]
    now_right = labels == predictions["pm"]
    return dict(methods=result, paired_pm_vs_source=dict(repair=int((now_right & ~was_right).sum()),
                                                        harm=int((was_right & ~now_right).sum())),
                timing=dict(total_s=float(seconds.sum()), mean_ms=float(seconds.mean() * 1000),
                            p50_ms=float(np.median(seconds) * 1000), p95_ms=float(np.quantile(seconds, .95) * 1000)))


def validate_batches(block, unit: dict, rows: list) -> None:
    ids = unit["ids"]
    reference = [rows[i] for i in ids]
    if (not np.array_equal(block["ids"], ids)
            or not np.array_equal(block["labels"], [r["label"] for r in reference])
            or not np.array_equal(block["input_sha256"], [r["input_sha256"] for r in reference])):
        raise ValueError("Prediction IDs, labels or input hashes differ from the test manifest")
    shape = (len(ids), 10) if unit["stage"] == "source" else (len(ids), 3, 10)
    if (block["logits"].shape != shape or block["logits"].dtype != np.float32
            or not np.isfinite(block["logits"]).all() or block["seconds"].shape != (len(ids),)
            or not np.isfinite(block["seconds"]).all() or (block["seconds"] <= 0).any()):
        raise ValueError("Invalid logits or time samples")
    if unit["stage"] == "baseline":
        if (block["rotation_accepted"].shape != (len(ids),)
                or block["rotation_accepted"].dtype != np.bool_):
            raise ValueError("Missing surface decision")


def verify_asset(path: Path, record: dict) -> None:
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Official asset identity mismatch: {path.name}")


def prepare(assets: Path, work: Path, official: Path) -> None:
    import h5py
    from importlib.util import module_from_spec, spec_from_file_location

    spec = json.loads(ASSET_MANIFEST.read_text())
    for filename, info in spec["files"].items():
        verify_asset(assets / filename, info)
    if tuple(spec["class_order"]) != LABELS:
        raise ValueError("Official source-domain class order changed")
    work.mkdir(parents=True, exist_ok=False)
    dataset_dir = work / "scannet"
    dataset_dir.mkdir()
    rows = []
    with ZipFile(assets / "PointDA_data.zip") as archive:
        members = archive.namelist()
        selected = sorted(n for n in members
                          if PurePosixPath(n).parent.name == "scannet"
                          and PurePosixPath(n).match("test_*.h5"))
        if selected != sorted(spec["test_files"]):
            raise ValueError("Unexpected coverage of official ScanNet test files")
        for direction in DIRECTIONS:
            classes = sorted({p.parts[-3] for n in members for p in [PurePosixPath(n)]
                              if direction in p.parts and p.parent.name == "train" and p.suffix == ".npy"})
            if tuple(classes) != LABELS:
                raise ValueError(f"Official {direction} source class vocabulary differs")
        for name in selected:
            target = dataset_dir / PurePosixPath(name).name
            with archive.open(name) as origin, target.open("xb") as output:
                shutil.copyfileobj(origin, output)
            verify_asset(target, spec["test_files"][name])
            with h5py.File(target, "r") as shard:
                data, labels = shard["data"], shard["label"][:].reshape(-1)
                if tuple(data.shape) != tuple(spec["test_files"][name]["shape"]) or len(labels) != len(data):
                    raise ValueError(f"Invalid HDF5 dimensions: {name}")
                for index, label in enumerate(labels):
                    coords = np.asarray(data[index], dtype="<f4", order="C")
                    if not np.isfinite(coords).all():
                        raise ValueError(f"Invalid raw HDF5 point data: {name} row {index}")
                    rows.append(dict(id=len(rows), file=name, row=index, label=int(label),
                                     raw_sha256=sha(coords.tobytes())))
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    if len(rows) != SIZE or np.bincount(labels).tolist() != spec["supports"]:
        raise ValueError("ScanNet label IDs/supports differ from the official manifest")

    sys.path.insert(0, str(official))
    loader = spec_from_file_location("cloudfixer_pointda_loader", official / "datasets/dataloader.py")
    module = module_from_spec(loader)
    loader.loader.exec_module(module)
    class ScanNetTest(module.PointDA10):
        def load_scannet(self, partition, dataset_dir="data"):
            xyz, labels = super().load_scannet(partition, dataset_dir)
            # The author's deduplication replaces each cloud with a shorter array.
            return list(xyz), labels

    dataset = ScanNetTest(SimpleNamespace(dataset="scannet", dataset_dir=str(dataset_dir)), partition="test")
    if dataset.random_remove or dataset.random_rotation or not np.array_equal(dataset.label_list.reshape(-1), labels):
        raise ValueError("Unexpected test loader contract")
    xyz = np.empty((SIZE, 1024, 3), dtype=np.float32)
    mask = np.empty((SIZE, 1024), dtype=bool)
    indices = np.empty((SIZE, 1024), dtype=np.int64)
    for item, row in enumerate(rows):
        np.random.seed(SEED * 100003 + item)
        points, label, valid, ind = dataset[item]
        xyz[item], mask[item], indices[item] = points, valid.reshape(-1), ind
        if (int(np.asarray(label).item()) != row["label"] or not np.isfinite(xyz[item]).all()
                or not mask[item].any() or (ind < 0).any() or (ind >= len(points)).any()
                or not mask[item][ind].all() or not np.array_equal(xyz[item][ind], xyz[item])):
            raise ValueError(f"Unexpected normalized input or mask at {item}")
        observed = xyz[item][mask[item]].astype(np.float64)
        row.update(input_sha256=input_hash(xyz[item], mask[item], indices[item]),
                   valid_points=int(mask[item].sum()), centroid=observed.mean(axis=0).tolist(),
                   xyz_std=observed.std(axis=0).tolist())
        if (item + 1) % 256 == 0:
            print(f"POINTDA_PREPARED {item + 1}/{SIZE}", flush=True)
    prepared = work / "inputs.npz"
    np.savez_compressed(prepared, xyz=xyz, mask=mask, indices=indices)
    manifest = dict(schema=1, source=spec, numpy=np.__version__, preprocessing=PREPROCESS,
                    input_seed="numpy seed=2*100003+original_id", seed=SEED, rows=rows,
                    inputs_sha256=digest(prepared), official_files={name: digest(official / name) for name in OFFICIAL_FILES})
    (work / "test_manifest.json").write_bytes(canonical(manifest))
    print("POINTDA_TEST_MANIFEST", digest(work / "test_manifest.json"), flush=True)


def make_units(campaign: str, direction: str, stage: str) -> list:
    return [dict(campaign=campaign, direction=direction, stage=stage, ids=list(range(i, min(i+BLOCK, SIZE))))
            for i in range(0, SIZE, BLOCK)]


def batch_values(unit: dict, rows: list, logits: np.ndarray, seconds: list, accepted: list) -> bytes:
    ids = unit["ids"]
    block = dict(ids=np.asarray(ids), labels=np.asarray([rows[i]["label"] for i in ids]),
                 input_sha256=np.asarray([rows[i]["input_sha256"] for i in ids]),
                 logits=logits, seconds=np.asarray(seconds))
    if unit["stage"] == "baseline":
        block["rotation_accepted"] = np.asarray(accepted, dtype=bool)
    validate_batches(block, unit, rows)
    output = io.BytesIO()
    np.savez_compressed(output, **block)
    return output.getvalue()


@contextmanager
def checked_model(model, hash_model):
    identity = hash_model(model)
    yield identity
    if hash_model(model) != identity:
        raise ValueError("Frozen model state changed")


def run(assets: Path, work: Path, official: Path, store_path: Path, deadline: float) -> None:
    import torch

    from cloudfixer_diffusion import verify_gamma
    from cloudfixer_rotation import SURFACE_ARM, rotation_policy
    from scripts.run_cloudfixer_point2vec import POLICIES, model_hash

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("This campaign requires one assigned A100")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or POLICIES["proximal_pm"] != POLICY:
        raise ValueError("CUDA workspace or locked sampler differs")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest_bytes = (work / "test_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    spec = json.loads(ASSET_MANIFEST.read_text())
    if (manifest["source"] != spec or manifest["preprocessing"] != PREPROCESS
            or manifest["seed"] != SEED or digest(work / "inputs.npz") != manifest["inputs_sha256"]):
        raise ValueError("Invalid test/input manifest")
    rows = manifest["rows"]
    with np.load(work / "inputs.npz", allow_pickle=False) as inp:
        xyz, mask, indices = (inp[k] for k in ("xyz", "mask", "indices"))
    if (len(rows) != SIZE or xyz.shape != (SIZE, 1024, 3) or mask.shape != (SIZE, 1024)
            or indices.shape != mask.shape):
        raise ValueError("Invalid prepared input layout")
    for i, row in enumerate(rows):
        if row["id"] != i or row["input_sha256"] != input_hash(xyz[i], mask[i], indices[i]):
            raise ValueError(f"Prepared input hash differs at {i}")
    for name, expected in manifest["official_files"].items():
        if digest(official / name) != expected:
            raise ValueError(f"Pinned CloudFixer source differs: {name}")
    sys.path.insert(0, str(official))
    from classifier.models import DGCNNWrapper
    from diffusion.build_model import get_model

    config = dict(run_id=store_path.name, protocol=POLICY, batch_size=1, seed=SEED, arm=SURFACE_ARM,
                  test_sha256=sha(manifest_bytes),
                  source_files={name: digest(ROOT / name) for name in SOURCE_FILES},
                  torch=torch.__version__, cuda=torch.version.cuda,
                  tf32=False, deterministic_cudnn=True)
    campaign = sha(canonical(config))
    drive = Path("/content/drive")
    if not drive.is_mount() or drive not in store_path.parents:
        raise RuntimeError("Prediction blocks require the mounted Drive")
    store = MountStore(store_path)
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    runtime_key = f"runtime_{boot}.json"
    if runtime_key not in store.keys(runtime_key):
        store.put(runtime_key, canonical(dict(gpu=torch.cuda.get_device_name(), memory=torch.cuda.mem_get_info())))
    store.put("config.json", canonical(config))
    store.put("test_manifest.json", manifest_bytes)
    store.put("inputs.npz", (work / "inputs.npz").read_bytes())
    if sha(store.get("inputs.npz")) != manifest["inputs_sha256"]:
        raise ValueError("Drive input cache differs")
    found = load_units(store, campaign)

    def input_tensors(i):
        return (torch.as_tensor(xyz[i:i+1], device="cuda"), torch.as_tensor(mask[i:i+1], device="cuda"),
                torch.as_tensor(indices[i:i+1], device="cuda"))

    def time_call(function):
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = function()
        torch.cuda.synchronize()
        return value, time.perf_counter() - start

    def score_units(direction, stage, score):
        for unit in make_units(campaign, direction, stage):
            key = unit_key(unit)
            if key in found:
                with np.load(io.BytesIO(found[key]["data"]), allow_pickle=False) as block:
                    validate_batches(block, unit, rows)
                continue
            logits, seconds, decisions = [], [], []
            with hard_deadline(min(180, deadline - time.time())):
                for i in unit["ids"]:
                    (output, accepted), elapsed = score(i, *input_tensors(i))
                    logits.append(output.detach().cpu().numpy())
                    decisions.append(accepted)
                    seconds.append(elapsed)
                batch = batch_values(unit, rows, np.stack(logits), seconds, decisions)
                commit_unit(store, unit, batch)
                print(f"POINTDA_BLOCK {direction} {stage} {unit['ids'][-1]+1}/{SIZE}", flush=True)

    heads = {}
    for direction in DIRECTIONS:
        name = f"dgcnn_{direction}_best_test.pth"
        verify_asset(assets / name, spec["files"][name])
        state = torch.load(assets / name, map_location="cpu", weights_only=True)
        head = DGCNNWrapper("scannet", output_channels=len(LABELS))
        head.load_state_dict(state.get("model_state", state), strict=True)
        head = head.cuda().eval().requires_grad_(False)
        heads[direction] = head

        @torch.no_grad()
        def source_score(i, x, valid, ind):
            value, elapsed = time_call(lambda: head(x))
            return (value[0], False), elapsed

        with checked_model(head, model_hash) as head_hash:
            store.put(f"{direction}_head.json", canonical(dict(sha256=head_hash, checkpoint=name)))
            score_units(direction, "source", source_score)
        counts = []
        for unit in make_units(campaign, direction, "source"):
            receipt = json.loads(store.get(unit_key(unit)))
            raw = store.get(receipt["payload"])
            if sha(raw) != receipt["sha256"]:
                raise ValueError("Archived source prediction hash differs")
            with np.load(io.BytesIO(raw), allow_pickle=False) as block:
                validate_batches(block, unit, rows)
                counts.append(int((block["logits"].argmax(-1) == block["labels"]).sum()))
        print(f"POINTDA_SOURCE_VERIFIED {direction} {sum(counts)}/{SIZE}", flush=True)

    def scorer(model, head):
        def candidate_score(i, x, valid, ind):
            with torch.random.fork_rng(devices=[x.device.index]):
                torch.manual_seed(SEED * 100003 + i)
                value, elapsed = time_call(lambda: rotation_policy(model, head, x, valid, ind, SURFACE_ARM))
            if (value.diagnostics["denoiser_calls"] != 9 or value.diagnostics["classifier_calls"] != 3
                    or value.logits.shape != (1, 3, len(LABELS)) or not value.logits.isfinite().all()):
                raise ValueError("Incorrect t50 geometry or PM call contract")
            update, = value.diagnostics["updates"]
            return (value.logits[0], update["reason"] == "accepted"), elapsed
        return candidate_score

    priors = {}
    for direction, head in heads.items():
        name = f"diffusion_model_transformer_{direction}.npy"
        verify_asset(assets / name, spec["files"][name])
        options = SimpleNamespace(model="transformer", probabilistic_model="diffusion", diffusion_steps=500,
                                  diffusion_noise_schedule="polynomial_2", diffusion_noise_precision=1e-5,
                                  diffusion_loss_type="l2")
        model = get_model(options, torch.device("cpu"))
        expected_gamma = model.gamma.gamma.detach().clone()
        model.load_state_dict(torch.load(assets / name, map_location="cpu", weights_only=True), strict=True)
        gamma = verify_gamma(model.gamma.gamma, expected_gamma)
        model = model.cuda().eval().requires_grad_(False)
        priors[direction] = model
        candidate_score = scorer(model, head)
        with checked_model(model, model_hash) as prior_hash, checked_model(head, model_hash):
            store.put(f"{direction}_prior.json", canonical(dict(sha256=prior_hash, gamma=gamma, checkpoint=name)))
            smoke = []
            for i in (0, SIZE // 2, SIZE - 1):
                (output, accepted), _ = candidate_score(i, *input_tensors(i))
                (repeated, repeat_accepted), _ = candidate_score(i, *input_tensors(i))
                if not torch.equal(output, repeated) or accepted != repeat_accepted:
                    raise ValueError("Repeated CUDA smoke differs")
                smoke.append(dict(id=i, input_sha256=rows[i]["input_sha256"], rotation_accepted=accepted,
                                  logits=output.detach().cpu().tolist()))
            smoke_key = f"{direction}_smoke.json"
            store.put(smoke_key, canonical(smoke))
            print(f"POINTDA_CUDA_SMOKE_PASS {direction}", flush=True)

    for direction, head in heads.items():
        model = priors[direction]
        with checked_model(model, model_hash), checked_model(head, model_hash):
            score_units(direction, "baseline", scorer(model, head))
    print("POINTDA_RUN_DONE", campaign, flush=True)


def read_report(store: MountStore) -> dict:
    config = json.loads(store.get("config.json"))
    test = store.get("test_manifest.json")
    manifest = json.loads(test)
    if config["test_sha256"] != sha(test) or config["protocol"] != POLICY or config["seed"] != SEED:
        raise ValueError("Run and test manifest do not match")
    campaign = sha(canonical(config))
    batches = load_units(store, campaign)
    rows = manifest["rows"]
    expected = [make_units(campaign, d, s) for d in DIRECTIONS for s in ("source", "baseline")]
    if set(batches) != {unit_key(unit) for units in expected for unit in units}:
        raise ValueError("Incomplete or extra prediction coverage")
    labels = np.asarray([r["label"] for r in rows])
    if len(labels) != SIZE or not np.array_equal(np.bincount(labels), manifest["source"]["supports"]):
        raise ValueError("Invalid archived test coverage")
    result = {}
    for direction in DIRECTIONS:
        arrays = {}
        for stage in ("source", "baseline"):
            logits, seconds, rotations = [], [], []
            for unit in make_units(campaign, direction, stage):
                with np.load(io.BytesIO(batches[unit_key(unit)]["data"]), allow_pickle=False) as block:
                    validate_batches(block, unit, rows)
                    logits.append(block["logits"])
                    seconds.append(block["seconds"])
                    if stage == "baseline":
                        rotations.append(block["rotation_accepted"])
            arrays[stage] = (np.concatenate(logits), np.concatenate(seconds), rotations)
        source, source_seconds, _ = arrays["source"]
        probes, seconds, rotations = arrays["baseline"]
        for check in json.loads(store.get(f"{direction}_smoke.json")):
            if (check["input_sha256"] != rows[check["id"]]["input_sha256"]
                    or not np.array_equal(probes[check["id"]], check["logits"])):
                raise ValueError("Smoke logits disagree with finalized predictions")
        result[direction] = evaluate(labels, source, probes, seconds)
        result[direction]["rotation_accepted"] = int(np.concatenate(rotations).sum())
        result[direction]["source_time_s"] = float(source_seconds.sum())
    return result


def csv_blob(rows: list) -> bytes:
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def reports(result: dict, run_id: str) -> dict:
    summary, per_group, recalls = [], [], []
    for direction, measurements in result.items():
        for readout, values in measurements["methods"].items():
            entry = dict(run_id=run_id, dataset="pointda10_scannet", direction=direction, method=readout,
                         seed=SEED, n_examples=values["n"], n_correct=values["correct"],
                         accuracy=values["top1"], macro_recall=values["macro_recall"], status="complete")
            summary.append(entry)
            per_group.append(dict(entry, corruption="none_natural_domain_shift"))
            for row in values["recall"]:
                recalls.append(dict(run_id=run_id, direction=direction, readout=readout, **row))
    return {"summary.csv": csv_blob(summary), "per_corruption.csv": csv_blob(per_group),
            "per_class.csv": csv_blob(recalls), "metrics.json": canonical(result)}


def finalize(store_path: Path, archive: Path, execution: Path) -> None:
    store = MountStore(store_path)
    result = read_report(store)
    config = json.loads(store.get("config.json"))
    if archive.stem != config["run_id"]:
        raise ValueError("Archive basename disagrees with the run ID")
    required = ("command.txt", "environment.txt", "stdout.log", "notes.md")
    if archive.exists() or not all((execution / file).is_file() for file in required):
        raise ValueError("Archive must be new and execution records must exist")
    with ZipFile(archive, "x", ZIP_DEFLATED) as bundle:
        for file, value in reports(result, archive.stem).items():
            bundle.writestr(file, value)
        for name in required:
            bundle.write(execution / name, name)
        for path in sorted(store.folder.iterdir()):
            if path.name.startswith(".") or not path.is_file():
                continue
            name = path.name
            if name == "config.json":
                bundle.writestr(name, store.get(name))
            else:
                bundle.writestr("raw/" + name, store.get(name))
        for name, checksum in config["source_files"].items():
            payload = (ROOT / name).read_bytes()
            if sha(payload) != checksum:
                raise ValueError("Executed scientific source differs from current source")
            bundle.writestr("source/" + name, payload)
    print("POINTDA_ARCHIVE_DONE", archive.stat().st_size, digest(archive), flush=True)


def verify(archive: Path, checksum: str) -> dict:
    from tempfile import TemporaryDirectory

    if digest(archive) != checksum:
        raise ValueError("Downloaded archive SHA-256 mismatch")
    with ZipFile(archive) as bundle, TemporaryDirectory() as temp:
        names = bundle.namelist()
        if (len(names) != len(set(names)) or sum(info.file_size for info in bundle.infolist()) > 100_000_000
                or any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in names)
                or any((info.external_attr >> 16) & 0o170000 == 0o120000 for info in bundle.infolist())
                or bundle.testzip() is not None):
            raise ValueError("Unsafe or invalid archive")
        store = MountStore(Path(temp))
        store.put("config.json", bundle.read("config.json"))
        for name in names:
            if name.startswith("raw/") and len(PurePosixPath(name).parts) == 2:
                store.put(PurePosixPath(name).name, bundle.read(name))
        config = json.loads(store.get("config.json"))
        if archive.stem != config["run_id"]:
            raise ValueError("Archive basename disagrees with the run ID")
        for name, checksum_expected in config["source_files"].items():
            if sha(bundle.read("source/" + name)) != checksum_expected:
                raise ValueError("Archived source hash differs")
        for name in ("command.txt", "environment.txt", "stdout.log", "notes.md"):
            if not bundle.read(name):
                raise ValueError(f"Missing execution evidence: {name}")
        manifest = json.loads(store.get("test_manifest.json"))
        if sha(store.get("inputs.npz")) != manifest["inputs_sha256"]:
            raise ValueError("Prepared inputs SHA-256 mismatch")
        with np.load(io.BytesIO(store.get("inputs.npz")), allow_pickle=False) as inp:
            xyz, mask, ind = inp["xyz"], inp["mask"], inp["indices"]
            for i, row in enumerate(manifest["rows"]):
                if input_hash(xyz[i], mask[i], ind[i]) != row["input_sha256"]:
                    raise ValueError("Prepared object hash mismatch")
        result = read_report(store)
        for name, value in reports(result, archive.stem).items():
            if name == "metrics.json":
                previous = json.loads(bundle.read(name))
                for direction in DIRECTIONS:
                    # Quantile arithmetic can vary at floating-point rounding between environments.
                    for k, v in previous[direction].pop("timing").items():
                        if not np.isclose(result[direction]["timing"][k], v, rtol=1e-12, atol=1e-12):
                            raise ValueError(f"Invalid archived timing {direction} {k}")
                if any(previous[d] != {k: v for k, v in result[d].items() if k != "timing"} for d in DIRECTIONS):
                    raise ValueError("Final metrics differ from raw recount")
            elif bundle.read(name) != value:
                raise ValueError(f"Archive recount disagrees with {name}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name in ("prepare", "run"):
        phase = phases.add_parser(name)
        phase.add_argument("--assets", type=Path, required=True)
        phase.add_argument("--work", type=Path, required=True)
        phase.add_argument("--official", type=Path, required=True)
        if name == "run":
            phase.add_argument("--store", type=Path, required=True)
            phase.add_argument("--deadline-epoch", type=float, required=True)
    phase = phases.add_parser("finalize")
    phase.add_argument("--store", type=Path, required=True)
    phase.add_argument("--archive", type=Path, required=True)
    phase.add_argument("--execution", type=Path, required=True)
    phase = phases.add_parser("verify")
    phase.add_argument("--archive", type=Path, required=True)
    phase.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.assets.resolve(), args.work.resolve(), args.official.resolve())
    elif args.phase == "run":
        run(args.assets.resolve(), args.work.resolve(), args.official.resolve(), args.store.resolve(), args.deadline_epoch)
    elif args.phase == "finalize":
        finalize(args.store, args.archive, args.execution)
    else:
        print(json.dumps(verify(args.archive, args.sha256), indent=2))


if __name__ == "__main__":
    main()
