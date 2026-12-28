"""Reserve LION rows before scoring. Stage only coordinates for the frozen source run."""

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from knowledge.evidence.xyz_transfer_20261226.report import SHAPE_IDS
from scripts import prepare_scan_development as dev
from scripts.eval_multibackbone_source import file_identity, verify_identity
from scripts.shapenet_assets import AUDIT, LABEL, SUPPORTED_INPUTS, data_file

E = Path("knowledge/evidence")
PREV = E / "lion_paper_20261226"
SCAN = "scanobjectnn_c"
SHAPE = "shapenet_c"


def read(p):
    return json.loads(p.read_bytes())


def reserve():
    old = read(PREV / "panel.json")
    pilot = read(PREV / "pilot3/registration.json")["panel"]
    result = {}
    for ds, short, classes in (
        ("modelnet40_c", "modelnet", 40),
        (SCAN, "scan", 15),
        (SHAPE, "shapenet", 55),
    ):
        used = set(pilot[ds]["ids"])
        if ds == SHAPE:
            used.update(SHAPE_IDS.tolist(), [0, 5163])
            assert len(used) == 130
            size, source = 10261, AUDIT["files"][data_file("original")]["sha256"]
        else:
            split = read(E / "xyz_joint_20261226" / (short + "_split.json"))
            size, source = split["source_size"], split["source_sha256"]
            used.update(old[ds]["ids"], split["development"], split["reserved"])
            for name in split["excluded_manifests"]:
                used.update(read(E / name)["ids"])
            if ds == "modelnet40_c":
                with (E / "flow_matching_20261226/coupling_probe.csv").open() as f:
                    used.update(int(row["train_id"]) for row in csv.DictReader(f))
        pool = np.setdiff1d(np.arange(size), sorted(used))
        seed = [20261228, classes]
        ids = np.random.default_rng(seed).choice(pool, 128, replace=False).tolist()
        assert (
            len(pool) + len(used) == size
            and len(set(ids)) == 128
            and used.isdisjoint(ids)
        )
        result[ds] = {
            "split": "test" if ds == SHAPE else "train",
            "source": source,
            "seed": seed,
            "excluded": len(used),
            "candidates": len(pool),
            "ids": ids,
            "excluded_sha256": dev.sha(np.array(sorted(used), dtype="<i8").tobytes()),
        }
    return result


def prepare(out, scan, shape, test):
    dest = out / "assets"
    dest.mkdir()
    inputs, labels = {}, {}
    files = read(E / "cloudfixer_scan_20261128/preparation.json")["scan_data"]["files"]
    x, y = dev.read_h5(test, dev.TEST, 581)

    def stage(name, path, expected=None):
        target = dest / (name + ".bin")
        if expected:
            verify_identity(path, expected)
            shutil.copyfile(path, target)
            verify_identity(target, expected)
        else:
            with target.open("xb") as f:
                np.save(f, path, allow_pickle=False)
        arr = np.load(target, mmap_mode="r", allow_pickle=False)
        assert arr.dtype == np.float32 and arr.ndim == 3 and arr.shape[2] == 3
        assert arr.shape[0] == (10261 if name.startswith("shape_") else 581)
        assert np.isfinite(arr).all() and (np.ptp(arr, axis=1).max(1) > 0).all()
        if expected:
            assert list(arr.shape) == expected["shape"]
        inputs[target.name] = {
            "size": target.stat().st_size,
            "target": target.name,
            "sha256": file_identity(target)["sha256"],
        }
        print(name, arr.shape, inputs[target.name]["sha256"], flush=True)

    for ds, root, spec, n, classes in [
        (SCAN, scan, files["label.npy"], 581, 15),
        (SHAPE, shape, AUDIT["files"][LABEL], 10261, 55),
    ]:
        labels[ds] = verify_identity(root / "label.npy", spec)
        a = np.load(root / "label.npy", allow_pickle=False).reshape(-1)
        assert len(a) == n and np.array_equal(np.unique(a), np.arange(classes))
        labels[ds]["counts"] = np.bincount(a).tolist()
        if ds == SCAN:
            np.testing.assert_array_equal(a, y)
        else:
            with (E / "shapenet_20261226/label_candidates.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert [int(row["label"]) for row in rows] == list(range(55))
            assert [int(row["archive_count"]) for row in rows] == labels[ds]["counts"]

    for c in SUPPORTED_INPUTS:
        name = Path(data_file(c)).name
        stage("shape_" + c, shape / name, AUDIT["files"][data_file(c)])
        if c in ("original", "gaussian"):
            stage("archive_" + c, scan / name, files[name])

    gaussian = dev.functions()["gaussian"]
    for seed in range(3):
        points = np.stack(
            [
                row[np.random.default_rng([seed, i]).permutation(2048)]
                for i, row in enumerate(x)
            ]
        )
        stage(f"s{seed}_original", points)
        for severity in (5, 8):
            noisy = np.empty_like(x)
            for i, row in enumerate(points):
                np.random.seed([seed, i, 2])
                noisy[i] = gaussian(row, severity)
                np.random.seed([seed, i, 2])
                np.testing.assert_array_equal(
                    noisy[i, :1024], gaussian(row[:1024], severity)
                )
            stage(f"s{seed}_gaussian{severity}", noisy)
    assert len(inputs) == 27 and {p.name for p in dest.iterdir()} == set(inputs)
    (dest / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "id": "batuhanorhon1/lion-source-inputs-20261228",
                "title": "Lion Source Inputs 20261228",
                "licenses": [{"name": "other"}],
            }
        )
    )
    return {
        "inputs": inputs,
        "labels": labels,
        "h5": dev.TEST,
        "generator": dev.GEN,
        "numpy": np.__version__,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    folder, *paths = map(Path, sys.argv[1:])
    with (folder / "reserved.json").open("x") as f:
        json.dump(reserve(), f, indent=2)
    with (folder / "data.json").open("x") as f:
        json.dump(prepare(folder, *paths), f, indent=2)
