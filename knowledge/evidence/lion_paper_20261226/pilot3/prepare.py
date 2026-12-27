"""Label-free private payloads and separate local answers for the three-panel pilot."""

import json
import shutil
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from knowledge.evidence.xyz_transfer_20261226.report import SHAPE_IDS
from scripts.prepare_lion_paper import prepare, select
from scripts.prepare_scan_development import sha
from scripts.shapenet_assets import AUDIT, LABEL, MAE, SUPPORTED_INPUTS, data_file

E = Path("knowledge/evidence")
PREVIOUS = E / "lion_paper_20261226"
SIZE = 64


def shape_panel(root, dest):
    def read(name):
        path = root / name
        assert sha(path.read_bytes()) == AUDIT["files"][name]["sha256"]
        return path

    checkpoint = read(MAE)
    shutil.copyfile(checkpoint, dest.parent / "shapenet_jt.pth")
    y = np.load(read(LABEL), allow_pickle=False).reshape(-1)
    assert len(y) == 10261 and np.array_equal(np.unique(y), np.arange(55))
    ids = select(y, np.r_[SHAPE_IDS, 0, 5163], SIZE)
    assert len(np.unique(y[ids])) == 55
    hashes = {}
    with ZipFile(dest, "x") as z:
        for c in SUPPORTED_INPUTS:
            arr = np.load(read(data_file(c)), mmap_mode="r", allow_pickle=False)
            a = arr[ids]
            assert a.shape == (SIZE, arr.shape[1], 3) and a.dtype == np.float32
            assert np.isfinite(a).all() and (np.ptp(a, axis=1).max(1) > 0).all()
            out = BytesIO()
            np.save(out, a, allow_pickle=False)
            hashes[c] = sha(out.getvalue())
            z.writestr(ZipInfo(c + ".npy"), out.getvalue(), compress_type=ZIP_DEFLATED)
    assert len(hashes) == 16
    return {
        "dataset": "shapenet_c",
        "split": "test_pilot",
        "ids": ids.tolist(),
        "labels": y[ids].tolist(),
        "selection": 20261226,
        "severity": 5,
        "files": hashes,
        "sha256": sha(dest.read_bytes()),
    }


def main(folder, modelnet, scan, shape):
    assert __debug__
    paths = folder / "assets"
    paths.mkdir(exist_ok=True)
    previous = json.loads((PREVIOUS / "panel.json").read_bytes())
    for ds, short, source in (
        ("modelnet40_c", "modelnet", modelnet),
        ("scanobjectnn_c", "scan", scan),
        ("shapenet_c", "shapenet", shape),
    ):
        output = paths / (ds + "_pilot.bin")
        if ds == "shapenet_c":
            a = shape_panel(source, output)
        else:
            split = json.loads(
                (E / "xyz_joint_20261226" / (short + "_split.json")).read_bytes()
            )
            exclude = previous[ds]["ids"] + split["development"] + split["reserved"]
            for name in split["excluded_manifests"]:
                exclude += json.loads((E / name).read_bytes())["ids"]
            a = prepare(ds, source, output, n=SIZE, extra_excluded=exclude)
            assert a["train_sha256"] == split["source_sha256"] and not set(
                a["ids"]
            ).intersection(exclude)
        assert len(set(a["ids"])) == len(a["labels"]) == SIZE
        with (folder / (ds + ".json")).open("x") as f:
            json.dump(a, f, indent=2)
        print(ds, a["sha256"], len(set(a["labels"])), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable asserts")
    main(*map(Path, sys.argv[1:]))
