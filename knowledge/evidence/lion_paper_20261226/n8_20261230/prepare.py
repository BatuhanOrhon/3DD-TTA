"""Check the entire input against the archived test files and keep labels off Kaggle."""
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from cloudfixer_store import sha
from knowledge.evidence.lion_paper_20261226.n8_20261230.pack import (
    CORRUPTIONS, DATASET, D, SIZES, SH, digest, read,
)
from scripts.recount_lion_paper import ASSETS, MN, SC


def labels(root, ds):
    meta = (read(D / "data.json")["labels"][ds] if ds == SH
            else ASSETS[ds]["data/" + ds + "/label.npy"])
    path = root / (ds + "_label.npy")
    assert digest(path) == meta["sha256"]
    y = np.load(path, allow_pickle=False).reshape(-1)
    assert len(y) == SIZES[ds] and y.dtype.kind in "iu"
    assert np.array_equal(np.unique(y), np.arange({MN: 40, SC: 15, SH: 55}[ds]))
    return y


def stage(root, scan):
    out = root / "assets"
    out.mkdir()
    manifest = {}
    with ZipFile(root / "modelnet40_c.zip") as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        for ds in (MN, SC):
            for c in ("label", *CORRUPTIONS):
                key = "label.npy" if c == "label" else f"data_{c}_5.npy"
                spec = ASSETS[ds][f"data/{ds}/{key}"]
                if ds == MN:
                    name = "modelnet40_c/" + key
                    assert z.getinfo(name).file_size == spec["bytes"]
                    b = z.read(name)
                else:
                    b = (scan / key).read_bytes()
                assert len(b) == spec["bytes"] and sha(b) == spec["sha256"], (ds, c)
                if c == "label":
                    with (root / (ds + "_label.npy")).open("xb") as f:
                        f.write(b)
                    labels(root, ds)
                    continue
                a = np.load(io.BytesIO(b), allow_pickle=False)
                assert a.ndim == 3 and a.shape[::2] == (SIZES[ds], 3)
                assert a.dtype == np.float32 and np.isfinite(a).all()
                assert (np.ptp(a, axis=1).max(1) > 0).all()
                file = ds + "_" + c + ".bin"
                (out / file).write_bytes(b)
                assert digest(out / file) == sha(b)
                manifest[file] = dict(target=file, size=len(b), sha256=sha(b))
                print(file, a.shape, sha(b))
    assert len(manifest) == 30 and {p.name for p in out.iterdir()} == set(manifest)
    (root / "ms_inputs.json").write_text(json.dumps(manifest, indent=2))
    meta = dict(id=DATASET, title="Lion N8 MS Inputs 20261230", licenses=[dict(name="other")])
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    stage(*map(Path, sys.argv[1:]))
