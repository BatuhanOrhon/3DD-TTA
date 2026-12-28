"""Materialize the frozen IDs without access to predictions. Keep all labels local."""

import io
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from knowledge.evidence.dgcnn_gate_20261220 import modelnet_train as mn
from knowledge.evidence.lion_paper_20261226.source_20261228.prepare import (
    PREV,
    SCAN,
    SHAPE,
    data_file,
    read,
    reserve,
)
from scripts import prepare_scan_development as dev
from scripts.eval_multibackbone_source import verify_identity
from scripts.shapenet_assets import AUDIT, LABEL


def materialize(ds, spec, path, folder):
    ids = np.array(spec["ids"])
    if ds == SHAPE:
        label = path / "label.npy"
        verify_identity(label, AUDIT["files"][LABEL])
        y = np.load(label, allow_pickle=False).ravel()
        data = {}
        for c in mn.KINDS:
            name = data_file(c)
            p = path / Path(name).name
            verify_identity(p, AUDIT["files"][name])
            data[c] = np.load(p, mmap_mode="r", allow_pickle=False)[ids]
    else:
        verify = dev.TRAIN if ds == SCAN else mn.ARCHIVE
        assert spec["source"] == verify
        if ds == SCAN:
            x, y = dev.read_h5(path, dev.TRAIN, 2309)
        else:
            x, y, _, _ = mn.training(path)
        data = dict(dev.clouds(x, ids))
        deformation = dict(dev.clouds(x, ids, deformation=True))
        np.testing.assert_array_equal(data["original"], deformation.pop("original"))
        data.update(deformation)
        data.update(mn.cameras(x, ids, mn.o3d))
    assert len(y) == spec["candidates"] + spec["excluded"]
    assert len(set(data)) == 16 and set(data) == set(mn.KINDS)
    output = folder / "assets" / (ds + "_validation.bin")
    hashes = {}
    with ZipFile(output, "x") as z:
        for c, a in data.items():
            size = (
                AUDIT["files"][data_file(c)]["shape"][1]
                if ds == SHAPE
                else (768 if c == "lidar" else dev.SIZES.get(c, 1024))
            )
            assert (
                a.shape == (128, size, 3)
                and a.dtype == np.float32
                and np.isfinite(a).all()
            )
            assert (np.ptp(a, axis=1).max(1) > 0).all() and len(
                {dev.sha(row.tobytes()) for row in a}
            ) == 128
            buf = io.BytesIO()
            np.save(buf, a, allow_pickle=False)
            hashes[c] = dev.sha(buf.getvalue())
            z.writestr(ZipInfo(c + ".npy"), buf.getvalue(), compress_type=ZIP_DEFLATED)
    with ZipFile(output) as z:
        assert not z.testzip() and all(
            dev.sha(z.read(c + ".npy")) == h for c, h in hashes.items()
        )
    meta = dict(
        dataset=ds,
        **spec,
        files=hashes,
        sha256=dev.sha(output.read_bytes()),
        severity=5,
        labels=y[ids].tolist(),
    )
    if ds != SHAPE:
        meta.update(
            generator=dev.GEN,
            generation=dev.SEED,
            pygem=dev.PYGEM,
            open3d=mn.o3d.__version__,
            scipy=mn.scipy.__version__,
        )
    with (folder / (ds + ".json")).open("x") as f:
        json.dump(meta, f, indent=2)
    print("VERIFIED", ds, len(ids), len(set(y[ids])), meta["sha256"], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out, m, s, h = map(Path, sys.argv[1:])
    locked = read(PREV / "source_20261228/reserved.json")
    assert locked == reserve()
    (out / "assets").mkdir()
    for name, src in [(SHAPE, h), ("modelnet40_c", m), (SCAN, s)]:
        materialize(name, locked[name], src, out)
