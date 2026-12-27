"""Development panels from training objects only. No benchmark arrays or labels."""

import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def select(y, excluded, n=80):
    rng = np.random.default_rng(20261226)
    classes = np.unique(y)
    ids = []
    for i, k in enumerate(rng.permutation(classes)):
        pool = np.setdiff1d(np.flatnonzero(y == k), excluded)
        ids.extend(
            rng.choice(
                pool, n // len(classes) + int(i < n % len(classes)), replace=False
            )
        )
    assert len(set(ids)) == n and not set(ids).intersection(excluded)
    return rng.permutation(ids)


def previous(name):
    return json.loads((ROOT / "knowledge/evidence" / name).read_bytes())["ids"]


def prepare(dataset, path, dest, *, n=80, extra_excluded=()):
    from scripts import prepare_scan_development as dev
    from knowledge.evidence.dgcnn_gate_20261220 import modelnet_train as mn

    if dataset == "modelnet40_c":
        x, y, _, _ = mn.training(path)
        excluded = previous("dgcnn_gate_20261220/modelnet_sample.json")
        digest = mn.ARCHIVE
    elif dataset == "scanobjectnn_c":
        x, y = dev.read_h5(path, dev.TRAIN, 2309)
        excluded = np.concatenate(
            [
                *dev.split(y, True),
                previous("scan_mean_20261220/sample.json"),
                previous("scan_preserve_20261220/sample.json"),
            ]
        )
        digest = dev.TRAIN
    else:
        raise ValueError(dataset)
    ids = select(y, np.union1d(excluded, np.asarray(extra_excluded, dtype=int)), n)
    data = dict(dev.clouds(x, ids))
    deformation = dict(dev.clouds(x, ids, deformation=True))
    np.testing.assert_array_equal(data["original"], deformation.pop("original"))
    data.update(deformation)
    data.update(mn.cameras(x, ids, mn.o3d))
    assert set(data) == set(mn.KINDS)
    hashes = {}
    with ZipFile(dest, "x") as z:
        for key, points in data.items():
            assert points.shape == (
                len(ids),
                768 if key == "lidar" else dev.SIZES.get(key, 1024),
                3,
            )
            assert np.isfinite(points).all() and points.dtype == np.float32
            assert (np.ptp(points, axis=1).max(1) > 0).all()
            buf = io.BytesIO()
            np.save(buf, points, allow_pickle=False)
            hashes[key] = dev.sha(buf.getvalue())
            z.writestr(
                ZipInfo(key + ".npy"), buf.getvalue(), compress_type=ZIP_DEFLATED
            )
    with ZipFile(dest) as z:
        assert not z.testzip() and all(
            dev.sha(z.read(k + ".npy")) == v for k, v in hashes.items()
        )
    return dict(
        dataset=dataset,
        split="train",
        train_sha256=digest,
        ids=ids.tolist(),
        labels=y[ids].tolist(),
        selection=20261226,
        generation=dev.SEED,
        generator=dev.GEN,
        pygem=dev.PYGEM,
        open3d=mn.o3d.__version__,
        numpy=np.__version__,
        scipy=mn.scipy.__version__,
        severity=5,
        files=hashes,
        sha256=dev.sha(dest.read_bytes()),
    )


if __name__ == "__main__":
    print(
        json.dumps(prepare(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])), indent=2)
    )
