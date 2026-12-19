"""Compare sampling support in the benchmark and the 60-row development pilot."""

import csv
import io
import sys
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.spatial import cKDTree


def overlap(archive, h5, archive_sha, h5_sha, pilot):
    for path, expected in [(archive, archive_sha), (h5, h5_sha)]:
        with path.open("rb") as f:
            h = file_digest(f, "sha256")
        if h.hexdigest() != expected:
            raise ValueError(f"Wrong input: {path}")
    with ZipFile(archive) as z, h5py.File(h5) as data:

        def load(name):
            base = "" if pilot else "datasets/scanobjectnn_c/"
            return np.load(io.BytesIO(z.read(base + name + ".npy")), allow_pickle=False)

        ids = load("ids") if pilot else np.arange(581)
        labels = load("labels" if pilot else "label").reshape(-1)
        assert np.array_equal(labels, data["label"][ids].reshape(-1))
        clean = load("original" if pilot else "data_original")
        assert clean.shape == (len(ids), 1024, 3)
        full = [cKDTree(x) for x in data["data"][ids]]
        observed = [cKDTree(x) for x in clean]
        for kind in ("original", "cutout", "density", "density_inc"):
            cloud = clean if kind == "original" else load(kind if pilot else f"data_{kind}_5")
            assert len(cloud) == len(ids)
            counts = []
            for raw, ref, x in zip(full, observed, cloud):
                assert (raw.query(x)[0] == 0).all()
                counts.append(np.count_nonzero(ref.query(x)[0] == 0))
            yield [
                "pilot" if pilot else "test",
                kind,
                len(ids),
                cloud.shape[1],
                min(counts),
                np.median(counts),
                max(counts),
            ]


if __name__ == "__main__":
    assets, dev = map(Path, sys.argv[1:])
    rows = list(
        overlap(
            assets,
            dev / "sources/test_objectdataset.h5",
            "35509cfa7fa3750830991db5fca85a6eb9dc7b6d20073e5e87218bc9e43d81a4",
            "4465e207202fe9375e3c58d2e13bf44bddc1baa1fcb6b123b82f99e55353e22e",
            False,
        )
    )
    rows.extend(
        overlap(
            dev / "pilot.zip",
            dev / "sources/training_objectdataset.h5",
            "5e1e6e63ab9667a9180e64a92500b7a41436a222a2d0b7a33350835f82cd7612",
            "d334dd3e44556606b0c38560a6a2ed6b191c2e2fe6588f22e3f154d5cbdf3cb1",
            True,
        )
    )
    with Path(__file__).with_suffix(".csv").open("w") as f:
        csv.writer(f, lineterminator="\n").writerows(
            [["panel", "kind", "objects", "points", "in_clean_min", "in_clean_median", "in_clean_max"], *rows]
        )
