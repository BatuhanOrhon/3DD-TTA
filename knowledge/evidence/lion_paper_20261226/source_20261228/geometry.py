"""Check archive severity and the fixed camera change of axes without a classifier."""

import sys
from pathlib import Path

import numpy as np
from prepare import AUDIT, SCAN, SHAPE, E, data_file, dev, read, verify_identity
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from knowledge.evidence.xyz_transfer_20261226.camera import ROT, unit
from scripts.recount_lion_paper import write


def check(folder, h5, shape, dest):
    files = read(E / "cloudfixer_scan_20261128/preparation.json")["scan_data"]["files"]
    x, _ = dev.read_h5(h5, dev.TEST, 581)

    def points(ds, c):
        key = data_file(c)
        p = (shape if ds == SHAPE else folder) / Path(key).name
        verify_identity(p, AUDIT["files"][key] if ds == SHAPE else files[p.name])
        return np.load(p, mmap_mode="r", allow_pickle=False)

    def order(q, start):
        def columns(a):
            return a[start : start + 80].transpose(1, 0, 2).reshape(a.shape[1], -1)

        return cdist(columns(q), columns(x), "sqeuclidean").argmin(1)

    clean = points(SCAN, "original")
    noisy = points(SCAN, "gaussian")
    base, ids = order(clean, 0), order(noisy, 0)
    assert len(set(ids)) == len(set(base)) == 1024
    np.testing.assert_array_equal(x[:, base], clean)
    np.testing.assert_array_equal(order(noisy, 80), ids)
    ref = x[:, ids]
    assert np.abs(noisy).max() <= 1
    # Stay away from both clipping boundaries when estimating the Gaussian amplitude.
    interior = np.abs(ref) < 0.75
    residual = (noisy.astype(float) - ref)[interior]
    rms = np.sqrt(
        np.mean((noisy.astype(float) - np.clip(ref, -1, 1)) ** 2, axis=(1, 2))
    )
    noise = {
        "clean_intersection": len(set(ids) & set(base)),
        "verified_columns": len(ids),
        "interior_coordinates": len(residual),
        "mean": residual.mean(),
        "sd": residual.std(),
        "clipped": int((np.abs(noisy) == 1).sum()),
        "n": noisy.size,
        "rms_clipped_reference_min": rms.min(),
        "rms_clipped_reference_max": rms.max(),
    }
    print(noise, flush=True)
    write(dest / "noise.csv", [noise])
    assert np.array_equal(ROT.T @ ROT, np.eye(3)) and np.linalg.det(ROT) == 1
    out = []
    for ds in (SCAN, SHAPE):
        clean = points(ds, "original")
        for name in ("uniform", "occlusion", "lidar"):
            q = points(ds, name)
            raw, other = [], []
            for a, b in zip(clean, q, strict=True):
                tree = cKDTree(unit(a))
                p = unit(b)
                raw.append(tree.query(p)[0].mean())
                other.append(tree.query(p @ ROT.T)[0].mean())
            assert np.isfinite([raw, other]).all()
            out.append(
                {
                    "dataset": ds,
                    "condition": name,
                    "n": len(q),
                    "raw_median": np.median(raw),
                    "inverse_median": np.median(other),
                    "closer": int(np.sum(np.less(other, raw))),
                }
            )
            print(out[-1], flush=True)
    write(dest / "camera.csv", out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check(*map(Path, sys.argv[1:]))
