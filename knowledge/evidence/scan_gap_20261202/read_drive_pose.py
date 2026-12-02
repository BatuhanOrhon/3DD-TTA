"""Read the sealed A100 pose decisions. Requires a mounted Drive and NumPy only."""

import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

RUN = "20261201_scan_t50_five_seed0"
BASE = Path("/content/drive/MyDrive/thesis/result/scanobjectnn_c/pose_pca_surface_t50")
CACHE = Path("/content/scan_gap_20261202")
ARCHIVE_SHA = "1450012b5c76bf9d9739670fe89d519c9cbbc0deb00b7155af34452abfd0e25b"
REASONS = {"accepted", "unstable", "surface_support", "surface_veto"}


def main():
    CACHE.mkdir(exist_ok=True)
    archive = (BASE / (RUN + ".zip")).read_bytes()
    assert hashlib.sha256(archive).hexdigest() == ARCHIVE_SHA
    with ZipFile(io.BytesIO(archive)) as z:
        manifest = json.loads(z.read("geometry.json"))
        labels = np.load(io.BytesIO(z.read("label.npy")), allow_pickle=False)
    conditions = {name[9:-9] for name in manifest}
    assert len(conditions) == 15 and len(labels) == 581
    expected = {f"geometry_{c}_{i:04d}.npz" for c in conditions for i in range(0, 581, 32)}
    assert manifest.keys() == expected

    def read(name):
        digest = manifest[name]["sha256"]
        cached = CACHE / (digest + ".json")
        condition = name[9:-9]
        start = int(name[-8:-4])
        ids = np.arange(start, min(start + 32, len(labels)))
        if not cached.exists():
            raw = (BASE / (RUN + "_r2") / name).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == digest, name
            with np.load(io.BytesIO(raw), allow_pickle=False) as g:
                assert str(g["condition"]) == condition and str(g["head"]) == "geometry"
                assert np.array_equal(g["ids"], ids) and np.array_equal(g["labels"], labels[ids])
                assert np.array_equal(g["probe_indices"], [20, 10, 0])
                reason, angle, pose = g["reason"], g["angle_deg"], g["pose"]
                assert set(reason.tolist()) <= REASONS and np.all((angle >= 0) & (angle <= 30.001))
                assert np.array_equal(reason == "accepted", angle > 0) and np.isfinite(pose).all()
                rejected = pose[reason != "accepted"]
                assert np.all(rejected == np.eye(3))
                rows = [
                    [condition, int(i), int(labels[i]), str(r), float(a)]
                    for i, r, a in zip(ids, reason, angle)
                ]
            temp = cached.with_suffix(".partial")
            temp.write_text(json.dumps(rows))
            temp.replace(cached)
        rows = json.loads(cached.read_text())
        assert [(v[0], v[1], v[2]) for v in rows] == [(condition, int(i), int(labels[i])) for i in ids]
        return rows

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, rows in enumerate(pool.map(read, sorted(manifest)), 1):
            results.extend(rows)
            if count % 19 == 0:
                print("Verified geometry blocks", count, "of", len(manifest), flush=True)
    assert len(results) == len({(r[0], r[1]) for r in results}) == 8715
    target = CACHE / "pose.csv"
    temp = target.with_suffix(".partial")
    with temp.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("condition", "id", "label", "reason", "angle_deg"))
        writer.writerows(results)
    temp.replace(target)
    print("POSE_COMPLETE", len(results), hashlib.sha256(target.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
