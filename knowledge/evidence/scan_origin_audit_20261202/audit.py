"""Compare the released PointDA-10 and ScanObjectNN-C test inputs and raw split lists."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np
from scipy.spatial import cKDTree


POINTDAN = "https://raw.githubusercontent.com/canqin001/PointDAN/5001b38cb5506b1c6b40ad1329c1d6f4fbbdd26d/data_extraction/ScanNet/benchmark/"
SCANOBJECT = "https://raw.githubusercontent.com/hkust-vgd/scanobjectnn/533e7e3bdca5a53825807136e5b9edd13f1cf34b/training_data/"
DA_NAMES = "bathtub bed bookshelf cabinet chair lamp monitor plant sofa table".split()
SCAN_NAMES = "bag bin box cabinet chair desk display door shelf table bed pillow sink sofa toilet".split()
SHARED = {"bed": "bed", "shelf": "bookshelf", "cabinet": "cabinet", "chair": "chair",
          "display": "monitor", "sofa": "sofa", "table": "table"}
ORIGINS = ("PointDA test scan", "PointDA training scan", "SceneNN")


def fingerprint(blob):
    return hashlib.sha256(blob).hexdigest()


def schema(h5):
    return {"arrays": {k: [list(v.shape), str(v.dtype)] for k, v in h5.items()},
            "attribute_names": {"root": list(h5.attrs), **{k: list(v.attrs) for k, v in h5.items()}}}


def cov_spectra(clouds):
    centered = clouds - clouds.mean(axis=1, keepdims=True)
    eig = np.linalg.eigvalsh(centered.transpose(0, 2, 1) @ centered)
    return eig / eig.sum(axis=1, keepdims=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pointda_zip", type=Path)
    p.add_argument("scanobject_h5", type=Path)
    p.add_argument("bftt_zip", type=Path)
    p.add_argument("prior_run_zip", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    source_files = {}
    def rows(url):
        blob = urlopen(url, timeout=30).read()
        source_files[url] = fingerprint(blob)
        return [line.split() for line in blob.decode().splitlines() if line.strip()]

    test_scans = {x[0] for x in rows(POINTDAN + "scannet_test.txt")}
    train_scans = {x[0] for x in rows(POINTDAN + "scannet_trainval.txt")}
    assert test_scans.isdisjoint(train_scans)
    raw_split = rows(SCANOBJECT + "main_split.txt")
    labels = rows(SCANOBJECT + "object_labels.txt")
    raw_info = {(scene, obj): (cls, int(original)) for scene, obj, cls, original in labels}
    n_by_origin = Counter()
    origin_scenes = {origin: set() for origin in ORIGINS}
    raw_test = []
    for row in raw_split:
        filename, class_id = row[:2]
        scene, obj = Path(filename).stem.rsplit("_", 1)
        cls = SCAN_NAMES[int(class_id)]
        assert raw_info[scene, obj][0] == cls
        if row[2:] != ["t"]:
            assert len(row) == 2
            continue
        if scene in test_scans:
            origin = ORIGINS[0]
        elif scene in train_scans:
            origin = ORIGINS[1]
        else:
            assert scene.isdigit()
            origin = ORIGINS[2]
        origin_scenes[origin].add(scene)
        n_by_origin[cls, origin] += 1
        raw_test.append((filename, scene, obj, raw_info[scene, obj][1], cls, origin))

    with zipfile.ZipFile(args.pointda_zip) as archive:
        members = sorted(name for name in archive.namelist() if name.startswith("PointDA_data/scannet/") and not name.endswith("/"))
        test_name = "PointDA_data/scannet/test_0.h5"
        assert [n for n in members if "/test_" in n and n.endswith(".h5")] == [test_name]
        pointda_file = archive.read(test_name)
        with h5py.File(io.BytesIO(pointda_file), "r") as f:
            da_schema, da_xyz, da_labels = schema(f), f["data"][:, :, :3], f["label"][:]
        train_shapes = {}
        for name in members:
            if "/train_" in name and name.endswith(".h5"):
                with h5py.File(io.BytesIO(archive.read(name)), "r") as f:
                    train_shapes[name] = list(f["data"].shape)
        da_filelist = archive.read("PointDA_data/scannet/test_files.txt").decode().splitlines()
    with h5py.File(args.scanobject_h5, "r") as f:
        scan_schema, scan_xyz, scan_labels = schema(f), f["data"][:], f["label"][:]
    with zipfile.ZipFile(args.bftt_zip) as archive:
        clean_blob = archive.read("scanobjectnn_c/data_original.npy")
        label_blob = archive.read("scanobjectnn_c/label.npy")
    clean = np.load(io.BytesIO(clean_blob), allow_pickle=False)
    clean_labels = np.load(io.BytesIO(label_blob), allow_pickle=False).ravel()
    assert np.array_equal(clean_labels, scan_labels)
    max_member_distance = max(float(cKDTree(parent).query(child)[0].max())
                              for parent, child in zip(scan_xyz, clean))
    assert max_member_distance == 0 and np.isfinite(da_xyz).all()

    class_counts = {}
    for i, cls in enumerate(SCAN_NAMES):
        origins = {key: n_by_origin[cls, key] for key in ORIGINS}
        raw = sum(origins.values())
        h5 = int((scan_labels == i).sum())
        assert h5 <= raw
        class_counts[cls] = {"raw_test": raw, "h5_test": h5, "removed": raw-h5, **origins}
    raw_counts = {key: sum(c[key] for c in class_counts.values()) for key in ORIGINS}
    # Per-class source bounds for any 581-object subset with the observed label histogram.
    origin_bounds = {
        key: [sum(max(0, c[key] - c["removed"]) for c in class_counts.values()),
              sum(min(c[key], c["h5_test"]) for c in class_counts.values())] for key in ORIGINS}
    assert all(class_counts[c]["removed"] == 0 for c in SHARED)
    same_class_scene = sum(class_counts[c][ORIGINS[0]] for c in SHARED)

    da_spectra = cov_spectra(da_xyz.astype(np.float64))
    scan_spectra = cov_spectra(scan_xyz.astype(np.float64))
    nearest, index = cKDTree(da_spectra).query(scan_spectra)
    close_scan = int(nearest.argmin())
    # Translation, uniform scaling, reflection, rigid rotation and row permutations
    # preserve the normalized covariance eigenvalues for an entire sampled multiset.
    geometry = {"parent_h5_comparison_pairs": len(scan_xyz)*len(da_xyz),
                "minimum_normalized_covariance_spectrum_l2": float(nearest.min()),
                "nearest_pair_0based_solely_by_spectrum": [close_scan, int(index[close_scan])],
                "pairs_with_spectrum_distance_at_most_1e-8": int(cKDTree(da_spectra).count_neighbors(cKDTree(scan_spectra), 1e-8)),
                "pointda_test_objects_with_all_y_nonnegative": int(np.all(da_xyz[:,:,1] >= 0, axis=1).sum()),
                "bftt_clean_objects_with_a_negative_y": int(np.any(clean[:,:,1] < 0, axis=1).sum()),
                "bftt_parent_max_rowwise_nearest_point_distance": max_member_distance}
    with zipfile.ZipFile(args.prior_run_zip) as archive:
        run_inputs = archive.read("raw/inputs.npz")
        run_manifest = json.loads(archive.read("raw/test_manifest.json"))
    assert fingerprint(run_inputs) == run_manifest["inputs_sha256"]
    with np.load(io.BytesIO(run_inputs), allow_pickle=False) as cache:
        prepared = cache["xyz"]
    assert prepared.shape == (len(da_xyz), 1024, 3)
    prepared_tree = cKDTree(cov_spectra(prepared.astype(np.float64)))
    panel = {}
    with zipfile.ZipFile(args.bftt_zip) as archive:
        selected = [name for name in archive.namelist() if name.startswith("scanobjectnn_c/data_")
                    and (name.endswith("_5.npy") or name.endswith("data_original.npy"))
                    and not name.endswith("data_scale_5.npy")]
        assert len(selected) == 16
        for name in sorted(selected):
            xyz = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
            assert len(xyz) == len(scan_xyz) and np.isfinite(xyz).all()
            entry = {"points_per_object": xyz.shape[1]}
            if xyz.shape[1] == prepared.shape[1]:
                spectra = cov_spectra(xyz.astype(np.float64))
                entry["minimum_spectrum_distance_to_any_prepared_pointda_row"] = float(prepared_tree.query(spectra)[0].min())
                entry["pairs_within_1e-8"] = int(prepared_tree.count_neighbors(cKDTree(spectra), 1e-8))
            panel[Path(name).stem] = entry
    geometry["prior_run_prepared_shape"] = list(prepared.shape)
    geometry["prior_run_prepared_sha256"] = fingerprint(run_inputs)
    geometry["prepared_pointda_vs_bftt_released_arrays"] = panel
    result = {"pointda_archive_sha256": hashlib.file_digest(args.pointda_zip.open("rb"), "sha256").hexdigest(),
              "pointda_test_h5_sha256": fingerprint(pointda_file), "pointda_test_schema": da_schema,
              "pointda_scan_members": members, "pointda_test_filelist": da_filelist, "pointda_train_h5_shapes": train_shapes,
              "pointda_test_counts": dict(zip(DA_NAMES, np.bincount(da_labels).tolist())),
              "scanobject_h5_sha256": hashlib.file_digest(args.scanobject_h5.open("rb"), "sha256").hexdigest(),
              "scanobject_h5_schema": scan_schema, "bftt_clean_sha256": fingerprint(clean_blob),
              "bftt_label_sha256": fingerprint(label_blob), "bftt_clean_shape": list(clean.shape),
              "pointda_test_train_scan_counts": [len(test_scans), len(train_scans)],
              "scanobject_raw_list_train_test": [len(raw_split)-len(raw_test), len(raw_test)],
              "raw_test_object_counts_by_origin": raw_counts,
              "raw_test_unique_scan_counts_by_origin": {k: len(v) for k,v in origin_scenes.items()},
              "h5_test_counts_bounds_conditional_on_documented_raw_subset": origin_bounds,
              "raw_and_h5_class_counts": class_counts,
              "explicit_label_correspondences": SHARED,
              "same_test_scan_and_corresponding_class": same_class_scene,
              "geometry": geometry, "manifest_source_sha256": source_files}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"audit.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output/"shared_test_scans.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("scanobject_raw_filename", "scan", "scanobject_object_id", "scanobject_instance_label",
                    "scanobject_class", "pointda_scan_split"))
        w.writerows([r for r in raw_test if r[-1] == ORIGINS[0]])


if __name__ == "__main__":
    main()
