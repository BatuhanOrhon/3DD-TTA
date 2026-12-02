"""Oracle foreground ablation on matched clean inputs and archived corruption outcomes."""

import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

from checkpoint_control import rows
from paired_probe import head_from_archive, scores
from prior_probe import scan_archive, read_scan
from archive_probe import historical, T50_SHA
from scripts import report_scan_t50 as r

H5_SHA = "4465e207202fe9375e3c58d2e13bf44bddc1baa1fcb6b123b82f99e55353e22e"


def foreground(points, original, mask, label):
    assert ((mask == -1) | (mask == label)).all()
    negative = {v.tobytes() for v in original[mask < 0]}
    positive = {v.tobytes() for v in original[mask >= 0]}
    assert not negative.intersection(positive)
    distance, idx = cKDTree(original).query(points)
    assert (distance == 0).all() and np.array_equal(points, original[idx])
    return mask[idx] >= 0


def run(a):
    torch.set_num_threads(4)
    assert (
        r.file_sha(a.h5) == H5_SHA
        and r.file_sha(a.plain) == r.CF_ARCHIVE_SHA
        and r.file_sha(a.t50) == T50_SHA
    )
    z, spec = scan_archive(a.assets)
    head = head_from_archive(z, spec)
    points = read_scan(z, spec, "data_original.npy")
    labels = read_scan(z, spec, "label.npy").reshape(-1)
    with ZipFile(a.plain) as old, h5py.File(a.h5) as h, a.clean.open("x") as f:
        assert np.array_equal(labels, h["label"][:])
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ("id", "label", "fg_count", "archive_raw", "local_raw", "foreground", "random_same_n")
        )
        for ids in r.blocks(4):
            key = f"dgcnn_original_{ids[0]:04d}"
            record = historical(old, key)
            r.check_ids(record, ids, labels, key)
            raw = record["dgcnn"][:, 0].argmax(1)
            views = []
            counts = []
            for i in ids:
                xyz = points[i]
                mask = foreground(xyz, h["data"][i], h["mask"][i], labels[i])
                count = int(mask.sum())
                counts.append(count)
                assert count > 0
                rng = np.random.default_rng(20261202 + int(i))
                index = np.sort(rng.choice(len(xyz), count, replace=False))
                views.extend((xyz, xyz[mask], xyz[index]))
            predictions = scores(head, views).argmax(1).reshape(-1, 3)
            for i, n, p, seq in zip(ids, counts, raw, predictions):
                w.writerow((i, labels[i], n, p, *seq))
        f.flush()
    checks = rows(a.clean)
    assert sum(t["archive_raw"] == t["local_raw"] for t in checks) >= 0.95 * 581
    assert sum(t["archive_raw"] == t["label"] for t in checks) == 399
    with ZipFile(a.t50) as new, a.archive.open("x") as f:
        cf = np.frombuffer(new.read(r.CF_PRED), dtype=np.uint8).reshape(5, 15, 581)
        assert r.sha(new.read(r.CF_PRED)) == r.CF_PRED_SHA and np.array_equal(
            r.labels_from(new.read("label.npy")), labels
        )
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("head", "id", "label", "bg_fraction", "t50_correct", "cf_correct", "n"))
        for hi, head in enumerate(r.HEADS):
            ok = np.zeros((15, 581), bool)
            for ci, condition in enumerate(r.CORRUPTIONS):
                for ids in r.blocks(r.BLOCK):
                    name = f"store/{head}_{condition}_{ids[0]:04d}.npz"
                    with np.load(
                        io.BytesIO(r.checked_object(new.read, name)[0]), allow_pickle=False
                    ) as b:
                        r.check_ids(b, ids, labels, name)
                        logits = r.checked_logits(b, "logits", len(ids), name)
                        pred, _ = r.probabilities_and_terminal(logits)
                        ok[ci, ids] = pred == labels[ids]
            successes = (cf[hi] == labels[None]).sum(0)
            for i, q in enumerate(checks):
                assert i == int(q["id"])
                w.writerow(
                    (
                        head,
                        i,
                        labels[i],
                        1 - int(q["fg_count"]) / 1024,
                        int(ok[:, i].sum()),
                        successes[i],
                        15,
                    )
                )
    print("Complete clean 581, archived 5 × 581 × 15")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("assets", "h5", "plain", "t50", "clean", "archive"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
