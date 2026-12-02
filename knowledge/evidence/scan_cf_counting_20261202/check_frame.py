"""Read the same DGCNN pilot objects in unit and observed coordinates for both methods."""

import argparse
import csv
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GAP = HERE.parent / "scan_gap_20261202"
sys.path.insert(0, str(GAP))
from archive_probe import T50_SHA, historical
from paired_probe import CONDITIONS, classify, head_from_archive
from prior_probe import read_scan, scan_archive
from scripts import report_scan_t50 as report


def evaluate(assets, plain, output):
    assert report.file_sha(plain) == report.CF_ARCHIVE_SHA
    z, spec = scan_archive(assets)
    torch.set_num_threads(4)
    head = head_from_archive(z, spec)
    labels = read_scan(z, spec, "label.npy").reshape(-1)
    with (GAP / "matched_noise.csv").open() as f:
        src = {(r["condition"], int(r["id"]), r["arm"]): r for r in csv.DictReader(f)}
    fields = [
        "condition",
        "id",
        "label",
        "raw",
        "frame",
        "cf_unit",
        "cf_restored",
        "t50_unit",
        "t50_restored",
    ]
    with ZipFile(plain) as archive, output.open("x") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for c in CONDITIONS:
            xyz = read_scan(z, spec, f"data_{c}_5.npy")
            ids = sorted(i for condition, i, arm in src if condition == c and arm == "cf")
            assert len(ids) == 32
            for i in ids:
                geometry = historical(archive, f"geo_{c}_{i // 4 * 4:04d}")
                pos = int(np.flatnonzero(geometry["ids"] == i).item())
                cloud = geometry["repaired"][pos : pos + 1]
                center = xyz[i].mean(0)
                radius = np.linalg.norm(xyz[i] - center, axis=1).max()
                label = int(labels[i])
                unit, prob = classify(head, cloud, label)
                old = src[c, i, "cf"]
                assert unit == int(old["pred"]) and abs(prob - float(old["true_prob"])) < 1e-6
                restored, _ = classify(head, cloud * radius + center, label)
                row = dict(condition=c, id=i, label=label, cf_unit=unit, cf_restored=restored)
                for key, arm in [
                    ("raw", "raw"),
                    ("frame", "frame"),
                    ("t50_unit", "t50"),
                    ("t50_restored", "scale_restore"),
                ]:
                    assert int(src[c, i, arm]["label"]) == label
                    row[key] = int(src[c, i, arm]["pred"])
                writer.writerow(row)
            f.flush()


def native_smoke(assets, plain, t50, output):
    assert report.file_sha(plain) == report.CF_ARCHIVE_SHA and report.file_sha(t50) == T50_SHA
    z, spec = scan_archive(assets)
    head = head_from_archive(z, spec)
    torch.set_num_threads(4)
    labels = read_scan(z, spec, "label.npy").reshape(-1)
    with ZipFile(plain) as old, ZipFile(t50) as new, output.open("x") as f:
        fields = (
            "condition",
            "id",
            "label",
            "cf_unit",
            "cf_restored",
            "t50_unit",
            "t50_restored",
            "native_cf",
            "native_t50",
        )
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        for c in report.CORRUPTIONS:
            xyz = read_scan(z, spec, f"data_{c}_5.npy")
            cf = historical(old, f"geo_{c}_0000")
            cf_head = historical(old, f"dgcnn_{c}_0000")
            geometry = report.checked_object(new.read, "store/smoke_" + c + ".npz")[0]
            scores = report.checked_object(new.read, "store/dgcnn_" + c + "_0000.npz")[0]
            with (
                np.load(io.BytesIO(geometry), allow_pickle=False) as g,
                np.load(io.BytesIO(scores), allow_pickle=False) as b,
            ):
                ids = list(range(4))
                for block in (cf, cf_head, g, b):
                    assert np.array_equal(block["ids"][:4], ids) and np.array_equal(
                        block["labels"][:4], labels[ids]
                    )
                pm, _ = report.probabilities_and_terminal(b["logits"][:4])
                for i in ids:
                    y = int(labels[i])
                    center = xyz[i].mean(0)
                    radius = np.linalg.norm(xyz[i] - center, axis=1).max()
                    row = dict(
                        condition=c,
                        id=i,
                        label=y,
                        native_cf=int(cf_head["dgcnn"][i, 2].argmax()),
                        native_t50=int(pm[i]),
                    )
                    for arm, clouds in [("cf", cf["repaired"][i : i + 1]), ("t50", g["clouds"][i])]:
                        row[arm + "_unit"] = classify(head, clouds, y)[0]
                        row[arm + "_restored"] = classify(head, clouds * radius + center, y)[0]
                    writer.writerow(row)
            f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("assets", "plain", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--native-t50", type=Path)
    args = p.parse_args()
    if args.native_t50:
        native_smoke(args.assets, args.plain, args.native_t50, args.output)
    else:
        evaluate(args.assets, args.plain, args.output)
