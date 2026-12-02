"""Recount frozen A100 predictions on both domains and separate frame, repair and readout."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts import report_scan_t50 as r

T50_SHA = "1450012b5c76bf9d9739670fe89d519c9cbbc0deb00b7155af34452abfd0e25b"
THREE = ("dgcnn", "curvenet", "pointnext")
FIELDS = ("raw", "frame", "cf", "t20", "t10", "t0", "pm", "any_probe")


def historical(z, key):
    meta = json.loads(z.read(key + ".json"))
    assert meta["key"] == key
    raw = z.read("data_" + meta["sha256"] + ".npz")
    assert len(raw) == meta["bytes"] and r.sha(raw) == meta["sha256"]
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        return dict(data)


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def analyze(t50, plain, pose=None):
    assert r.file_sha(t50) == T50_SHA and r.file_sha(plain) == r.CF_ARCHIVE_SHA
    root = ROOT / "knowledge/evidence"
    counted = []
    paired = {}
    source_transitions = {}
    examples = []
    classes = []
    smoke_pose = {}
    pose_rows = csv_rows(pose) if pose else []
    pose_index = {(row["condition"], int(row["id"])): row for row in pose_rows}
    conditional = []
    if pose:
        assert len(pose_rows) == len(pose_index) == len(r.CORRUPTIONS) * r.N
    with ZipFile(t50) as z, ZipFile(plain) as old:
        labels = r.labels_from(z.read("label.npy"))
        pilot = []
        pilot_ids = np.sort(np.random.default_rng(20261202).choice(r.N, 32, replace=False))
        assert json.loads(old.read("config.json"))["methods"] == [
            "source_raw",
            "source_cf_frame",
            "cloudfixer_plain",
        ]
        baseline = np.frombuffer(z.read(r.CF_PRED), dtype=np.uint8).reshape(
            len(r.HEADS), len(r.CORRUPTIONS), r.N
        )
        assert r.sha(z.read(r.CF_PRED)) == r.CF_PRED_SHA
        for hidx, head in enumerate(r.HEADS):
            rows = []
            for ci, c in enumerate(r.CORRUPTIONS):
                current = np.empty((r.N, 3, 15), np.float32)
                for ids in r.blocks(r.BLOCK):
                    name = f"store/{head}_{c}_{ids[0]:04d}.npz"
                    raw, _ = r.checked_object(z.read, name)
                    with np.load(io.BytesIO(raw), allow_pickle=False) as b:
                        r.check_ids(b, ids, labels, name)
                        assert b["probe_indices"].tolist() == [20, 10, 0] and str(b["head"]) == head
                        current[ids] = r.checked_logits(b, "logits", len(ids), name)
                prev = np.empty_like(current)
                for ids in r.blocks(4):
                    key = f"{'geo' if head == 'point2vec' else head}_{c}_{ids[0]:04d}"
                    b = historical(old, key)
                    r.check_ids(b, ids, labels, key)
                    prev[ids] = r.checked_logits(b, head, len(ids), key)
                p = current.argmax(2)
                hist = prev.argmax(2)
                assert np.array_equal(hist[:, 2], baseline[hidx, ci])
                pm, t0 = r.probabilities_and_terminal(current)
                assert np.array_equal(p[:, 2], t0)
                if head == "dgcnn" and c in ("impulse", "rotation", "gaussian", "lidar"):
                    for ident in pilot_ids:
                        raw_pred, frame_pred, cf_pred = map(int, hist[ident])
                        pilot.append(
                            dict(
                                condition=c,
                                id=int(ident),
                                label=int(labels[ident]),
                                raw=raw_pred,
                                frame=frame_pred,
                                cf=cf_pred,
                                pm=int(pm[ident]),
                            )
                        )
                ok = np.column_stack(
                    (
                        hist == labels[:, None],
                        p == labels[:, None],
                        pm == labels,
                        (p == labels[:, None]).any(1),
                    )
                )
                if pose:
                    records = [pose_index[c, i] for i in range(r.N)]
                    assert np.array_equal([int(v["label"]) for v in records], labels)
                    accepted = np.array([v["reason"] == "accepted" for v in records])
                    assert np.array_equal(accepted, [float(v["angle_deg"]) > 0 for v in records])
                    for status, mask in [("accepted", accepted), ("rejected", ~accepted)]:
                        correct = ok[mask]
                        conditional.append(
                            dict(
                                head=head,
                                condition=c,
                                pose=status,
                                n=int(mask.sum()),
                                cf=int(correct[:, 2].sum()),
                                pm=int(correct[:, 6].sum()),
                                cf_only=int((correct[:, 2] & ~correct[:, 6]).sum()),
                                pm_only=int((correct[:, 6] & ~correct[:, 2]).sum()),
                            )
                        )
                rows.append(ok)
                counted.append(
                    dict(
                        dataset="scan",
                        head=head,
                        condition=c,
                        n=r.N,
                        **dict(zip(FIELDS, map(int, ok.sum(0)))),
                    )
                )
                data, _ = r.checked_object(z.read, "store/smoke_" + c + ".npz")
                with np.load(io.BytesIO(data), allow_pickle=False) as g:
                    ids = g["ids"]
                    assert np.array_equal(labels[ids], g["labels"]) and np.array_equal(ids, [0, 1, 2, 3])
                    active = g["angle_deg"] > 0
                    assert np.array_equal(active, g["reason"] == "accepted")
                    if head == r.HEADS[0]:
                        smoke_pose[c] = dict(
                            ids=ids.tolist(), accepted=active.tolist(), reason=g["reason"].tolist()
                        )
                    for idx, use in zip(ids, active):
                        examples.append(
                            dict(
                                head=head,
                                condition=c,
                                id=int(idx),
                                accepted=bool(use),
                                cf=int(ok[idx, 2]),
                                pm=int(ok[idx, 6]),
                                frame=int(ok[idx, 1]),
                            )
                        )
            mat = np.stack(rows)
            hcf = mat[:, :, 2]
            raw, pm = mat[:, :, 0], mat[:, :, 6]
            source_transitions[head] = dict(
                n=int(raw.size), raw_correct=int(raw.sum()),
                cf_fixes=int((~raw & hcf).sum()), pm_fixes=int((~raw & pm).sum()),
                both_fix=int((~raw & hcf & pm).sum()),
                cf_breaks=int((raw & ~hcf).sum()), pm_breaks=int((raw & ~pm).sum()),
                both_break=int((raw & ~hcf & ~pm).sum()),
            )
            anyprobe = mat[:, :, 7]
            paired[head] = dict(
                cf_correct_all_late_wrong=int((hcf & ~anyprobe).sum()),
                cf_wrong_any_late_correct=int((~hcf & anyprobe).sum()),
            )
            for label in range(15):
                x = mat[:, labels == label].reshape(-1, len(FIELDS))
                classes.append(
                    dict(head=head, label=label, n=len(x), **dict(zip(FIELDS, map(int, x.sum(0)))))
                )
    mn = csv_rows(root / "cloudfixer_surface_four_20261128/per_corruption.csv")
    comparisons = csv_rows(root / "cloudfixer_multibackbone_20261122/a100_per_corruption.csv")
    for head in THREE:
        for c in r.CORRUPTIONS:
            rows = [row for row in mn if row["model"] == head and row["group"] == c]
            assert len(rows) == 1
            d = rows[0]
            hist = {
                row["method"]: int(row["n_correct"])
                for row in comparisons
                if row["backbone"] == head and row["corruption"] == c
            }
            assert int(d["n"]) == 2468 and int(d["cf_correct"]) == hist["cloudfixer_plain"]
            counted.append(
                dict(
                    dataset="modelnet",
                    head=head,
                    condition=c,
                    n=2468,
                    raw=hist["source_raw"],
                    frame=hist["source_cf_frame"],
                    cf=hist["cloudfixer_plain"],
                    t0=int(d["terminal_correct"]),
                    pm=int(d["pm_correct"]),
                    pca_accepted=int(d["accepted"]),
                )
            )
    published = csv_rows(root / "scan_t50_five_20261201/per_corruption.csv")
    for row in counted:
        if row["dataset"] == "scan":
            ref = next(
                u
                for u in published
                if u["backbone"] == row["head"]
                and u["corruption"] == row["condition"]
                and u["method"].endswith("_pm")
            )
            assert row["pm"] == int(ref["n_correct"]) and row["cf"] == int(ref["cf_correct"])
    assert len(pilot) == 128
    return dict(
        pose_conditioned=conditional,
        pilot_dgcnn=pilot,
        counts=counted,
        by_class=classes,
        paired=paired,
        source_transitions=source_transitions,
        smoke_pose=smoke_pose,
        smoke_outcomes=examples,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("t50", "plain", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--pose", type=Path)
    a = p.parse_args()
    result = analyze(a.t50, a.plain, a.pose)
    a.output.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    print(
        "Verified",
        len(result["counts"]),
        "model/condition rows,",
        len(result["by_class"]),
        "Scan head/class rows.",
    )
