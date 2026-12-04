"""Paired object bootstrap and the fixed, symmetric 1:1 observation readout."""
import argparse
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scan_gap_20261202"))
from archive_probe import T50_SHA, historical, r

READOUTS = ("source", "cf", "pm", "source_cf", "source_pm")


def interval(d):
    # d has one equally weighted, paired accuracy difference per original object.
    indices = np.random.default_rng(20261204).integers(len(d), size=(10000, len(d)))
    lo, hi = np.quantile(d[indices].mean(1) * 100, [0.025, 0.975])
    return dict(pp=round(float(d.mean() * 100), 3), lo=round(float(lo), 3), hi=round(float(hi), 3))


def softmax(x):
    x = x.astype(np.float64)
    exp = np.exp(x - x.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True)


def merge_readouts(args):
    assert r.file_sha(args.plain) == r.CF_ARCHIVE_SHA and r.file_sha(args.t50) == T50_SHA
    correct = {name: np.empty((5, 15, 581), dtype=bool) for name in READOUTS}
    with ZipFile(args.t50) as prod, ZipFile(args.plain) as old:
        labels = r.labels_from(prod.read("label.npy"))
        frozen = prod.read(r.CF_PRED)
        assert r.sha(frozen) == r.CF_PRED_SHA
        cf_ref = np.frombuffer(frozen, dtype=np.uint8).reshape(5, 15, 581)
        for hi, head in enumerate(r.HEADS):
            for ci, kind in enumerate(r.CORRUPTIONS):
                original = np.empty((581, 3, 15), np.float32)
                current = np.empty_like(original)
                for ids in r.blocks(4):
                    b = historical(old, f"{'geo' if head == 'point2vec' else head}_{kind}_{ids[0]:04d}")
                    r.check_ids(b, ids, labels, kind)
                    original[ids] = r.checked_logits(b, head, len(ids), kind)
                for ids in r.blocks(r.BLOCK):
                    blob, _ = r.checked_object(prod.read, f"store/{head}_{kind}_{ids[0]:04d}.npz")
                    with np.load(io.BytesIO(blob)) as b:
                        r.check_ids(b, ids, labels, kind)
                        assert str(b["head"]) == head and str(b["condition"]) == kind
                        assert b["probe_indices"].tolist() == [20, 10, 0]
                        current[ids] = r.checked_logits(b, "logits", len(ids), kind)
                source, cf = softmax(original[:, 1]), softmax(original[:, 2])
                pm = softmax(current).mean(1)
                np.testing.assert_array_equal(cf.argmax(1), cf_ref[hi, ci])
                np.testing.assert_array_equal(pm.argmax(1), r.probabilities_and_terminal(current)[0])
                for name, probs in zip(READOUTS, (source, cf, pm, (source + cf) / 2, (source + pm) / 2)):
                    correct[name][hi, ci] = probs.argmax(1) == labels
    assert correct["cf"].sum() == 21830 and correct["pm"].sum() == 18677
    pairs = (("source_pm", "pm"), ("source_cf", "cf"), ("pm", "cf"),
             ("source_pm", "cf"), ("source_pm", "source_cf"))
    groups = []
    for hi, head in enumerate((*r.HEADS, "all")):
        data = {k: v[hi:hi+1] if hi < 5 else v for k, v in correct.items()}
        groups.append(dict(head=head, n=data["pm"].size, counts={k: int(v.sum()) for k, v in data.items()},
                           differences={a + "_minus_" + b: interval((data[a].astype(int) - data[b]).mean((0, 1)))
                                        for a, b in pairs}))
    per = [dict(head=h, condition=c, **{k: int(v[i, j].sum()) for k, v in correct.items()})
           for i, h in enumerate(r.HEADS) for j, c in enumerate(r.CORRUPTIONS)]
    (args.out / "readout_cells.csv").write_bytes(r.csv_bytes(per))
    return groups


def probe_summary(args):
    with (args.out / "axis.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (args.out / "direct.csv").open() as f:
        rows.extend(csv.DictReader(f))
    ids = sorted({int(row["id"]) for row in rows})
    old_ids = np.random.default_rng(20261202).choice(581, 32, replace=False)
    expected = np.random.default_rng(20261204).choice(np.setdiff1d(np.arange(581), old_ids), 32, replace=False)
    assert ids == sorted(expected) and len(rows) == 3 * 15 * 32
    lookup = {(s["condition"], int(s["id"]), s["axis"]): s for s in rows}
    assert len(lookup) == len(rows)
    labels = np.array([int(lookup[r.CORRUPTIONS[0], i, "author"]["label"]) for i in ids])
    assert set(labels) == set(range(15))
    fields = ("raw", "frame", "cf", "a100_pm", "t80", "t50_pre", "t20", "t10", "t0", "pm")
    ok, accepted = {}, {}
    for axis in ("author", "native", "direct"):
        accepted[axis] = 0
        by_field = {k: [] for k in fields}
        for kind in r.CORRUPTIONS:
            group = [lookup[kind, i, axis] for i in ids]
            assert [int(s["label"]) for s in group] == labels.tolist()
            accepted[axis] += sum(int(s["pose_accepted"]) for s in group)
            for k in fields:
                by_field[k].append(np.array([int(s[k]) for s in group]) == labels)
        ok[axis] = {k: np.stack(v) for k, v in by_field.items()}
    cells = [dict(axis=axis, condition=kind, **{k: int(v[j].sum()) for k, v in data.items()})
             for axis, data in ok.items() for j, kind in enumerate(r.CORRUPTIONS)]
    (args.out / "probe_cells.csv").write_bytes(r.csv_bytes(cells))
    for k in fields[:4]:
        for axis in ("native", "direct"):
            np.testing.assert_array_equal(ok["author"][k], ok[axis][k])
    pairs = (("native", "pm", "author", "pm"), ("native", "pm", "author", "cf"),
             ("author", "pm", "author", "cf"), ("author", "t80", "author", "frame"),
             ("author", "pm", "author", "t80"), ("native", "pm", "native", "t80"),
             ("author", "pm", "author", "a100_pm"), ("direct", "pm", "native", "pm"),
             ("direct", "pm", "author", "pm"))
    return dict(n=480, ids=ids, accepted=accepted,
                counts={a: {k: int(v.sum()) for k, v in data.items()} for a, data in ok.items()},
                differences={f"{a}_{k}_minus_{b}_{m}": interval((ok[a][k].astype(int) - ok[b][m]).mean(0))
                             for a, k, b, m in pairs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("readout", "probe"))
    parser.add_argument("--plain", type=Path)
    parser.add_argument("--t50", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = (merge_readouts if args.phase == "readout" else probe_summary)(args)
    (args.out / (args.phase + "_summary.json")).write_text(json.dumps(result, indent=2) + "\n")
