"""Recount the alternative references, metric weights and paired coordinate controls."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ARMS = ("raw", "frame", "cf", "pm", "t0")


def aggregate(rows, class_balanced=False):
    weights = np.array([row["n"] for row in rows])
    out = {}
    for arm in ARMS:
        correct = np.array([row[arm] for row in rows])
        out[arm] = 100 * (
            np.mean(correct / weights) if class_balanced else correct.sum() / weights.sum()
        )
    for ref in ("raw", "frame"):
        out["cf_minus_" + ref] = out["cf"] - out[ref]
        out["pm_minus_" + ref] = out["pm"] - out[ref]
    out["cf_minus_pm"] = out["cf"] - out["pm"]
    assert np.isclose(out["cf_minus_pm"], out["cf_minus_raw"] - out["pm_minus_raw"])
    assert np.isclose(out["cf_minus_pm"], out["cf_minus_frame"] - out["pm_minus_frame"])
    return out


def panel(which):
    with (HERE / which).open() as f:
        rows = list(csv.DictReader(f))
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    ids = sorted({int(r["id"]) for r in rows})
    lookup = {(r["condition"], int(r["id"])): r for r in rows}
    assert len(rows) == len(conditions) * len(ids) == len(lookup)
    ok = {}
    for arm in ("cf_unit", "cf_restored", "t50_unit", "t50_restored"):
        ok[arm] = np.array(
            [[int(lookup[c, i][arm] == lookup[c, i]["label"]) for i in ids] for c in conditions]
        )
    changes = {}
    unit = ok["cf_unit"] - ok["t50_unit"]
    restored = ok["cf_restored"] - ok["t50_restored"]
    draws = np.random.default_rng(20261202).integers(len(ids), size=(10000, len(ids)))
    for name, block in [
        ("unit_cf_minus_t50", unit),
        ("restored_cf_minus_t50", restored),
        ("gap_change", restored - unit),
    ]:
        item = dict(points=float(100 * block.mean()), net_correct=int(block.sum()))
        if len(ids) == 32:
            item["object_bootstrap_95pp"] = np.quantile(
                100 * block.mean(0)[draws].mean(1), [0.025, 0.975]
            ).tolist()
        changes[name] = item
    parity = {}
    if "native_cf" in rows[0]:
        parity = {a: sum(r["native_" + a] == r[a + "_unit"] for r in rows) for a in ("cf", "t50")}
    return dict(
        n=len(rows),
        objects=len(ids),
        correct={k: int(a.sum()) for k, a in ok.items()},
        conditions={c: {k: int(a[j].sum()) for k, a in ok.items()} for j, c in enumerate(conditions)},
        changes=changes,
        unit_prediction_parity=parity,
    )


if __name__ == "__main__":
    j = json.loads((HERE.parent / "scan_gap_20261202/archive_counts.json").read_text())
    scan = [r for r in j["counts"] if r["dataset"] == "scan"]
    three = {"dgcnn", "curvenet", "pointnext"}
    assert len(scan) == 75 and {r["n"] for r in scan} == {581}
    out = dict(
        scan_all=aggregate(scan),
        scan_macro_recall=aggregate(j["by_class"], True),
        by_domain_shared={
            d: aggregate([r for r in j["counts"] if r["dataset"] == d and r["head"] in three])
            for d in ("scan", "modelnet")
        },
        by_head={
            h: aggregate([r for r in scan if r["head"] == h]) for h in sorted({r["head"] for r in scan})
        },
        held_panel=panel("paired_frames.csv"),
        native_smoke=panel("native_smoke.csv"),
    )
    print(json.dumps(out, indent=2, allow_nan=False))
