"""Recount the two local probes with paired, object-level bootstrap intervals."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def rows(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def clean_summary():
    clean = rows("clean_pairs.csv")
    groups = {(int(r["t"]), r["dataset"], int(r["pair"])): r for r in clean}
    assert len(clean) == len(groups) == 768
    sample = np.random.default_rng(20261202).integers(16, size=(20000, 8, 16))
    summary = {}
    for step in (80, 50, 20):
        domain = {d: [groups[step, d, i] for i in range(128)] for d in ("modelnet", "scan")}
        a, b = domain.values()
        assert all((x["class"], x["noise_mse"]) == (y["class"], y["noise_mse"]) for x, y in zip(a, b))
        classes = [a[i]["class"] for i in range(0, 128, 16)]
        assert len(set(classes)) == 8 and all(r["class"] == classes[i // 16] for i, r in enumerate(a))
        error = {d: np.array([float(r["pred_mse"]) for r in v]) for d, v in domain.items()}
        diff = (error["scan"] - error["modelnet"]).reshape(8, 16)
        draws = diff[np.arange(8)[None, :, None], sample].mean(axis=(1, 2))
        summary[step] = dict(
            mse={d: float(z.mean()) for d, z in error.items()},
            difference=float(diff.mean()),
            interval=interval(draws),
            per_class_difference=dict(zip(classes, diff.mean(1))),
            residual_chamfer_ratio={
                d: sum(float(r["pred_cd"]) for r in v) / sum(float(r["noisy_cd"]) for r in v)
                for d, v in domain.items()
            },
        )
    return summary


def panel_summary():
    matched = rows("matched_noise.csv")
    arms = sorted({r["arm"] for r in matched})
    conditions = ["impulse", "rotation", "gaussian", "lidar"]
    ids = sorted({int(r["id"]) for r in matched})
    cells = {(r["arm"], r["condition"], int(r["id"])): r for r in matched}
    assert (len(matched), len(cells), len(arms), len(ids)) == (1024, 1024, 8, 32)
    correct = {
        arm: np.array(
            [[cells[arm, c, i]["label"] == cells[arm, c, i]["pred"] for i in ids] for c in conditions],
            int,
        )
        for arm in arms
    }
    historical = json.loads((ROOT / "archive_counts.json").read_text())["pilot_dgcnn"]
    agreement = {}
    for arm, original in [("raw", "raw"), ("frame", "frame"), ("cf", "cf"), ("t50", "pm")]:
        agreement[arm] = sum(
            int(cells[arm, r["condition"], r["id"]]["pred"]) == r[original] for r in historical
        )
    assert len(historical) == 128
    diffs = {}
    draw = np.random.default_rng(20261202).integers(32, size=(20000, 32))
    for arm, control in [
        ("t50", "no_pose"),
        ("zero_noise_no_pose", "no_pose"),
        ("scale_restore", "t50"),
        ("t50", "cf"),
    ]:
        diff = correct[arm] - correct[control]
        diffs[arm + " minus " + control] = dict(
            net=int(diff.sum()),
            gain=int((diff > 0).sum()),
            loss=int((diff < 0).sum()),
            points=100 * diff.mean(),
            interval=interval(100 * diff.mean(0)[draw].mean(1)),
        )
    return dict(
        conditions=conditions,
        n_per_condition=32,
        correct={a: v.sum(1).tolist() for a, v in correct.items()},
        accepted=[sum(int(cells["t50", c, i]["accepted"]) for i in ids) for c in conditions],
        agreement_with_a100=agreement,
        paired=diffs,
    )


if __name__ == "__main__":
    print(json.dumps(dict(prior=clean_summary(), panel=panel_summary()), ensure_ascii=False, indent=2))
