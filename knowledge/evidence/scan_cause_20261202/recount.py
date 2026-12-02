"""Recount the three diagnostic panels; cluster repeated predictions by original object."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PRIOR = HERE.parent / "scan_gap_20261202"
NAMES = ("modelnet40", "modelnet", "shapenet", "scannet")
CONDITIONS = ("impulse", "rotation", "gaussian", "lidar")


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def ci(draws):
    return np.quantile(draws, [0.025, 0.975]).tolist()


def history():
    old = json.loads(
        (HERE.parent / "fulltest_n5_proximal_n8_20261112/complete_results_20261114.json").read_text()
    )
    current = json.loads((PRIOR / "archive_counts.json").read_text())["counts"]
    out = {}
    common = ("dgcnn", "curvenet", "pointnext")
    for dom, full in (("scan", "scanobjectnn_c"), ("modelnet", "modelnet40_c")):
        group = [r for r in current if r["dataset"] == dom and r["head"] in common]
        previous = [r for r in old["overall"] if r["dataset"] == full and r["backbone"] in common]
        n = sum(r["n"] for r in group)
        assert n == sum(r["n_examples"] for r in previous)
        scores = {k: 100 * sum(r[k] for r in group) / n for k in ("raw", "pm", "cf")}
        for key, k in (("lion", "proximal_n8_pm_correct"), ("lion_n5", "terminal_n5_correct")):
            scores[key] = 100 * sum(r[k] for r in previous) / n
        out[dom] = scores
    return out


def clean():
    summary = {}
    samples = np.random.default_rng(20261202).integers(16, size=(10000, 8, 16))
    reference = rows(HERE / "clean_modelnet40.csv")
    for name in NAMES:
        data = rows(HERE / f"clean_{name}.csv")
        assert len(data) == len(reference) == 768
        assert all(
            all(a[k] == b[k] for k in ("dataset", "id", "class", "pair", "t", "noisy_cd"))
            for a, b in zip(reference, data)
        )
        summary[name] = {}
        for t in (80, 50, 20):
            means = {}
            errors = {}
            ratio = {}
            for d in ("scan", "modelnet"):
                subset = [r for r in data if int(r["t"]) == t and r["dataset"] == d]
                assert len(subset) == 128 and [int(v["pair"]) for v in subset] == list(range(128))
                errors[d] = np.array([float(v["mse"]) for v in subset]).reshape(8, 16)
                means[d] = float(errors[d].mean())
                ratio[d] = sum(float(v["cd"]) for v in subset) / sum(
                    float(v["noisy_cd"]) for v in subset
                )
            diff = errors["scan"] - errors["modelnet"]
            draws = diff[np.arange(8)[None, :, None], samples].mean((1, 2))
            summary[name][t] = dict(
                mse=means,
                difference=float(diff.mean()),
                interval=ci(draws),
                classes_with_larger_scan_error=int((diff.mean(1) > 0).sum()),
                chamfer_ratio=ratio,
            )
    return summary


def classification():
    reference = rows(PRIOR / "matched_noise.csv")
    truth = {}
    outcomes = {}
    for arm in ("raw", "cf", "t50", *NAMES):
        subset = (
            [r for r in reference if r["arm"] == arm]
            if arm in ("raw", "cf", "t50")
            else rows(HERE / f"classes_{arm}.csv")
        )
        current = {(v["condition"], int(v["id"])): int(v["label"]) for v in subset}
        if truth:
            assert current == truth
        truth = current
        outcomes[arm] = np.array(
            [
                [
                    int(v["pred"]) == int(v["label"])
                    for v in sorted(
                        (r for r in subset if r["condition"] == c), key=lambda r: int(r["id"])
                    )
                ]
                for c in CONDITIONS
            ],
            int,
        )
        assert outcomes[arm].shape == (4, 32)
    np.testing.assert_array_equal(outcomes["modelnet40"], outcomes["t50"])
    draws = np.random.default_rng(20261202).integers(32, size=(10000, 32))
    ret = {}
    for arm, ok in outcomes.items():
        diff = ok - outcomes["modelnet40"]
        ret[arm] = dict(
            n=128,
            total=int(ok.sum()),
            correct=dict(zip(CONDITIONS, map(int, ok.sum(1)))),
            gain=int((diff > 0).sum()),
            loss=int((diff < 0).sum()),
            paired_diff_points=float(100 * diff.mean()),
            paired_interval=ci(100 * diff.mean(0)[draws].mean(1)),
        )
    return ret


def background():
    clean = rows(HERE / "foreground.csv")
    acc = {
        k: np.array([r[k] == r["label"] for r in clean], int)
        for k in ("archive_raw", "local_raw", "foreground", "random_same_n")
    }
    draws = np.random.default_rng(20261202).integers(581, size=(10000, 581))
    diffs = {}
    for ctrl in ("local_raw", "random_same_n"):
        d = acc["foreground"] - acc[ctrl]
        diffs[ctrl] = dict(
            points=100 * d.mean(),
            interval=ci(100 * d[draws].mean(1)),
            gain=int((d > 0).sum()),
            loss=int((d < 0).sum()),
        )
    archive = rows(HERE / "background_archive.csv")
    association = {}
    for head in sorted({r["head"] for r in archive}):
        block = [r for r in archive if r["head"] == head]
        assert len(block) == 581 and [int(r["id"]) for r in block] == list(range(581))
        x = np.array([float(r["bg_fraction"]) for r in block])
        y = np.array([(int(r["t50_correct"]) - int(r["cf_correct"])) / 15 for r in block])
        label = np.array([r["label"] for r in block])
        rng = np.random.default_rng(20261202)
        numerator = np.zeros(10000)
        denom = np.zeros(10000)
        num = den = 0
        for cls in np.unique(label):
            a, b = x[label == cls], y[label == cls]
            ii = rng.integers(len(a), size=(10000, len(a)))
            u = a[ii] - a[ii].mean(1, keepdims=True)
            v = b[ii] - b[ii].mean(1, keepdims=True)
            numerator += (u * v).sum(1)
            denom += (u * u).sum(1)
            num += ((a - a.mean()) * (b - b.mean())).sum()
            den += ((a - a.mean()) ** 2).sum()
        association[head] = dict(
            points_per_10pp_background=10 * num / den, interval=ci(10 * numerator / denom)
        )
    return dict(
        correct={k: int(v.sum()) for k, v in acc.items()},
        parity=sum(r["archive_raw"] == r["local_raw"] for r in clean),
        differences=diffs,
        association=association,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                shared_history=history(),
                prior=clean(),
                classifications=classification(),
                background=background(),
            ),
            indent=2,
        )
    )
