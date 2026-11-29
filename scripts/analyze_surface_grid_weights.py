"""Tune three archived probability weights and validate the locked choice on separate objects."""

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from scripts.analyze_cloudfixer_surface_four import file_sha
from scripts.analyze_surface_grid import digest, evaluate, save_json, save_table

ARCHIVE_SHA = "bf77bc366e00e3aa0b6ec03cfaa9f3f49b0d577653507368e5bf57276e822968"
BASELINE = (1, 1, 1)


def holdout_ids(grid, old_panel):
    exclude = set(
        grid["dev_ids"] + grid["validation_ids"] + old_panel["ids"] + old_panel["excluded"] + [321, 1146]
    )
    pool = sorted(
        set(range(2468)) - exclude,
        key=lambda i: digest(f"surface-grid-weights-holdout-20261129:{i}".encode()),
    )
    return sorted(pool[:128])


def weight_grid():
    options = [(a, b, 10 - a - b) for a in range(11) for b in range(11 - a)]
    return [BASELINE] + sorted(options, key=lambda w: (sum((3 * x - 10) ** 2 for x in w), w))


def load_panel(archive, heads, conditions, ids):
    blocks = sorted({i // 32 * 32 for i in ids})
    panels, labels = [], []
    for condition in conditions:
        rows, truth, seen = [], [], []
        for start in blocks:
            name = f"blocks/{condition}/{start:04d}-{min(start + 32, 2468):04d}.npz"
            raw = archive.read(name)
            if digest(raw) != archive.read(name + ".sha256").decode().strip():
                raise ValueError(f"Invalid source block {name}")
            with np.load(io.BytesIO(raw), allow_pickle=False) as block:
                original = block["ids"]
                use = np.isin(original, ids)
                seen.extend(original[use].tolist())
                truth.extend(block["labels"][use].tolist())
                logits = np.stack([block[h + "_logits"][use] for h in heads], axis=1).astype(np.float64)
                if logits.shape[1:] != (4, 3, 40) or not np.isfinite(logits).all():
                    raise ValueError("Invalid archived logits")
                probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
                probabilities /= probabilities.sum(axis=-1, keepdims=True)
                archived = np.stack([block[h + "_pm"][use] for h in heads], axis=1)
                if not np.array_equal(probabilities.mean(axis=-2).argmax(-1), archived):
                    raise ValueError("Archived baseline PM disagrees")
                rows.append(probabilities)
        if seen != ids or (labels and truth != labels):
            raise ValueError("Unpaired labels or original IDs")
        labels = truth
        panels.append(np.concatenate(rows))
    return np.stack(panels), np.asarray(labels)


def correct(probability, labels, weights):
    scores = sum(w * probability[..., i, :] for i, w in enumerate(weights) if w)
    return (scores.argmax(-1) == labels[None, :, None]).astype(np.int8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if file_sha(args.archive) != ARCHIVE_SHA:
        raise ValueError("Unexpected four-head archive")
    raw = args.grid.read_bytes()
    grid = json.loads(raw)
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as archive:
        probability, labels = load_panel(archive, grid["models"], grid["corruptions"], grid["dev_ids"])
        options = weight_grid()
        counts = {w: int(correct(probability, labels, w).sum()) for w in options}
        ranking = sorted(options, key=lambda w: -counts[w])  # stable, registered tie order
        best = ranking[0]
        rows = [
            dict(
                rank=i + 1,
                t20=w[0] / sum(w),
                t10=w[1] / sum(w),
                t0=w[2] / sum(w),
                correct=counts[w],
                total=probability.shape[0] * len(labels) * 4,
            )
            for i, w in enumerate(ranking)
        ]
        save_table(args.out / "weight_ranking.csv", rows)
        old_panel = json.loads((args.grid.parent / "cloudfixer_surface512.json").read_bytes())
        ids = holdout_ids(grid, old_panel)
        lock = save_json(
            args.out / "weight_selection.json",
            dict(
                weights=best,
                integer_weights_order=["t20", "t10", "t0"],
                manifest_sha256=digest(raw),
                source_sha256=ARCHIVE_SHA,
                selection_correct=counts[best],
                baseline_correct=counts[BASELINE],
                total=rows[0]["total"],
                weights_tested=len(counts),
                tied_best=sum(v == counts[best] for v in counts.values()),
                holdout_ids=ids,
            ),
        )
        holdout, labels = load_panel(archive, grid["models"], grid["validation_corruptions"], ids)
    equality = correct(holdout, labels, BASELINE)[None]
    chosen = correct(holdout, labels, best)[None]
    config = dict(grid, validation_seeds=[0])
    winner = dict(id="fixed_t50", readout="/".join(map(str, best)))
    result = evaluate(
        config,
        {"winner": winner},
        {("baseline", "late3"): equality, (winner["id"], winner["readout"]): chosen},
    )
    result.update(selection_sha256=digest(lock), models=grid["models"], n_objects=len(ids), seed=0)
    save_json(args.out / "weight_validation.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "per_corruption"}, indent=2))


if __name__ == "__main__":
    main()
