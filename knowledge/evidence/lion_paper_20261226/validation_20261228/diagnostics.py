"""Descriptive follow-up. Keep the original all-corruption tests and margins unchanged."""

import csv
import sys
from pathlib import Path

import numpy as np
from score import KINDS, REG, SCORES, block, compare, pm, read, workers, write


def percentiles(delta):
    # The sum of 128 iid draws from the empirical integer net-count distribution.
    net = delta.sum(axis=(0, 1))
    n = len(net)
    freq = np.bincount(net - net.min()) / n
    p = np.array([1.0])
    for _ in range(n):
        p = np.convolve(p, freq)
    values = (np.arange(len(p)) + n * net.min()) * (100 / delta.size)
    assert np.isclose(p.sum(), 1) and np.isclose(p @ values, delta.mean() * 100)
    return values[np.searchsorted(np.cumsum(p), [0.025, 0.975])]


def inspect(folder, raw, dest):
    streams, _ = workers(raw)
    parts, margin = [], []
    for ds, spec in REG["panel"].items():
        y = np.array(read(folder / (ds + ".json"))["labels"])
        grid = {k: np.empty((3, 15, 128), bool) for k in [*SCORES.values(), "src"]}
        for i, c in enumerate(KINDS[1:]):
            for card in (0, 1):
                ix = np.arange(128).reshape(8, 16)[card::2].ravel()
                for seed in range(3):
                    with block(streams, card, ds, c, "paired", seed) as z:
                        np.testing.assert_array_equal(
                            z["ids"].ravel(), np.array(spec["ids"])[ix]
                        )
                        grid["src"][seed, i, ix] = z["src"].argmax(-1).ravel() == y[ix]
                        for arm, name in SCORES.items():
                            logits = z[arm].reshape(64, 7, -1)
                            choice = (
                                logits[:, 3].argmax(1)
                                if name == "N5"
                                else pm(logits[:, :4])
                            )
                            grid[name][seed, i, ix] = choice == y[ix]
        with (dest / "effects.csv").open() as f:
            rows = {
                r["reference"]: r
                for r in csv.DictReader(f)
                if r["dataset"] == ds
                and r["method"] == "P8_PM"
                and r["group"] == "all15"
            }
        for name, ref in [
            ("N5", "N5_end"),
            ("G8", "G8_PM"),
            ("F8", "F8_PM"),
            ("U8", "U8_PM"),
            ("src", "src"),
        ]:
            d = grid["P8"].astype(int) - grid[name]
            assert abs(float(rows[ref]["delta_pp"]) - 100 * d.mean()) < 1e-6
            lo, hi = percentiles(d)
            margin.append({"dataset": ds, "reference": ref, "lo": lo, "hi": hi})
            assert tuple(KINDS[1:6]) == (
                "uniform",
                "gaussian",
                "background",
                "impulse",
                "upsampling",
            )
            for label, sl in [
                ("first5", slice(5)),
                ("other10", slice(5, None)),
                ("occlusion_lidar", slice(-2, None)),
            ]:
                x = grid["P8"][:, sl].reshape(-1, 128)
                b = grid[name][:, sl].reshape(-1, 128)
                parts.append(
                    dict(
                        dataset=ds,
                        part=label,
                        reference=ref,
                        n=x.size,
                        net=x.sum() - b.sum(),
                        **compare(x, b),
                    )
                )
    write(dest / "groups.csv", parts)
    write(dest / "sensitivity.csv", margin)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    inspect(*map(Path, sys.argv[1:]))
