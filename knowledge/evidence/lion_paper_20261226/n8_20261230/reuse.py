"""Recount old Point-MAE decisions at their original IDs, before matching new N8 outputs."""
import csv
import sys
from pathlib import Path

import numpy as np

from knowledge.evidence.lion_paper_20261226.n8_20261230.prepare import (
    MN, SC, CORRUPTIONS, labels,
)
from knowledge.evidence.lion_paper_20261226.n8_20261230.pack import REG
from scripts.recount_lion_paper import november


def reuse(root, source):
    y, states = {}, {}
    grids, n5 = november(source, ([], [], []), y, states)
    with (Path(__file__).parent.parent / "uniform.csv").open() as f:
        locked = {(r["dataset"], r["group"]): r for r in csv.DictReader(f)
                  if r["head"] == "pointmae"}
    raw = {}
    for ds in (MN, SC):
        assert states[ds, "pointmae"] == REG["panel"][ds]["states"]
        np.testing.assert_array_equal(labels(root, ds), y[ds])
        raw[ds + "_y"] = y[ds]
        counts = []
        for c in CORRUPTIONS:
            arr = grids[ds, "pointmae"][c]
            m = np.stack([n5[ds, "pointmae", c], arr[:, -3], arr[:, -2]], axis=-1)
            assert m.dtype == bool and m.shape == (len(y[ds]), 3)
            row = locked[ds, c]
            hits = [int(row[k]) for k in ("n5", "prox8", "pm8")]
            assert m.sum(0).tolist() == hits
            counts.append(hits)
            raw[ds + "_" + c] = m
        totals = np.sum(counts, axis=0).tolist()
        assert totals == [int(locked[ds, "all15"][k]) for k in ("n5", "prox8", "pm8")]
        print(ds, len(counts), len(y[ds])*15, totals)
    with (root / "reuse.npz").open("xb") as f:
        np.savez_compressed(f, **raw)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    reuse(*map(Path, sys.argv[1:]))
