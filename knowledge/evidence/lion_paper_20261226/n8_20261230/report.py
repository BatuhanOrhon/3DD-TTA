"""Compare frozen decisions on the same object and corruption. No model access."""
import csv
import sys
from pathlib import Path

import numpy as np

from knowledge.evidence.lion_paper_20261226.n8_20261230.pack import PARTS, SIZES, read
from knowledge.evidence.lion_paper_20261226.n8_20261230.prepare import (
    CORRUPTIONS, MN, SC, SH, labels,
)
from scripts.recount_lion_paper import compare, write

DATASETS = [SC, SH, MN]
METHODS = ["N8_end", "P8_end", "P8_PM"]
CONTRASTS = [("P8_PM", "N8_end"), ("P8_end", "N8_end"), ("P8_PM", "P8_end")]


def per_type(ds, c, ok):
    n = len(ok["P8_PM"])
    row = dict(dataset=ds, condition=c, n=n)
    for method in METHODS:
        row[method+"_correct"] = ok[method].sum()
        row[method+"_pct"] = 100 * ok[method].mean()
    for a, b in CONTRASTS:
        row[a+"-"+b+"_pp"] = 100 * (ok[a].sum()-ok[b].sum()) / n
    benefit = ok["P8_PM"] & ~ok["N8_end"]
    cost = ~ok["P8_PM"] & ok["N8_end"]
    row.update(repair=benefit.sum(), harm=cost.sum())
    return row


def report(root, out):
    global_rows, details, effects = [], [], []
    scores = {ds:{} for ds in DATASETS}
    with np.load(root / "reuse.npz", allow_pickle=False) as old:
        for part, study in PARTS.items():
            data = root / part / "analysis1"
            assert read(data / "report.json")["decisions"] == sum(SIZES[d]*len(k) for d,k in study.items())
            with np.load(data / "predictions.npz", allow_pickle=False) as pred:
                assert set(pred.files) == {ds+"_"+c for ds, kinds in study.items() for c in kinds}
                for ds, kinds in study.items():
                    y = labels(root, ds)
                    if ds != SH:
                        np.testing.assert_array_equal(old[ds+"_y"], y)
                    for c in kinds:
                        assert c not in scores[ds]
                        key = ds+"_"+c
                        hit = pred[key] == y[:,None]
                        ok = dict(N8_end=hit[:,0])
                        if ds == SH:
                            ok.update(P8_end=hit[:,1], P8_PM=hit[:,2])
                        else:
                            ok.update(N5_end=old[key][:,0], P8_end=old[key][:,1], P8_PM=old[key][:,2])
                        scores[ds][c] = ok
    for ds in DATASETS:
        assert set(scores[ds]) == set(CORRUPTIONS)
        for c in CORRUPTIONS:
            details.append(per_type(ds, c, scores[ds][c]))
        ok = {m: np.stack([scores[ds][c][m] for c in CORRUPTIONS]) for m in scores[ds][c]}
        global_rows.append(per_type(ds, "all15", {m:v.ravel() for m,v in ok.items()}))
        contrasts = CONTRASTS + ([("N8_end", "N5_end")] if ds != SH else [])
        for a,b in contrasts:
            metrics = compare(ok[a], ok[b])
            d = ok[a].sum(1)-ok[b].sum(1)
            assert d.sum() == metrics["repair"]-metrics["harm"]
            effects.append(dict(dataset=ds, method=a, reference=b, n=ok[a].size,
                                acc_pct=100*ok[a].mean(), ref_pct=100*ok[b].mean(),
                                **metrics, wins=(d>0).sum(), ties=(d==0).sum(), losses=(d<0).sum()))
    assert len(details)==45 and sum(r["n"] for r in details)==199650
    assert sum(r["n"] for r in details if r["dataset"]==SH)==153915
    out.mkdir()
    for file, rows in [("per_corruption",details), ("summary",global_rows), ("effects",effects)]:
        write(out/(file+".csv"),rows)
    for ds in DATASETS:
        rs = [r for r in details if r["dataset"] == ds]
        row = next(r for r in global_rows if r["dataset"]==ds)
        assert all(sum(r[m+"_correct"] for r in rs)==row[m+"_correct"] for m in METHODS)
        print(ds, row)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    report(*map(Path, sys.argv[1:]))
