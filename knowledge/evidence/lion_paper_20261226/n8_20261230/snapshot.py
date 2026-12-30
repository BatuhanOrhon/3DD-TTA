"""Keep complete corruptions separate from the last saved prediction blocks."""
import sys
from pathlib import Path

import numpy as np

from cloudfixer_store import canonical, sha, unit_key
from knowledge.evidence.lion_paper_20261226.n8_20261230.archive import save
from knowledge.evidence.lion_paper_20261226.n8_20261230.mirror import unpack
from knowledge.evidence.lion_paper_20261226.n8_20261230.pack import HERE, SH, digest, read
from knowledge.evidence.lion_paper_20261226.n8_20261230.prepare import labels
from knowledge.evidence.lion_paper_20261226.n8_20261230.report import METHODS, CONTRASTS, per_type
from scripts.recount_lion_paper import compare, write


def snapshot(root, out):
    y = labels(root, SH)
    out.mkdir()
    a = root / "shape1"
    assert digest(a / "raw1.zip") == read(HERE / "shape1/accepted.json")["raw"]["sha256"]
    full = read(HERE / "shape1.json")["panel"][SH]["kinds"]
    rows, effects = [], []
    with np.load(a / "analysis1/predictions.npz", allow_pickle=False) as z:
        hit = np.stack([z[SH + "_" + c] == y[:, None] for c in full])
    assert hit.shape == (4, len(y), 3)
    for c, m in zip(full+["first4"], [*hit, hit.reshape(-1,3)], strict=True):
        rows.append(per_type(SH, c, dict(zip(METHODS,m.T,strict=True))))
    scores = dict(zip(METHODS, hit.transpose(2,0,1), strict=True))
    for x, z in CONTRASTS:
        effects.append(dict(dataset=SH, group="first4", method=x, reference=z, **compare(scores[x],scores[z])))
    write(out / "complete.csv", rows)
    write(out / "effects.csv", effects)

    b = root / "shape2"
    spec = read(HERE / "shape2.json")["panel"][SH]
    live = (b/"live1.log").read_bytes()
    buf = {}
    receipts = []
    for f in sorted((b / "checkpoints").glob("unit_*.json")):
        r = read(f)
        enc = canonical(r)
        u = r["unit"]
        assert f.name == unit_key(u) and u["dataset"] == SH
        assert b"SAVED "+sha(enc).encode()+b" "+enc in live
        ids, pred = unpack(r, spec)
        g = buf.setdefault(u["condition"],np.full((len(y),3),-1,dtype=int))
        assert (g[ids]==-1).all()
        g[ids] = pred
        receipts.append(dict(file=f.name,sha256=sha(enc),n=len(ids)))
    partial, raw = [], {}
    for c, g in buf.items():
        ids = np.flatnonzero(g[:,0]>=0)
        assert (g[ids]>=0).all()
        raw[c+"_ids"], raw[c+"_pred"] = ids, g[ids]
        hits = g[ids]==y[ids,None]
        partial.append(per_type(SH,c,dict(zip(METHODS,hits.T,strict=True))))
    assert partial
    write(out / "incomplete.csv", partial)
    np.savez_compressed(out / "saved.npz", **raw)
    save(out / "checkpoint_manifest.json", dict(checkpoints=receipts,sha256=digest(out/"saved.npz")))
    print(len(receipts),sum(row["n"] for row in partial))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    snapshot(*map(Path, sys.argv[1:]))
