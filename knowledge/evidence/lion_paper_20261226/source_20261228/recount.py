"""Independent count in receipt order with torch, without the scoring loader."""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch


def recount(raw, scan, shape, out):
    torch.set_num_threads(1)
    labels = {
        ds: torch.tensor(np.load(root / "label.npy", allow_pickle=False).ravel())
        for ds, root in [("scanobjectnn_c", scan), ("shapenet_c", shape)]
    }
    ids = defaultdict(set)
    hits = Counter()
    summaries = Counter()
    for p in raw.glob("*/source/unit_*.json"):
        rec = json.loads(p.read_bytes())
        u = rec["unit"]
        if u["kind"] != "source":
            continue
        ds, name = u["dataset"], u["condition"]
        if name.startswith("shape_"):
            method, seed, c = "source", "0", name[6:]
        elif name.startswith("archive_"):
            method, seed, c = "archive", "0", name[8:]
        else:
            method, seed = "nested_" + name.split("_")[-1], name[1]
            c = "gaussian" if "gaussian" in name else "original"
        sev = "0" if c == "original" else "8" if "gaussian8" in name else "5"
        group = (ds, method, seed, sev)
        k = (*group, c)
        assert rec["payload"] == "data_" + rec["sha256"] + ".npz"
        path = p.parent / rec["payload"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"]
        with np.load(path, allow_pickle=False) as z:
            ix = z["ids"].tolist()
            assert len(ix) == len(set(ix)) and ids[k].isdisjoint(ix)
            ids[k].update(ix)
            n = int(
                torch.eq(
                    torch.from_numpy(z["logits"]).argmax(dim=-1), labels[ds][ix]
                ).sum()
            )
            hits[k] += n
            summaries[group] += n
    assert len(ids) == 36 and sum(map(len, ids.values())) == 175796
    for name, tally, field in [
        ("per_corruption", hits, "n_correct"),
        ("summary", summaries, "total_correct"),
    ]:
        with (out / (name + ".csv")).open() as f:
            for r in csv.DictReader(f):
                key = tuple(r[k] for k in ["dataset", "method", "seed", "severity"])
                if field == "n_correct":
                    key += (r["corruption"],)
                    assert ids[key] == set(range(len(labels[r["dataset"]])))
                    assert len(ids[key]) == int(r["n_examples"])
                assert tally.pop(key) == int(r[field])
        assert not tally
    print("PASS 175796 unique source decisions, 36 conditions and 22 summary rows")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    recount(*map(Path, sys.argv[1:]))
