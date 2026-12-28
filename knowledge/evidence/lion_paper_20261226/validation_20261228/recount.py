"""Rebuild correctness in receipt order with CPU Torch. Check all gains and losses."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def recount(folder, raw, out):
    torch.set_num_threads(1)
    names = {
        "T5_PM": "N5",
        "gradient": "G8",
        "cheap": "P8",
        "fixed": "F8",
        "unguided": "U8",
    }
    seen = set()
    records = defaultdict(dict)
    events = defaultdict(list)
    labels = {}
    for file in sorted(raw.glob("*/validation/unit_*.json")):
        receipt = json.loads(file.read_bytes())
        u = receipt["unit"]
        ds, c, seed, kind = u["dataset"], u["condition"], u["seed"], u["kind"]
        key = (ds, c, seed)
        if ds not in labels:
            d = json.loads((folder / (ds + ".json")).read_bytes())
            labels[ds] = dict(zip(d["ids"], d["labels"], strict=True))
        path = file.parent / receipt["payload"]
        assert path.name == "data_" + receipt["sha256"] + ".npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["sha256"]
        with np.load(path, allow_pickle=False) as z:
            if kind != "paired":
                for a, m in [
                    ("T5", "N5_end"),
                    ("gradient", "G8_PM"),
                    ("cheap", "P8_PM"),
                ]:
                    for ms, mem in z[a + "_perf"]:
                        events[ds, kind[4:], m].append((ms, mem))
                continue
            ids = z["ids"].ravel().tolist()
            assert len(ids) == len(set(ids)) == 64
            y = torch.tensor([labels[ds][i] for i in ids])
            counts = {"src": torch.tensor(z["src"]).flatten(0, 1).argmax(-1) == y}
            for a, m in names.items():
                scores = torch.tensor(z[a], dtype=torch.double).flatten(0, 1)
                votes = scores.softmax(-1)
                counts[m + "_end"] = scores[:, 3].argmax(1) == y
                counts[m + "_PM"] = votes[:, :4].sum(1).argmax(1) == y
                counts[m + "_FPS4"] = votes[:, 3:].sum(1).argmax(1) == y
            for j, i in enumerate(ids):
                assert (*key, i) not in seen
                seen.add((*key, i))
                records[key][i] = {k: v[j].item() for k, v in counts.items()}
    assert len(seen) == 18432 and len(records) == 144 and len(events) == 18

    def read(name):
        with (out / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    kinds = read("conditions")
    assert len(kinds) == len(records)
    by = defaultdict(list)
    for row in kinds:
        ds, c, seed = row["dataset"], row["condition"], int(row["seed"])
        block = records.pop((ds, c, seed))
        assert set(block) == set(labels[ds]) and int(row["n"]) == len(block)
        for name in next(iter(block.values())):
            assert int(row[name]) == sum(item[name] for item in block.values())
        by[ds, "clean" if c == "original" else "all15"].extend(block.values())
    assert not records
    scores = read("scores")
    assert len(scores) == 96
    for row in scores:
        group = by[row["dataset"], row["group"]]
        assert len(group) == int(row["n"])
        assert int(row["correct"]) == sum(v[row["method"]] for v in group)
    effects = read("effects")
    assert len(effects) == 114
    for row in effects:
        group = by[row["dataset"], row["group"]]
        a, b = row["method"], row["reference"]
        up = sum(v[a] and not v[b] for v in group)
        down = sum(v[b] and not v[a] for v in group)
        assert (up, down) == (int(row["repair"]), int(row["harm"]))
        assert abs(100 * (up - down) / len(group) - float(row["delta_pp"])) < 1e-6
    for row in read("timing"):
        if row["card"] == "both":
            pairs = events.pop((row["dataset"], row["batch"], row["method"]))
            ms, mem = torch.tensor(pairs, dtype=torch.double).T
            assert int(row["batches"]) == len(ms)
            for k, v in [
                ("peak_mib", mem.max()),
                ("mean_ms", ms.mean()),
                ("p50_ms", ms.quantile(0.5)),
                ("p95_ms", ms.quantile(0.95)),
            ]:
                assert abs(float(row[k]) - v.item()) < 1e-6
    assert not events
    print(
        "PASS 18432 paired inputs, 144 conditions, 96 scores, 114 contrasts, 18 pooled latency rows"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    recount(*map(Path, sys.argv[1:]))
