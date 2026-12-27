"""Post-hoc frame check and maximum top-1 recoveries from existing decisions."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cloudfixer_store import MountStore, canonical, load_units, sha
from knowledge.evidence.lion_paper_20261226.pilot3.score import (
    KINDS,
    REG,
    decisions,
    read_block,
    write,
)
from knowledge.evidence.xyz_transfer_20261226.camera import ROT, unit


def diagnose(root, raw, out):
    records = []
    for card in range(2):
        store = MountStore(raw / str(card) / "pilot3")
        campaign = sha(canonical(json.loads(store.get("config.json"))))
        records.append((campaign, load_units(store, campaign)))
    rows, cameras = [], []
    for ds, spec in REG["panel"].items():
        local = (root / (ds + ".json")).read_bytes()
        assert sha(local) == REG["local_panels"][ds]
        labels = np.array(json.loads(local)["labels"])
        n = spec["heads"][0]["num_classes"]
        a = root / "assets" / (ds + "_pilot.bin")
        assert sha(a.read_bytes()) == spec["sha256"]
        with np.load(a, allow_pickle=False) as clouds:
            trees = [cKDTree(unit(x)) for x in clouds["original"]]
            for c in ("uniform", "occlusion", "lidar"):
                pairs = [
                    (tree.query(q)[0].mean(), tree.query(q @ ROT.T)[0].mean())
                    for tree, q in zip(trees, map(unit, clouds[c]), strict=True)
                ]
                d, r = np.array(pairs).T
                assert len(d) == 64 and np.isfinite(pairs).all()
                cameras.append(
                    {
                        "dataset": ds,
                        "condition": c,
                        "raw_median": np.median(d),
                        "inverse_median": np.median(r),
                        "closer": (d > r).sum(),
                    }
                )
        for c in KINDS:
            counts = Counter()
            for i in range(4):
                start = 16 * i
                y = labels[start : start + 16]
                with read_block(records, ds, c, "paired", i % 2, start, spec) as z:
                    v = decisions(z, n)
                p = v["P8_PM"] == y
                any_view = np.logical_or.reduce(
                    [v[k] == y for k in ("P8_2", "P8_4", "P8_6", "P8_end")]
                )
                counts.update(wrong=(~p).sum(), any_view=(~p & any_view).sum())
                for name in ("src", "early", "F8_PM", "N5_end"):
                    counts[name] += (~p & (v[name] == y)).sum()
            assert all(0 <= x <= counts["wrong"] <= 64 for x in counts.values())
            rows.append(dict(dataset=ds, condition=c, **counts))
    write(out / "camera.csv", cameras)
    write(out / "recoverable.csv", rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    diagnose(*map(Path, sys.argv[1:]))
