"""Post-hoc reviewer checks. Reuse one locked stopping rule on competing trajectories."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from cloudfixer_store import MountStore, canonical, load_units, sha
from knowledge.evidence.lion_paper_20261226.adaptive_20261227.replay import replay
from knowledge.evidence.lion_paper_20261226.pilot3.score import REG, read_block
from scripts.recount_lion_paper import (
    CORRUPTIONS,
    SPEED,
    checked,
    compare,
    npz,
    pm,
    write,
)

HERE = Path(__file__).resolve().parent
THETA = json.loads((HERE / "lock.json").read_bytes())["theta"]


def uniform(root):
    summary = json.loads(
        (SPEED / "uniform_per_corruption_detail_20261108.json").read_bytes()
    )
    old = json.loads((SPEED / "background_final_raw_acceptance.json").read_bytes())
    paths = {sha(f.read_bytes()): f for f in root.glob("*.zip")}
    data = {k: [] for k in ("cheap", "gradient", "N5", "special")}
    y = None
    for c in CORRUPTIONS:
        (row,) = (r for r in summary["per_corruption"] if r["corruption"] == c)
        (digest,) = row["source_raw_sha256"]
        for name, arm in (
            ("cheap", "cheap"),
            ("gradient", "original"),
            ("N5", "terminal"),
            ("special", "terminal"),
        ):
            if name == "special" and c != "background":
                data[name].append(data["N5"][-1])
                continue
            h = old["archive_sha256"] if name == "special" else digest
            parts = []
            labels = []
            with checked(paths[h], h) as z:
                for i in range(20):
                    with npz(z, f"{c}_s0_b{i}/{arm}_r0.npz") as b:
                        np.testing.assert_array_equal(
                            b["index"], np.arange(i * 128, min((i + 1) * 128, 2468))
                        )
                        np.testing.assert_array_equal(pm(b["logits"]), b["prediction"])
                        parts.append(b["logits"])
                        labels.append(b["label"])
            if y is None:
                y = np.concatenate(labels)
            np.testing.assert_array_equal(y, np.concatenate(labels))
            v = np.concatenate(parts)
            if name != "special":
                assert (pm(v) == y).sum() == row["arms"][arm]["correct"]
            data[name].append(v)
    return "B128/modelnet40_c", {k: np.stack(v) for k, v in data.items()}, y


def pilot(root):
    records = []
    ref = json.loads((HERE.parent / "pilot3/report.json").read_bytes())
    for i in range(2):
        store = MountStore(root / "raw1" / str(i) / "pilot3")
        campaign = sha(canonical(json.loads(store.get("config.json"))))
        assert campaign == ref["campaigns"][i]
        records.append((campaign, load_units(store, campaign)))
    for ds, spec in REG["panel"].items():
        blob = (root / (ds + ".json")).read_bytes()
        assert sha(blob) == REG["local_panels"][ds]
        y = np.array(json.loads(blob)["labels"])
        data = {
            k: np.empty((15, 64, 4, len(set(y))))
            for k in ("cheap", "fixed", "gradient", "unguided", "T5_PM")
        }
        for i, c in enumerate(CORRUPTIONS):
            for j in range(4):
                with read_block(records, ds, c, "paired", j % 2, j * 16, spec) as z:
                    for k, scores in data.items():
                        scores[i, j * 16 : j * 16 + 16] = z[k][:, :4]
        yield "pilot/" + ds, data, y


def score(name, data, y):
    controls = {}
    for k, v in data.items():
        fixed = np.stack([pm(x) for x in v]) == y
        controls[k] = (fixed, None)
        if k in ("N5", "special", "T5_PM"):
            continue
        a, d, r = replay(v[None], y, THETA)
        np.testing.assert_array_equal(fixed, r[3, 0])
        controls[k + "_adaptive"] = a[0], 2 * (d.mean() + 1)
    candidate, steps = controls.pop("cheap_adaptive")
    for control, (other, count) in controls.items():
        delta = compare(candidate, other)
        assert candidate.sum() - other.sum() == delta["repair"] - delta["harm"]
        yield dict(
            panel=name,
            control=control,
            n=other.size,
            correct=candidate.sum(),
            ref=other.sum(),
            steps=steps,
            ref_adaptive_steps=count,
            **delta,
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable asserts")
    torch.set_num_threads(1)
    root, archive, dest = map(Path, sys.argv[1:])
    rows = [r for p in [*pilot(root), uniform(archive)] for r in score(*p)]
    assert len(rows) == 29
    write(dest, rows)
