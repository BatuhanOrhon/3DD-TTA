"""Choose one threshold using only the old training panels, then evaluate it frozen."""

import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from cloudfixer_store import MountStore, canonical, load_units, sha, unit_key
from knowledge.evidence.lion_paper_20261226.adaptive_20261227.policy import decide
from knowledge.evidence.lion_paper_20261226.legacy_20261227.replay import archive_traces
from knowledge.evidence.lion_paper_20261226.pilot3.score import REG, read_block
from scripts.check_lion_kaggle import check
from scripts.kaggle_lion_paper import RUN
from scripts.recount_lion_paper import (
    CORRUPTIONS,
    compare,
    pm,
    write,
)
from scripts.report_lion_kaggle import EVIDENCE, KINDS, N, draws, labels

HERE = Path(__file__).resolve().parent
GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def development(raw):
    report = json.loads((EVIDENCE / "t4_20261227/report.json").read_bytes())
    verified = check(raw)
    assert all(report[k] == v for k, v in verified.items())
    for ds, campaign in verified["campaigns"].items():
        store = MountStore(raw / ds / RUN)
        spec = json.loads(store.get("config.json"))["spec"]
        assert spec["heads"][0]["num_classes"] in (40, 15)
        y = labels(ds, spec)
        assert set(spec["ids"]).isdisjoint(REG["panel"][ds]["ids"])
        blocks = load_units(store, campaign)
        v = np.full((3, 15, N, 4, len(set(y))), np.nan, np.float32)
        for u in draws("paired", 16):
            if u["condition"] == "original":
                continue
            key = unit_key(dict(u, campaign=campaign))
            with np.load(io.BytesIO(blocks.pop(key)["data"]), allow_pickle=False) as z:
                start = u["start"]
                part = slice(start, start + 16)
                np.testing.assert_array_equal(z["ids"], spec["ids"][part])
                v[u["seed"], CORRUPTIONS.index(u["condition"]), part] = z["cheap"][
                    :, 0, :4
                ]
        yield ds, v, y


def pilot(root):
    raw = root / "raw1"
    records = []
    ref = json.loads((EVIDENCE / "pilot3/report.json").read_bytes())
    for card in (0, 1):
        store = MountStore(raw / str(card) / "pilot3")
        campaign = sha(canonical(json.loads(store.get("config.json"))))
        assert campaign == ref["campaigns"][card]
        records.append((campaign, load_units(store, campaign)))
    for ds, spec in REG["panel"].items():
        local = (root / (ds + ".json")).read_bytes()
        assert sha(local) == REG["local_panels"][ds]
        y = np.array(json.loads(local)["labels"])
        v = np.empty((1, 16, 64, 4, len(set(y))), np.float32)
        base = np.empty((1, 16, 64), bool)
        for i, c in enumerate(KINDS):
            for j in range(4):
                part = slice(j * 16, j * 16 + 16)
                with read_block(records, ds, c, "paired", j % 2, j * 16, spec) as z:
                    v[0, i, part] = z["cheap"][:, :4]
                    base[0, i, part] = z["T5_PM"][:, 3].argmax(1) == y[part]
        for suffix, sl in (("all15", slice(1, None)), ("clean", slice(0, 1))):
            yield "pilot/" + ds + "/pointmae", suffix, v[:, sl], y, base[:, sl]


def replay(v, y, theta, mode="adaptive"):
    x = torch.from_numpy(v.reshape(-1, 4, v.shape[-1]))
    if not torch.isfinite(x).all() or len(y) != v.shape[2]:
        raise ValueError("Incomplete score grid")
    exits = np.full(len(x), -1)
    prefix = []
    for i in range(4):
        top, stop = decide(x[:, : i + 1], theta, mode)
        exits[(exits < 0) & stop.numpy()] = i
        prefix.append(top.numpy().reshape(v.shape[:-2]) == y)
    assert (exits >= 0).all()
    selected = np.choose(exits.reshape(v.shape[:-2]), prefix)
    return selected, exits.reshape(v.shape[:-2]), np.stack(prefix)


def calibrate(raw, dest):
    data = list(development(raw))
    assert len(data) == 2
    scores, eligible = [], []
    for t in GRID:
        cost = 0
        trial = []
        for ds, v, y in data:
            ok, exit_at, ref = replay(v, y, t)
            cost += exit_at.mean() + 1
            diffs = [100 * (ok.mean() - a.mean()) for a in ref]
            trial.append(
                {
                    "dataset": ds,
                    "theta": t,
                    "n": ok.size,
                    "correct": ok.sum(),
                    "mean_steps": 2 * (exit_at.mean() + 1),
                    "vs2": diffs[0],
                    "vs4": diffs[1],
                    "vs6": diffs[2],
                    "vs8": diffs[3],
                }
            )
        scores.extend(trial)
        if all(min(r["vs6"], r["vs8"]) >= -0.3 for r in trial):
            eligible.append((cost, t))
    theta = min(eligible)[1] if eligible else GRID[0]
    dest.mkdir(exist_ok=False)
    write(dest / "calibration.csv", scores)
    lock = {
        "theta": theta,
        "eligible": len(eligible),
        "grid_sha256": sha((dest / "calibration.csv").read_bytes()),
        "policy_sha256": sha((HERE / "policy.py").read_bytes()),
    }
    (dest / "lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(lock)


def evaluate(panel, group, v, y, base, t, tables):
    a, depth, refs = replay(v, y, t)
    np.testing.assert_array_equal(
        refs[3], pm(v.reshape(-1, 4, v.shape[-1])).reshape(a.shape) == y
    )
    methods = {"N5": base, **{str(i * 2): r for i, r in enumerate(refs, 1)}}
    for mode in ("entropy", "stable", "adaptive"):
        if mode == "adaptive":
            ok, ex = a, depth
        else:
            ok, ex, _ = replay(v, y, t, mode)
        methods[mode] = ok
        counts = np.bincount(ex.ravel(), minlength=4)
        assert counts.sum() == a.size
        # Uniform permutations of the observed exit depths, keeping the same marginal budget.
        matched = counts @ refs.reshape(4, -1).mean(1) / a.size
        tables["exits"].append(
            {
                "panel": panel,
                "group": group,
                "method": mode,
                "n": a.size,
                "correct": ok.sum(),
                "exit2": counts[0],
                "exit4": counts[1],
                "exit6": counts[2],
                "exit8": counts[3],
                "mean_steps": 2 * (1 + ex.mean()),
                "matched_pp": 100 * (ok.mean() - matched),
                "oracle": refs.any(0).sum(),
            }
        )
    for i in range(4):
        at = depth == i
        tables["depth"].append(
            {
                "panel": panel,
                "group": group,
                "step": 2 * (i + 1),
                "n": at.sum(),
                "correct": a[at].sum(),
                "fixed6": refs[2][at].sum(),
                "fixed8": refs[3][at].sum(),
                "repair8": (at & a & ~refs[3]).sum(),
                "harm8": (at & ~a & refs[3]).sum(),
            }
        )
    for key, ref in methods.items():
        if key == "adaptive" or ref is None:
            continue
        diff = compare(a.reshape(-1, len(y)), ref.reshape(-1, len(y)))
        assert diff["repair"] - diff["harm"] == a.sum() - ref.sum()
        tables["effects"].append(
            dict(
                panel=panel,
                group=group,
                reference=key,
                adaptive=a.sum(),
                control=ref.sum(),
                n=a.size,
                **diff,
            )
        )
    for j, c in enumerate(("original",) if group == "clean" else CORRUPTIONS):
        valid = depth[:, j]
        tables["conditions"].append(
            dict(
                panel=panel,
                condition=c,
                n=valid.size,
                **{
                    k: z[:, j].sum() if z is not None else None
                    for k, z in methods.items()
                },
                mean_steps=2 * (valid.mean() + 1),
            )
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    if sys.argv[1] == "select":
        calibrate(*map(Path, sys.argv[2:]))
    elif sys.argv[1] == "evaluate":
        local, old, *extra, dest = map(Path, sys.argv[2:])
        lock = json.loads((dest / "lock.json").read_bytes())
        assert lock["policy_sha256"] == sha((HERE / "policy.py").read_bytes())
        assert lock["grid_sha256"] == sha((dest / "calibration.csv").read_bytes())
        tables = defaultdict(list)
        for p in pilot(local):
            evaluate(*p, lock["theta"], tables)
        for name, v, y, base in archive_traces(old, extra):
            evaluate(name, "all15", v, y, base, lock["theta"], tables)
        assert len(tables["conditions"]) == 228
        for name, rows in tables.items():
            write(dest / (name + ".csv"), rows)
    else:
        raise ValueError("Expected select or evaluate")
