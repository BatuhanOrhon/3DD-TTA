"""Verify sealed B1 blocks, reconstruct each causal decision, and compare paired times."""

import csv
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from cloudfixer_store import MountStore, canonical, load_units, sha, unit_key
from knowledge.evidence.lion_paper_20261226.adaptive_20261227.live import ARMS, LIMIT
from knowledge.evidence.lion_paper_20261226.adaptive_20261227.policy import decide
from knowledge.evidence.lion_paper_20261226.pilot3.score import REG, tensor
from scripts.check_lion_kaggle import telemetry
from scripts.recount_lion_paper import compare, pm, write
from scripts.run_lion_paper import KINDS

HERE = Path(__file__).resolve().parent
JOB = json.loads((HERE / "receipt.json").read_bytes())
THETA = json.loads((HERE / "lock.json").read_bytes())["theta"]
A, G, F = map(ARMS.index, ("adaptive", "geometry", "F8"))


def verify_block(z, ids, n):
    np.testing.assert_array_equal(z["ids"], ids)
    assert z["states"].shape == (16, 3) and all(
        re.fullmatch("[0-9a-f]{64}", s) for s in z["states"].flat
    )
    shape = (16, len(ARMS))
    reads = tensor(z, "reads", shape)
    times = tensor(z, "times", (*shape, 2))
    v = tensor(z, "logits", (*shape, 4, n))
    y = tensor(z, "pred", shape)
    changes = tensor(z, "change", (16, 3))
    same = tensor(z, "identical", (*shape, 3))
    assert same.dtype == bool and same[:, :, 2].all() and (times > 0).all()
    assert (
        reads.dtype.kind == "i"
        and y.dtype.kind == "i"
        and ((reads >= 1) & (reads <= 4)).all()
    )
    assert (reads[:, :5] == [1, 1, 2, 3, 4]).all()
    used = np.arange(3) < reads[:, G, None]
    assert (changes[used] >= 0).all() and (changes[~used] == -1).all()
    assert (v[np.arange(4) >= reads[..., None]] == 0).all()
    for j, arm in enumerate(ARMS):
        for k in range(1, 5):
            rows = reads[:, j] == k
            if rows.any():
                np.testing.assert_array_equal(pm(v[rows, j, :k]), y[rows, j])
            if j in (A, G):
                live = reads[:, j] >= k
                if not live.any():
                    continue
                _, ready = decide(torch.from_numpy(v[live, j, :k]), THETA)
                if j == G and k < 4:
                    ready &= torch.from_numpy(changes[live, k - 1] <= LIMIT)
                np.testing.assert_array_equal(ready.numpy(), reads[live, j] == k)
    # F8 is a separate run. Count, rather than silently discard, native drift.
    ref = torch.from_numpy(v[:, F])
    ref_depth = np.zeros(16, int)
    prefix = []
    for k in range(1, 5):
        top, ready = decide(ref[:, :k], THETA)
        ref_depth[(ref_depth == 0) & ready.numpy()] = k
        prefix.append(top.numpy())
    mismatch = np.choose(reads[:, A] - 1, prefix) != y[:, A]
    return y, reads, times, same, changes, ref_depth != reads[:, A], mismatch


def relative(sample, control):
    ids = np.random.default_rng(20261226).integers(32, size=(10000, 32))

    def avg(x):
        return x.mean(0)[ids].mean(1)

    lo, hi = np.quantile(100 * (1 - avg(sample) / avg(control)), [0.025, 0.975])
    return {
        "saved_pct": 100 * (1 - sample.mean() / control.mean()),
        "time_lo": lo,
        "time_hi": hi,
        "faster": (sample < control).sum(),
    }


def analyze(ds, labels, blocks, tables):
    # Alternating object positions belong to different cards in every condition.
    y, k, time, same, change, drift, other = [
        np.stack(values)
        .reshape(16, 2, 16, *values[0].shape[1:])
        .swapaxes(1, 2)
        .reshape(16, 32, *values[0].shape[1:])
        for values in zip(*blocks, strict=True)
    ]
    correct = y == labels[None, :, None]
    ms, mem = time[..., 0], time[..., 1]
    for i, c in enumerate(KINDS):
        tables["live_conditions"].append(
            dict(
                dataset=ds,
                condition=c,
                n=32,
                **dict(zip(ARMS, correct[i].sum(0), strict=True)),
                adaptive_steps=2 * k[i, :, A].mean(),
                geometry_steps=2 * k[i, :, G].mean(),
            )
        )
    for group, sl in [("all15", slice(1, None)), ("clean", slice(0, 1))]:
        obs = change[sl]
        tables["audit"].append(
            {
                "dataset": ds,
                "group": group,
                "n": len(y[sl]) * 32,
                "unequal_shape": (~same[sl, :, :, 0]).sum(),
                "unequal_local": (~same[sl, :, :, 1]).sum(),
                "exit_drift": drift[sl].sum(),
                "same_depth_disagreement": other[sl].sum(),
                "motion2_median": np.median(obs[:, :, 0]),
                "motion2_above_limit": (obs[:, :, 0] > LIMIT).sum(),
                "geometry_later": (k[sl, :, G] > k[sl, :, A]).sum(),
                "geometry_sooner": (k[sl, :, G] < k[sl, :, A]).sum(),
            }
        )
        for j, arm in enumerate(ARMS):
            t = ms[sl, :, j]
            steps = 2 * k[sl, :, j] if arm != "N5" else np.full(t.shape, 5)
            counts = np.bincount(steps.ravel(), minlength=9)
            tables["live_scores"].append(
                {
                    "dataset": ds,
                    "group": group,
                    "arm": arm,
                    "n": t.size,
                    "correct": correct[sl, :, j].sum(),
                    "accuracy_pct": 100 * correct[sl, :, j].mean(),
                    "mean_steps": steps.mean(),
                    "exit2": counts[2],
                    "exit4": counts[4],
                    "exit5": counts[5],
                    "exit6": counts[6],
                    "exit8": counts[8],
                    "ms": t.mean(),
                    "sd": t.std(ddof=1),
                    "p50": np.median(t),
                    "p95": np.percentile(t, 95),
                    "peak_mib": mem[sl, :, j].mean(),
                    "gpu0": t[:, ::2].mean(),
                    "gpu1": t[:, 1::2].mean(),
                }
            )
            if j == A:
                continue
            effect = compare(correct[sl, :, A], correct[sl, :, j])
            assert (
                effect["repair"] - effect["harm"]
                == correct[sl, :, A].sum() - correct[sl, :, j].sum()
            )
            tables["live_effects"].append(
                dict(
                    dataset=ds,
                    group=group,
                    reference=arm,
                    **effect,
                    **relative(ms[sl, :, A], t),
                )
            )


def run(root, raw, dest):
    assert json.loads((raw / "exit.json").read_bytes()) == {"0": 0, "1": 0}
    log = (raw / (JOB["id"].split("/")[1] + ".log")).read_bytes()
    output = "".join(x["data"] for x in json.loads(log) if x["stream_name"] == "stdout")
    assert "BOTH_COMPLETE" in output
    with (raw / "gpu.csv").open() as f:
        rows = csv.reader(f, skipinitialspace=True)
        assert next(rows) == [
            "utc",
            "index",
            "name",
            "util_percent",
            "used_mib",
            "total_mib",
            "power_w",
        ]
        util = telemetry(rows)
    tables = defaultdict(list)
    records = []
    env = []
    for i in range(2):
        assert f"NATIVE_OK {i} " in output and f"ADAPTIVE_OK {i}" in output
        folder = raw / str(i) / "adaptive"
        assert folder.is_dir()
        store = MountStore(folder)
        cfg = json.loads(store.get("config.json"))
        assert cfg["source"] == JOB["source"] == sha(store.get("source.zip"))
        assert cfg["card"] == i and cfg["panel"] == REG["panel"] and cfg["batch"] == 1
        assert (
            cfg["theta"] == THETA
            and cfg["motion_limit"] == LIMIT
            and tuple(cfg["arms"]) == ARMS
        )
        env.append({k: cfg[k] for k in ("torch", "cuda", "backend")})
        campaign = sha(canonical(cfg))
        records.append((campaign, load_units(store, campaign)))
        assert len(records[-1][1]) == 48
    assert env[0] == env[1]
    for ds, spec in REG["panel"].items():
        blob = (root / (ds + ".json")).read_bytes()
        assert sha(blob) == REG["local_panels"][ds]
        local = json.loads(blob)
        assert local["ids"] == spec["ids"] and len(set(local["ids"])) == 64
        n = spec["heads"][0]["num_classes"]
        parts = []
        for c in KINDS:
            for card, (campaign, blocks) in enumerate(records):
                assert f"DOMAIN_OK {card} {ds}" in output
                u = {"campaign": campaign, "dataset": ds, "condition": c, "card": card}
                with np.load(
                    io.BytesIO(blocks.pop(unit_key(u))["data"]), allow_pickle=False
                ) as z:
                    parts.append(verify_block(z, spec["ids"][card:32:2], n))
        analyze(ds, np.array(local["labels"][:32]), parts, tables)
    assert not any(b for _, b in records)
    dest.mkdir(exist_ok=False)
    files = {}
    for name, rows in tables.items():
        p = dest / (name + ".csv")
        write(p, rows)
        files[name] = {"rows": len(rows), "sha256": sha(p.read_bytes())}
    report = {
        "files": files,
        "env": env[0],
        "telemetry": util,
        "log": sha(log),
        "campaigns": [v for v, _ in records],
    }
    (dest / "live.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable asserts")
    torch.set_num_threads(1)
    run(*map(Path, sys.argv[1:]))
