"""Audit the two worker streams, then score locked readouts on local labels."""

import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from cloudfixer_store import MountStore, canonical, load_units, sha, unit_key
from knowledge.evidence.lion_paper_20261226.pilot3.score import (
    KINDS,
    SCORES,
    compare,
    pm,
    tensor,
    write,
)
from knowledge.evidence.lion_paper_20261226.source_20261228.prepare import read
from scripts.check_lion_kaggle import telemetry

HERE = Path(__file__).resolve().parent
REG = read(HERE / "registration.json")
JOB = REG["metadata"]["id"].split("/")[1]
TIMED = {"T5": "N5_end", "gradient": "G8_PM", "cheap": "P8_PM"}
CONTRASTS = (
    [
        ("P8_PM", b)
        for b in (
            "N5_end",
            "G8_PM",
            "F8_PM",
            "U8_PM",
            "P8_end",
            "P8_FPS4",
            "N5_PM",
            "src",
        )
    ]
    + [("G8_PM", "N5_end"), ("P8_end", "G8_end"), ("F8_PM", "U8_PM")]
    + [
        (key + "_PM", key + "_" + ref)
        for key in ("N5", "G8", "F8", "U8")
        for ref in ("end", "FPS4")
    ]
)


def workers(raw):
    assert read(raw / "exit.json") == {"0": 0, "1": 0}
    log = (raw / (JOB + ".log")).read_bytes()
    text = "".join(x["data"] for x in json.loads(log) if x["stream_name"] == "stdout")
    assert "BOTH_COMPLETE" in text and "PARTIAL" not in text
    for name in REG["inputs"]:
        assert "INPUT_OK " + name in text
    with (raw / "gpu.csv").open() as f:
        next(f)
        stats = telemetry(csv.reader(f, skipinitialspace=True))
    assert stats["both_active_pct"] > 0
    report = {
        "log_sha256": sha(log),
        "telemetry": stats,
        "campaigns": [],
        "calibration": [],
        "receipts": 0,
        "domains": {},
    }
    streams = []
    for card in (0, 1):
        for check in ("NATIVE_OK", "VALIDATION_OK"):
            assert f"{check} {card}" in text
        for ds in REG["panel"]:
            assert f"DOMAIN_OK {card} {ds}" in text
        (line,) = [
            line
            for line in text.splitlines()
            if line.startswith(f"CALIBRATION {card} ")
        ]
        estimate, peak, remaining = map(float, line.split()[2:])
        assert 0 < estimate <= remaining <= 39600 and 0 < peak <= 0.75 * 15360
        report["calibration"].append(
            {
                "remaining_estimate_s": estimate,
                "peak_mib": peak,
                "remaining_s": remaining,
            }
        )
        store = MountStore(raw / str(card) / "validation")
        cfg = json.loads(store.get("config.json"))
        assert cfg["source"] == REG["source_zip"] == sha(store.get("source.zip"))
        assert cfg["panel"] == REG["panel"] and cfg["card"] == card
        assert (
            cfg["device"] == "Tesla T4"
            and cfg["seeds"] == [0, 1, 2]
            and cfg["batch"] == 16
        )
        env = {k: cfg[k] for k in ("device", "torch", "cuda", "backend")}
        assert report.setdefault("environment", env) == env
        key = sha(canonical(cfg))
        blocks = load_units(store, key)
        assert len(blocks) == 234 and set(store.keys("data_")) == {
            x["payload"] for x in blocks.values()
        }
        report["receipts"] += len(blocks)
        report["campaigns"].append(key)
        streams.append((key, blocks))
    return streams, report


def block(streams, card, ds, c, kind, seed):
    key, blocks = streams[card]
    u = {
        "campaign": key,
        "card": card,
        "dataset": ds,
        "condition": c,
        "kind": kind,
        "seed": seed,
    }
    return np.load(io.BytesIO(blocks.pop(unit_key(u))["data"]), allow_pickle=False)


def time_rows(z, n, ds, c, card, spec, pred, i):
    count = 3 if n == 1 else 1
    start = 16 * card
    ids = np.array(spec["ids"][start : start + n * count]).reshape(count, n)
    np.testing.assert_array_equal(ids, z["ids"])
    for a, method in TIMED.items():
        steps, reads = (5, 1) if a == "T5" else (8, 4)
        shape = (count, n, reads, spec["heads"][0]["num_classes"])
        v = tensor(z, a, shape)
        trace = tensor(z, a + "_trace", shape)
        perf = tensor(z, a + "_perf", (count, 2))
        gpu = tensor(z, a + "_pred", (count, n, 1))
        calls = tensor(z, a + "_counts", (count, 3))
        times = tensor(z, a + "_ms", (count, steps, 4))
        assert (perf > 0).all() and (perf[:, 1] < 15360).all()
        assert (calls == [steps, reads, reads]).all()
        assert (times >= 0).all() and (times[:, :, 0] > 0).all()
        assert ((times[:, :, 2] > 0) == (a != "cheap")).all()
        for j in range(count):
            prior, match, bwd, update = times[j].sum(0)
            vote = pm(v[j])
            yield {
                "dataset": ds,
                "card": card,
                "batch": n,
                "condition": c,
                "rep": j,
                "method": method,
                "ms": perf[j, 0],
                "peak_mib": perf[j, 1],
                "prior_calls": steps,
                "decoder_calls": reads,
                "head_calls": reads,
                "backward_calls": np.count_nonzero(times[j, :, 2]),
                "prior_ms": prior,
                "match_ms": match,
                "backward_ms": bwd,
                "update_ms": update,
                "scd_ms": match + bwd + update,
                "trace_changes": (vote != pm(trace[j])).sum(),
                "gpu_vote_changes": (vote != gpu[j, :, 0]).sum(),
                "paired_changes": (vote != pred[method][0, i, start : start + 16]).sum()
                if n == 16
                else 0,
            }


def timing(rows):
    groups = defaultdict(list)
    for r in rows:
        for card in [r["card"], "both"]:
            groups[r["dataset"], r["batch"], card, r["method"]].append(r)
    for (ds, n, card, method), samples in groups.items():
        assert len(samples) == (2 if card == "both" else 1) * (45 if n == 1 else 15)

        def values(k, samples=samples):
            return np.array([s[k] for s in samples])

        t = values("ms")
        result = {
            "dataset": ds,
            "batch": n,
            "card": card,
            "method": method,
            "batches": len(t),
            "mean_ms": t.mean(),
            "ms_per_input": t.mean() / n,
            "p50_ms": np.median(t),
            "p95_ms": np.quantile(t, 0.95),
            "peak_mib": values("peak_mib").max(),
        }
        for k in ("prior_calls", "decoder_calls", "head_calls", "backward_calls"):
            assert len(set(values(k))) == 1
            result[k] = values(k)[0]
        for k in ("prior_ms", "match_ms", "backward_ms", "update_ms", "scd_ms"):
            result[k] = values(k).mean()
        for k in ("trace_changes", "gpu_vote_changes", "paired_changes"):
            result[k] = values(k).sum()
        yield result


def accuracy(ds, pred, y, tables):
    assert all((v >= 0).all() for v in pred.values())
    assert (pred["src"] == pred["src"][0]).all()
    ok = {k: v == y for k, v in pred.items()}
    for i, c in enumerate(KINDS):
        for seed in range(3):
            tables["conditions"].append(
                {
                    "dataset": ds,
                    "condition": c,
                    "seed": seed,
                    "n": 128,
                    **{k: v[seed, i].sum() for k, v in ok.items()},
                }
            )
    for group, sl in [("all15", slice(1, None)), ("clean", slice(0, 1))]:
        data = {k: v[:, sl] for k, v in ok.items()}
        for method, v in data.items():
            rates = v.mean((1, 2)) * 100
            tables["scores"].append(
                {
                    "dataset": ds,
                    "group": group,
                    "method": method,
                    "n": v.size,
                    "correct": v.sum(),
                    "accuracy_pct": rates.mean(),
                    "sd_pp": rates.std(ddof=1),
                    **{f"seed{i}_pct": x for i, x in enumerate(rates)},
                }
            )
        for a, b in CONTRASTS:
            x, z = data[a], data[b]
            delta = compare(x.reshape(-1, 128), z.reshape(-1, 128))
            d = x.astype(int) - z
            assert d.sum() == delta["repair"] - delta["harm"]
            net = d.sum((0, 2))
            tables["effects"].append(
                {
                    "dataset": ds,
                    "group": group,
                    "method": a,
                    "reference": b,
                    **delta,
                    **{f"seed{i}_pp": v for i, v in enumerate(d.mean((1, 2)) * 100)},
                    "win": (net > 0).sum(),
                    "tie": (net == 0).sum(),
                    "loss": (net < 0).sum(),
                }
            )


def score(folder, raw, out):
    streams, report = workers(raw)
    tables = defaultdict(list)
    for ds, spec in REG["panel"].items():
        meta = folder / (ds + ".json")
        assert (
            sha(meta.read_bytes()) == read(HERE / "prepared.json")[ds]["local_sha256"]
        )
        labels = read(meta)
        assert all(spec[k] == v for k, v in labels.items() if k != "labels")
        y = np.array(labels["labels"])
        n = spec["heads"][0]["num_classes"]
        assert y.shape == (128,) and 0 <= y.min() <= y.max() < n
        ids = np.array(spec["ids"])
        pred = defaultdict(lambda: np.full((3, 16, 128), -1, dtype=int))
        seconds, peaks = [], []
        states = set()
        for i, c in enumerate(KINDS):
            for card in (0, 1):
                ix = np.arange(128).reshape(8, 16)[card::2]
                for seed in range(3):
                    with block(streams, card, ds, c, "paired", seed) as z:
                        np.testing.assert_array_equal(z["ids"], ids[ix])
                        np.testing.assert_array_equal(
                            z["draw"], 100000 * seed + ix[:, 0]
                        )
                        h = z["state"]
                        assert h.shape == (4, 3) and all(
                            len(bytes.fromhex(v)) == 32 for v in h.flat
                        )
                        states.update(map(tuple, h))
                        seconds.extend(tensor(z, "seconds", (4,)))
                        peaks.extend(tensor(z, "peak_mib", (4,)))
                        pred["src"][seed, i, ix] = tensor(z, "src", (4, 16, n)).argmax(
                            -1
                        )
                        for arm, k in SCORES.items():
                            v = tensor(z, arm, (4, 16, 7, n)).reshape(64, 7, n)
                            pred[k + "_end"][seed, i, ix] = (
                                v[:, 3].argmax(-1).reshape(4, 16)
                            )
                            pred[k + "_PM"][seed, i, ix] = pm(v[:, :4]).reshape(4, 16)
                            pred[k + "_FPS4"][seed, i, ix] = pm(v[:, 3:]).reshape(4, 16)
                if i:
                    for size in (1, 16):
                        with block(streams, card, ds, c, "time" + str(size), 0) as z:
                            tables["timing_blocks"].extend(
                                time_rows(z, size, ds, c, card, spec, pred, i)
                            )
        assert len(states) == 384 and 0 < min(seconds) <= max(seconds) < 39600
        assert 0 < min(peaks) <= max(peaks) < 15360 and len(pred) == 16
        report["domains"][ds] = {
            "state_triples": len(states),
            "paired_worker_s": sum(seconds),
            "peak_mib": max(peaks),
            "pairs": pred["src"].size,
        }
        accuracy(ds, pred, y, tables)
    assert not any(blocks for _, blocks in streams)
    tables["timing"] = list(timing(tables["timing_blocks"]))
    out.mkdir()
    for name, rows in tables.items():
        write(out / (name + ".csv"), rows)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report["receipts"], report["telemetry"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    score(*map(Path, sys.argv[1:]))
