"""Validate both T4 shards, then count predictions against local labels."""

import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from prepare import SCAN, SHAPE, E, read, reserve
from scipy.optimize import linear_sum_assignment

from cloudfixer_store import MountStore, canonical, load_units, sha, unit_key
from scripts.check_lion_kaggle import telemetry
from scripts.eval_multibackbone_source import file_identity, verify_identity
from scripts.recount_lion_paper import compare, write
from scripts.run_lion_paper import KINDS

HERE = Path(__file__).resolve().parent
REG = read(HERE / "registration.json")
DATA = read(HERE / "data.json")
RUN = REG["metadata"]["id"].split("/")[1]


def load(raw):
    assert read(raw / "exit.json") == {"0": 0, "1": 0}
    log = (raw / (RUN + ".log")).read_bytes()
    text = "".join(x["data"] for x in json.loads(log) if x["stream_name"] == "stdout")
    assert "BOTH_COMPLETE" in text and "PARTIAL" not in text
    for f in [*DATA["inputs"], "scanobject_jt.pth", "shapenet_jt.pth"]:
        assert "INPUT_OK " + f in text
    with (raw / "gpu.csv").open() as f:
        next(f)
        stats = telemetry(csv.reader(f, skipinitialspace=True))
    assert stats["both_active_pct"] > 0
    result = {"log_sha256": sha(log), "telemetry": stats, "campaigns": [], "pilot": []}
    rows = defaultdict(list)
    for card in range(2):
        assert f"NATIVE_OK {card} " in text and f"PILOT_OK {card}" in text
        store = MountStore(raw / str(card) / "source")
        cfg = json.loads(store.get("config.json"))
        assert cfg["source"] == REG["source_zip"] == sha(store.get("source.zip"))
        assert cfg["panel"] == REG["panel"] and cfg["card"] == card
        assert (cfg["device"], cfg["batch"], cfg["seed"]) == ("Tesla T4", 16, 0)
        info = {
            k: cfg[k] for k in ("backend", "python", "torch", "numpy", "cuda", "device")
        }
        assert result.setdefault("environment", info) == info
        campaign = sha(canonical(cfg))
        result["campaigns"].append(campaign)
        blocks = load_units(store, campaign)
        assert len(blocks) == 52 and set(store.keys("data_")) == {
            b["payload"] for b in blocks.values()
        }
        for ds, spec in REG["panel"].items():
            assert f"DOMAIN_OK {card} {ds}" in text
            ids = np.array_split(np.arange(spec["n"]), [spec["split"]])[card]
            for name, (_, n) in spec["arrays"].items():
                for kind in ["pilot", "source"] if ds == SHAPE else ["source"]:
                    u = {
                        "campaign": campaign,
                        "card": card,
                        "dataset": ds,
                        "condition": name,
                        "kind": kind,
                    }
                    data = blocks.pop(unit_key(u))["data"]
                    expected = spec["pilot_ids"] if kind == "pilot" else ids
                    with np.load(io.BytesIO(data), allow_pickle=False) as z:
                        np.testing.assert_array_equal(z["ids"], expected)
                        a, idx = z["logits"], z["fps"]
                        assert a.shape == (len(expected), spec["head"]["num_classes"])
                        assert a.dtype == np.float32 and np.isfinite(a).all()
                        assert idx.shape == (len(a), 1024) and idx.dtype == np.uint16
                        assert (idx[:, 0] == 0).all() and idx.max() < n
                        t, mem = float(z["seconds"]), float(z["peak_mib"])
                        assert 0 < t < 5100 and 0 < mem < 15360
                        if kind == "pilot":
                            assert (
                                sha(a.argmax(1).astype("u1").tobytes())
                                == spec["pilot"][name]
                            )
                            rows[kind, name].append((a, idx))
                        else:
                            rows[kind, name].append(
                                (
                                    a,
                                    t,
                                    mem,
                                    idx[np.isin(ids, spec.get("pilot_ids", []))],
                                )
                            )
        assert not blocks
    result["receipts"] = 104
    predictions = {}
    for ds, spec in REG["panel"].items():
        for name in spec["arrays"]:
            logits, times, peaks, samples = zip(*rows["source", name])
            z = np.concatenate(logits)
            assert len(z) == spec["n"]
            if ds == SHAPE:
                ix = spec["pilot_ids"]
                first, second = rows["pilot", name]
                for a, idx in (first, second):
                    np.testing.assert_array_equal(z[ix].argmax(1), a.argmax(1))
                    np.testing.assert_array_equal(
                        np.concatenate(samples), idx[np.argsort(ix)]
                    )
                result["pilot"].append(
                    {
                        "name": name,
                        "n": len(ix),
                        "changed": 0,
                        "max_abs_logit": float(np.abs(z[ix] - first[0]).max()),
                    }
                )
            predictions[name] = (z.argmax(1), sum(times), max(peaks))
    return predictions, result


def sensitivity(y, predictions, batch):
    # Upper bound only. No remapping is used to score or select the model.
    pred = np.stack(predictions)
    ok = pred == y
    conf = np.zeros((y.max() + 1,) * 2, dtype=int)
    np.add.at(conf, (np.broadcast_to(y, pred.shape), pred), 1)
    best = conf[linear_sum_assignment(-conf)].sum()
    assert best >= conf.trace() == ok.sum() and conf.sum() == ok.size
    keep = len(y) // 16 * 16
    assert len(y) - keep == 5
    return {
        "total_correct": int(ok.sum()),
        "permutation_upper_correct": int(best),
        "total_predictions": ok.size,
        "tail5_correct": int(ok[:, keep:].sum()),
        "ordered_drop5_delta_pp": float((ok[:, :keep].mean() - ok.mean()) * 100),
        "batch": batch,
        "ordered_batch_macro_pct": float(
            100
            * np.mean([ok[:, i : i + batch].mean() for i in range(0, len(y), batch)])
        ),
        "last_batch_correct": int(ok[:, len(y) // batch * batch :].sum()),
    }


def historical_scan(path, y):
    previous = E / "lion_scan_surface_pm_20261202"
    info = read(previous / "verified.json")["raw_source_archive"]
    assert info["model_state_sha256"] == REG["panel"][SCAN]["state"]
    assert file_identity(path)["sha256"] == info["sha256"]
    with (previous / "per_corruption.csv").open() as f:
        old = {r["corruption"]: int(r["source_raw"]) for r in csv.DictReader(f)}
    preds = {}
    with ZipFile(path) as z:
        assert z.testzip() is None
        index = json.loads(z.read("config.json"))["methods"].index("source_raw")
        for c in KINDS[1:]:
            parts = []
            for start in range(0, len(y), info["batch_size"]):
                key = f"pointmae_{c}_{start:04}"
                item = json.loads(z.read(key + ".json"))
                data = z.read("data_" + item["sha256"] + ".npz")
                assert sha(data) == item["sha256"] and len(data) == item["bytes"]
                with np.load(io.BytesIO(data), allow_pickle=False) as b:
                    ids = np.arange(start, min(len(y), start + info["batch_size"]))
                    assert b["checkpoint_key"].item() == key == item["key"]
                    np.testing.assert_array_equal(ids, b["ids"])
                    np.testing.assert_array_equal(y[ids], b["labels"])
                    v = b["pointmae"][:, index]
                    assert v.shape == (len(ids), 15) and np.isfinite(v).all()
                    parts.append(v.argmax(1))
            preds[c] = np.concatenate(parts)
            assert (preds[c] == y).sum() == old[c]
    assert len(preds) == 15 and sum(old.values()) == 2970
    return preds


def main(raw, scan, shape, history, dest):
    assert REG["data"] == sha((HERE / "data.json").read_bytes())
    assert REG["reserved"] == sha((HERE / "reserved.json").read_bytes())
    assert reserve() == read(HERE / "reserved.json")
    preds, report = load(raw)
    details, summary, classes, effects = [], [], [], []
    for ds, root in [(SHAPE, shape), (SCAN, scan)]:
        verify_identity(root / "label.npy", DATA["labels"][ds])
        y = np.load(root / "label.npy", allow_pickle=False).reshape(-1)
        assert np.bincount(y).tolist() == DATA["labels"][ds]["counts"]
        spec = REG["panel"][ds]
        batch = 256 if ds == SHAPE else 64
        prefix = "shape_" if ds == SHAPE else "archive_"
        names = KINDS[1:] if ds == SHAPE else ["gaussian"]
        report[ds] = {
            "clean": sensitivity(y, [preds[prefix + "original"][0]], batch),
            "all15" if ds == SHAPE else "gaussian": sensitivity(
                y, [preds[prefix + c][0] for c in names], batch
            ),
        }
        ok = {}
        totals = defaultdict(list)
        for name in spec["arrays"]:
            pred, seconds, mem = preds[name]
            ok[name] = pred == y
            if ds == SHAPE:
                method, seed, c = "source", 0, name.removeprefix("shape_")
            elif name.startswith("archive"):
                method, seed, c = "archive", 0, name.split("_")[1]
            else:
                key, kind, size = name.split("_")
                method, seed, c = "nested_" + size, int(key[1:]), kind.rstrip("58")
            sev = (
                0
                if c == "original"
                else 8
                if name.startswith("s") and "gaussian8" in name
                else 5
            )
            base = {
                "run_id": RUN,
                "dataset": ds,
                "severity": sev,
                "method": method,
                "seed": seed,
            }
            row = dict(
                **base,
                corruption=c,
                n_examples=len(y),
                n_correct=int(ok[name].sum()),
                accuracy=ok[name].mean(),
                runtime_seconds=seconds,
                peak_gpu_memory_mb=mem,
                status="complete",
            )
            details.append(row)
            totals[tuple(base.items())].append(row)
        for key, items in totals.items():
            total = sum(v["n_examples"] for v in items)
            hits = sum(v["n_correct"] for v in items)
            summary.append(
                dict(
                    key,
                    n_corruptions=len(items),
                    macro_accuracy=np.mean([v["accuracy"] for v in items]),
                    total_examples=total,
                    total_correct=hits,
                    micro_accuracy=hits / total,
                    total_runtime_seconds=sum(v["runtime_seconds"] for v in items),
                    status="complete",
                )
            )
        if ds == SHAPE:
            pilot = spec["pilot_ids"]
            full = np.stack([ok["shape_" + c] for c in KINDS[1:]])
            assert full.size == 153915 and int(full[:, pilot].sum()) == 350
            clean = preds["shape_original"][0]
            for i in range(55):
                mask = y == i
                votes = np.bincount(clean[mask], minlength=55)
                classes.append(
                    {
                        "label": i,
                        "n": mask.sum(),
                        "clean_correct": votes[i],
                        "clean_mode": votes.argmax(),
                        "clean_mode_n": votes.max(),
                        "all15_correct": full[:, mask].sum(),
                        "all15_pct": 100 * full[:, mask].mean(),
                        "pilot_n": mask[pilot].sum(),
                    }
                )
            rates = np.array([x["all15_pct"] for x in classes])
            report["shape"] = {
                "clean_pct": float(100 * (clean == y).mean()),
                "all15_pct": float(100 * full.mean()),
                "class_macro_pct": float(rates.mean()),
                "at_pilot_frequencies_pct": float(rates[y[pilot]].mean()),
                "pilot_pct": float(100 * full[:, pilot].mean()),
                "modal_diagonal": sum(
                    int(x["label"] == x["clean_mode"]) for x in classes
                ),
            }
        else:
            past = historical_scan(history, y)
            report[ds]["historical_all15"] = sensitivity(y, list(past.values()), 64)
            report[ds]["historical_gaussian_prediction_changes"] = int(
                np.sum(past["gaussian"] != preds["archive_gaussian"][0])
            )

            def grid(kind, n, ok=ok):
                return np.stack([ok[f"s{i}_{kind}_{n}"] for i in range(3)])

            for kind, a, b in [
                (c + "_2048_minus_1024", grid(c, 2048), grid(c, 1024))
                for c in ("original", "gaussian5", "gaussian8")
            ] + [
                (f"sev8_minus_5_{n}", grid("gaussian8", n), grid("gaussian5", n))
                for n in (1024, 2048)
            ]:
                effects.append(
                    dict(
                        contrast=kind,
                        **compare(a, b),
                        candidate_pct=100 * a.mean(),
                        reference_pct=100 * b.mean(),
                        sd_pp=100 * (a.mean(1) - b.mean(1)).std(ddof=1),
                        seed_deltas="|".join(
                            f"{x * 100:.4f}" for x in a.mean(1) - b.mean(1)
                        ),
                    )
                )
    assert len(details) == 36 and len(summary) == 22
    dest.mkdir()
    for name, rows in (
        ("per_corruption", details),
        ("summary", summary),
        ("classes", classes),
        ("effects", effects),
    ):
        write(dest / (name + ".csv"), rows)
    (dest / "report.json").write_text(json.dumps(report, indent=2))
    print(report["shape"], report["telemetry"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(*map(Path, sys.argv[1:]))
