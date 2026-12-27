"""Validate both T4 receipts and score the locked single-seed readouts on the host."""

import csv
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from cloudfixer_store import MountStore, canonical, load_units, sha, unit_key
from scripts.check_lion_kaggle import telemetry
from scripts.recount_lion_paper import compare, pm, write
from scripts.run_lion_paper import KINDS

HERE = Path(__file__).resolve().parent
REG = json.loads((HERE / "registration.json").read_bytes())
SCORES = {
    "T5_PM": "N5",
    "gradient": "G8",
    "fixed": "F8",
    "cheap": "P8",
    "unguided": "U8",
}
SPEED = ("T5", "T8", "prox_terminal", "gradient", "cheap", "early", "fixed", "unguided")
TRACE = ("T5", "gradient", "local_only", "cheap", "fixed")
EFFECTS = (
    ("P8_PM", "N5_end"),
    ("P8_PM", "G8_PM"),
    ("P8_end", "G8_end"),
    ("P8_PM", "F8_PM"),
    ("P8_PM", "U8_PM"),
    ("P8_PM", "P8_end"),
    ("P8_PM", "FPS4"),
    ("early", "P8_PM"),
    ("early", "N5_end"),
    ("early", "P8_2"),
    ("P8_PM", "N5_PM"),
    ("G8_PM", "N5_end"),
    ("G8_end", "N5_end"),
    ("P8_end", "N5_end"),
    ("F8_PM", "U8_PM"),
    ("F8_PM", "N5_end"),
    ("P8_PM", "src"),
    ("N5_end", "src"),
    ("G8_PM", "G8_end"),
    ("N5_PM", "N5_end"),
)


def tensor(z, k, shape):
    a = z[k]
    assert a.shape == shape and np.isfinite(a).all(), (k, a.shape, shape)
    return a


def decisions(z, n):
    preds = {"src": tensor(z, "src", (16, n)).argmax(-1)}
    for arm, key in SCORES.items():
        v = tensor(z, arm, (16, 7 if arm == "cheap" else 4, n))
        preds[key + "_end"] = v[:, 3].argmax(-1)
        preds[key + "_PM"] = pm(v[:, :4])
        if arm == "cheap":
            for i, t in enumerate((2, 4, 6)):
                preds["P8_" + str(t)] = v[:, i].argmax(-1)
            preds["FPS4"] = pm(v[:, 3:])
            preds["early"] = pm(v[:, :3])
    return preds


def table(ds, y, pred, tables):
    ok = {k: m == y for k, m in pred.items()}
    for label, sl in [("all15", slice(1, None)), ("clean", slice(0, 1))]:
        for arm, z in ok.items():
            x = z[sl]
            tables["scores"].append(
                {
                    "dataset": ds,
                    "group": label,
                    "method": arm,
                    "n": x.size,
                    "correct": x.sum(),
                    "accuracy_pct": 100 * x.mean(),
                }
            )
        for a, b in EFFECTS:
            x, z = ok[a][sl], ok[b][sl]
            delta = compare(x, z)
            assert x.sum() - z.sum() == delta["repair"] - delta["harm"]
            net = (x.astype(int) - z).sum(1)
            tables["effects"].append(
                dict(
                    dataset=ds,
                    group=label,
                    method=a,
                    reference=b,
                    **delta,
                    win=(net > 0).sum(),
                    tie=(net == 0).sum(),
                    loss=(net < 0).sum(),
                )
            )
    for i, c in enumerate(KINDS):
        tables["conditions"].append(
            dict(
                dataset=ds,
                condition=c,
                n=len(y),
                **{k: a[i].sum() for k, a in ok.items()},
            )
        )


def read_block(records, ds, c, kind, card, start, spec):
    campaign, blocks = records[card]
    u = {
        "campaign": campaign,
        "dataset": ds,
        "condition": c,
        "kind": kind,
        "start": start,
        "card": card,
    }
    data = blocks.pop(unit_key(u))["data"]
    z = np.load(io.BytesIO(data), allow_pickle=False)
    count = 16 if kind == "paired" else 1
    np.testing.assert_array_equal(z["ids"], spec["ids"][start : start + count])
    return z


def read_time(z, n, ds, c, card, tables):
    for name in SPEED:
        k = {"early": 3, "T5": 1, "T8": 1, "prox_terminal": 1}.get(name, 4)
        v = tensor(z, name, (1, k, n))
        perf = tensor(z, name + "_perf", (2,))
        gpu = tensor(z, name + "_pred", (1, 1)).item()
        assert min(perf) > 0 and 0 <= gpu < n
        tables["timing_blocks"].append(
            {
                "dataset": ds,
                "card": card,
                "condition": c,
                "arm": name,
                "ms": perf[0],
                "peak_mib": perf[1],
                "cpu_vote_change": int(pm(v).item() != gpu),
            }
        )
    for name in TRACE:
        m = 5 if name == "T5" else 8
        tensor(z, name + "_trace", (1, 1 if name == "T5" else 4, n))
        a = tensor(z, name + "_ms", (m, 4))
        assert (a >= 0).all() and (a[:, 0] > 0).all()
        assert ((a[:, 2] > 0) == (name in ("T5", "gradient", "local_only"))).all()
        prior, scd, bwd, step = a.sum(0)
        tables["trace_blocks"].append(
            {
                "dataset": ds,
                "card": card,
                "condition": c,
                "arm": name,
                "prior_ms": prior,
                "scd_ms": scd,
                "backward_ms": bwd,
                "update_ms": step,
            }
        )
    tables["parity"].append(
        {
            "dataset": ds,
            "card": card,
            "condition": c,
            "n": 1,
            "changes": int(pm(z["early"])[0] != pm(z["cheap"][:, :3])[0]),
            "max_abs": np.abs(z["early"] - z["cheap"][:, :3]).max(),
        }
    )


def run(root, raw, dest):
    assert json.loads((raw / "exit.json").read_bytes()) == {"0": 0, "1": 0}
    log = (raw / (REG["id"].split("/")[1] + ".log")).read_bytes()
    output = "".join(
        line["data"] for line in json.loads(log) if line["stream_name"] == "stdout"
    )
    assert "BOTH_COMPLETE" in output
    with (raw / "gpu.csv").open() as f:
        reader = csv.reader(f, skipinitialspace=True)
        assert next(reader) == [
            "utc",
            "index",
            "name",
            "util_percent",
            "used_mib",
            "total_mib",
            "power_w",
        ]
        util = telemetry(reader)
    tables = defaultdict(list)
    records = []
    for i in range(2):
        assert f"NATIVE_OK {i} " in output and f"PILOT_OK {i}" in output
        for ds in REG["panel"]:
            assert f"DOMAIN_OK {i} {ds}" in output
        folder = raw / str(i) / "pilot3"
        assert folder.is_dir()
        store = MountStore(folder)
        cfg = json.loads(store.get("config.json"))
        assert cfg["source"] == REG["source_zip"] == sha(store.get("source.zip"))
        assert (
            cfg["panel"] == REG["panel"]
            and cfg["batch"] == 16
            and cfg["seed"] == 0
            and cfg["card"] == i
        )
        campaign = sha(canonical(cfg))
        records.append((campaign, load_units(store, campaign)))
        assert len(records[-1][1]) == 141
    for ds, spec in REG["panel"].items():
        blob = (root / (ds + ".json")).read_bytes()
        assert sha(blob) == REG["local_panels"][ds]
        local = json.loads(blob)
        y = np.array(local.pop("labels"))
        n = spec["heads"][0]["num_classes"]
        assert (
            all(spec[k] == v for k, v in local.items()) and len(set(local["ids"])) == 64
        )
        assert y.shape == (64,) and set(y) == set(range(n))
        pred = defaultdict(lambda: np.full((16, 64), -1, dtype=int))
        for i, c in enumerate(KINDS):
            for start in range(0, 64, 16):
                card = start // 16 % 2
                with read_block(records, ds, c, "paired", card, start, spec) as z:
                    assert z["state"].shape == (3,) and all(
                        re.fullmatch("[a-f0-9]{64}", h) for h in z["state"]
                    )
                    for name, cls in decisions(z, n).items():
                        pred[name][i, start : start + 16] = cls
                    if i == 0:
                        e = tensor(z, "early_check", (16, 3, n))
                        p = z["cheap"][:, :3]
                        tables["parity"].append(
                            {
                                "dataset": ds,
                                "card": card,
                                "condition": c,
                                "n": 16,
                                "changes": (pm(e) != pm(p)).sum(),
                                "max_abs": np.abs(e - p).max(),
                            }
                        )
            if i:
                for card in (0, 1):
                    with read_block(records, ds, c, "time", card, 0, spec) as z:
                        read_time(z, n, ds, c, card, tables)
        assert all((a >= 0).all() and (a < n).all() for a in pred.values())
        table(ds, y, pred, tables)
        for name, arms, cols in [
            ("timing_blocks", SPEED, ["ms", "peak_mib"]),
            ("trace_blocks", TRACE, ["prior_ms", "scd_ms", "backward_ms", "update_ms"]),
        ]:
            for arm in arms:
                rows = [
                    r for r in tables[name] if (r["dataset"], r["arm"]) == (ds, arm)
                ]
                assert len(rows) == 30
                for metric in cols:
                    x = np.array([r[metric] for r in rows])
                    tables["timing"].append(
                        {
                            "dataset": ds,
                            "arm": arm,
                            "metric": metric,
                            "mean": x.mean(),
                            "sd": x.std(ddof=1),
                            "median": np.median(x),
                            "p95": np.percentile(x, 95),
                            "maximum": x.max(),
                            "gpu0": x[::2].mean(),
                            "gpu1": x[1::2].mean(),
                        }
                    )
    assert all(not blocks for _, blocks in records)
    report = {
        "log_sha256": sha(log),
        "campaigns": [c for c, _ in records],
        "telemetry": util,
        "files": {},
    }
    dest.mkdir(exist_ok=False)
    for k, rows in tables.items():
        path = dest / (k + ".csv")
        write(path, rows)
        report["files"][k] = {"rows": len(rows), "sha256": sha(path.read_bytes())}
    (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    run(*map(Path, sys.argv[1:]))
