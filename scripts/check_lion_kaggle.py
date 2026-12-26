"""Verify a retrieved two-T4 run before scoring. No labels or GPU needed."""

import csv
import io
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import MountStore, canonical, load_units, sha, unit_key
from scripts.kaggle_lion_paper import DATASETS, RUN
from scripts.run_lion_paper import ARMS, TIMED, N5, KINDS, draws


def check_grid(folder, ds, spec, digest):
    assert folder.is_dir()
    store = MountStore(folder)
    cfg = json.loads(store.get("config.json"))
    assert cfg["dataset"] == ds and cfg["spec"] == spec and cfg["run_id"] == RUN
    assert cfg["device"] == "Tesla T4" and cfg["batch"] == 16
    assert cfg["source"] == digest == sha(store.get("source.zip"))
    assert cfg["seeds"] == [0, 1, 2] and cfg["timing_repeats"] == 3
    for key, names in (
        ("arms", ARMS),
        ("timed", TIMED),
        ("n5", N5),
        ("conditions", KINDS),
    ):
        assert cfg[key] == list(names)
    campaign = sha(canonical(cfg))
    blocks = load_units(store, campaign)
    assert len(blocks) == 336
    classes = spec["heads"][0]["num_classes"]
    for phase, n in (("paired", 16), ("timing1", 1), ("timing16", 16)):
        for i, unit in enumerate(draws(phase, n)):
            receipt = blocks.pop(unit_key(dict(unit, campaign=campaign)))
            with np.load(io.BytesIO(receipt["data"]), allow_pickle=False) as row:
                start = unit["start"]
                np.testing.assert_array_equal(
                    row["ids"], spec["ids"][start : start + n]
                )
                assert row["draw"].item() == unit["seed"] * 100000 + start
                if phase == "paired":
                    assert row["state"].shape == (3,) and all(
                        re.fullmatch("[a-f0-9]{64}", s) for s in row["state"]
                    )
                    assert (
                        row["shadow"].shape == (8, 4)
                        and np.isfinite(row["shadow"]).all()
                    )
                    for arm in ARMS:
                        logits = row[arm]
                        assert (
                            logits.shape == (n, 2, 7, classes)
                            and np.isfinite(logits).all()
                        )
                        if i == 0:
                            np.testing.assert_array_equal(
                                row[arm + "_counts"], [5 if arm in N5 else 8, 4, 7, 7]
                            )
                    if i == 0:
                        for arm in (
                            "T5",
                            "P5",
                            "T5_PM",
                            "P5_PM",
                            "gradient",
                            "cheap",
                            "style_frozen",
                            "local_only",
                        ):
                            repeat = row["repeat_" + arm]
                            assert (
                                repeat.shape
                                == (n, 2, 1 if arm in ("T5", "P5") else 4, classes)
                                and np.isfinite(repeat).all()
                            )
                else:
                    for arm in TIMED:
                        logits, perf, pred = (
                            row[arm],
                            row[arm + "_perf"],
                            row[arm + "_pred"],
                        )
                        votes = 4 if arm in ARMS or arm == "terminal4" else 1
                        assert (
                            logits.shape == (n, 1, votes, classes)
                            and np.isfinite(logits).all()
                        )
                        assert (
                            perf.shape == (2,)
                            and np.isfinite(perf).all()
                            and (perf > 0).all()
                        )
                        assert (
                            pred.shape == (n, 1)
                            and ((pred >= 0) & (pred < classes)).all()
                        )
    assert not blocks
    return campaign


def telemetry(rows):
    samples = {}
    for stamp, index, name, util, used, total, power in rows:
        assert name == "Tesla T4" and index in ("0", "1")
        assert 0 <= int(util) <= 100 and 0 <= int(used) <= int(total)
        pair = samples.setdefault(stamp, {})
        assert index not in pair
        pair[index] = int(util)
    assert samples and all(set(pair) == {"0", "1"} for pair in samples.values())
    values = np.array([[pair["0"], pair["1"]] for pair in samples.values()])
    return dict(
        samples=len(values),
        mean_utilization_pct=values.mean(0).tolist(),
        both_active_pct=100 * float((values > 0).all(1).mean()),
    )


def check(raw):
    evidence = ROOT / "knowledge/evidence/lion_paper_20261226"
    panel = json.loads((evidence / "panel.json").read_bytes())
    job = json.loads((evidence / "kaggle_submission.json").read_bytes())["submission"]
    assert json.loads((raw / "exit.json").read_bytes()) == dict.fromkeys(DATASETS, 0)
    log = raw / (job["job"].split("/")[1] + ".log")
    text = "".join(
        item["data"]
        for item in json.loads(log.read_bytes())
        if item["stream_name"] == "stdout"
    )
    assert "BOTH_COMPLETE" in text
    for i, ds in enumerate(DATASETS):
        assert f"NATIVE_OK {i} " in text and f"WORKER {ds} {i} " in text
        assert f"LION_GRID_COMPLETE {ds}" in text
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
        stats = telemetry(reader)
    return dict(
        campaigns={
            ds: check_grid(raw / ds / RUN, ds, panel[ds], job["source_zip"])
            for ds in DATASETS
        },
        worker_telemetry=stats,
        log_sha256=sha(log.read_bytes()),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
