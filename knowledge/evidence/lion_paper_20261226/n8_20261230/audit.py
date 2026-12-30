"""Validate one finished offline job and preserve per-type predictions before aggregation."""
import csv
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from cloudfixer_store import MountStore, canonical, load_units, sha, unit_key
from knowledge.evidence.lion_paper_20261226.n8_20261230.mirror import collect, unpack
from knowledge.evidence.lion_paper_20261226.n8_20261230.pack import HERE, SH, digest, read
from knowledge.evidence.lion_paper_20261226.n8_20261230.prepare import labels
from scripts.check_lion_kaggle import telemetry
from scripts.recount_lion_paper import pm, write


def audit(root, part, out):
    torch.set_num_threads(1)
    folder = root / part
    raw = folder / "raw1"
    reg = read(HERE / (part + ".json"))
    slug = reg["metadata"]["id"].split("/")[1]
    assert reg == read(folder / "registration.json")
    assert reg["source_zip"] == digest(folder / "runtime.zip")
    meta = read(folder / "readback1/kernel-metadata.json")
    assert meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    assert meta["id"] == reg["metadata"]["id"] and meta["machine_shape"] == "NvidiaTeslaT4"
    assert digest(folder / "readback1" / meta["code_file"]) == reg["driver"]
    assert "KernelWorkerStatus.COMPLETE" in (folder / "closed.log").read_text()
    assert read(raw / "exit.json") == {"0": 0, "1": 0}
    log = raw / (slug + ".log")
    stream = read(log)
    text = "".join(t["data"] for t in stream if t["stream_name"] == "stdout")
    assert "BOTH_COMPLETE" in text and "PARTIAL" not in text
    assert all("INPUT_OK " + k in text for k in reg["inputs"])
    with (raw / "gpu.csv").open() as f:
        next(f)
        gpu = telemetry(csv.reader(f, skipinitialspace=True))
    assert gpu["both_active_pct"] > 0
    report = dict(job=reg["metadata"]["id"]+"/1", log_sha256=digest(log), telemetry=gpu,
                  receipts=0, decisions=0, calibration=[], campaigns=[], arms={}, mirrored=0)
    collect(folder, text)
    arms = {}
    y = {}
    for ds, spec in reg["panel"].items():
        y[ds] = labels(root, ds)
        for c in spec["kinds"]:
            arms[ds, c] = np.full((spec["n"], 3 if ds == SH else 1), -1, dtype=int)
    times = []
    for card in (0, 1):
        for check in ("NATIVE_OK", "N8_OK"):
            assert f"{check} {card}" in text
        store = MountStore(raw / str(card) / "n8")
        cfg = json.loads(store.get("config.json"))
        assert cfg["source"] == reg["source_zip"] == sha(store.get("source.zip"))
        assert cfg["panel"] == reg["panel"] and cfg["card"] == card
        assert cfg["device"] == "Tesla T4" and cfg["batch"] == 16 and cfg["seed"] == 0
        env = {k: cfg[k] for k in ("torch", "cuda", "device", "backend")}
        assert report.setdefault("environment", env) == env
        campaign = sha(canonical(cfg))
        report["campaigns"].append(campaign)
        units = load_units(store, campaign)
        assert set(store.keys("data_")) == {v["payload"] for v in units.values()}
        for ds, spec in reg["panel"].items():
            assert f"DOMAIN_OK {card} {ds}" in text
            (line,) = [ln for ln in text.splitlines() if ln.startswith(f"CALIBRATION {card} {ds} ")]
            estimate, peak, left = map(float, line.split()[3:])
            assert 0 < estimate <= left <= 39600 and 0 < peak <= 11520
            report["calibration"].append(line)
            n, classes = spec["n"], spec["heads"][0]["num_classes"]
            starts = list(range(card*16, n, 32))
            for c in spec["kinds"]:
                grid = arms[ds, c]
                for j in range(0, len(starts), 8):
                    u = dict(campaign=campaign, card=card, dataset=ds, condition=c, offset=j)
                    key = unit_key(u)
                    sl = starts[j:j+8]
                    ids = np.concatenate([np.arange(start, min(n, start+16)) for start in sl])
                    assert (grid[ids] == -1).all()
                    with np.load(io.BytesIO(units.pop(key)["data"]), allow_pickle=False) as z:
                        np.testing.assert_array_equal(z["ids"], ids)
                        np.testing.assert_array_equal(z["start"], sl)
                        assert z["state"].shape == (len(sl), 3)
                        assert all(re.fullmatch("[a-f0-9]{64}", h) for h in z["state"].flatten())
                        for k in ("peak", "elapsed", "encode_s", *(a+"_s" for a in spec["arms"])):
                            assert z[k].shape == (len(sl),) and np.isfinite(z[k]).all() and (z[k]>0).all()
                        assert z["peak"].max() <= 11520
                        for a in spec["arms"]:
                            reads = 1 if a == "T8" else 4
                            v, ms = z[a], z[a+"_ms"]
                            assert v.dtype == np.float32 and v.shape == (len(ids), reads, classes)
                            assert np.isfinite(v).all() and ms.shape == (len(sl), 8, 4)
                            assert np.isfinite(ms).all() and (ms >= 0).all() and (ms[:,:,0] > 0).all()
                            assert ((ms[:,:,2] > 0) == (a == "T8")).all()
                            np.testing.assert_array_equal(z[a+"_calls"], np.tile([8,reads,reads], (len(sl),1)))
                            logits = torch.from_numpy(v).double()
                            pred = v[:, -1].argmax(-1)
                            np.testing.assert_array_equal(pred, logits[:,-1].argmax(-1).numpy())
                            grid[ids, 0 if a == "T8" else 1] = pred
                            if a == "cheap":
                                grid[ids, 2] = pm(v)
                                np.testing.assert_array_equal(grid[ids, 2], logits.softmax(-1).mean(1).argmax(-1).numpy())
                            times.append(dict(dataset=ds, condition=c, card=card, offset=j, arm=a, n=len(ids),
                                              encode_s=z["encode_s"].sum(), infer_s=z[a+"_s"].sum(),
                                              backward_ms=ms[:,:,2].sum(), peak_mib=z["peak"].max()))
                    p = folder / "checkpoints" / key
                    if p.exists():
                        record = read(p)
                        assert record["unit"] == u
                        idx, mirror = unpack(record, spec)
                        np.testing.assert_array_equal(ids, idx)
                        np.testing.assert_array_equal(grid[ids], mirror)
                        report["mirrored"] += 1
                    report["receipts"] += 1
                    report["decisions"] += len(ids)
        assert not units
    out.mkdir()
    rows, arrays = [], {}
    for (ds, c), pred in arms.items():
        assert (pred >= 0).all() and np.all(pred < reg["panel"][ds]["heads"][0]["num_classes"])
        arrays[ds+"_"+c] = pred.astype("u1")
        row = dict(dataset=ds, condition=c, n=len(pred))
        row.update(zip(["N8_end", "P8_end", "P8_PM"], (pred==y[ds][:, None]).sum(0)))
        rows.append(row)
    for a in ("T8", "cheap"):
        group = [r for r in times if r["arm"]==a]
        if group:
            report["arms"][a] = {k:float(sum(r[k] for r in group)) for k in ("n","encode_s","infer_s","backward_ms")}
            report["arms"][a]["peak_mib"] = float(max(r["peak_mib"] for r in group))
    write(out / "conditions.csv", rows)
    write(out / "timings.csv", times)
    np.savez_compressed(out / "predictions.npz", **arrays)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(part, report["receipts"], report["mirrored"], report["decisions"], gpu)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
