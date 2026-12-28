"""Registered 128-object panels, five trajectories, independent timing and CUDA traces."""

import gc
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pilot import CHECKPOINTS, SCORE, apply_backend_policy, base, inputs, marks, ops

from cloudfixer_store import MountStore, canonical, commit_unit, sha

ROOT = Path(__file__).resolve().parent
SPEED = ("T5", "gradient", "cheap")
SEEDS = (0, 1, 2)


def domain(ds, spec, card, store, campaign, deadline, first):
    path = spec["heads"][0]["pointmae_checkpoint"]
    CHECKPOINTS[ds] = (Path(path).name, spec["assets"][path])
    assert "labels" not in spec and len(spec["ids"]) == base.N == 128
    arrays = base.read_panel(ROOT, ds, spec)
    lion, heads = base.load_models(ds, ROOT, spec)
    assert len(heads) == 1
    classes = spec["heads"][0]["num_classes"]
    print("LOADED", card, ds, spec["states"], flush=True)

    def save(c, seed, kind, items):
        buf = io.BytesIO()
        np.savez_compressed(buf, **items)
        unit = {
            "campaign": campaign,
            "dataset": ds,
            "card": card,
            "kind": kind,
            "condition": c,
            "seed": seed,
        }
        commit_unit(store, unit, buf.getvalue())
        print("COMMIT", card, ds, kind, c, seed, round(time.time()), flush=True)

    def run(a, batch, ids, draw, votes=False):
        if time.time() >= deadline:
            raise TimeoutError("validation deadline")
        return base.infer(a, lion, ops, heads, ds, batch, ids, draw, votes=votes)

    def paired(c, seed, start, order):
        raw = arrays[c][start : start + 16]
        ids = spec["ids"][start : start + 16]
        draw = seed * 100000 + start
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tic = time.perf_counter()
        batch = inputs(raw, draw, lion)
        state = base.digest_state(batch[3])
        row = {"ids": np.array(ids), "draw": draw, "state": np.array(state)}
        with base.isolated_probe([lion.vae, lion.priors, *heads]):
            cloud = torch.from_numpy(np.ascontiguousarray(raw)).cuda()
            source = heads[0](base.native_fps(cloud)[0])
            assert torch.isfinite(source).all()
            row["src"] = source.detach().cpu().numpy()
        for a in base.arm_order(SCORE, order):
            v = run(a, batch, ids, draw, votes=True)
            assert v.shape == (16, 1, 7, classes) and torch.isfinite(v).all()
            assert state == base.digest_state(batch[3])
            row[a] = v.detach().cpu().numpy()[:, 0]
            del v
        row["seconds"] = time.perf_counter() - tic
        row["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        return row

    def timings(c, start, n, order):
        raw = arrays[c][start : start + n]
        ids = spec["ids"][start : start + n]
        row = {"ids": np.array(ids)}
        for a in base.arm_order(SPEED, order):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tic = time.perf_counter()
            v = run(a, inputs(raw, start, lion), ids, start)
            pred = v.softmax(-1).mean(2).argmax(-1)
            torch.cuda.synchronize()
            row[a + "_perf"] = np.array(
                [
                    (time.perf_counter() - tic) * 1000,
                    torch.cuda.max_memory_allocated() / 2**20,
                ]
            )
            assert torch.isfinite(v).all()
            row[a] = v.detach().cpu().numpy()[:, 0]
            row[a + "_pred"] = pred.cpu().numpy()
            del v, pred
        batch = inputs(raw, start, lion)
        for a in base.arm_order(SPEED, order):
            steps, reads = (5, 1) if a == "T5" else (8, 4)
            with marks.record() as log:
                v, counts = base.counted_call(
                    lion, heads, lambda a=a: run(a, batch, ids, start)
                )
            torch.cuda.synchronize()
            row[a + "_ms"] = marks.elapsed(log, steps, a != "cheap")
            assert counts == [steps, reads, reads] and torch.isfinite(v).all()
            row[a + "_counts"] = np.array(counts)
            row[a + "_trace"] = v.detach().cpu().numpy()[:, 0]
            del v
        return row

    # Warm up outside all recorded blocks and check the separate terminal-only path.
    warm = inputs(arrays["upsampling"][:1], 8000, lion)
    for a in (*SCORE, "T5"):
        v = run(a, warm, spec["ids"][:1], 8000, votes=a != "T5")
        assert torch.isfinite(v).all()
    del warm, v
    start = card * 16
    for i, c in enumerate(base.KINDS):
        for seed in SEEDS:
            rows = []
            for j in range(4):
                row = paired(c, seed, start + 32 * j, 12 * i + 4 * seed + j + card)
                rows.append(row)
                if first and i == seed == 0 and j == 1:
                    estimate = sum(r["seconds"] for r in rows) / 2 * 574 + 4600
                    peak = max(r["peak_mib"] for r in rows)
                    print(
                        "CALIBRATION",
                        card,
                        estimate,
                        peak,
                        deadline - time.time(),
                        flush=True,
                    )
                    if (
                        estimate > deadline - time.time()
                        or peak * 2**20 > 0.75 * torch.cuda.mem_get_info()[1]
                    ):
                        raise RuntimeError("insufficient budget")
            save(
                c, seed, "paired", {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            )
        if i:
            for n in (1, 16):
                rows = [
                    timings(c, start + j, n, 3 * i + j + card)
                    for j in range(3 if n == 1 else 1)
                ]
                save(
                    c,
                    0,
                    "time" + str(n),
                    {k: np.stack([r[k] for r in rows]) for k in rows[0]},
                )
    assert [base.source.state_hash(m) for m in (lion.vae, lion.priors, *heads)] == spec[
        "states"
    ]
    print("DOMAIN_OK", card, ds, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    card, folder, deadline = sys.argv[1:]
    card = int(card)
    assert (
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "Tesla T4"
        and card in (0, 1)
    )
    store = MountStore(Path(folder))
    panel = json.loads((ROOT / "panel.json").read_bytes())
    cfg = {
        "panel": panel,
        "card": card,
        "backend": apply_backend_policy("controlled"),
        "source": sha(store.get("source.zip")),
        "seeds": SEEDS,
        "batch": 16,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
    }
    campaign = sha(canonical(cfg))
    store.put("config.json", canonical(cfg))
    for ds in ("shapenet_c", "modelnet40_c", "scanobjectnn_c"):
        domain(
            ds, panel[ds], card, store, campaign, float(deadline), ds == "shapenet_c"
        )
        gc.collect()
        torch.cuda.empty_cache()
    print("VALIDATION_OK", card, flush=True)
