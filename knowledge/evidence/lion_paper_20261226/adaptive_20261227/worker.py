"""Offline single-example benchmark. One CUDA device per worker, no labels."""

import gc
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import utilities_3dd_tta as ops
from cloudfixer_store import MountStore, canonical, commit_unit, sha
from knowledge.evidence.lion_paper_20261226.adaptive_20261227.live import (
    ARMS,
    LIMIT,
    rule,
)
from scripts import run_lion_paper as base
from scripts.diagnose_decoded_spectral import apply_backend_policy
from scripts.verify_multibackbone_pointmae_parity import CHECKPOINTS

ROOT = Path(__file__).resolve().parent


def one_dataset(ds, cfg, store, deadline):
    spec, card = cfg["panel"][ds], cfg["card"]
    if ds == "shapenet_c":
        path = spec["heads"][0]["pointmae_checkpoint"]
        CHECKPOINTS[ds] = (Path(path).name, spec["assets"][path])
    arrays = base.read_panel(ROOT, ds, spec)
    lion, heads = base.load_models(ds, ROOT, spec)
    assert "labels" not in spec and len(heads) == 1
    n = spec["heads"][0]["num_classes"]
    print("LOADED", card, ds, n, flush=True)

    def fresh(raw, draw):
        base.seed_inference(draw)
        prep = base.prepare(raw, lion, ops)
        return (*prep, base.encode(prep[0], lion))

    def predict(a, batch, idx, draw, moves):
        return base.infer(
            "T5" if a == "N5" else "cheap",
            lion,
            ops,
            heads,
            ds,
            batch,
            [spec["ids"][idx]],
            draw,
            exit_rule=rule(a, cfg["theta"], moves),
        )

    warm = fresh(arrays["upsampling"][:1], 8000)
    before = base.digest_state(warm[3])
    for a in ARMS:
        v, counts = base.counted_call(
            lion, heads, lambda a=a, warm=warm: predict(a, warm, 0, 8000, [])
        )
        k = v.shape[2]
        assert counts == [5 if a == "N5" else 2 * k, k, k] and torch.isfinite(v).all()
        assert base.digest_state(warm[3]) == before
        print("WARM", card, ds, a, counts, flush=True)
    del warm, v
    ids = np.arange(card, 32, 2)
    for i, c in enumerate(base.KINDS):
        times = np.zeros((16, len(ARMS), 2), np.float64)
        logits = np.zeros((16, len(ARMS), 4, n), np.float32)
        reads = np.zeros((16, len(ARMS)), np.int32)
        pred = np.zeros_like(reads)
        change = np.full((16, 3), -1.0, np.float32)
        states = []
        identical = np.zeros((16, len(ARMS), 3), dtype=bool)
        for j, idx in enumerate(ids.tolist()):
            raw = arrays[c][idx : idx + 1]
            # Time fresh encoding in every arm, but pin the initial state across native CUDA reductions.
            anchor = fresh(raw, idx)
            hashes = base.digest_state(anchor[3])
            for a in base.arm_order(ARMS, 32 * i + idx):
                if time.time() > deadline:
                    raise TimeoutError("soft deadline")
                b = ARMS.index(a)
                moves = []
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                batch = fresh(raw, idx)
                v = predict(a, anchor, idx, idx, moves)
                result = v.double().softmax(-1).mean(2).argmax(-1)
                torch.cuda.synchronize()
                times[j, b] = [
                    (time.perf_counter() - start) * 1000,
                    torch.cuda.max_memory_allocated() / 2**20,
                ]
                state = base.digest_state(batch[3])
                identical[j, b] = np.equal(hashes, state)
                assert (
                    identical[j, b, 2]
                    and torch.isfinite(v).all()
                    and base.digest_state(anchor[3]) == hashes
                )
                k = v.shape[2]
                assert v.shape == (1, 1, k, n) and 1 <= k <= 4
                if a == "N5":
                    assert k == 1
                if a.startswith("F"):
                    assert int(a[1]) == 2 * k
                if a == "geometry":
                    assert len(moves) == min(k, 3)
                    change[j, : len(moves)] = torch.stack(moves).cpu().numpy()
                reads[j, b] = k
                pred[j, b] = result.item()
                logits[j, b, :k] = v[0, 0].cpu().numpy()
                del v, batch, result, moves
            states.append(hashes)
            del anchor
        assert (times > 0).all() and np.isfinite(change).all() and (reads > 0).all()
        buf = io.BytesIO()
        np.savez_compressed(
            buf,
            ids=np.array(spec["ids"])[ids],
            times=times,
            logits=logits,
            reads=reads,
            pred=pred,
            change=change,
            states=np.array(states),
            identical=identical,
        )
        commit_unit(
            store,
            {
                "campaign": sha(canonical(cfg)),
                "dataset": ds,
                "condition": c,
                "card": card,
            },
            buf.getvalue(),
        )
        print("COMMIT", card, ds, c, round(time.time()), flush=True)
    assert [base.source.state_hash(m) for m in (lion.vae, lion.priors, *heads)] == spec[
        "states"
    ]
    print("DOMAIN_OK", card, ds, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable asserts")
    card, folder, limit = sys.argv[1:]
    card = int(card)
    assert (
        card in (0, 1)
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "Tesla T4"
    )
    cfg = {
        "panel": json.loads((ROOT / "panel.json").read_bytes()),
        "card": card,
        "source": sha((ROOT / "source.zip").read_bytes()),
        "batch": 1,
        "arms": ARMS,
        "theta": json.loads((ROOT / "lock.json").read_bytes())["theta"],
        "motion_limit": LIMIT,
        "backend": apply_backend_policy("controlled"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    store = MountStore(Path(folder))
    store.put("config.json", canonical(cfg))
    for ds in ("shapenet_c", "modelnet40_c", "scanobjectnn_c"):
        one_dataset(ds, cfg, store, float(limit))
        gc.collect()
        torch.cuda.empty_cache()
    print("ADAPTIVE_OK", card, flush=True)
