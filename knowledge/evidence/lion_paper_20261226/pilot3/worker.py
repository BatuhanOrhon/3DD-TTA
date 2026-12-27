"""Each GPU executes two B16 blocks per condition and one timing pass in each domain."""

import gc
import io
import json
import sys
import time
from pathlib import Path

import lion_marks as marks
import numpy as np
import torch

import utilities_3dd_tta as ops
from cloudfixer_store import MountStore, canonical, commit_unit, sha
from scripts import run_lion_paper as base
from scripts.diagnose_decoded_spectral import apply_backend_policy
from scripts.verify_multibackbone_pointmae_parity import CHECKPOINTS

ROOT = Path(__file__).resolve().parent
SCORE = ("T5_PM", "gradient", "fixed", "cheap", "unguided")
SPEED = ("T5", "T8", "prox_terminal", "gradient", "cheap", "early", "fixed", "unguided")
TRACE = ("T5", "gradient", "local_only", "cheap", "fixed")


def inputs(raw, draw, lion):
    base.seed_inference(draw)
    pre = base.prepare(raw, lion, ops)
    return (*pre, base.encode(pre[0], lion))


def run_domain(ds, spec, card, store, deadline):
    if ds == "shapenet_c":
        path = spec["heads"][0]["pointmae_checkpoint"]
        CHECKPOINTS[ds] = (Path(path).name, spec["assets"][path])
    arrays = base.read_panel(ROOT, ds, spec)
    lion, heads = base.load_models(ds, ROOT, spec)
    assert len(heads) == 1 and len(spec["ids"]) == 64 and "labels" not in spec
    print("LOADED", card, ds, spec["states"], flush=True)

    def evaluate(a, batch, ids, draw, votes=False):
        if time.time() > deadline:
            raise TimeoutError("pilot soft timeout")
        return base.infer(a, lion, ops, heads, ds, batch, ids, draw, votes=votes)

    def save(kind, c, start, items):
        buf = io.BytesIO()
        np.savez_compressed(buf, **items)
        u = {
            "campaign": campaign,
            "dataset": ds,
            "condition": c,
            "kind": kind,
            "start": start,
            "card": card,
        }
        commit_unit(store, u, buf.getvalue())
        print("COMMIT", card, ds, kind, c, start, round(time.time()), flush=True)

    # Untimed warm-up. Disjoint noise key, same geometry contract.
    raw = arrays["upsampling"][:1]
    warm = inputs(raw, 8000, lion)
    for a in dict.fromkeys((*SPEED, *TRACE)):
        x = evaluate(a, warm, spec["ids"][:1], 8000)
        assert torch.isfinite(x).all()
    del x, warm
    for i, c in enumerate(base.KINDS):
        for start in (card * 16, 32 + card * 16):
            ids = spec["ids"][start : start + 16]
            raw = arrays[c][start : start + 16]
            batch = inputs(raw, start, lion)
            state = base.digest_state(batch[3])
            row = {"ids": np.asarray(ids), "state": np.asarray(state)}
            with base.isolated_probe([lion.vae, lion.priors, *heads]):
                cloud = torch.from_numpy(np.ascontiguousarray(raw)).float().cuda()
                row["src"] = heads[0](base.native_fps(cloud)[0]).detach().cpu().numpy()
            for a in base.arm_order(SCORE, 2 * i + start // 32 + card):
                v = evaluate(a, batch, ids, start, votes=a == "cheap")
                assert v.shape == (
                    16,
                    1,
                    7 if a == "cheap" else 4,
                    spec["heads"][0]["num_classes"],
                )
                assert torch.isfinite(v).all() and base.digest_state(batch[3]) == state
                row[a] = v.detach().cpu().numpy()[:, 0]
                del v
            if i == 0:
                early = evaluate("early", batch, ids, start)
                row["early_check"] = early.detach().cpu().numpy()[:, 0]
                del early
            save("paired", c, start, row)
            del batch, row
        if c == "original":
            continue
        ids = spec["ids"][:1]
        raw = arrays[c][:1]
        row = {"ids": np.asarray(ids)}
        for a in base.arm_order(SPEED, 2 * i + card):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            v = evaluate(a, inputs(raw, 0, lion), ids, 0)
            pred = v.softmax(-1).mean(2).argmax(-1)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t) * 1000
            row[a + "_perf"] = np.array([ms, torch.cuda.max_memory_allocated() / 2**20])
            assert torch.isfinite(v).all()
            row[a] = v.detach().cpu().numpy()[:, 0]
            row[a + "_pred"] = pred.cpu().numpy()
            del v, pred
        batch = inputs(raw, 0, lion)
        for a in base.arm_order(TRACE, 2 * i + card):
            with marks.record() as log:
                v = evaluate(a, batch, ids, 0)
            torch.cuda.synchronize()
            row[a + "_ms"] = marks.elapsed(
                log, 5 if a == "T5" else 8, a in ("T5", "gradient", "local_only")
            )
            assert torch.isfinite(v).all()
            row[a + "_trace"] = v.detach().cpu().numpy()[:, 0]
            del v
        save("time", c, 0, row)
        del batch, row
    assert [base.source.state_hash(m) for m in (lion.vae, lion.priors, *heads)] == spec[
        "states"
    ]
    print("DOMAIN_OK", card, ds, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    card, folder, deadline = sys.argv[1:]
    card = int(card)
    assert (
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "Tesla T4"
        and card in (0, 1)
    )
    backend = apply_backend_policy("controlled")
    store = MountStore(Path(folder))
    panel = json.loads((ROOT / "panel.json").read_bytes())
    cfg = {
        "panel": panel,
        "card": card,
        "backend": backend,
        "source": sha((ROOT / "source.zip").read_bytes()),
        "seed": 0,
        "batch": 16,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    campaign = sha(canonical(cfg))
    store.put("config.json", canonical(cfg))
    for ds in ("shapenet_c", "modelnet40_c", "scanobjectnn_c"):
        run_domain(ds, panel[ds], card, store, float(deadline))
        gc.collect()
        torch.cuda.empty_cache()
    print("PILOT_OK", card, flush=True)
