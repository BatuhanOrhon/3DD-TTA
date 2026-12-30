"""One worker per T4. T8 is terminal-only. Only ShapeNet still needs proximal PM."""
import base64
import gc
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pilot import CHECKPOINTS, apply_backend_policy, base, inputs, marks, ops

from cloudfixer_store import MountStore, canonical, commit_unit, sha

ROOT = Path(__file__).resolve().parent
BATCH = 16
BLOCKS = 8


def checkpoint(unit, payload):
    # The CLI can mirror these decisions while Kaggle still holds the full logits.
    decisions = [payload["T8"][:, 0].argmax(-1)]
    if "cheap" in payload:
        x = payload["cheap"].astype(np.float64)
        p = np.exp(x - x.max(axis=-1, keepdims=True))
        decisions += [x[:, -1].argmax(-1), (p / p.sum(-1, keepdims=True)).mean(1).argmax(-1)]
    record = canonical(dict(unit=unit, start=int(payload["start"][0]), n=len(payload["ids"]),
                            pred=base64.b64encode(np.stack(decisions, axis=1).astype("u1")).decode()))
    print("SAVED " + sha(record) + " " + record.decode(), flush=True)


def domain(ds, spec, card, store, campaign, deadline):
    path = spec["heads"][0]["pointmae_checkpoint"]
    CHECKPOINTS[ds] = (Path(path).name, spec["assets"][path])
    lion, heads = base.load_models(ds, ROOT, spec)
    assert len(heads) == 1
    classes = spec["heads"][0]["num_classes"]
    n = spec["n"]
    starts = list(range(card * BATCH, n, 2 * BATCH))
    arms = spec["arms"]
    assert arms == (["T8", "cheap"] if ds == "shapenet_c" else ["T8"])
    print("LOADED", card, ds, n, arms, flush=True)
    for i, c in enumerate(spec["kinds"]):
        data = np.load(ROOT / spec["files"][c], mmap_mode="r", allow_pickle=False)
        assert data.dtype == np.float32 and data.ndim == 3 and data.shape[::2] == (n, 3)
        for j in range(0, len(starts), BLOCKS):
            rows = []
            for k, start in enumerate(starts[j:j+BLOCKS]):
                if time.time() + 90 >= deadline:
                    raise TimeoutError("Save completed receipts")
                sample = data[start:start+BATCH]
                assert np.isfinite(sample).all()
                ids = np.arange(start, start + len(sample))
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                tic = time.perf_counter()
                batch = inputs(sample, start, lion)
                torch.cuda.synchronize()
                row = dict(ids=ids, start=start, encode_s=time.perf_counter()-tic)
                row["state"] = np.array(base.digest_state(batch[3]))
                for a in base.arm_order(arms, i + j + k + card):
                    reads = 1 if a == "T8" else 4
                    def run():
                        return base.infer(a, lion, ops, heads, ds, batch, ids.tolist(), start)
                    t = time.perf_counter()
                    with marks.record() as log:
                        v, calls = base.counted_call(lion, heads, run)
                    torch.cuda.synchronize()
                    row[a+"_s"] = time.perf_counter()-t
                    assert calls == [8, reads, reads]
                    assert v.shape == (len(ids), 1, reads, classes) and torch.isfinite(v).all()
                    row[a+"_calls"] = np.array(calls)
                    row[a+"_ms"] = marks.elapsed(log, 8, a == "T8")
                    row[a] = v.detach().cpu().numpy()[:, 0]
                    assert base.digest_state(batch[3]) == row["state"].tolist()
                    del v
                del batch
                row["peak"] = torch.cuda.max_memory_allocated()/2**20
                row["elapsed"] = time.perf_counter()-tic
                if row["peak"]*2**20 > .75*torch.cuda.mem_get_info()[1]:
                    raise RuntimeError("memory limit")
                rows.append(row)
                if i == j == 0 and k == 2:
                    estimate = np.mean([x["elapsed"] for x in rows[1:]]) * (len(starts)*len(spec["kinds"])-3)
                    print("CALIBRATION", card, ds, estimate, row["peak"], deadline-time.time(), flush=True)
                    if estimate + 90 > deadline - time.time():
                        raise RuntimeError("domain exceeds available time")
            buf = io.BytesIO()
            payload = {key: (np.concatenate if key in ("ids", *arms) else np.stack)(
                [x[key] for x in rows]) for key in rows[0]}
            np.savez_compressed(buf, **payload)
            unit = dict(campaign=campaign, card=card, dataset=ds, condition=c, offset=j)
            commit_unit(store, unit, buf.getvalue())
            checkpoint(unit, payload)
            print("COMMIT", card, ds, c, j, len(payload["ids"]), round(time.time()), flush=True)
    assert [base.source.state_hash(m) for m in (lion.vae, lion.priors, *heads)] == spec["states"]
    print("DOMAIN_OK", card, ds, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    card, folder, deadline = sys.argv[1:]
    card = int(card)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "Tesla T4"
    assert card in (0, 1)
    store = MountStore(Path(folder))
    panel = json.loads((ROOT / "panel.json").read_bytes())
    cfg = dict(panel=panel, card=card, backend=apply_backend_policy("controlled"),
               source=sha(store.get("source.zip")), batch=BATCH, seed=0,
               torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    store.put("config.json", canonical(cfg))
    for ds, spec in panel.items():
        domain(ds, spec, card, store, sha(canonical(cfg)), float(deadline))
        gc.collect()
        torch.cuda.empty_cache()
    print("N8_OK", card, flush=True)
