"""Source-only B16 inference. First reproduce pilot decisions on this device."""

import io
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cloudfixer_store import MountStore, canonical, commit_unit, sha
from scripts import eval_multibackbone_source as source
from scripts.diagnose_decoded_spectral import apply_backend_policy
from scripts.eval_multibackbone_guidance import seed_inference
from scripts.verify_multibackbone_pointmae_parity import CHECKPOINTS
from trajectory_sampling import native_fps

ROOT = Path(__file__).resolve().parent


def load(ds, spec):
    config = dict(spec["head"], asset_root=str(ROOT), dataset=ds)
    for key, digest in spec["assets"].items():
        assert source.file_identity(ROOT / key)["sha256"] == digest
    path = config["pointmae_checkpoint"]
    CHECKPOINTS[ds] = (Path(path).name, spec["assets"][path])
    model = source.load_classifier(config, {"files": spec["assets"]})
    assert model.model.num_group == spec["groups"] and not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert source.state_hash(model) == spec["state"]
    return model


@torch.no_grad()
def predict(model, points, ids, deadline):
    logits, indices = [], []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for j in range(0, len(ids), 16):
        if time.time() >= deadline:
            raise TimeoutError("source deadline")
        x = torch.from_numpy(np.ascontiguousarray(points[ids[j : j + 16]])).cuda()
        cloud, idx = native_fps(x)
        assert idx.shape == (len(x), 1024) and (idx[:, 0] == 0).all()
        assert idx.min() >= 0 and idx.max() < x.shape[1]
        assert torch.equal(
            cloud, x.gather(1, idx.long().unsqueeze(-1).expand(-1, -1, 3))
        )
        logits.append(model(cloud).cpu().numpy())
        indices.append(idx.cpu().numpy().astype(np.uint16))
    elapsed = time.perf_counter() - start
    return {
        "ids": ids,
        "logits": np.concatenate(logits),
        "fps": np.concatenate(indices),
        "seconds": elapsed,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


def run(card, folder, deadline):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "Tesla T4"
    panel = json.loads((ROOT / "panel.json").read_bytes())
    store = MountStore(folder)
    cfg = {
        "card": card,
        "source": sha((ROOT / "source.zip").read_bytes()),
        "batch": 16,
        "seed": 0,
        "panel": panel,
        "backend": apply_backend_policy("controlled"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "device": torch.cuda.get_device_name(),
    }
    store.put("config.json", canonical(cfg))
    campaign = sha(canonical(cfg))
    for ds in ("shapenet_c", "scanobjectnn_c"):
        seed_inference(0)
        spec = panel[ds]
        model = load(ds, spec)
        print("LOADED", card, ds, spec["state"], flush=True)
        ids = np.array_split(np.arange(spec["n"]), [spec["split"]])[card]

        def save(kind, name, data, ds=ds):
            buf = io.BytesIO()
            np.savez_compressed(buf, **data)
            unit = {
                "campaign": campaign,
                "dataset": ds,
                "condition": name,
                "kind": kind,
                "card": card,
            }
            commit_unit(store, unit, buf.getvalue())
            print(
                "COMMIT",
                card,
                ds,
                kind,
                name,
                len(data["ids"]),
                round(data["seconds"], 3),
                flush=True,
            )

        if ds == "shapenet_c":
            for name, expected in spec["pilot"].items():
                points = np.load(name + ".bin", mmap_mode="r", allow_pickle=False)
                data = predict(model, points, np.array(spec["pilot_ids"]), deadline)
                save("pilot", name, data)
                assert (
                    sha(data["logits"].argmax(1).astype("u1").tobytes()) == expected
                ), name
            print("PILOT_OK", card, flush=True)

        for name, (file, count) in spec["arrays"].items():
            points = np.load(file, mmap_mode="r", allow_pickle=False)
            assert points.shape[0] == spec["n"] and points.shape[1] >= count
            data = predict(model, points[:, :count], ids, deadline)
            assert data["logits"].shape == (len(ids), spec["head"]["num_classes"])
            save("source", name, data)
        assert source.state_hash(model) == spec["state"]
        del model
        print("DOMAIN_OK", card, ds, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    run(int(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
