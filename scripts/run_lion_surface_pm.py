"""Matched LION N8 and noise-matched surface-PCA evaluation on ModelNet40-C and ScanObjectNN-C."""

import argparse
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import (
    MountStore,
    canonical,
    commit_unit,
    load_units,
    sha,
    unit_key,
)
from research_artifacts import CORRUPTIONS


# Existing ModelNet40-C result archives predate the dataset option.
DATASET_SIZES = {"modelnet40_c": (2468, 40), "scanobjectnn_c": (581, 15)}


def pm(logits):
    logits = np.asarray(logits, dtype=np.float64)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return (p / p.sum(axis=-1, keepdims=True)).mean(axis=1).argmax(axis=-1)


def recount(store):
    config = json.loads(store.get("config.json"))
    campaign = sha(canonical(config))
    blocks = load_units(store, campaign)
    n_objects, n_classes = DATASET_SIZES[config.get("dataset", "modelnet40_c")]
    labels = np.asarray(json.loads(store.get("labels.json")))
    if labels.shape != (n_objects,) or not np.array_equal(np.unique(labels), np.arange(n_classes)):
        raise ValueError("Incomplete label manifest")
    rows = []
    consumed = set()
    for corruption in CORRUPTIONS:
        counts = dict(old=0, new=0, old_t0=0, new_t0=0, repair=0, harm=0, rotations=0)
        seconds = np.zeros(3)
        peak_mb = np.zeros(2)
        counts["old_pm_reducer_diff"] = 0
        for unit in units(config, corruption):
            key = unit_key(unit)
            consumed.add(key)
            with np.load(io.BytesIO(blocks[key]["data"]), allow_pickle=False) as b:
                ids = np.asarray(unit["ids"])
                y = labels[ids]
                if not np.array_equal(b["ids"], ids) or not np.array_equal(
                    b["labels"], y
                ):
                    raise ValueError("Mismatched block identities")
                if b["state_sha256"].shape != (5,) or any(
                    len(t) != 64 or any(c not in "0123456789abcdef" for c in t)
                    for t in b["state_sha256"]
                ):
                    raise ValueError("Invalid paired input hashes")
                right = []
                for method, probes in [("old", 4), ("new", 3)]:
                    v = b[method]
                    if v.shape != (len(ids), probes, n_classes) or not np.isfinite(v).all():
                        raise ValueError("Invalid probe logits")
                    prediction = pm(v)
                    if method == "old":
                        native_pm = b["old_native_pm"]
                        if (
                            native_pm.shape != y.shape
                            or not np.issubdtype(native_pm.dtype, np.integer)
                            or not np.all((native_pm >= 0) & (native_pm < n_classes))
                        ):
                            raise ValueError("Invalid historical GPU PM readout")
                        counts["old_pm_reducer_diff"] += int(
                            (prediction != native_pm).sum()
                        )
                        prediction = native_pm
                    correct = prediction == y
                    right.append(correct)
                    counts[method] += int(correct.sum())
                    counts[method + "_t0"] += int((v[:, -1].argmax(-1) == y).sum())
                counts["repair"] += int((right[1] & ~right[0]).sum())
                counts["harm"] += int((right[0] & ~right[1]).sum())
                if b["angle"].shape != (len(ids),) or not np.all(
                    (b["angle"] >= 0) & (b["angle"] <= 30.001)
                ):
                    raise ValueError("Invalid pose angles")
                counts["rotations"] += int((b["angle"] > 0).sum())
                if b["seconds"].shape != (3,) or not np.all(
                    np.isfinite(b["seconds"]) & (b["seconds"] > 0)
                ):
                    raise ValueError("Invalid timing record")
                seconds += b["seconds"]
                memory = b["peak_mb"]
                if memory.shape != (2,) or not np.all(
                    np.isfinite(memory) & (memory > 0)
                ):
                    raise ValueError("Invalid memory record")
                peak_mb = np.maximum(peak_mb, memory)
        rows.append(
            dict(
                corruption=corruption,
                n=len(labels),
                **counts,
                old_peak_mb=peak_mb[0],
                new_peak_mb=peak_mb[1],
                prepare_s=seconds[0],
                old_s=seconds[1],
                new_s=seconds[2],
            )
        )
    if consumed != set(blocks):
        raise ValueError("Unexpected blocks")
    return rows


def units(config, corruption):
    size = config["batch_size"]
    campaign = sha(canonical(config))
    n_objects, _ = DATASET_SIZES[config.get("dataset", "modelnet40_c")]
    for start in range(0, n_objects, size):
        yield dict(
            campaign=campaign,
            corruption=corruption,
            ids=list(range(start, min(start + size, n_objects))),
        )


def run(args, *, matched=None):
    import torch
    from default_config import cfg
    from models.lion import LION
    from pointnet2_ops import pointnet2_utils
    import utilities_3dd_tta as ops
    from legacy_trajectory import _rng_state, _restore_rng, tensor_hash
    from lion_guidance_pilot import sample
    from lion_surface_pm import sample_surface, CF_LEVELS, CF_GAMMA, native_grid
    from diffusers import DDIMScheduler
    from scripts.run_lion_guidance_speed import pm_readout
    from scripts import eval_multibackbone_source as source
    from scripts.eval_multibackbone_guidance import seed_inference, decoded_to_geometry
    from scripts.diagnose_decoded_spectral import apply_backend_policy

    root = args.asset_root.resolve()
    if (
        not Path("/content/drive").is_mount()
        or Path("/content/drive") not in args.store.resolve().parents
    ):
        raise RuntimeError("Physical Drive mount required")

    def check_runtime():
        if time.time() >= args.deadline:
            raise TimeoutError("Active time budget reached")
        if not Path("/content/drive").is_mount():
            raise RuntimeError("Drive disconnected")

    check_runtime()
    store = MountStore(args.store)
    backend = apply_backend_policy("controlled")
    if "A100" not in torch.cuda.get_device_name() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one A100")
    dataset = args.dataset
    n_objects, n_classes = DATASET_SIZES[dataset]
    if dataset == "scanobjectnn_c":
        assets = json.loads((ROOT / "cfgs/lion_scan_surface_assets.json").read_text())["files"]
        mae_config, mae_checkpoint = "cfgs/tta_scanobj.yaml", "pointnet_ckpts/scanobject_jt.pth"
    else:
        assets = json.loads((ROOT / "cfgs/legacy_trajectory_provenance.json").read_text())["baseline_assets"]
        mae_config, mae_checkpoint = "cfgs/tta_modelnet.yaml", "pointnet_ckpts/modelnet_jt.pth"
    for name, expected in assets.items():
        actual = source.file_identity(root / name)
        if (
            actual["sha256"] != expected["sha256"]
            or actual["bytes"] != expected["bytes"]
        ):
            raise ValueError("Asset mismatch: " + name)
    labels = np.load(root / "data" / dataset / "label.npy").reshape(-1)
    if labels.shape != (n_objects,) or not np.array_equal(np.unique(labels), np.arange(n_classes)):
        raise ValueError("Invalid test labels")
    store.put("labels.json", canonical(labels.tolist()))
    base = dict(
        asset_root=str(root),
        backbone="pointmae",
        dataset=dataset,
        num_classes=n_classes,
        input_layout="bnc",
        pointmae_config=mae_config,
        pointmae_checkpoint=mae_checkpoint,
    )
    options = cfg.clone()
    options.merge_from_file(str(root / "lion_ckpts/unconditional_all55_cfg.yml"))
    lion = LION(options)
    lion.load_model(
        str(root / "lion_ckpts/epoch_10999_iters_2100999.pt"), use_ema=False
    )
    head = source.load_classifier(base, {"files": assets})
    models = [lion.vae, lion.priors, head]
    for m in models:
        m.eval().requires_grad_(False)
    initial = [source.state_hash(m) for m in models]

    def fps(points, n):
        idx = pointnet2_utils.furthest_point_sample(points.contiguous(), n)
        return (
            pointnet2_utils.gather_operation(points.transpose(1, 2).contiguous(), idx)
            .transpose(1, 2)
            .contiguous()
        )

    def batches(raw, seed, reverse=False):
        seed_inference(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        raw = torch.tensor(raw, dtype=torch.float32)
        normalized, center, scale = ops.normalize(raw)
        observed = ops.rotate_pointcloud(normalized.cuda() * 3.3885)
        x = ops.rotate_pointcloud(
            torch.from_numpy(ops.upsample_all(normalized.numpy(), 2048)).float().cuda()
            * 3.3885
        )
        with torch.no_grad():
            enc = lion.vae.encode(x)
            z = enc[2][0][0][:, :, None, None]
            h = enc[2][1][0][:, :, None, None]
            lion.vae.global2style(z)
            noise = torch.randn_like(h)
        state = dict(
            shape_latent=z, local_latent=h, noise=noise, rng_after_prepare=_rng_state()
        )

        def decode(h, z):
            return lion.vae.decoder(
                None,
                beta=None,
                context=h.reshape(len(x), -1),
                style=z.reshape(len(x), -1),
            )

        def classify(decoded):
            geom = decoded_to_geometry(decoded, dataset, scale, center, ops)
            if matched is not None:
                geom = matched.frame(geom)
            points, features = source.preprocess(geom, base, fps)
            return head(points, features=features)

        def readout(h, z, terminal):
            return pm_readout(h, z, terminal, decode, classify, models)

        torch.cuda.synchronize()
        times = {"prepare": time.perf_counter() - start}
        result = {}
        peaks = {}
        for name in ("new", "old") if reverse else ("old", "new"):
            _restore_rng(state["rng_after_prepare"])
            torch.cuda.synchronize()
            start = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            if name == "old":
                saved = []

                def callback(h, z, loop):
                    saved.append(readout(h, z, loop == 8))

                sample(lion, state, 8, "cheap", tau=0.1, callback=callback)
                logits = torch.stack(saved, 1)
                native_pm = logits.softmax(-1).mean(1).argmax(-1)
            else:
                logits, angle = sample_surface(lion, state, observed, decode, readout, num_classes=n_classes)
                result["angle"] = np.asarray(angle)
                late_pm = logits.double().softmax(-1).mean(1).argmax(-1)
            torch.cuda.synchronize()
            peaks[name] = torch.cuda.max_memory_allocated() / 2**20
            times[name] = time.perf_counter() - start
            result[name] = logits.detach().cpu().numpy()
            if name == "old":
                result["old_native_pm"] = native_pm.cpu().numpy()
            elif not np.array_equal(pm(result[name]), late_pm.cpu().numpy()):
                raise ValueError("Late PM CPU and CUDA disagree")
            if not np.isfinite(result[name]).all():
                raise ValueError("Nonfinite predictions")
        result["peak_mb"] = np.array([peaks["old"], peaks["new"]])
        result["state_sha256"] = np.array(
            [tensor_hash(v) for v in (observed, x, h, z, noise)]
        )
        result["seconds"] = np.asarray([times[k] for k in ("prepare", "old", "new")])
        return result

    if matched is not None:
        if dataset != "scanobjectnn_c":
            raise ValueError("Matched control is only available for Scan")
        return matched.score(args, batches, labels, models, initial, base, fps, backend)

    def data(c):
        return np.load(root / "data" / dataset / f"data_{c}_5.npy", mmap_mode="r")

    cal = {}
    selected = None
    if store.keys("calibration.json"):
        selected = json.loads(store.get("calibration.json"))["selected"]
    else:
        batches(data("background")[:2], 100)
        print("LION_PAIRED_CUDA_SMOKE_PASS", flush=True)
        for n in (2, 8, 16, 32, 64, 128):
            try:
                check_runtime()
                batches(data("background")[:n], 100)
                torch.cuda.reset_peak_memory_stats()
                rows = batches(data("background")[:n], 100)
                assert rows["old"].shape == (n, 4, n_classes) and rows["new"].shape == (
                    n,
                    3,
                    n_classes,
                )
                duration = sum(rows["seconds"])
                peak = torch.cuda.max_memory_reserved()
                free, total = torch.cuda.mem_get_info()
                cal[str(n)] = dict(
                    samples_s=n / duration, reserved=peak, free=free, total=total
                )
                if peak > total * 0.85:
                    break
                if selected is None or n / duration > cal[str(selected)]["samples_s"]:
                    selected = n
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                break
            print("LION_CAL", n, cal[str(n)], flush=True)
        if selected is None:
            raise RuntimeError("GPU capacity calibration failed")
        store.put("calibration.json", canonical(dict(selected=selected, trials=cal)))
    native = native_grid(
        DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
        ).alphas_cumprod
    )
    config = dict(
        source=args.source,
        dataset=dataset,
        severity=5,
        backbone="pointmae",
        native_parameter="sigma/alpha nearest native index, t_model=index+1",
        pca="decoded pre-SCD, original unresampled normals in LION frame, t50, latent XYZ transport",
        correction=dict(tau=0.1, retained=0.95),
        pm=dict(
            old="native float32 GPU clean2/4/6,terminal", new="float64 CF20/10,terminal"
        ),
        block_rng="seed + 1000*corruption_order + 10*block_order",
        seed=0,
        batch_size=selected,
        levels=CF_LEVELS,
        gamma=CF_GAMMA,
        native=native,
        model_hashes=initial,
        assets={n: v["sha256"] for n, v in assets.items()},
        backend=backend,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
    )
    store.put("config.json", canonical(config))
    already = load_units(store, sha(canonical(config)))
    for ci, corruption in enumerate(CORRUPTIONS):
        values = data(corruption)
        for bi, unit in enumerate(units(config, corruption)):
            if unit_key(unit) in already:
                continue
            check_runtime()
            ids = unit["ids"]
            output = batches(values[ids], ci * 1000 + bi * 10, bi % 2)
            stream = io.BytesIO()
            np.savez_compressed(stream, ids=ids, labels=labels[ids], **output)
            check_runtime()
            commit_unit(store, unit, stream.getvalue())
            print("LION_BLOCK", corruption, ids[-1] + 1, flush=True)
        if [source.state_hash(m) for m in models] != initial:
            raise ValueError("Frozen model changed")
    check_runtime()
    store.put("results.json", canonical(recount(store)))
    print("LION_ALL15_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(DATASET_SIZES), default="modelnet40_c")
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--source", required=True)
    run(parser.parse_args())
