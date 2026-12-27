"""Locked LION controls. Score cached-state blocks and fresh timing blocks separately."""

import io
import json
import shutil
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import MountStore, canonical, commit_unit, load_units, sha
from legacy_trajectory import isolated_probe, tensor_hash, _restore_rng
from research_artifacts import CORRUPTIONS
from scripts import eval_multibackbone_source as source
from scripts.eval_multibackbone_guidance import decoded_to_geometry, seed_inference
from scripts.run_lion_guidance_speed import arm_order, pm_readout, SpeedObserver
from scripts.run_terminal_logit_pilot import prepare, encode
from trajectory_sampling import native_fps, alternate_fps, view_starts

ARMS = (
    "T5_PM",
    "P5_PM",
    "gradient",
    "full",
    "style_frozen",
    "local_only",
    "unguided",
    "fixed",
    "cheap",
)
TIMED = (*ARMS, "T5", "P5", "T8", "prox_terminal", "terminal4")
N5 = ("T5", "P5", "T5_PM", "P5_PM")
KINDS = ("original", *CORRUPTIONS)
N = 80
HEADS = ("pointmae", "dgcnn")


def draws(phase, batch):
    for i in range(3):
        for c in KINDS:
            for start in range(0, N if phase == "paired" else batch, batch):
                yield dict(
                    phase=phase,
                    seed=i if phase == "paired" else 0,
                    repeat=0 if phase == "paired" else i,
                    condition=c,
                    start=start,
                    batch=batch,
                )


def check_schedule(scheduler):
    assert scheduler.timesteps.tolist() == list(range(990, -1, -10))
    assert (
        float(scheduler.final_alpha_cumprod) == 1 and not scheduler.config.clip_sample
    )


def counted_call(lion, heads, method):
    # Hooks are only enabled on the untimed first paired batch.
    counts = [0] * (2 + len(heads))

    def hook(i):
        def count(*_):
            counts[i] += 1

        return count

    handles = [
        module.register_forward_hook(hook(i))
        for i, module in enumerate([lion.priors[1], lion.vae.decoder, *heads])
    ]
    try:
        logits = method()
    finally:
        for handle in handles:
            handle.remove()
    return logits, counts


def digest_state(state):
    return [tensor_hash(state[k]) for k in ("shape_latent", "local_latent", "noise")]


def infer(
    arm,
    lion,
    ops,
    heads,
    dataset,
    inputs,
    ids,
    seed,
    votes=False,
    audit=None,
    *,
    exit_rule=None,
):
    import torch
    from tta import tta_reconstruct
    from lion_guidance_pilot import sample, proximal_chamfer

    x, center, scale, state = inputs
    models = [lion.vae, lion.priors, *heads]
    _restore_rng(state["rng_after_prepare"])
    geom = None

    def classify(decoded):
        nonlocal geom
        geom = decoded_to_geometry(decoded, dataset, scale, center, ops)
        cloud, _ = native_fps(geom.contiguous())
        return torch.stack([head(cloud) for head in heads], 1)

    def decode(h, z):
        return lion.vae.decoder(
            None, beta=None, context=h.flatten(1), style=z.flatten(1)
        )

    saved = []

    def read(h, z, terminal):
        return pm_readout(h, z, terminal, decode, classify, models)

    def shadow(r):
        q = r["clean"].reshape(len(x), -1, 4)[..., :3]
        args = (
            q,
            r["reference"][..., :3],
            r["idx1"],
            r["idx2"],
            r["keep1"],
            r["keep2"],
            0.1,
        )
        v = proximal_chamfer(*args, fixed=True)
        p = proximal_chamfer(*args)
        counts = r["keep1"].long().scatter_add(1, r["idx2"].long(), r["keep2"].long())
        audit.append(
            torch.stack(
                [
                    counts.max().float(),
                    (counts != 2).float().mean(),
                    (v - p).square().mean().sqrt(),
                    (p - q).square().mean().sqrt(),
                ]
            )
        )

    if exit_rule is not None and (
        arm != "cheap" or len(heads) != 1 or votes or audit is not None
    ):
        raise ValueError(
            "Early exit requires a single proximal head without extra votes"
        )
    if arm not in TIMED:
        raise ValueError("Unknown LION control")
    depth = 5 if arm in N5 else 8
    single = arm not in ARMS
    if arm in ("T5", "T5_PM", "T8", "gradient"):
        observer = (
            None
            if single
            else SpeedObserver([2, 3, 4] if depth == 5 else [2, 4, 6], read)
        )
        gamma, eta = (0.01, 0.01) if depth == 5 else (0.03, 0.003)
        decoded = tta_reconstruct(
            x,
            lion,
            depth,
            gamma,
            eta,
            0.95,
            prepared_state=state,
            scheduler_observer=check_schedule,
            trajectory_observer=observer,
        )
        with isolated_probe(models):
            last = classify(decoded).detach()
        saved = [*observer.saved, last] if observer else [last]
    else:
        _, records = sample(
            lion,
            state,
            depth,
            "cheap" if single or arm == "P5_PM" else arm,
            tau=0.1,
            callback=lambda h, z, i: saved.append(read(h, z, i == depth)),
            terminal_only=single,
            scheduler_observer=check_schedule,
            diagnostic=shadow if audit is not None else None,
            stop=(lambda prev, cur: exit_rule(saved, prev, cur))
            if exit_rule is not None
            else None,
        )
        backward = arm in ("full", "style_frozen", "local_only")
        updates = (
            2 * len(saved) - 1 if exit_rule is not None and len(saved) < 4 else depth
        )
        assert len(records) == updates and all(
            r["full_backward"] == backward for r in records
        )
    assert len(saved) in (
        (1, 2, 3, 4) if exit_rule is not None else (1 if single else 4,)
    )
    if votes or arm == "terminal4":
        # The terminal view at FPS index zero is reused, so four votes cost four head calls.
        for starts in view_starts(seed, ids, geom.shape[1], 3).T:
            with isolated_probe(models):
                cloud, _ = alternate_fps(geom, starts)
                saved.append(torch.stack([head(cloud) for head in heads], 1))
    return torch.stack(saved, 2)


def load_models(dataset, asset_root, spec):
    from default_config import cfg
    from models.lion import LION

    for name, digest in spec["assets"].items():
        if source.file_identity(asset_root / name)["sha256"] != digest:
            raise ValueError("Asset mismatch " + name)
    options = cfg.clone()
    options.merge_from_file(str(asset_root / "lion_ckpts/unconditional_all55_cfg.yml"))
    lion = LION(options)
    lion.load_model(
        str(asset_root / "lion_ckpts/epoch_10999_iters_2100999.pt"), use_ema=False
    )
    heads = []
    for config in spec["heads"]:
        data = dict(config, asset_root=str(asset_root), dataset=dataset)
        heads.append(source.load_classifier(data, {"files": spec["assets"]}))
    models = [lion.vae, lion.priors, *heads]
    for model in models:
        model.eval().requires_grad_(False)
    assert [source.state_hash(m) for m in models] == spec["states"]
    return lion, heads


def read_panel(folder, dataset, spec):
    path = folder / (dataset + ".zip")
    assert sha(path.read_bytes()) == spec["sha256"] and len(set(spec["ids"])) == N
    with zipfile.ZipFile(path) as z:
        assert (
            set(z.namelist()) == {c + ".npy" for c in KINDS} and len(z.namelist()) == 16
        )
        panel = {}
        for c in KINDS:
            b = z.read(c + ".npy")
            assert sha(b) == spec["files"][c]
            x = np.load(io.BytesIO(b), allow_pickle=False)
            assert (
                x.shape[0] == N
                and x.shape[2] == 3
                and x.dtype == np.float32
                and np.isfinite(x).all()
            )
            panel[c] = x
    return panel


def run(dataset, work, deadline):
    import torch
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    from cloudfixer_store import unit_key

    backend = apply_backend_policy("controlled")
    import utilities_3dd_tta as ops

    device = torch.cuda.get_device_name()
    assert (
        device in ("NVIDIA L4", "Tesla T4") or "A100" in device
    ) and torch.cuda.device_count() == 1
    kaggle = ROOT == Path("/kaggle/temp/lion")
    if kaggle:
        assert work.resolve().parent == Path("/kaggle/working") / dataset
    store = MountStore(work)
    spec = json.loads((ROOT / "panel.json").read_bytes())[dataset]
    panel = read_panel(ROOT, dataset, spec)
    lion, heads = load_models(
        dataset, ROOT if kaggle else Path("/content/3DD-TTA"), spec
    )
    before = torch.cuda.mem_get_info()
    print("LOADED", dataset, device, before, flush=True)

    def fresh(raw, draw):
        seed_inference(draw)
        prepared = prepare(raw, lion, ops)
        return (*prepared, encode(prepared[0], lion))

    def gate():
        if time.time() >= deadline:
            raise TimeoutError("LION time budget exhausted")
        if kaggle:
            if shutil.disk_usage(work).free < 2**30:
                raise RuntimeError("Insufficient Kaggle output space")
        elif not Path("/content/drive").is_mount():
            raise RuntimeError("Drive gate")

    def timed(raw, ids, draw, arm):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tic = time.perf_counter()
        inputs = fresh(raw, draw)
        v = infer(arm, lion, ops, heads[:1], dataset, inputs, ids, draw)
        decision = v.softmax(-1).mean(2).argmax(-1)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - tic) * 1000
        assert torch.isfinite(v).all()
        return (
            v.cpu().numpy(),
            decision.cpu().numpy(),
            ms,
            torch.cuda.max_memory_allocated() / 2**20,
        )

    if not store.keys("config.json"):
        cal = []
        for n in (1, 16) if device in ("NVIDIA L4", "Tesla T4") else (1, 16, 40):
            gate()
            raw = panel["upsampling"][:n]
            try:
                for a in TIMED if n <= 16 else ("gradient",):
                    v, _, ms, peak = timed(raw, spec["ids"][:n], 7000, a)
                    cal.append(
                        dict(
                            batch=n,
                            arm=a,
                            ms=ms,
                            peak_mib=peak,
                            free=torch.cuda.mem_get_info()[0],
                        )
                    )
                    print("WARMUP", dataset, cal[-1], flush=True)
            except torch.cuda.OutOfMemoryError:
                if n <= 16:
                    raise
                torch.cuda.empty_cache()
                cal.append(dict(batch=n, arm="gradient", oom=True))
        safe = [
            r
            for r in cal
            if r["batch"] > 1
            and r["arm"] == "gradient"
            and "ms" in r
            and r["peak_mib"] * 2**20 < 0.75 * before[1]
        ]
        batch = min(safe, key=lambda r: r["ms"] / r["batch"])["batch"]
        cfg = dict(
            dataset=dataset,
            run_id=work.name,
            calibration=cal,
            batch=batch,
            device=device,
            backend=backend,
            torch=torch.__version__,
            spec=spec,
            initial_memory=before,
            source=sha(store.get("source.zip")),
            arms=ARMS,
            timed=TIMED,
            conditions=KINDS,
            seeds=[0, 1, 2],
            timing_repeats=3,
            n5=N5,
        )
        store.put("config.json", canonical(cfg))
    cfg = json.loads(store.get("config.json"))
    assert (
        cfg["spec"] == spec
        and cfg["source"] == sha(store.get("source.zip"))
        and cfg["device"] == device
        and cfg["arms"] == list(ARMS)
        and cfg["timed"] == list(TIMED)
        and cfg["n5"] == list(N5)
        and cfg["timing_repeats"] == 3
    )
    campaign = sha(canonical(cfg))
    done = load_units(store, campaign)
    phases = [("timing1", 1), ("timing16", 16), ("paired", cfg["batch"])]
    if kaggle:
        phases.insert(
            0, phases.pop()
        )  # Audit both heads before committing hours of timings.
    for phase, n in phases:
        for index, unit in enumerate(draws(phase, n)):
            gate()
            unit["campaign"] = campaign
            if unit_key(unit) in done:
                continue
            c, start, seed = unit["condition"], unit["start"], unit["seed"]
            raw = panel[c][start : start + n]
            ids = spec["ids"][start : start + n]
            draw = seed * 100000 + start
            row = dict(ids=np.array(ids), draw=np.array(draw))
            if phase == "paired":
                inputs = fresh(raw, draw)
                hashes = digest_state(inputs[3])
                row["state"] = np.array(hashes)
                for arm in arm_order(ARMS, index):
                    audit = [] if arm == "cheap" else None

                    def execute():
                        return infer(
                            arm,
                            lion,
                            ops,
                            heads,
                            dataset,
                            inputs,
                            ids,
                            draw,
                            votes=True,
                            audit=audit,
                        )

                    if index == 0:
                        v, counts = counted_call(lion, heads, execute)
                        assert counts == [5 if arm in N5 else 8, 4, 7, 7]
                        row[arm + "_counts"] = np.array(counts)
                    else:
                        v = execute()
                    assert torch.isfinite(v).all() and hashes == digest_state(inputs[3])
                    row[arm] = v.detach().cpu().numpy()
                    if audit is not None:
                        row["shadow"] = torch.stack(audit).cpu().numpy()
                if index == 0:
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
                        v = infer(arm, lion, ops, heads, dataset, inputs, ids, draw)
                        row["repeat_" + arm] = v.detach().cpu().numpy()
            else:
                for arm in arm_order(TIMED, index):
                    v, pred, ms, peak = timed(raw, ids, draw, arm)
                    row[arm] = v
                    row[arm + "_perf"] = np.array([ms, peak])
                    row[arm + "_pred"] = pred
            buf = io.BytesIO()
            np.savez_compressed(buf, **row)
            commit_unit(store, unit, buf.getvalue())
            print(
                time.strftime("%FT%TZ", time.gmtime()),
                dataset,
                phase,
                index,
                c,
                seed,
                start,
                flush=True,
            )
    assert [source.state_hash(m) for m in [lion.vae, lion.priors, *heads]] == spec[
        "states"
    ]
    print("LION_GRID_COMPLETE", dataset, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    run(sys.argv[1], Path(sys.argv[2]), float(sys.argv[3]))
