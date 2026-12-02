"""Change only the learned XYZ denoiser; replay two previously sealed diagnostics."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "scan_gap_20261202"
sys.path.insert(0, str(PREVIOUS))

from paired_probe import (
    CONDITIONS,
    HostSampler,
    OutputPose,
    POLICIES,
    SURFACE_ARM,
    classify,
    forward_frame,
    head_from_archive,
    official_item,
    sample,
)
from prior_probe import (
    MODELNET_FILES,
    SEED,
    author_definitions,
    author_prior,
    chamfer,
    checked,
    read_scan,
    scan_archive,
)

SCANNET_SHA = "b72b137d6fee94285d4646fd7ce13f105cb7bfb6decc963a1f35e069c93c4838"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load_model(a, z, spec, name):
    model = author_prior(a.official, z, spec, "cpu")
    if name != "modelnet40":
        filename = f"diffusion_model_transformer_{name}.npy"
        if name == "scannet":
            path, digest = a.scannet, SCANNET_SHA
        else:
            asset = HERE.parent / "pointda10_scannet_t50_20261201/official_assets.json"
            digest = json.loads(asset.read_text())["files"][filename]["sha256"]
            path = a.pointda / filename
        weights = torch.load(
            io.BytesIO(checked(path.read_bytes(), digest)), map_location="cpu", weights_only=True
        )
        assert weights.keys() == model.state_dict().keys()
        assert {k for k in weights if not k.startswith("dynamics.")} == {"buffer", "gamma.gamma"}
        diff = float((model.gamma.gamma - weights["gamma.gamma"]).abs().max())
        assert diff == 0, f"{name}: timestep schedule differs from ModelNet40"
        print(name, "native schedule max absolute difference", diff, flush=True)
        # Hold the ModelNet40 schedule fixed, including its EMA rounding.
        model.dynamics.load_state_dict(
            {k.removeprefix("dynamics."): v for k, v in weights.items() if k.startswith("dynamics.")},
            strict=True,
        )
    return model.to(a.device).eval().requires_grad_(False)


def unique_objects(records):
    return sorted({(int(r["pair"]), r["class"], int(r["id"])) for r in records})


@torch.inference_mode()
def clean(a, z, spec, prior, name):
    records = rows(PREVIOUS / "clean_pairs.csv")
    objects = {d: unique_objects(r for r in records if r["dataset"] == d) for d in ("scan", "modelnet")}
    clouds = {
        "scan": read_scan(z, spec, "data_original.npy"),
        "modelnet": np.load(
            io.BytesIO(checked(a.clean_modelnet.read_bytes(), MODELNET_FILES["points"]))
        ),
    }
    ops = author_definitions(
        a.official / "utils/pc_utils.py", ("rotate_pc", "rotate_shape", "scale"), {"np": np}
    )
    with (a.out / f"clean_{name}.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("dataset", "class", "id", "pair", "t", "mse", "cd", "noisy_cd"))
        for i, (scan, mn) in enumerate(zip(objects["scan"], objects["modelnet"], strict=True)):
            assert scan[:2] == mn[:2] and scan[0] == i
            ids = [scan[2], mn[2]]
            points = np.stack(
                [
                    ops["rotate_pc"](ops["scale"](clouds[d][ident].copy(), "unit_std"))
                    for d, ident in zip(clouds, ids)
                ]
            )
            x = torch.from_numpy(points).to(a.device)
            noise = torch.randn((1, 1024, 3), generator=torch.Generator().manual_seed(SEED + i)).to(
                a.device
            )
            for step in (80, 50, 20):
                time = torch.full((2, 1), step / 500, device=a.device)
                g = prior.gamma(time)
                alpha, sigma = prior.alpha(g, x), prior.sigma(g, x)
                latent = alpha * x + sigma * noise
                predicted = prior.phi(latent, time, torch.ones_like(x[:, :, :1]))
                mse = (predicted - noise).square().mean((1, 2)).cpu().numpy()
                restored = ((latent - sigma * predicted) / alpha).cpu().numpy()
                noisy = (latent / alpha).cpu().numpy()
                for k, d in enumerate(clouds):
                    writer.writerow(
                        (
                            d,
                            scan[1],
                            ids[k],
                            i,
                            step,
                            float(mse[k]),
                            chamfer(restored[k], points[k]),
                            chamfer(noisy[k], points[k]),
                        )
                    )
    if name == "modelnet40":
        saved = rows(a.out / f"clean_{name}.csv")
        assert len(records) == len(saved) == 768
        for old, new in zip(records, saved, strict=True):
            assert all(old[k] == new[k] for k in ("dataset", "id", "pair", "t", "class"))
            np.testing.assert_allclose(
                [float(new["mse"]), float(new["cd"])],
                [float(old["pred_mse"]), float(old["pred_cd"])],
                rtol=1e-6,
                atol=1e-8,
            )


@torch.no_grad()
def classify_scan(a, z, spec, model, name):
    reference = {
        (r["condition"], int(r["id"])): r
        for r in rows(PREVIOUS / "matched_noise.csv")
        if r["arm"] == "t50"
    }
    prior = HostSampler(model, a.device)
    head = head_from_archive(z, spec)
    item = official_item(a.official)
    ops = author_definitions(a.official / "utils/pc_utils.py", ("rotate_shape",), {"np": np})
    labels = read_scan(z, spec, "label.npy").reshape(-1)
    with (a.out / f"classes_{name}.csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("condition", "id", "label", "pred", "true_prob", "pose_reason"))
        for condition in CONDITIONS:
            raw = read_scan(z, spec, f"data_{condition}_5.npy")
            ds = SimpleNamespace(
                pc_list=raw,
                label_list=labels,
                corruption=condition,
                rotate=True,
                jitter=False,
                random_rotation=False,
                subsample=2048,
            )
            ids = sorted(i for c, i in reference if c == condition)
            assert len(ids) == 32 and raw.shape[1] <= 2048
            for ident in ids:
                obs, y, mask, index = item(ds, ident)
                x = torch.from_numpy(obs[None])
                mask = torch.from_numpy(mask.reshape(1, -1)).bool()
                idx = torch.from_numpy(index.reshape(1, -1))
                noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(ident))
                pose = OutputPose(x, mask, idx, SURFACE_ARM)

                def update(t, pre, ref):
                    return pose.update(t, pre, ref) if t == 50 else None

                candidates, _ = sample(
                    prior, x, mask, noise, output_rotation=update, **POLICIES["proximal_pm"]
                )
                framed = np.stack([forward_frame(v, ops) for v in candidates[0].numpy()])
                pred, prob = classify(head, framed, y)
                old = reference[condition, ident]
                assert int(old["label"]) == int(y)
                if name == "modelnet40":
                    assert int(old["pred"]) == pred and abs(float(old["true_prob"]) - prob) < 1e-6
                writer.writerow((condition, ident, int(y), pred, prob, pose.updates[0]["reason"]))
            f.flush()
            print(name, condition, "32 matched", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("official", "assets", "pointda", "scannet", "clean_modelnet", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--device", default="mps", choices=["mps", "cpu"])
    p.add_argument("--phase", required=True, choices=["clean", "classify"])
    a = p.parse_args()
    torch.set_num_threads(4)
    z, spec = scan_archive(a.assets)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ("modelnet40", "shapenet", "scannet", "modelnet"):
        prior = load_model(a, z, spec, name)
        (clean if a.phase == "clean" else classify_scan)(a, z, spec, prior, name)
        del prior
        print("COMPLETE", name, a.phase, flush=True)
