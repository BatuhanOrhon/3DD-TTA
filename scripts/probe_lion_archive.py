"""Frozen-mask and matched four-call controls on the November technical/A archives."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from classifier_backbones import FrozenClassifier
from legacy_trajectory import tensor_hash
from lion_guidance_pilot import proximal_chamfer
from scripts.recount_lion_paper import (
    E,
    MN,
    check_data,
    checked,
    npz,
    pm,
    compare,
    scores,
    sha,
    write,
)
from scripts.eval_multibackbone_source import state_hash
from scripts.verify_multibackbone_pointmae_parity import (
    load_pinned_legacy_checkpoint,
    CHECKPOINTS,
)
from trajectory_sampling import view_starts

PANEL = json.loads((E / "lion_paper_20261226/panel.json").read_bytes())[MN]
ARMS = ("full", "style_frozen", "cheap")


def classifiers(checkpoint, assets):
    from models_mate.Point_MAE import Point_MAE

    file = ROOT / "cfgs/tta_modelnet.yaml"
    assert sha(file.read_bytes()) == PANEL["assets"]["cfgs/tta_modelnet.yaml"]
    conf = yaml.safe_load(file.read_text())["model"]
    conf["transformer_config"] = NS(**conf["transformer_config"])
    mae = Point_MAE(NS(**conf, cls_dim=40), build_loss=False)
    weights = load_pinned_legacy_checkpoint(checkpoint, CHECKPOINTS[MN][1])
    for f, d in PANEL["assets"].items():
        if f.startswith(("model_probe_sources/", "checkpoints/")):
            assert sha((assets / f).read_bytes()) == d
    sys.path.insert(0, str(assets / "model_probe_sources"))
    from study_svwa import model

    assert (
        Path(model.__file__).resolve()
        == (assets / "model_probe_sources/study_svwa/model.py").resolve()
    )
    # Only the index-generation device is hard-coded in SVWA's get_graph_feature.
    model.torch = NS(**vars(torch))
    model.torch.device = lambda name: torch.device("cpu" if name == "cuda" else name)
    dg = model.DGCNN_cls(
        NS(
            cls_dim=40,
            k=20,
            emb_dims=1024,
            dropout=0.5,
            transformer_config=NS(dataset_name="scanobject"),
        )
    )
    other = torch.load(
        assets / PANEL["heads"][1]["checkpoint"], map_location="cpu", weights_only=True
    )
    heads = {}
    for i, (name, m, payload) in enumerate(
        [("pointmae", mae, weights), ("dgcnn", dg, other)]
    ):
        state = {k.removeprefix("module."): v for k, v in payload["base_model"].items()}
        assert len(state) == len(payload["base_model"])
        m.load_state_dict(state, strict=True)
        heads[name] = FrozenClassifier(m, name, 40, input_layout="bnc")
        assert state_hash(heads[name]) == PANEL["states"][i + 2]
    return heads


def views(decoded, ids):
    # rotateback and normalize in the same ModelNet frame as the archived run.
    x = torch.from_numpy(decoded).flatten(0, 1)[..., [2, 1, 0]]
    x[..., 2].neg_()
    x = x - (x.amax(1, keepdim=True) + x.amin(1, keepdim=True)) / 2
    x = x / x.amax((1, 2), keepdim=True)
    from utils_mate.misc import fps

    base = fps(x, 1024).reshape(len(ids), 4, 1024, 3)
    terminal = x[3::4]
    rows = torch.arange(len(ids))
    extra = []
    for starts in view_starts(0, ids, 2048, 3).T:
        swapped = terminal.clone()
        swapped[:, 0], swapped[rows, starts] = terminal[rows, starts], terminal[:, 0]
        extra.append(fps(swapped, 1024))
    return torch.cat((base, torch.stack(extra, 1)), 1)


def readouts(v, y):
    assert v.shape == (len(y), 7, 40) and np.isfinite(v).all()
    return np.column_stack([scores(v[:, :4], y), pm(v[:, 3:]) == y])


def gates(z):
    env = json.loads(z.read("environment.json"))
    check_data(MN, env["dataset"]["files"])
    assert env["initial_state_hashes"] == PANEL["states"][:3]
    for k, v in json.loads(z.read("evidence_manifest.json")).items():
        assert sha(z.read(k)) == v["sha256"] and len(z.read(k)) == v["bytes"]
    return json.loads(z.read("selection.json"))


def fixed_probe(z):
    ids = gates(z)["calibration"]
    rows = []
    for name in sorted(
        n for n in z.namelist() if n.endswith("calibration_first_step.npz")
    ):
        case = name.split("/")[0]
        c, i = case.split("_")
        state = json.loads(z.read(case + "/paired_state.json"))
        assert state["ids"] == ids[2 * int(i) : 2 * int(i) + 2]
        t = json.loads(z.read(case + "/full.json"))["details"][0]["timestep"]
        assert t == (340 if c == "background" else 70)
        with npz(z, name) as a:
            q, r = [torch.from_numpy(a[k]) for k in ("clean", "reference")]
            assert (
                tensor_hash(r.reshape(2, -1, 1, 1))
                == state["state_hashes"]["local_latent"]
            )
            q, r = q.double()[..., :3], r.double()[..., :3]
            f, b, k, j = [
                torch.from_numpy(a[n]) for n in ("idx1", "idx2", "keep1", "keep2")
            ]
            f, b = f.long(), b.long()
            assert (
                k.dtype == j.dtype == torch.bool
                and (k.sum(1) == 1945).all()
                and (j.sum(1) == 1945).all()
            )
            actual = (
                torch.from_numpy(a["exact_delta"]).double().reshape(2, 2048, 4)[..., :3]
            )

        def objective(u):
            forward = (u - r.gather(1, f[..., None].expand_as(q))).square().sum(2)
            reverse = (r - u.gather(1, b[..., None].expand_as(r))).square().sum(2)
            return 0.5 * (u - q).square().sum((1, 2)) + 0.05 * (
                (forward * k).sum(1) + (reverse * j).sum(1)
            )

        p = proximal_chamfer(q, r, f, b, k, j, 0.1)
        v = proximal_chamfer(q, r, f, b, k, j, 0.1, fixed=True)
        counts = k.long().scatter_add(1, b, j.long())
        gap = objective(v) - objective(p)
        torch.testing.assert_close(
            gap,
            0.5 * ((1 + 0.1 * counts.double()) * (v - p).square().sum(2)).sum(1),
            atol=1e-12,
            rtol=1e-9,
        )
        assert (objective(p) <= objective(q)).all() and (counts.sum(1) == 3890).all()
        for h, idx in enumerate(state["ids"]):

            def cosine(u):
                return float(
                    torch.nn.functional.cosine_similarity(
                        (u - q)[h].flatten(), actual[h].flatten(), dim=0
                    )
                )

            rows.append(
                dict(
                    condition=c,
                    object_id=idx,
                    t=t,
                    m0=int((counts[h] == 0).sum()),
                    m2=int((counts[h] == 2).sum()),
                    max_m=int(counts[h].max()),
                    unstable_points=int((counts[h] > 14).sum()),
                    start=float(objective(q)[h]),
                    fixed=float(objective(v)[h]),
                    prox=float(objective(p)[h]),
                    gap=float(gap[h]),
                    rms=float((v[h] - p[h]).square().mean().sqrt()),
                    fixed_cos=cosine(v),
                    prox_cos=cosine(p),
                )
            )
    assert len(rows) == 16
    return rows


@torch.no_grad()
def run(raw, assets, checkpoint, dest):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    receipt = json.loads(
        (E / "lion_guidance_pilot_20261107/raw_receipts.json").read_bytes()
    )

    def old(i):
        row = receipt[i]
        return checked(raw / (row["run_id"] + ".zip"), row["sha256"])

    with old(0) as z:
        fixed = fixed_probe(z)
    heads = classifiers(checkpoint, assets)
    print("state guards verified", flush=True)
    rawrows, means, all_scores = [], [], {}
    with old(1) as z:
        ids = gates(z)["pilot"]
        assert len(set(ids)) == 16
        for arm in ARMS:
            for c in ("density", "occlusion"):
                blocks = []
                for i in range(8):
                    with npz(z, f"{c}_{i}/{arm}.npz") as a:
                        assert np.array_equal(a["index"], ids[2 * i : 2 * i + 2])
                        assert np.array_equal(pm(a["logits"]), a["prediction"])
                        x = views(a["decoded"], a["index"])
                        y = a["label"]
                        old_v = a["logits"]
                    data = {"pointmae_native": scores(old_v, y)}
                    for name, head in heads.items():
                        v = torch.stack(
                            [head(x[:, j].contiguous()) for j in range(7)], 1
                        ).numpy()
                        data[name] = readouts(v, y)
                        for h, idx in enumerate(ids[2 * i : 2 * i + 2]):
                            rawrows.append(
                                dict(
                                    condition=c,
                                    arm=arm,
                                    head=name,
                                    object_id=idx,
                                    label=y[h],
                                    predictions="|".join(map(str, v[h].argmax(1))),
                                    pm=pm(v[h : h + 1, :4])[0],
                                    lm=v[h, :4].mean(0, dtype=np.float64).argmax(),
                                    terminal4=pm(v[h : h + 1, 3:])[0],
                                    gpu="|".join(map(str, old_v[h].argmax(1)))
                                    if name == "pointmae"
                                    else "",
                                    gpu_pm=pm(old_v[h : h + 1])[0]
                                    if name == "pointmae"
                                    else "",
                                    max_abs=float(np.abs(v[h, :4] - old_v[h]).max())
                                    if name == "pointmae"
                                    else "",
                                )
                            )
                    blocks.append(data)
                for name in blocks[0]:
                    all_scores[arm, c, name] = np.concatenate([v[name] for v in blocks])
                print(c, arm, flush=True)
    for i, head in enumerate(heads.values()):
        assert state_hash(head) == PANEL["states"][i + 2]
    for head in (*heads, "pointmae_native"):
        for arm in ARMS:
            a = np.stack([all_scores[arm, c, head] for c in ("density", "occlusion")])
            names = ("2", "4", "6", "8", "PM", "LM", "terminal4")[: a.shape[-1]]
            if head == "pointmae_native":
                assert a[..., 4].sum() == 22
            for k, n in enumerate(names):
                if k == 4:
                    continue
                means.append(
                    dict(
                        head=head,
                        arm=arm,
                        ref=n,
                        correct=a[..., 4].sum(),
                        ref_correct=a[..., k].sum(),
                        n=32,
                        **compare(a[..., 4], a[..., k]),
                    )
                )
    dest.mkdir(exist_ok=False)
    for name, records in [("fixed", fixed), ("views", rawrows), ("readouts", means)]:
        write(dest / (name + ".csv"), records)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    run(*map(Path, sys.argv[1:]))
