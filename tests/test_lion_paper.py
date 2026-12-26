"""Checks for CPU scoring and the controlled LION runner. No native/GPU claims."""

import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from torch import nn

from legacy_trajectory import _rng_state
from lion_guidance_pilot import proximal_chamfer
from scripts import run_lion_paper as runner
from scripts.prepare_lion_paper import select
from scripts.probe_lion_archive import readouts
from scripts.recount_lion_paper import compare, sha


def test_frozen_step_matches_at_two_and_leaves_zero_unchanged():
    q = torch.zeros(1, 4, 3, dtype=torch.float64)
    r = torch.ones_like(q)
    # m = 3, 2, 1, 0 after trimming.
    args = (
        q,
        r,
        torch.arange(4)[None],
        torch.tensor([[0, 0, 1, 3]]),
        torch.tensor([[1, 1, 1, 0]], dtype=torch.bool),
        torch.tensor([[1, 1, 1, 0]], dtype=torch.bool),
        0.1,
    )
    p = proximal_chamfer(*args)
    v = proximal_chamfer(*args, fixed=True)
    np.testing.assert_allclose(p[0, :, 0], [3 / 13, 2 / 12, 1 / 11, 0])
    np.testing.assert_allclose(v[0, :, 0], [3 / 12, 2 / 12, 1 / 12, 0])
    assert torch.equal(p[:, 3], q[:, 3]) and (p[0, 0] < v[0, 0]).all()


def test_count_original_objects_and_separate_logit_probability_and_repeated_terminal():
    a = np.zeros((1, 7, 40))
    a[0, :, 2:] = -100
    a[0, :, 0] = [-2, -2, -2, 20, 2, 2, 2]
    assert readouts(a, np.array([1])).tolist() == [
        [True, True, True, False, True, False, False]
    ]
    x = np.array([[1, 0], [0, 1]])
    assert compare(x, 1 - x) == dict(delta_pp=0, lo=0, hi=0, repair=2, harm=2)
    with pytest.raises(ValueError):
        compare(x, x[:1])


def test_panel_gates_and_counts(tmp_path):
    ids = select(np.repeat(np.arange(40), 4), np.arange(0, 160, 4))
    np.testing.assert_array_equal(np.bincount(ids // 4), np.full(40, 2))
    assert np.all(ids % 4)
    units = list(runner.draws("paired", 16))
    assert len(units) == 3 * 16 * 5 and len(
        set(tuple(v.values()) for v in units)
    ) == len(units)
    assert len(list(runner.draws("timing1", 1))) == 16
    assert "background" in runner.KINDS and len(runner.KINDS) == 16
    folder = Path("knowledge/evidence/lion_paper_20261226")
    for ds, spec in json.loads((folder / "panel.json").read_bytes()).items():
        assert "labels" not in spec and spec["split"] == "train"
        assert spec["ids"] == json.loads((folder / (ds + ".json")).read_bytes())["ids"]
        (tmp_path / (ds + ".zip")).write_bytes(b"corrupt")
        with pytest.raises(AssertionError):
            runner.read_panel(tmp_path, ds, spec)
    assert (
        sha((folder / "panel.json").read_bytes())
        == json.loads((folder / "snapshot.json").read_bytes())["files"]["panel.json"]
    )


def test_shared_state_paths_and_budget_with_cpu_spies(monkeypatch):
    class Scheduler:
        def __init__(self, **kwargs):
            self.config = NS(**kwargs)
            self.final_alpha_cumprod = torch.tensor(1.0)
            self.alphas_cumprod = torch.linspace(1, 0.01, 1000)

        def set_timesteps(self, n, device):
            self.timesteps = torch.arange(990, -1, -10)

        def step(self, eps, t, x):
            return NS(pred_original_sample=x - eps * 0.1, prev_sample=x - eps * 0.05)

    class Prior(nn.Module):
        def forward(self, x, t, condition_input, clip_feat):
            return x * 0.5 + condition_input * 0.01

    class Decoder(nn.Module):
        def forward(self, _, beta, context, style):
            return context.view(len(context), 2048, 4)[..., :3]

    class Head(nn.Module):
        def forward(self, x):
            return x.mean(1)

    def distance(q, r):
        d = (q - r).square().sum(-1)
        ids = torch.arange(q.size(1))[None].expand_as(d)
        return d, d, ids, ids

    monkeypatch.setitem(sys.modules, "diffusers", NS(DDIMScheduler=Scheduler))
    monkeypatch.setitem(
        sys.modules,
        "third_party.ChamferDistancePytorch.chamfer3D.dist_chamfer_3D",
        NS(chamfer_3DDist=lambda: distance),
    )
    monkeypatch.setitem(
        sys.modules, "utilities_3dd_tta", NS(grad_freeze=lambda model: None)
    )
    spec = importlib.util.spec_from_file_location("tta", "tta.py")
    tta = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "tta", tta)
    spec.loader.exec_module(tta)
    tta.torch = NS(**vars(torch))
    tta.torch.ones = lambda n, dtype, device: torch.ones(n, dtype=dtype)
    monkeypatch.setattr(runner, "native_fps", lambda x: (x[:, :1024], None))
    monkeypatch.setattr(runner, "alternate_fps", lambda x, s: (x[:, 1:1025], None))
    monkeypatch.setattr(runner, "decoded_to_geometry", lambda x, *args: x)
    vae = nn.Module()
    vae.global2style = nn.Identity()
    vae.decoder = Decoder()
    model = NS(vae=vae.eval(), priors=nn.ModuleList([nn.Identity(), Prior()]).eval())
    heads = [Head().eval(), Head().eval()]
    h = torch.linspace(-1, 1, 8192).reshape(1, -1, 1, 1)
    state = dict(
        local_latent=h,
        shape_latent=torch.ones(1, 1, 1, 1),
        noise=h.flip(1),
        rng_after_prepare=_rng_state(),
    )
    inputs = torch.zeros(1, 2048, 3), None, None, state
    before = runner.digest_state(state)
    for arm in runner.TIMED:
        votes = arm in runner.ARMS and arm != "T5"
        witness = [] if arm == "cheap" else None

        def execute():
            return runner.infer(
                arm,
                model,
                None,
                heads,
                "modelnet40_c",
                inputs,
                [42],
                0,
                votes=votes,
                audit=witness,
            )

        v, counts = runner.counted_call(model, heads, execute)
        n = 7 if votes else 4 if arm == "terminal4" else 1
        assert counts == [5 if arm == "T5" else 8, 4 if votes else 1, n, n]
        assert v.shape == (1, 2, n, 3) and torch.isfinite(v).all()
        assert runner.digest_state(state) == before
        if votes:
            assert torch.equal(
                v[:, :, :4],
                runner.infer(arm, model, None, heads, "modelnet40_c", inputs, [42], 0),
            )
        if witness is not None:
            assert torch.stack(witness).shape == (8, 4)


def test_published_counts_against_object_records():
    evidence = Path("knowledge/evidence/lion_paper_20261226")

    def read(name):
        with (evidence / name).open() as stream:
            return list(csv.DictReader(stream))

    views = read("views.csv")
    assert (
        len({(r["object_id"], r["condition"], r["arm"], r["head"]) for r in views})
        == len(views)
        == 192
    )
    for row in views:
        if row["head"] == "pointmae":
            assert row["gpu"].split("|") == row["predictions"].split("|")[:4]
            assert row["pm"] == row["gpu_pm"]
        assert (
            len({r["label"] for r in views if r["object_id"] == row["object_id"]}) == 1
        )
    for result in read("readouts.csv"):
        if result["ref"] != "terminal4":
            continue
        rows = [
            r for r in views if (r["head"], r["arm"]) == (result["head"], result["arm"])
        ]
        assert len(rows) == 32 and len(set(r["object_id"] for r in rows)) == 16
        right, other = [
            sum(r[k] == r["label"] for r in rows) for k in ("pm", "terminal4")
        ]
        assert right == int(result["correct"]) and other == int(result["ref_correct"])
        assert right - other == int(result["repair"]) - int(result["harm"])
    for name in ["history.csv", "gsd.csv"]:
        for row in read(name):
            n = int(row["n"])
            assert (
                abs(
                    (int(row["repair"]) - int(row["harm"])) * 100 / n
                    - float(row["delta_pp"])
                )
                < 1e-6
            )
    for r in read("scores.csv"):
        if r["group"] != "all15":
            continue
        rows = [
            x
            for x in read("conditions.csv")
            if x["panel"] == r["panel"] and x["condition"] != "original"
        ]
        assert len(rows) == 15
        counts = np.array([x["counts"].split("|") for x in rows], int).sum(0)
        np.testing.assert_array_equal(counts, np.array(r["correct"].split("|"), int))
        assert (
            sum(int(x["repairs"]) - int(x["harms"]) for x in rows)
            == counts[-2] - counts[-3]
        )
    for r in read("fixed.csv"):
        assert float(r["prox"]) <= min(float(r["start"]), float(r["fixed"]))
        if not int(r["unstable_points"]):
            assert float(r["fixed"]) <= float(r["start"])
