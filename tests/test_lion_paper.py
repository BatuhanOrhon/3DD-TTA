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

from legacy_trajectory import _rng_state, rng_hash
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
    for phase, batch in [("timing1", 1), ("timing16", 16)]:
        timing = list(runner.draws(phase, batch))
        assert len(timing) == 48
        assert {(u["condition"], u["seed"], u["repeat"]) for u in timing} == {
            (c, 0, r) for c in runner.KINDS for r in range(3)
        }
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

    calls = []

    class Prior(nn.Module):
        def forward(self, x, t, condition_input, clip_feat):
            calls.append((int(t[0]), x.requires_grad, condition_input.requires_grad))
            return x * 0.5 + condition_input * 0.01

    class Decoder(nn.Module):
        def forward(self, _, beta, context, style):
            return context.view(len(context), 2048, 4)[..., :3]

    class Head(nn.Module):
        def forward(self, x):
            torch.rand(1)  # A probe must not advance the trajectory RNG.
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
    rng = rng_hash()
    outputs = {}
    for arm in runner.TIMED:
        calls.clear()
        votes = arm in runner.ARMS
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
        depth = 5 if arm in ("T5", "P5", "T5_PM", "P5_PM") else 8
        assert counts == [depth, 4 if votes else 1, n, n]
        assert [t for t, _, _ in calls] == list(range(10 * depth - 9, 0, -10))
        if arm in ("style_frozen", "local_only"):
            assert all(g and style == (arm == "style_frozen") for _, g, style in calls)
        assert rng_hash() == rng
        outputs[arm] = v
        assert v.shape == (1, 2, n, 3) and torch.isfinite(v).all()
        assert runner.digest_state(state) == before
        if votes:
            assert torch.equal(
                v[:, :, :4],
                runner.infer(arm, model, None, heads, "modelnet40_c", inputs, [42], 0),
            )
        if witness is not None:
            assert torch.stack(witness).shape == (8, 4)
    for terminal, multi in [
        ("T5", "T5_PM"),
        ("P5", "P5_PM"),
        ("T8", "gradient"),
        ("prox_terminal", "cheap"),
    ]:
        assert torch.equal(outputs[terminal][:, :, 0], outputs[multi][:, :, 3])
    assert torch.equal(outputs["style_frozen"], outputs["local_only"])
    assert not torch.equal(outputs["full"], outputs["local_only"])
    assert torch.equal(outputs["gradient"], outputs["full"])
    from knowledge.evidence.lion_paper_20261226.adaptive_20261227.live import rule

    for arm in ("F2", "F4", "F6", "F8", "adaptive", "geometry"):
        calls.clear()
        moves = []
        gate = rule(arm, 0.5, moves)
        v, counts = runner.counted_call(
            model,
            heads[:1],
            lambda gate=gate: runner.infer(
                "cheap",
                model,
                None,
                heads[:1],
                "modelnet40_c",
                inputs,
                [42],
                0,
                exit_rule=gate,
            ),
        )
        k = v.shape[2]
        if arm.startswith("F"):
            assert 2 * k == int(arm[1])
        assert counts == [2 * k, k, k]
        assert torch.equal(v, outputs["cheap"][:, :1, :k])
        assert len(moves) == (min(k, 3) if arm == "geometry" else 0)
        assert rng_hash() == rng and runner.digest_state(state) == before
    with pytest.raises(ValueError):
        runner.infer(
            "T5", model, None, heads, "modelnet40_c", inputs, [42], 0, exit_rule=gate
        )

    with pytest.raises(ValueError):
        runner.infer("N35", model, None, heads, "modelnet40_c", inputs, [42], 0)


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
    uniform = read("uniform.csv")
    assert len(uniform) == 2 * 5 * 17
    for row in uniform:
        if row["group"] == "all15":
            pieces = [
                x
                for x in uniform
                if x["dataset"] == row["dataset"]
                and x["head"] == row["head"]
                and x["group"] in runner.CORRUPTIONS
            ]
            assert {x["group"] for x in pieces} == set(runner.CORRUPTIONS)
        elif row["head"] == "mean4":
            pieces = [
                x
                for x in uniform
                if x["dataset"] == row["dataset"]
                and x["head"] != "mean4"
                and x["group"] == row["group"]
            ]
            assert len(pieces) == 4
        else:
            continue
        for key in ("n", "n5", "prox8", "pm8", "repair", "harm"):
            assert int(row[key]) == sum(int(x[key]) for x in pieces)
    for name in ["history.csv", "gsd.csv", "uniform.csv"]:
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


def test_kaggle_offline_inputs_fail_closed(tmp_path, monkeypatch):
    import base64
    import io
    import zipfile
    from scripts import kaggle_lion_paper as job

    def archive(data):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for name, value in data.items():
                z.writestr(name, value)
        return buf.getvalue()

    data = tmp_path / "input"
    folder = data / "datasets" / "owner" / "private"
    folder.mkdir(parents=True)
    payload = archive({"head.py": b"test"})
    asset = folder / "dgcnn.bin"
    asset.write_bytes(payload)
    inputs = {
        "dgcnn.bin": dict(target="dgcnn.zip", size=len(payload), sha256=sha(payload))
    }
    panel = {ds: dict(assets={"head.py": sha(b"test")}) for ds in job.DATASETS}
    src = archive({"inputs.json": json.dumps(inputs), "panel.json": json.dumps(panel)})
    monkeypatch.setattr(job, "SOURCE", base64.b64encode(src))
    monkeypatch.setattr(job, "ROOT", tmp_path / "valid")
    assert job.stage(data).read_bytes() == src
    assert (job.ROOT / "head.py").read_bytes() == b"test"
    with pytest.raises(FileExistsError):
        job.stage(data)
    monkeypatch.setattr(job, "ROOT", tmp_path / "invalid")
    asset.write_bytes(b"x" + payload[1:])
    with pytest.raises(AssertionError, match="dgcnn.bin"):
        job.stage(data)
    assert not (job.ROOT / "head.py").exists()
    compile(job.SMOKE, "gpu_smoke", "exec")


def test_two_gpu_telemetry_requires_matching_samples_and_success(tmp_path):
    from scripts.check_lion_kaggle import check, telemetry

    rows = [
        (stamp, str(i), "Tesla T4", str(util), "200", "15000", "60")
        for stamp, values in (("a", (0, 50)), ("b", (100, 90)))
        for i, util in enumerate(values)
    ]
    assert telemetry(rows) == dict(
        samples=2, mean_utilization_pct=[50, 70], both_active_pct=50
    )
    for incomplete in ([], rows[:-1], rows + [rows[0]]):
        with pytest.raises(AssertionError):
            telemetry(incomplete)
    (tmp_path / "exit.json").write_text('{"modelnet40_c":0,"scanobjectnn_c":1}')
    with pytest.raises(AssertionError):
        check(tmp_path)


def test_kaggle_readouts_use_shared_terminal_and_match_held_out_labels():
    from scripts.report_lion_kaggle import EVIDENCE, decisions, labels

    for ds, spec in json.loads((EVIDENCE / "panel.json").read_bytes()).items():
        y = labels(ds, spec)
        assert y.shape == (80,)
        with pytest.raises(AssertionError):
            labels(ds, dict(spec, ids=spec["ids"][::-1]))
        logits = np.zeros((1, 7, spec["heads"][0]["num_classes"]))
        logits[0, 3:, (y[0] + 1) % logits.shape[-1]] = 12
        # Three moderately confident votes win PM, but lose to one large logit in LM.
        logits[0, :3] -= 10
        logits[0, :3, y[0]] = 2
        logits[0, :3, (y[0] + 1) % logits.shape[-1]] = 0
        assert decisions(logits, y[:1]).tolist() == [
            [False, True, True, True, False, True, False]
        ]


def test_kaggle_factorial_and_timing_keep_clean_separate():
    from scripts.report_lion_kaggle import contrasts, timing

    grid = {arm: np.zeros((15, 3, 80, 7), dtype=bool) for arm in runner.ARMS}
    grid["P5_PM"][:, :, :20, -2] = True
    grid["P5_PM"][:, :, :8, -3] = True
    grid["T5_PM"][:, :, :4, -2] = True
    effects = {key: 100 * (a.astype(float) - b).mean() for key, a, b in contrasts(grid)}
    assert effects["N5 prox.PM-grad.end"] == 25
    assert effects["N5 PM main"] == 10
    assert effects["N5 guidance main"] == 15
    assert effects["N5 interaction"] == 10
    assert effects["N8 interaction"] == 0
    times = np.ones((16, 3, 2))
    times[:, :, 0] = [16, 32, 48]
    times[0, :, 0] = 1600
    output = []
    timing("test", 16, {"gradient": times}, output)
    assert [(r["group"], r["blocks"], r["ms_per_input"]) for r in output] == [
        ("all15", 45, 2),
        ("clean", 3, 100),
    ]
    assert output[0]["repeat_sd"] == 1


def test_pilot3_pm_windows_and_backward_events():
    from knowledge.evidence.lion_paper_20261226.pilot3 import marks, score

    v = np.zeros((16, 7, 2))
    v[:, :3, 1] = 2
    v[:, 3:, 0] = 50
    grid = {arm: v[:, :4] for arm in score.SCORES}
    z = dict(grid, cheap=v, src=v[:, 0])
    y = score.decisions(z, 2)
    assert (y["P8_PM"] == 1).all() and (y["early"] == 1).all()
    assert (y["P8_end"] == 0).all() and (y["FPS4"] == 0).all()
    v[0, 6, 0] = np.nan
    with pytest.raises(AssertionError):
        score.decisions(z, 2)

    class Tick(int):
        def elapsed_time(self, later):
            return later - self

    events = list(
        zip(
            ["prior", "end", "scd", "backward", "update", "end"],
            map(Tick, [0, 10, 80, 82, 108, 109]),
        )
    )
    assert marks.elapsed(events, 1, True).tolist() == [[10, 2, 26, 1]]
    with pytest.raises(AssertionError):
        marks.elapsed(events, 1, False)
    del events[3]
    assert marks.elapsed(events, 1, False).tolist() == [[10, 28, 0, 1]]


def test_adaptive_pm_never_uses_future_candidates():
    from knowledge.evidence.lion_paper_20261226.adaptive_20261227.live import rule
    from knowledge.evidence.lion_paper_20261226.adaptive_20261227.policy import decide

    # Strong first score, repeated moderate score, two inconsistent scores, fallback.
    z = torch.tensor(
        [
            [[10.0, 0], [0, 70], [0, 70], [0, 70]],
            [[2.0, 0], [3, 0], [0, 70], [0, 70]],
            [[0.0, 1], [2, 0], [2, 0], [0, 70]],
            [[1.0, 0], [0, 2], [1, 0], [0, 50]],
        ]
    )
    exits = torch.zeros(4, dtype=torch.int)
    for k in range(1, 5):
        _, ready = decide(z[:, :k], 0.5)
        exits[(exits == 0) & ready] = 2 * k
    assert exits.tolist() == [2, 4, 6, 8]
    start = torch.tensor([[[0.0, 1, 2, 3], [2.0, 1, 2, 3]]])
    values = []
    allow = rule("geometry", 0.5, values)
    assert allow([z[:1, :1]], start, start)
    assert not allow([z[:1, :1]], start, start + 1)
    assert values[0] == 0 and values[1] > 0.01
    with pytest.raises(ValueError):
        decide(z[:, :0], 0.5)


def test_single_input_early_exit_receipts_and_paired_cost():
    from collections import defaultdict
    from knowledge.evidence.lion_paper_20261226.adaptive_20261227.report import (
        analyze,
        verify_block,
    )

    # Confident first prediction, with geometry vetoing step 2 only.
    steps = np.tile([1, 1, 2, 3, 4, 1, 2], (16, 1))
    z = {
        "ids": np.arange(16),
        "states": np.full((16, 3), "a" * 64),
        "reads": steps,
        "times": np.repeat(steps[..., None], 2, axis=2).astype(float),
        "pred": np.zeros_like(steps),
        "logits": np.zeros((16, 7, 4, 2)),
        "change": np.tile([0.04, 0.001, -1.0], (16, 1)),
        "identical": np.ones((16, 7, 3), bool),
    }
    z["logits"][..., 0] = 20 * (np.arange(4) < steps[..., None])
    block = verify_block(z, z["ids"], 2)
    tables = defaultdict(list)
    right = (np.ones_like(block[0]), *block[1:])
    analyze("test", np.arange(32) % 2, [block, right] * 16, tables)
    (r,) = [
        r
        for r in tables["live_effects"]
        if r["group"] == "all15" and r["reference"] == "F8"
    ]
    assert r["saved_pct"] == 75 and r["time_lo"] == 75 and r["time_hi"] == 75
    assert tables["live_scores"][0]["correct"] == 480
    z["change"][0, 0] = 0
    with pytest.raises(AssertionError):
        verify_block(z, z["ids"], 2)
