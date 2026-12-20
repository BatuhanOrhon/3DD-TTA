import sys
from types import SimpleNamespace

import pytest
import numpy as np
import torch

import lion_surface_pm as sampler
from legacy_trajectory import _rng_state
from scripts.run_lion_surface_pm import pm


@pytest.mark.parametrize("n_classes", [40, 15])
def test_noise_matched_grid_and_true_native_terminal(monkeypatch, n_classes):
    alphas = (1 - torch.linspace(0.0001, 0.02, 1000)).cumprod(0)
    indices = [67, 58, 49, 40, 31, 22, 13, 5, 0]
    assert sampler.native_grid(alphas) == indices
    monkeypatch.setitem(
        sys.modules,
        "diffusers",
        SimpleNamespace(
            DDIMScheduler=lambda **kwargs: SimpleNamespace(alphas_cumprod=alphas)
        ),
    )
    vae = torch.nn.Identity().eval()
    vae.global2style = lambda z: z
    h = torch.arange(12, dtype=torch.float32).reshape(1, 12, 1, 1)
    noise = torch.full_like(h, 0.5)
    z = torch.ones(1, 1, 1, 1)
    expected = h
    calls = []

    def denoise(x, t, condition_input, clip_feat):
        i = int(t.item()) - 1
        calls.append(i)
        assert condition_input is z
        torch.testing.assert_close(
            x, alphas[i].sqrt() * expected + (1 - alphas[i]).sqrt() * noise
        )
        return noise

    lion = SimpleNamespace(vae=vae, priors=[None, denoise])
    flags = []

    def readout(clean, style, terminal):
        assert style is z
        torch.testing.assert_close(clean, h)
        flags.append(terminal)
        return torch.zeros(1, n_classes)

    state = dict(
        local_latent=h, shape_latent=z, noise=noise, rng_after_prepare=_rng_state()
    )
    observed = h.reshape(1, 3, 4)[..., :3]
    logits, decisions = sampler.sample_surface(
        lion, state, observed, lambda clean, z: clean.reshape(1, 3, 4)[..., :3], readout, num_classes=n_classes
    )
    assert logits.shape == (1, 3, n_classes) and decisions == [0.0]
    assert calls == indices and flags == [False, False, True]

    def unexpected_pose(*args):
        pytest.fail("Disabled PCA must not call the intermediate decoder")

    off, degrees = sampler.sample_surface(
        lion, state, observed, unexpected_pose, readout, num_classes=n_classes, use_pose=False
    )
    assert torch.equal(off, logits) and degrees == [0.0]


def test_pose_transports_only_local_xyz_and_pm_averages_probabilities():
    h = torch.tensor([[[1.0, 2.0, 3.0, 7.0], [4.0, 5.0, 6.0, 8.0]]])
    pose = torch.tensor([[[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    result = sampler.rotate_local(h, pose)
    torch.testing.assert_close(result[..., 3], h[..., 3])
    torch.testing.assert_close(
        result[..., :3], torch.tensor([[[-2.0, 1.0, 3.0], [-5.0, 4.0, 6.0]]])
    )
    logits = np.array([[[2.0, 0.0], [2.0, 0.0], [0.0, 10.0]]])
    assert pm(logits).tolist() == [0]
    assert logits.mean(axis=1).argmax(-1).tolist() == [1]


@pytest.mark.parametrize("dataset,n_obj,n_cls", [(None, 2468, 40), ("scanobjectnn_c", 581, 15)])
def test_archive_recount_rejects_mismatched_identity(tmp_path, dataset, n_obj, n_cls):
    import hashlib
    import io
    from cloudfixer_store import MountStore, canonical, commit_unit
    from research_artifacts import CORRUPTIONS
    from scripts.archive_lion_surface_pm import finalize, verify
    from scripts.run_lion_surface_pm import recount, units
    import pytest

    folder = tmp_path / "fixture"
    store = MountStore(folder)
    config = {"batch_size": n_obj}
    if dataset:
        config["dataset"] = dataset
    ids = np.arange(n_obj)
    y = ids % n_cls
    store.put("labels.json", canonical(y.tolist()))
    store.put("config.json", canonical(config))
    new = np.zeros((len(y), 3, n_cls), np.float32)
    old = np.zeros((len(y), 4, n_cls), np.float32)
    new[np.arange(len(y)), :, y] = 5.0
    stream = io.BytesIO()
    np.savez_compressed(
        stream,
        ids=ids,
        labels=y,
        new=new,
        old=old,
        angle=np.zeros(len(y)),
        seconds=np.ones(3),
        state_sha256=np.array(["0" * 64] * 5),
        peak_mb=np.ones(2),
        old_native_pm=np.zeros_like(y),
    )
    for corruption in CORRUPTIONS:
        commit_unit(store, next(units(config, corruption)), stream.getvalue())
    rows = recount(store)
    assert len(rows) == 15 and all(
        r["new"] == n_obj and r["old"] == (y == 0).sum() and r["repair"] == (y != 0).sum() and r["harm"] == 0
        for r in rows
    )
    for name in (
        "command.txt",
        "environment.txt",
        "notes.md",
        "stdout.log",
        "calibration.json",
    ):
        store.put(name, b"fixture")
    store.put("results.json", canonical(rows))
    archive = tmp_path / "evidence.zip"
    finalize(folder, archive)
    import csv
    summary = list(csv.DictReader(io.StringIO(store.get("summary.csv").decode())))
    assert all(row["dataset"] == (dataset or "modelnet40_c") for row in summary)
    verify(archive, hashlib.sha256(archive.read_bytes()).hexdigest(), folder.name)
    import json

    receipt = next(folder.glob("unit_*.json"))
    info = json.loads(receipt.read_text())
    info["unit"]["ids"] = [0] * n_obj
    receipt.write_bytes(canonical(info))
    with pytest.raises(ValueError, match="identity"):
        recount(store)
