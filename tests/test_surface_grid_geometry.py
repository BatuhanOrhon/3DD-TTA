"""Native probe, frozen-head RNG and configurable surface geometry contracts."""
import random

import numpy as np
import pytest
import torch

from scripts.cloudfixer_surface_four_runtime import MODELS, SurfaceRuntime
from test_cloudfixer_diffusion import ConstantEpsilon


@pytest.fixture
def runtime(monkeypatch):
    # The loader and classifying heads are replaced at the native/GPU boundary only.
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
    for name in ('synchronize', 'reset_peak_memory_stats', 'max_memory_allocated'):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    obj = SurfaceRuntime.__new__(SurfaceRuntime)
    obj.identity = {'dataset_files': {'data_rotation_5.npy': {}}}
    obj.condition = None
    obj.options = None
    obj.labels = np.arange(2468) % 40
    obj.model = ConstantEpsilon()

    class Dataset:
        def __getitem__(self, i):
            x = np.random.randn(3, 32).astype('float32').T
            return x, obj.labels[i], np.ones(32), np.arange(32)

    obj._dataset = lambda options, condition: Dataset()

    def forward(name, x):
        assert x.shape == (1, 32, 3) and not torch.is_grad_enabled()
        return (torch.rand(1, 40) + x.mean() + random.random() + np.random.rand()
                + MODELS.index(name))

    obj._forward = forward
    return obj


def test_seed_zero_matches_pinned_runtime_exactly_and_is_independent_of_chunking(runtime):
    from scripts.surface_grid_geometry import GridConfig, native_probes, predict_grid, verify_baseline

    cfg = GridConfig()
    ids = [3, 5]
    assert list(native_probes(cfg)) == [40, 30, 20, 10, 0]
    before = torch.get_rng_state().clone()
    values = predict_grid(runtime, 'rotation', ids, cfg, 0)
    assert values['logits'].shape == (2, 4, 5, 40)
    assert values['probe_indices'].tolist() == [40, 30, 20, 10, 0]
    assert values['ids'].tolist() == values['labels'].tolist() == ids
    reversed_rows = predict_grid(runtime, 'rotation', ids[::-1], {}, 0)
    np.testing.assert_array_equal(values['logits'], reversed_rows['logits'][::-1])
    for i, ident in enumerate(ids):
        historic = runtime.predict('rotation', [ident])
        np.testing.assert_array_equal(values['logits'][i, :, -3:], historic['logits'][0])
    receipt = verify_baseline(runtime, 'rotation', ids)
    assert receipt['exact'] and len({r['logits_sha256'] for r in receipt['objects']}) == 2
    assert torch.equal(before, torch.get_rng_state())


def test_off_baseline_uses_each_native_index_and_addresses_input_and_noise_by_seed(runtime):
    from scripts.cloudfixer_surface_four_runtime import host_rng, tensor_hash
    from scripts.run_cloudfixer_rotation import item
    from scripts.surface_grid_geometry import predict_grid

    cfg = dict(steps=6, start=60, pose_index=40, tau=0, retained=.8)
    one = predict_grid(runtime, 'rotation', [7], cfg, 1)
    assert runtime.model.calls == [60, 50, 40, 30, 20, 10, 0]
    repeat = predict_grid(runtime, 'rotation', [7], dict(cfg, normal_centers=12), 1)
    zero = predict_grid(runtime, 'rotation', [7], cfg, 0)
    assert one['input_sha256'][0] == repeat['input_sha256'][0] != zero['input_sha256'][0]
    with host_rng():
        rng, *historic = item(runtime.dataset, 7, 1, runtime.labels[7])
    assert rng == 100010 and one['input_sha256'][0] == tensor_hash(*historic)
    assert one['probe_indices'].tolist() == [40, 30, 20, 10, 0]
    assert not np.array_equal(one['logits'], zero['logits'])


@pytest.mark.parametrize('overrides', [
    {'pose_index': 49}, {'pose_index': 0}, {'min_angle': 31}, {'min_gap': float('nan')},
    {'half_disagreement': -1}, {'normal_centers': 1}, {'normal_neighbors': 2},
    {'min_margin': -1}, {'tau': -1}, {'retained': 0},
])
def test_rejects_unscheduled_or_invalid_parameters(overrides):
    from scripts.surface_grid_geometry import GridConfig

    with pytest.raises(ValueError):
        GridConfig(**overrides)


def test_box_surface_gate_matches_pinned_accept_and_veto_and_applies_config():
    from cloudfixer_rotation import OutputPose, SURFACE_ARM, axis_rotation
    from scripts.surface_grid_geometry import GridConfig, GridPose

    u, v = np.meshgrid(np.linspace(-1, 1, 16), np.linspace(-1, 1, 16))
    faces = [np.stack([u.ravel(), v.ravel(), np.full(u.size, sign)], axis=1)[:, perm]
             for sign in (-1, 1) for perm in [(0, 1, 2), (2, 0, 1), (1, 2, 0)]]
    x = torch.tensor(np.unique(np.concatenate(faces), axis=0) * [3, 2, 1], dtype=torch.float32)[None]
    q = x @ axis_rotation(0, .27, x) @ axis_rotation(1, -.21, x) @ axis_rotation(2, .22, x)
    ids = torch.arange(x.shape[1])[None]
    mask = torch.ones_like(ids, dtype=torch.bool)
    for observed, expected in [(x, 'surface_veto'), (q, 'accepted')]:
        pinned = OutputPose(observed, mask, ids, SURFACE_ARM)
        pinned.update(50, q, observed)
        pose = GridPose(observed, mask, ids, GridConfig(pose_index=40))
        assert pose.update(50, q, observed) is None and not pose.updates
        pose.update(40, q, observed)
        assert pose.updates[0]['reason'] == pinned.updates[0]['reason'] == expected
        assert torch.equal(pose.pose, pinned.pose)
    for opts, reason in [({'min_margin': 1}, 'surface_veto'), ({'max_angle': 10}, 'unstable'),
                         ({'min_gap': 1}, 'unstable'), ({'normal_neighbors': q.shape[1]}, 'surface_support'),
                         ({'normal_centers': 128, 'normal_neighbors': 12}, 'accepted')]:
        pose = GridPose(q, mask, ids, GridConfig(**opts))
        pose.update(50, q, q)
        assert pose.updates[0]['reason'] == reason
