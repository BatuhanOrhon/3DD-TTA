"""Cross-check the r34 B1 sampler, object-addressed RNG, PCA timing and Point2Vec readouts."""
import numpy as np
import pytest
import torch

from cloudfixer_diffusion import grid, sample
from cloudfixer_rotation import SURFACE_ARM, axis_rotation, rotation_policy
from scripts import point2vec_candidate_geometry as geom
from scripts import run_cloudfixer_rotation as historical
from scripts.surface_grid_geometry import GridConfig, GridPose
from test_cloudfixer_diffusion import ConstantEpsilon


def fixture_runtime(monkeypatch):
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
    runtime = geom.Point2VecCandidateRuntime.__new__(geom.Point2VecCandidateRuntime)
    runtime.labels = np.arange(16) % 40
    runtime.identity = {'dataset_files': {'data_rotation_5.npy': 'fixture'}}
    runtime.condition = 'rotation'
    class Dataset:
        def __getitem__(self, i):
            x = np.random.normal(size=(3, 97)).astype('float32').T
            return x, runtime.labels[i], np.ones(97), np.arange(97)
    runtime.dataset = Dataset()
    runtime._legacy = historical
    runtime.model = ConstantEpsilon()
    runtime._timed = lambda fn: (fn(), .125, 64.)
    calls = []
    def forward(x):
        assert not torch.is_grad_enabled() and x.is_contiguous()
        calls.append(1)
        return torch.rand(1, 40) + x[:, :40, 0]
    runtime.head = forward
    return runtime, calls


def test_prepared_seed2_baseline_is_the_historical_b1_trajectory_and_readout(monkeypatch):
    runtime, _ = fixture_runtime(monkeypatch)
    before = torch.get_rng_state().clone()
    old_np_state = np.random.get_state()
    obj = runtime.prepare('rotation', 9)
    np.testing.assert_array_equal(np.random.get_state()[1], old_np_state[1])
    assert obj.rng == 200015 and obj.label == obj.id == 9
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(obj.rng)
        ref = rotation_policy(runtime.model, runtime.head, obj.xyz, obj.mask, obj.indices, SURFACE_ARM)
    now = runtime.predict_one(obj, 'baseline')
    np.testing.assert_array_equal(now['logits'], ref.logits[0].numpy())
    np.testing.assert_array_equal(now['pose'], ref.pose.numpy())
    assert now['trajectory_sha256'] == geom._tensor_hash(ref.clouds[0])
    assert now['reason'] == ref.diagnostics['updates'][0]['reason']
    assert geom.readout_predictions(now['logits'])['late3'] == ref.probabilities.argmax().item()
    assert torch.equal(before, torch.get_rng_state())


def test_all_arms_leave_prepared_tensors_unchanged_and_use_three_native_indexed_calls(monkeypatch):
    runtime, calls = fixture_runtime(monkeypatch)
    obj = runtime.prepare('rotation', 7)
    initial = (obj.xyz.clone(), obj.mask.clone(), obj.indices.clone())
    hashes = {}
    for arm in reversed(geom.GEOMETRIES):
        cfg = geom.GEOMETRIES[arm]
        runtime.model.calls.clear()
        calls.clear()
        result = runtime.predict_one(obj, arm)
        native = grid(steps=cfg.steps, start=80)
        assert runtime.model.calls == native and len(calls) == 3
        assert result['probe_indices'].tolist() == native[-3:]
        assert result['probe_indices'].tolist() == ([27, 13, 0] if arm == 'only_steps' else [20, 10, 0])
        assert result['seconds'] == .125 and result['peak_mib'] == 64.
        assert result['input_sha256'] == geom._tensor_hash(*initial)
        assert all(torch.equal(a,b) for a,b in zip(initial,(obj.xyz,obj.mask,obj.indices)))
        pose = GridPose(obj.xyz,obj.mask,obj.indices,GridConfig(steps=cfg.steps,pose_index=cfg.pose_index,tau=cfg.tau))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(obj.rng)
            noise = torch.randn_like(obj.xyz)
            torch.randint(2**31,(501,))
            reference, _ = sample(runtime.model,obj.xyz,obj.mask,noise,steps=cfg.steps,start=cfg.start,
                                  tau=cfg.tau,retained=cfg.retained,probe_indices=native[-3:],output_rotation=pose.update)
        assert [row['index'] for row in pose.updates] == [cfg.pose_index]
        assert result['reason'] == pose.updates[0]['reason']
        np.testing.assert_array_equal(result['pose'], pose.pose.numpy())
        assert result['trajectory_sha256'] == geom._tensor_hash(reference[0])
        hashes[arm] = result['trajectory_sha256']
    for arm in geom.GEOMETRIES:
        assert runtime.predict_one(obj, arm)['trajectory_sha256'] == hashes[arm]


def test_native_surface_acceptance_at_registered_timestep(monkeypatch):
    runtime, _ = fixture_runtime(monkeypatch)
    class IdentityPrior(ConstantEpsilon):
        def alpha(self,g,target_tensor):
            return torch.ones((1,1,1))
        def sigma(self,g,target_tensor):
            return torch.zeros((1,1,1))
    runtime.model = IdentityPrior()
    u,v = np.meshgrid(np.linspace(-1,1,12),np.linspace(-1,1,12))
    faces=[np.stack([u.ravel(),v.ravel(),np.full(u.size,s)],axis=1)[:,p]
           for s in (-1,1) for p in ((0,1,2),(2,0,1),(1,2,0))]
    box=torch.tensor(np.unique(np.concatenate(faces),axis=0)*[3,2,1],dtype=torch.float32)[None]
    x=box @ axis_rotation(0,.27,box) @ axis_rotation(1,-.21,box) @ axis_rotation(2,.22,box)
    ids=torch.arange(x.shape[1])[None]; mask=torch.ones_like(ids,dtype=torch.bool)
    obj=geom.PreparedObject('rotation',0,0,200006,x,mask,ids,geom._tensor_hash(x,mask,ids))
    for arm,cfg in geom.GEOMETRIES.items():
        _,_,row,_=geom._trajectory(runtime.model,runtime.head,obj,cfg)
        assert row['index']==cfg.pose_index and row['reason']=='accepted' and row['applied_degrees']>0, arm


def test_probability_weight_order_and_temperature_over_batched_logits():
    values = np.random.default_rng(211).normal(size=(150,3,40)).astype(np.float32)
    result=geom.readout_predictions(values)
    def reference(t,weights):
        scores=torch.from_numpy(values).double().div(t).softmax(-1)
        return (scores*torch.tensor(weights)[None,:,None]).sum(1).argmax(-1).numpy()
    np.testing.assert_array_equal(result['late3'],reference(1.,[1,1,1]))
    weighted=result['late3_w9_1_0_T0p75']
    np.testing.assert_array_equal(weighted,reference(.75,[9,1,0]))
    assert np.any(weighted!=reference(1.,[9,1,0])) and np.any(weighted!=reference(.75,[0,1,9]))
    with pytest.raises(ValueError,match='finite'):
        geom.readout_predictions(np.full((3,40),np.nan))
