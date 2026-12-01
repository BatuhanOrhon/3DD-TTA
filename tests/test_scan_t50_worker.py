import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cloudfixer_store import sha
from scripts import run_scan_t50 as worker


def candidates(ids):
    ids = np.asarray(ids)
    size = len(ids)
    scores = np.repeat(np.eye(15, dtype=np.float32)[ids % 15, None], 3, axis=1)
    return dict(clouds=np.zeros((size, 3, 8, 3), dtype=np.float32), logits=scores,
                probe_seeds=np.zeros((size, 3), dtype=np.int64), pose=np.repeat(np.eye(3)[None], size, axis=0),
                reason=np.array(['unstable'] * size), angle_deg=np.zeros(size),
                model_ms=np.ones(size), geometry_ms=np.ones(size), peak_mib=np.ones(size))


def test_geometry_picker_rejects_changed_frame_rng_pose_or_pm():
    ref = candidates([4])
    assert worker.equivalent(ref, ref)['equivalent']
    for field in ('clouds', 'probe_seeds', 'pose', 'reason', 'angle_deg', 'logits'):
        trial = {k:np.copy(v) for k,v in ref.items()}
        trial[field].flat[0] = 'accepted' if field == 'reason' else 5
        assert not worker.equivalent(trial, ref)['equivalent']


def test_block_bindings_require_expected_labels_finite_logits_and_intact_sidecar(tmp_path):
    labels = np.array([0, 1, 2])
    name = worker.block_name('geometry', 'rotation', 0)
    expected = worker.identity('geometry', 'rotation', [0, 1], labels, 'config', 'profile', 'runtime')
    validate = lambda row: worker.validate_geometry(row, 8)
    def compute():
        return candidates([0, 1])
    row, digest = worker.publish_block(tmp_path, name, expected, compute, validate)
    assert row['clouds'].shape == (2, 3, 8, 3) and digest == sha((tmp_path / name).read_bytes())
    (tmp_path / (name+'.sha256')).unlink()
    saved, recovered = worker.publish_block(tmp_path, name, expected, lambda: pytest.fail('recomputed'), validate)
    assert np.array_equal(saved['logits'], row['logits']) and recovered == digest
    assert (tmp_path / (name+'.sha256')).read_text() == digest+'\n'
    for key, replacement in (('ids', [1,0]), ('labels', [1,0]), ('condition','density'),
                             ('config_sha256','other'), ('runtime_sha256','other'), ('profile_sha256','other')):
        with pytest.raises(ValueError, match='identity'):
            worker.publish_block(tmp_path, name, dict(expected, **{key:replacement}), compute, validate)
    (tmp_path / name).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='SHA-256'):
        worker.publish_block(tmp_path, name, expected, compute, validate)
    for shape in ((2,3,40), (2,2,15), (2,3,15)):
        bad = dict(compute(), logits=np.full(shape, np.nan, dtype=np.float32))
        with pytest.raises(ValueError, match='score vectors'):
            worker.publish_block(tmp_path, 'bad.npz', expected, lambda: bad, validate)


def test_head_smoke_validates_scores_with_the_labels_from_the_geometry(tmp_path, monkeypatch):
    ids = np.array(worker.PROFILE_IDS)
    labels = (ids + 7) % 15
    geometry = dict(candidates(ids), ids=ids, labels=labels)
    monkeypatch.setattr(worker, 'CORRUPTIONS', ('rotation',))
    monkeypatch.setattr(worker.scan, 'load_points', lambda *_: np.zeros((len(ids), 8, 3)))
    monkeypatch.setattr(worker, 'read_profile', lambda *_: ({'smoke_sha256': 'geometry'}, 'profile'))
    monkeypatch.setattr(worker, 'read_geometry', lambda *_: (geometry, 'geometry'))

    def evaluate(head, row):
        scores = candidates(ids[:len(row['clouds'])])
        return {key: scores[key] for key in ('logits', 'model_ms', 'peak_mib')}

    args = SimpleNamespace(output=tmp_path, deadline_epoch=float('inf'))
    report = worker.head_smoke(args, SimpleNamespace(evaluate=evaluate), labels, tmp_path, 'config', 'heads', 'geo')
    checks = report['calibrations']['rotation']['heads']
    assert set(checks) == set(worker.scan.HEADS[1:])
    assert all(entry['exact_b1_replay'] for entry in checks.values())


def test_split_worker_skips_verified_heads_and_keeps_short_tail(tmp_path, monkeypatch):
    labels = np.arange(37) % 15
    calls = {}
    class Geometry:
        directory = Path('.')
        def items(self, condition, ids):
            return ids
        def evaluate(self, ids):
            calls['geometry'] = calls.get('geometry', 0) + len(ids)
            return candidates(ids)
    class Heads:
        def evaluate(self, h, geo):
            calls[h] = calls.get(h, 0) + len(geo['ids'])
            return {k:geo[k] for k in ('logits','model_ms','peak_mib')}
    g = Geometry()
    g.labels = labels
    monkeypatch.setattr(worker.scan, 'N', len(labels))
    monkeypatch.setattr(worker, 'CORRUPTIONS', ('rotation',))
    monkeypatch.setattr(worker.scan, 'load_points', lambda *args:np.zeros((37,8,3)))
    args = SimpleNamespace(output=tmp_path, deadline_epoch=float('inf'), boot_id='test-boot')
    profile = dict(condition='rotation', config_sha256='config', runtime_sha256='geometry-runtime', batch_size=4,
                   independent_b1_ids=[0,1], trials=[dict(size=i,equivalent=True,headroom=True) for i in (1,4)])
    profile_sha = worker.seal_json(tmp_path, 'profile_rotation.json', profile)
    worker.process_geometry(args, g,'rotation','config','geometry-runtime')
    worker.seal_json(tmp_path, 'head_smoke.complete.json', dict(config_sha256='config', runtime_sha256='head-runtime',
        geometry_runtime_sha256='geometry-runtime', calibrations={'rotation':{'profile_sha256':profile_sha}}))
    for _ in range(2):
        worker.process_heads(args, Heads(), labels, Path('.'), 'config', 'head-runtime', 'geometry-runtime')
        worker.process_geometry(args, g,'rotation','config','geometry-runtime')
    assert calls == dict.fromkeys(('geometry', *worker.scan.HEADS[1:]),37)
    geo_name = worker.block_name('geometry', 'rotation', 32)
    geo_hash = sha(worker.contents(tmp_path, geo_name))
    for h in worker.scan.HEADS:
        name = worker.block_name(h, 'rotation', 32)
        with np.load(io.BytesIO(worker.contents(tmp_path, name))) as row:
            assert np.array_equal(row['ids'], np.arange(32,37))
            assert np.array_equal(row['labels'], labels[32:37])
            assert row['geometry_sha256'] == geo_hash
            assert row['logits'].shape == (5,3,15)
            assert np.array_equal(row['logits'][:,-1].argmax(-1),labels[32:])


def test_three_scan_logits_use_same_probe_draws_as_independent_b1():
    torch = pytest.importorskip('torch')
    from tests.test_cloudfixer_diffusion import ConstantEpsilon
    from cloudfixer_rotation import rotation_policy, SURFACE_ARM
    from scripts.cloudfixer_surface_four_runtime import shared_trajectory, score_clouds
    x = torch.randn(1,32,3, generator=torch.Generator().manual_seed(101))
    item = (7, x, torch.ones(1,32,dtype=torch.bool), torch.arange(32)[None])
    model = ConstantEpsilon()
    clouds, seeds, _ = shared_trajectory(model, [item])
    def head(cloud):
        return torch.rand(1,15) + cloud.mean()
    logits = score_clouds(head, clouds, seeds, num_classes=15)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        single = rotation_policy(ConstantEpsilon(), head, *item[1:], SURFACE_ARM)
    assert torch.equal(single.clouds, clouds) and torch.equal(single.logits, logits)
    assert np.array_equal(worker.predictions(logits.numpy())[0],single.probabilities.argmax(-1).numpy())
