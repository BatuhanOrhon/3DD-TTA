from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import scan_fps as fps


def test_fixed_indices_and_shared_views():
    # Deliberately return a new FPS order for every repair.
    calls = []
    def sampling(x, n):
        assert n == 1024
        calls.append(1)
        return torch.tensor([[0, 1]] if len(calls) == 1 else [[1, 0]])

    ops = SimpleNamespace(furthest_point_sample=sampling,
                          gather_operation=lambda x, ids: x[:, :, ids[0]])
    points = torch.tensor([[[1., 0., 0.], [-1., 0., 0.]]] * 5)
    scores, changed = fps.classify(points, lambda x, features: x[:, 0].repeat(1, 5), ops)
    assert scores.shape == (9, 15) and len(calls) == 5
    np.testing.assert_array_equal(scores[:, 0], [1, -1, -1, -1, -1, 1, 1, 1, 1])
    np.testing.assert_array_equal(changed, [2] * 4)


def test_replay_counts_and_resume(tmp_path, monkeypatch):
    monkeypatch.setitem(fps.PLAN, 'conditions', ['original', 'uniform'])
    monkeypatch.setitem(fps.PLAN, 'ids', list(range(8)))
    s = fps.scan.store
    cfg = dict(plan=fps.PLAN, reference=fps.REFERENCE, run_id='probe',
               bootstrap_seed=fps.BOOTSTRAP, arms=fps.ARMS)
    key = s.seal_json(tmp_path, 'config.json', cfg)
    blocks = {}
    for cond, seed, ids, suffix in fps.scan.schedule():
        logits = np.zeros((8, 9, 15), dtype=np.float32)
        logits[:, 2:5, 1] = 10
        obs = fps.predictions(logits[:, :5])
        meta = dict(config=key, condition=cond, seed=seed, ids=ids, labels=np.zeros(8), expected=obs)
        payload = dict(logits=logits, ms=np.ones(8), peak_mib=np.ones(8), changed=np.zeros((8, 4)))
        row, blocks[suffix] = s.publish_block(tmp_path, suffix, meta, lambda: payload, fps.validate)
        _, digest = s.publish_block(tmp_path, suffix, meta, lambda: pytest.fail('Recomputed'), fps.validate)
        assert blocks[suffix] == digest
    s.seal_json(tmp_path, 'complete.json', dict(config=key, blocks=blocks))
    docs = fps.recount(lambda k: (tmp_path / k).read_bytes())
    assert b'all15,XYZ_fixed,XYZ,24,24,0,1.000000000,24,0,100.000000000' in docs['summary.csv']
    with pytest.raises(ValueError, match='Historical'):
        fps.validate(dict(row, expected=obs + 1))
    (tmp_path / suffix).write_bytes(b'broken')
    with pytest.raises(ValueError, match='SHA'):
        fps.recount(lambda k: (tmp_path / k).read_bytes())
