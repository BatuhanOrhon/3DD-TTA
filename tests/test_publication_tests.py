from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import publication_protocol as p
from scripts import run_publication_tests as run
from scripts.run_scan_t50 import publish_block, sidecar
from test_cloudfixer_diffusion import ConstantEpsilon


def test_panel_angles_and_unseen_split():
    for task in p.N:
        a, b = p.ids_for(task), p.ids_for(task, True)
        assert len(set(a) | set(b)) == 128
        assert np.array_equal(a, p.ids_for(task))
    for condition in p.ANGLES:
        r = p.transform(condition, 2)
        assert p.degrees(r) == pytest.approx(float(condition.split('_')[-1]))
        np.testing.assert_allclose(r @ p.transform(condition, 3), np.eye(3), atol=1e-14)
    assert len(set(p.BASE+p.PANELS['angles']+p.PANELS['severity'])) == 1+75+24


def test_motion_limit_is_independent_of_proposal(monkeypatch):
    rot = torch.tensor(p.transform('z_45', 2), dtype=torch.float32)
    monkeypatch.setattr(run.GridPose, 'pca', lambda *args: rot)
    x = torch.ones(1, 32, 3)
    for name, expected in [('gate60', 30), ('move60', 45)]:
        delta, reason = run.propose(name, x, x, torch.ones(1, 32), torch.arange(32)[None])
        assert reason == 'accepted'
        assert p.degrees(delta.numpy()) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize('task,classes', [('pose', 40), ('scan', 15)])
def test_replay_and_torn_commit(monkeypatch, task, classes, tmp_path):
    monkeypatch.setattr(run, 'timed', lambda fn: (fn(), .001, 12))
    def head(x):
        return torch.rand(1, classes)+x.mean()
    def cf(args, model, x, mask, ind):
        assert mask.shape == x.shape[:2]+(1,)
        return x
    env = SimpleNamespace(head=head, prior=ConstantEpsilon(), labels=np.zeros(p.N[task]),
                          parallel=None, adapt=SimpleNamespace(cloudfixer=cf))
    x = torch.randn(1, 64, 3)
    record = (19, x, torch.ones(1, 64), torch.arange(64)[None])
    def compute():
        row = run.evaluate(env, record, x, np.eye(3), p.ARMS[task], {'CF': 30})
        return {k: np.stack([v]) for k, v in row.items()}
    expected = dict(ids=[19], labels=[0], arms=p.ARMS[task], task=task, cf_names=['CF'])
    name = 'block.npz'
    row, digest = publish_block(tmp_path, name, expected, compute, p.validate)
    repeat = compute()
    for k in repeat:
        np.testing.assert_array_equal(row[k], repeat[k])
    assert {'raw', 'frame', 'D', 't0', 'terminal3', 'CF', 'CF_mix', 'D_mix'} <= p.decisions(row).keys()
    sidecar(tmp_path/name).unlink()
    fail = lambda: pytest.fail('recomputed committed block')
    assert publish_block(tmp_path, name, expected, fail, p.validate)[1] == digest
    with pytest.raises(ValueError, match='identity'):
        publish_block(tmp_path, name, dict(expected, ids=[1]), fail, p.validate)
    (tmp_path/name).write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='SHA-256'):
        publish_block(tmp_path, name, expected, fail, p.validate)



def test_archive_recount_and_weight_interaction(monkeypatch, tmp_path):
    from zipfile import ZipFile
    from scripts import report_publication_tests as report
    from scripts.run_scan_t50 import seal_json
    from cloudfixer_store import sha

    ids = np.array([23, 18])
    monkeypatch.setattr(p, 'ids_for', lambda *_: ids)
    monkeypatch.setitem(p.PANELS, 'base', ['original', 'rotation_5', 'cutout_5'])
    folder = tmp_path/'data'
    spec = dict(run_id='fixture', panel='base', confirmation=False, ids=ids.tolist(), task='scan',
                prior='modelnet40', conditions=p.PANELS['base'], seeds=list(p.SEEDS), block=p.BLOCK,
                arms=p.ARMS['scan'], timings=['D', 'raw', 'frame', 'CF'])
    digest = seal_json(folder, 'config.json', spec)
    blocks = {}
    def compute():
        logits = np.zeros((2, 3, 3, 15), np.float32)
        cf = np.zeros((2, 1, 15), np.float32)
        cf[1, 0, 1] = 1
        return dict(logits=logits, cf=cf, source=logits[:, :2, 0], terminal3=logits[:, 1],
                    input_sha=['a'*64, 'b'*64], probe_seeds=np.zeros((2, 3), int),
                    pose=np.tile(np.eye(3), (2, 3, 1, 1)), transform=np.tile(np.eye(3), (2, 1, 1)),
                    applied=np.zeros((2, 3)), residual_nn=np.zeros((2, 3)), reason=np.full((2, 3), 'unstable'),
                    proposal=np.zeros(2), ms=np.ones((2, 4)), peak_mib=np.ones((2, 4)))
    for condition in spec['conditions']:
        for seed in p.SEEDS:
            name = f'{condition}_s{seed}_b000.npz'
            expected = dict(config=digest, task='scan', ids=ids, labels=[0, 1], prior='modelnet40',
                            arms=p.ARMS['scan'], condition=condition, seed=seed, cf_names=['CF'])
            _, blocks[name] = publish_block(folder, name, expected, compute, p.validate)
    seal_json(folder, 'complete.json', dict(config=digest, blocks=blocks))
    report.write_reports(folder)
    path = tmp_path/'result.zip'
    with ZipFile(path, 'w') as z:
        for file in folder.iterdir():
            z.write(file, file.name)
        for k in ('notes.md', 'environment.txt', 'command.txt', 'stdout.log'):
            z.writestr(k, 'fixture')
    path.with_suffix('.sha256').write_text(sha(path.read_bytes()))
    _, data, _ = report.verify(path)
    rows = report.paired(data, spec)
    row, = [r for r in rows if (r['method'], r['reference'], r['group']) == ('D', 'CF', 'all15')]
    assert row['n'] == 12 and row['breaks'] == 6 and row['paired_pp'] == -50
    assert all(r['paired_pp'] == 0 for r in report.paired(data, spec, data))


def test_symmetric_geometry_handles_equivalent_orientations():
    x = torch.tensor([[[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.]]])
    r = p.transform('z_90', 2)
    assert p.degrees(r) == pytest.approx(90)
    assert run.residual_geometry(x, r, [torch.eye(3)])[0] < 1e-6
    x[0, 0, 0] = 2
    errors = run.residual_geometry(x, r, [torch.eye(3), torch.tensor(r.T, dtype=x.dtype)])
    assert errors[0] > .1 and errors[1] < 1e-6


def test_signed_panels_do_not_select_direction_by_object():
    assert len(p.SIGNED)==len(set(p.SIGNED))==10
    for cond in p.SIGNED:
        original, sign = cond.rsplit('_', 1)
        expected = p.transform(original, int(sign=='neg'))
        for ident in (0, 1, 83):
            np.testing.assert_allclose(p.transform(cond, ident), expected)
    assert not set(p.SIGNED) & set(p.ANGLES)


def test_balanced_cost_order_and_prediction_identity(monkeypatch):
    monkeypatch.setattr(run, 'timed', lambda fn: (fn(), .001, 12))
    calls = []
    cf = {'CF': 30, 'cf9': 9, 'short': 10}
    def head(x):
        return torch.rand(1, 40)
    def plain(env, record, seed, name, steps):
        calls.append(name)
        return run.read(env.head, record[1], seed)
    standard = run.standard
    def record_d(*args):
        calls.append('D')
        return standard(*args)
    monkeypatch.setattr(run, 'plain', plain)
    monkeypatch.setattr(run, 'standard', record_d)
    env = SimpleNamespace(head=head, prior=ConstantEpsilon(), labels=np.zeros(p.N['pose']))
    x = torch.randn(1, 64, 3)
    rec = (21, x, torch.ones(1,64), torch.arange(64)[None])
    args = env, rec, x, np.eye(3), p.ARMS['pose'], cf
    ref = run.evaluate(*args)
    calls.clear()
    for shift in range(4):
        got = run.evaluate(*args, order_shift=shift)
        for field in ('logits', 'source', 'cf', 'terminal3', 'probe_seeds'):
            np.testing.assert_array_equal(got[field], ref[field])
    assert all(set(col)=={'D', *cf} for col in np.array(calls).reshape(4, 4).T)
