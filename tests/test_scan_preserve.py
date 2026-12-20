import json
import numpy as np

from knowledge.evidence.scan_preserve_20261220 import panel, run


def test_fresh_rows():
    previous = json.loads(panel.PREVIOUS.read_bytes())
    y = np.repeat(np.arange(15), previous['balance']['population'])
    ids, strata, _ = panel.select(y, np.arange(len(y)))
    used = np.concatenate([*panel.dev.split(y, deformation=True), previous['ids']])
    assert not np.intersect1d(used, ids).size
    assert len(set(ids)) == 384 and len(set(strata)) == 60
    assert np.bincount(y[ids]).tolist() == previous['balance']['panel']


def test_preserve_requires_source_and_lion_agreement():
    original_gpu = run.study.e.run.GPU
    with run.protocol() as s:
        assert s.e.run.GPU == 'NVIDIA L4'
        assert s.paths.SEEDS == () and len(s.paths.VIEWS) == 14
        logits = np.zeros((14, 4, 15), np.float32)
        for view, labels in [('aligned', [1, 2, 3, 4]), ('xyz_0', [2, 1, 2, 4]),
                             ('mean_20', [1, 1, 4, 4]), ('mean_10', [1, 1, 4, 4]),
                             ('mean_0', [2, 2, 3, 3])]:
            logits[s.paths.VIEWS.index(view), np.arange(4), labels] = 9
        pred = s.e.decisions(logits, s.paths)
        np.testing.assert_array_equal(pred['preserve'], [1, 1, 2, 4])
        assert len(pred) == 18
    assert run.study.e.run.GPU == original_gpu
    assert len(run.paths.VIEWS) == 26 and run.paths.SEEDS == (0, 1, 2)


def test_full_and_lazy_rules_agree_for_every_three_class_case():
    from itertools import product
    src, lion, xyz = np.array(list(product(range(3), repeat=3))).T
    take = src != xyz
    lazy = xyz.copy()
    lazy[take] = run.preserve(src[take], lion[take], xyz[take])
    np.testing.assert_array_equal(lazy, run.preserve(src, lion, xyz))


def test_latency_grid_and_rejection():
    import pytest
    from knowledge.evidence.scan_preserve_20261220 import compare, latency

    grid = list(latency.order())
    assert len(grid) == 256 and grid == list(latency.order())
    assert len(set(j for _, j, _ in grid)) == 16
    rows = [dict(kind=k, row=j, method=latency.METHODS[m], position=pos, prediction=1,
                 source=1 if latency.METHODS[m] in ('full', 'lazy') else None,
                 lion=latency.METHODS[m] in ('full', 'LION_G'), ms=0.5, peak=1024)
            for k, j, order in grid for pos, m in enumerate(order)]
    summary = compare.timing(rows, list(range(384)))
    assert len(summary.splitlines()) == len(latency.METHODS)*20+1
    scores = {('curvenet', m):np.ones((16,384),int) for m in ('xyz','xyz_0','mean','preserve','CF30','CF30_native')}
    result = compare.timing_sensitivity(rows, list(range(384)), scores, np.ones(384))
    assert len(result.splitlines()) == 8
    next(r for r in rows if r['method'] == 'lazy')['prediction'] = 0
    with pytest.raises(ValueError, match='Conditional'):
        compare.timing(rows, list(range(384)))


def test_control_rejects_partial_view_and_nonfinite():
    import pytest
    from knowledge.evidence.scan_preserve_20261220.control import validate
    row = dict(logits=np.zeros((3, 4, 32, 15), np.float32), seconds=1., peak_mib=1.)
    validate(row)
    with pytest.raises(ValueError):
        validate(dict(row, logits=row['logits'][:, :3]))
    row['logits'][0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        validate(row)


def test_native_cf_probe_separates_optimizer_and_frozen_sources():
    import pytest
    from knowledge.evidence.scan_preserve_20261220.control import compare_repeats
    from knowledge.evidence.scan_preserve_20261220.compare import repeat_counts
    ref = dict(checks=list(range(32)), steps=[dict(gradient='a')]*30,
               logits=np.zeros((3, 4, 32, 15), np.float32))
    repeat = dict(ref, steps=[dict(gradient='b')]+ref['steps'][1:], logits=ref['logits'].copy())
    repeat['logits'][0, 3, 0, 2] = 1
    audit = compare_repeats(ref, repeat)
    assert audit['first'] == (1, ['gradient']) and audit['flips'] == 1
    rows = list(repeat_counts('rotation', [ref, repeat], np.zeros(32)))
    assert len(rows) == 12 and rows[3]['losses'] == 1 and rows[3]['second_correct'] == 31
    with pytest.raises(ValueError):
        compare_repeats(ref, dict(repeat, checks=[1]*32))
    repeat['logits'][0, 0, 0, 2] = 1
    with pytest.raises(AssertionError):
        compare_repeats(ref, repeat)


def test_native_probe_handles_torch_wrapper_and_restores_distance(monkeypatch):
    import torch
    from knowledge.evidence.scan_preserve_20261220.control import probe

    def distances(x, y):
        return x.sum(), y.sum(), None, None

    monkeypatch.setitem(globals(), 'chamfer_dist_fn', distances)
    monkeypatch.setattr(torch.cuda, 'get_rng_state', torch.get_rng_state)

    @torch.enable_grad()
    def wrapped(args, model, x, mask, idx):
        a = x.clone().requires_grad_()
        globals()['chamfer_dist_fn'](a, x)[0].backward()
        return a

    log = dict(steps=[], checks=[])
    measured = probe((wrapped, None, None), log)[0]
    measured(None, None, *[torch.ones(3)]*3)
    assert log['steps'][0]['gradient'] and len(log['checks'][0]) == 7
    assert globals()['chamfer_dist_fn'] is distances
