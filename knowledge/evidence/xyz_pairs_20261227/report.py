"""Paired top-1 comparisons. Resample subjects, keeping all their conditions together."""
import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226.report import KINDS, csv_text

ARMS = ('pair', 'iso', 'shuffle', 'single')
CONTROLS = ('zero', 'half', 'full')
FIELDS = ('valid', 'unique', 'pairs', 'e_sum', 'e_diff', 'e_all',
          'var_sum', 'var_diff', 'var_all', 'rho_sum', 'rho_diff', 'rho_all',
          'base_norm', 'pair_norm', 'iso_norm', 'shuffle_norm', 'single_norm')


def validate(block, ids, y, ds, kind, arms):
    n = len(ids)
    assert n == len(set(ids)) and tuple(block['methods']) == arms
    assert str(block['dataset']) == ds and str(block['condition']) == kind
    assert np.array_equal(block['ids'], ids) and np.array_equal(block['labels'], y)
    assert np.array_equal(block['keys'], ids+KINDS.index(kind)*(9840 if ds == 'modelnet' else 2309))
    z, d = block['logits'], block['diagnostics']
    assert z.shape == (n, len(arms), 40 if ds == 'modelnet' else 15)
    assert z.dtype == np.float32 and np.isfinite(z).all() and np.isin(y, np.arange(z.shape[2])).all()
    assert d.shape == (n, len(FIELDS)) and np.isfinite(d).all() and tuple(block['fields']) == FIELDS
    assert (d[:, 0] >= d[:, 1]).all() and (d[:, 1] >= 2*d[:, 2]).all() and (d[:, 2] >= 0).all()
    np.testing.assert_allclose(d[:, 9:12]**2, d[:, 6:9].clip(0, 1), atol=1e-12)
    np.testing.assert_allclose(d[:, 13], d[:, 14], rtol=2e-6, atol=1e-6)
    assert (d[:, 13:] <= d[:, 12:13]*1.00001).all()
    assert np.all(block['calls'] == 9) and block['calls'].shape == z.shape[:2]
    assert block['seconds'].shape == z.shape[:2] and (block['seconds'] > 0).all()
    assert np.isfinite(block['seconds']).all()


def tables(rid, ds, parts):
    kinds = tuple(k for k in KINDS if k in parts)
    arms = tuple(parts[kinds[0]]['methods'])
    hit = np.stack([parts[k]['logits'].argmax(-1) == parts[k]['labels'][:, None] for k in kinds])
    groups = {k:[k] for k in kinds}
    if kinds == KINDS:
        groups.update(all15=kinds[1:], other14=[k for k in kinds[1:] if k != 'rotation'])
    n = hit.shape[1]
    draws = np.random.default_rng(20261227).multinomial(n, np.full(n, 1/n), size=10000)/n
    per, summary, paired = [], [], []
    for group, keys in groups.items():
        a = hit[[kinds.index(k) for k in keys]]
        info = dict(run_id=rid, dataset=ds, group=group, n=n*len(keys), status='partial')
        for j, name in enumerate(arms):
            v = a[:, :, j]
            row = dict(info, method=name, correct=int(v.sum()), accuracy_pct=100*v.mean())
            if group in kinds:
                per.append(row)
            if group not in kinds or group == 'original':
                summary.append(row)
            if j:
                delta = a[:, :, 0].astype(int) - v
                lo, hi = np.percentile(draws @ (100*delta.mean(0)), [2.5, 97.5])
                paired.append(dict(info, method=arms[0], control=name, gain=int((delta>0).sum()),
                                   loss=int((delta<0).sum()), diff_pp=100*delta.mean(), lo=lo, hi=hi))
    return {name+'.csv':csv_text(rows) for name, rows in
            [('summary', summary), ('per_corruption', per), ('paired', paired)]}
