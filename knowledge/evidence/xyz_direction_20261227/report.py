"""Reuse the object bootstrap with explicit same-cost comparisons."""
import csv
import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226.report import KINDS, csv_text
from knowledge.evidence.xyz_pairs_20261227.report import tables as paired
from .direction import METHODS

CONTRASTS = {
    'toward10': ('away10', 'random10', 'pre10', 'invert10', 'zero10', 'half10'),
    'toward9': ('zero9', 'half9'),
    'guide9': ('toward9', 'zero9', 'half9'),
    'guide10': ('toward10', 'zero10', 'half10')
}


def selection(labels, stride):
    rng = np.random.default_rng([20261227, stride])
    return np.sort([rng.choice(np.flatnonzero(labels == c)) for c in np.unique(labels)])


def validate(b, ds, k, ids, labels):
    n = 40 if ds == 'modelnet' else 15
    assert str(b['dataset']) == ds and str(b['condition']) == k
    assert tuple(b['methods']) == METHODS
    assert len(set(ids)) == n and sorted(labels.tolist()) == list(range(n))
    np.testing.assert_array_equal(b['ids'], ids)
    np.testing.assert_array_equal(b['labels'], labels)
    np.testing.assert_array_equal(b['keys'], ids+KINDS.index(k)*(9840 if ds == 'modelnet' else 2309))
    assert b['logits'].shape == (n, len(METHODS), n) and b['logits'].dtype == np.float32
    assert np.isfinite(b['logits']).all() and b['elapsed'] > 0
    for key in ('seconds', 'peak_mib', 'calls', 'extra'):
        a = b[key]
        assert a.shape == (n, len(METHODS)) and np.isfinite(a).all()
        if key != 'extra':
            assert (a > 0).all()
    assert (b['calls'] == np.array([10 if m.endswith('10') else 9 for m in METHODS])).all()
    assert (b['extra'] == np.array([1,1,1,1,2,0,0,1,0,0,0,0])).all()


def tables(rid, ds, parts):
    assert set(parts) == set(KINDS)
    result = paired(rid, ds, parts)
    rows = []
    for main, controls in CONTRASTS.items():
        names = (main, *controls)
        cols = [METHODS.index(m) for m in names]
        subset = {k: dict(b, methods=names, logits=b['logits'][:, cols]) for k,b in parts.items()}
        pairs = paired(rid, ds, subset)['paired.csv']
        rows.extend(csv.DictReader(pairs.splitlines()))
    result['paired.csv'] = csv_text(rows)
    return result
