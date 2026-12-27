"""Retrospective matched noise-amplitude selection on two development panels."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from knowledge.evidence.xyz_joint_classify_20261226 import report as r, selection

BASE = Path('result/preparation/xyz_joint_classify_20261226')
META = Path(__file__).resolve().parent.parent / 'xyz_joint_20261226'
RUNS = ('20261226T095535Z_xyz_joint', '20261226T104509Z_xyz_half')


def variation(points):
    x = np.unique(points.astype(float), axis=0)
    assert x.shape[1] == 3 and len(x) >= 17 and np.isfinite(x).all()
    patch = x[cKDTree(x).query(x, k=17)[1]]
    patch -= patch.mean(axis=1, keepdims=True)
    eigen = np.linalg.eigvalsh(patch.transpose(0, 2, 1) @ patch)
    return np.median(eigen[:, 0].clip(min=0) / eigen.sum(axis=1))


def load(ds):
    info = json.loads((META / f'{ds}_receipt.json').read_bytes())
    split = META / f'{ds}_split.json'
    path = BASE / 'unpacked' / info['archive']
    assert sha256(path.read_bytes()).hexdigest() == info['archive_sha256']
    assert sha256(split.read_bytes()).hexdigest() == info['split_sha256']
    manifest = json.loads(split.read_bytes())
    with np.load(path, allow_pickle=False) as data:
        ids, y = data['ids'], data['labels']
        assert ids.tolist() == manifest['development'] and len(ids) == 120
        assert not set(ids).intersection(manifest['reserved']) and manifest['severity'] == 5
        scores = np.array([[variation(x) for x in data[k]] for k in r.KINDS])
    hits, ref = {}, None
    for run, methods in zip(RUNS, (r.METHODS, r.HALF)):
        blocks = selection.load(BASE / run, ds)
        for k, b in zip(r.KINDS, blocks, strict=True):
            r.validate(ds, k, ids, y, b)
            assert tuple(b['methods']) == methods
        raw = np.stack([b['logits'] for b in blocks])
        if ref is not None:
            np.testing.assert_array_equal(raw[:, :, 0], ref)
        ref = raw[:, :, 0]
        for m, h in zip(methods, raw.argmax(-1).transpose(2, 0, 1), strict=True):
            hits[m] = (h == y).astype(int)
    return scores, hits


def choose(s, external=None):
    if external is None:
        # Leave out the same object in all conditions, including the clean control.
        pct = ((s[:, :, None] >= s[0]) & ~np.eye(s.shape[1], dtype=bool)).sum(-1) / (s.shape[1]-1)
    else:
        pct = (s[:, :, None] >= external).mean(-1)
    return np.rint(2 * (1 - pct)).astype(int)


def summarize(ds, arm, source, correct, choice):
    n = choice.shape[1]
    picked = np.take_along_axis(correct, choice[..., None], axis=-1)[..., 0]
    totals = correct.sum(axis=1)
    counts = np.stack([(choice == i).sum(axis=1) for i in range(3)], axis=-1)
    assert (counts.sum(axis=1) == n).all()
    expected = (totals * counts).sum(axis=1) / n
    weights = np.random.default_rng(20261227).multinomial(n, np.full(n, 1/n), size=10000)
    for name, group in [('all15', slice(1,None)), ('clean', slice(0,1))]:
        hits = picked[group]
        row = dict(dataset=ds, pose=arm, calibration=source, group=name, n=hits.size,
                   selected=hits.sum(), shuffled=expected[group].sum(), oracle=totals[group].max(axis=1).sum())
        for i, key in enumerate(('zero','half','full')):
            row[key] = totals[group,i].sum()
            row['uses_'+key] = counts[group,i].sum()
            delta = (hits - correct[group,:,i]).mean(axis=0)*100
            row['diff_'+key] = delta.mean()
            row['lo_'+key], row['hi_'+key] = np.quantile(weights @ delta / n, [.025,.975])
        yield row


def run():
    rows = []
    src = None
    for ds in ('modelnet','scan'):
        s, hits = load(ds)
        rules = {'own': choose(s)}
        if ds == 'modelnet':
            src = s[0]
        else:
            rules['mn'] = choose(s,src)
        for arm, keys in [('verified','FIC'),('off','DGA')]:
            correct = np.stack([hits[k] for k in keys], axis=-1)
            for name, choice in rules.items():
                rows.extend(summarize(ds, arm, name, correct, choice))
    return r.csv_text(rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    print(run(), end='')
