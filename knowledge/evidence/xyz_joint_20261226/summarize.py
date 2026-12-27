"""Paired geometry differences in degrees. Negative values favor the first condition."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).parent


def summarize(path: Path, repeat: Path | None = None) -> list[dict]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    idx = {(r['dataset'], int(r['object_id']), r['condition'], r['start']): r for r in rows}
    assert len(rows) == len(idx) == 510
    if repeat:
        with repeat.open() as f:
            wide = list(csv.DictReader(f))
        keys = {(r['dataset'], int(r['object_id']), r['condition'], r['start']) for r in wide}
        assert len(keys) == len(wide) == 255 and keys == {k for k in idx if k[-1] == 'zero'}
        for r in wide:
            base = idx[r['dataset'], int(r['object_id']), r['condition'], r['start']]
            assert all(r[k] == v for k, v in base.items())
            assert r['rechecked'] != 'accepted' or r['wide'] == 'accepted'
            base.update(r)
    out = []
    for ds, n in (('modelnet', 40), ('scan', 45)):
        split = json.loads((HERE / f'{ds}_split.json').read_bytes())
        ids = sorted({i for d, i, _, _ in idx if d == ds})
        assert len(ids) == n and set(ids) <= set(split['development']) and not set(ids) & set(split['reserved'])
        draws = np.random.default_rng(20261228).integers(n, size=(10000, n))
        for kind in ('original', 'rotation', 'gaussian'):
            values, accepted = {}, {}
            for start in ('gaussian', 'zero'):
                data = [idx[ds, i, kind, start] for i in ids]
                extra = ('wide', 'rechecked') if repeat and start == 'zero' else ()
                for arm in ('off', 'unverified', 'verified', *extra):
                    key = f'{start}_{arm}'
                    values[key] = np.array([float(r[arm+'_error']) for r in data])
                    assert np.isfinite(values[key]).all()
                    accepted[key] = sum(r.get(arm) == 'accepted' for r in data)
                    if arm != 'off':
                        assert all(r[arm] == 'accepted' or r['off_error'] == r[arm+'_error'] for r in data)
                assert all(r['verified'] != 'accepted' or
                           (r['unverified'] == 'accepted' and r['verified_error'] == r['unverified_error'])
                           for r in data)
            np.testing.assert_array_equal(values['zero_off'], values['gaussian_off'])
            pairs = [(s+'_verified', s+'_'+b) for s in ('gaussian', 'zero') for b in ('off', 'unverified')]
            pairs.append(('zero_verified', 'gaussian_verified'))
            if repeat:
                pairs.extend([('zero_wide', 'zero_verified'), ('zero_rechecked', 'zero_verified'),
                              ('zero_rechecked', 'zero_wide')])
            for a, b in pairs:
                delta = values[a] - values[b]
                lo, hi = np.quantile(delta[draws].mean(1), [.025, .975])
                out.append(dict(dataset=ds, condition=kind, n=n, method=a, reference=b,
                                moves=accepted[a], reference_moves=accepted[b],
                                error_deg=values[a].mean(), ref_deg=values[b].mean(),
                                diff_deg=delta.mean(), lo_deg=lo, hi_deg=hi,
                                better=int((delta < -1e-5).sum()), worse=int((delta > 1e-5).sum())))
    return out


if __name__ == '__main__':
    results = summarize(*map(Path, sys.argv[1:]))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)
