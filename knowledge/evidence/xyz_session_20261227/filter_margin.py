"""Bound the gain from changing only the inputs selected by the archived filter."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def archive(receipt):
    data = json.loads((Path(__file__).resolve().parents[1] / receipt).read_bytes())
    path = Path('result/preparation') / data['study'] / (data['rid'] + '_complete.zip')
    assert path.stat().st_size == data['bytes']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == data['sha256']
    return ZipFile(path)


def correct(block, method):
    scores = block['logits'][:, list(block['methods']).index(method)]
    assert np.isfinite(scores).all()
    return scores.argmax(-1) == block['labels']


def margin(pose, equal, ds):
    a, b = (json.loads(z.read(ds + '/config.json')) for z in (pose, equal))
    for key in ('inputs', 'stride', 'kinds', 'severity', 'ids'):
        assert a[key] == b[key]
    assert len(set(a['ids'])) == 120 and len(set(a['kinds'])) == 16
    assert a['prior'] == b['states'][0] and a['severity'] == 5
    changed = fixed = before = target = n = 0
    for kind in a['kinds']:
        path = f'{ds}/{kind}.npz'
        with np.load(BytesIO(pose.read(path))) as x, np.load(BytesIO(equal.read(path))) as y:
            for key in ('ids', 'keys', 'labels'):
                np.testing.assert_array_equal(x[key], y[key])
            np.testing.assert_array_equal(x['ids'], a['ids'])
            mask = y['changed']
            assert mask.shape == (120,) and mask.dtype == np.bool_
            old = correct(x, 'surface52')
            ref = correct(y, 'cf_filtered')
            np.testing.assert_array_equal(ref[~mask], correct(y, 'CF30')[~mask])
            if kind == 'original':
                assert not mask.any()
                continue
            n += mask.size
            changed += int(mask.sum())
            fixed += int(old[~mask].sum())
            before += int(old[mask].sum())
            target += int(ref.sum())
    assert n == 1800
    assert (changed, fixed + before, target) == {'modelnet': (92, 1250, 1295), 'scan': (123, 1316, 1358)}[ds]
    print(ds, changed, before, fixed, target, target + 1 - fixed, target + n // 50 - fixed,
          round(100 * (changed + fixed - target) / n, 4))


if __name__ == '__main__':
    print('domain changed previous_hits fixed_hits CF30_filtered need_positive need_2pp upper_pp')
    with archive('xyz_pose52_20261228/t4/receipt.json') as x, archive('xyz_repair_20261226/receipt_modelnet_equal.json') as y:
        for dataset in ('modelnet', 'scan'):
            margin(x, y, dataset)
