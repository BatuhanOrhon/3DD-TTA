"""Descriptive pooled estimates across two disjoint parts of each development panel."""
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.xyz_time_20261227.pilot import KINDS, contrasts
from knowledge.evidence.xyz_reverse_20261227.verify import FIXED, ARCHIVE, NAMES, digest, join, read

EVIDENCE = Path(__file__).resolve().parents[1]
DIRECTION = ('away10', 'random10', 'zero10', 'half10')
TIME = ('zero_60', 'zero_40', 'full_60', 'full_40')
FIELDS = ('ids', 'keys', 'labels', 'logits')


def load(name, path, ds, cols, day='20261227'):
    receipt = read(EVIDENCE/('xyz_'+name+'_'+day)/'t4/receipt.json')
    file = path.with_name(receipt['archive'])
    assert path.name == receipt['rid'] and digest(file) == receipt['sha256']
    blocks = {}
    with ZipFile(file) as z:
        for k in KINDS:
            with np.load(BytesIO(z.read(ds+'/'+k+'.npz')), allow_pickle=False) as b:
                assert str(b['dataset']) == ds and str(b['condition']) == k
                take = [list(b['methods']).index(m) for m in cols]
                blocks[k] = dict(ids=b['ids'], keys=b['keys'], labels=b['labels'], logits=b['logits'][:,take])
    return blocks


def combine(a, b):
    ids = np.concatenate((a['ids'], b['ids']))
    assert len(np.unique(ids)) == len(ids) == 120
    order = ids.argsort()
    return {f: np.concatenate((a[f], b[f]))[order] for f in FIELDS}


def run(direction, reverse, time, short, fixed, transfer, dest):
    for root, h in ((fixed, FIXED), (transfer, ARCHIVE)):
        assert digest(root.with_name(root.name+'_complete.zip')) == h
    for ds in ('modelnet', 'scan'):
        d = load('direction', direction, ds, DIRECTION)
        r = load('reverse', reverse, ds, DIRECTION)
        t = load('time', time, ds, TIME)
        s = load('short', short, ds, TIME)
        blocks = {}
        for k in KINDS:
            for a,b in ((d[k],t[k]), (r[k],s[k])):
                for f in FIELDS[:3]:
                    np.testing.assert_array_equal(a[f], b[f])
            x,y = combine(d[k],r[k]),combine(t[k],s[k])
            blocks[k] = dict(x, methods=DIRECTION+TIME, logits=np.concatenate((x['logits'], y['logits']),axis=1))
        data = join(blocks,ds,fixed,transfer)
        checked = {'away10': DIRECTION[1:]+NAMES, 'zero_60': TIME[1:]+NAMES}
        results = contrasts('pooled_development_20261227',ds,data,checked)
        for name, body in results.items():
            with (dest/(ds+'_'+name)).open('x') as f:
                f.write(body)


if __name__ == '__main__':
    run(*map(Path,sys.argv[1:]))
