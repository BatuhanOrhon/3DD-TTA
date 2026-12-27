"""Decompose SCD and readout using only matched unfiltered, B1 three-score trajectories."""
import json
from pathlib import Path
import sys
import numpy as np

from . import policy as p
from .tables import CORE,r
from .rules import mean_logprob

E=p.HERE


def read(record,k):
    path=Path(record['path'])/(k+'.npz')
    assert p.digest(path)==record['sha'][path.name]
    with np.load(path) as data:return dict(data)


def compare(ds):
    shape=ds=='shapenet'
    receipt=E/('receipt_shapenet_check.json' if shape else 'receipt_modelnet_check.json')
    measured=json.loads(receipt.read_bytes())['domains'][ds]
    if shape:
        src=E.parent/'xyz_transfer_20261226/receipt_shapenet_pm.json'
        ref=json.loads(src.read_bytes())['domains'][ds]
        kinds=r.KINDS
    else:
        train=json.loads((E/'receipt_modelnet.json').read_bytes())
        ref=train['domains'][ds]
        kinds=train['kinds']
    assert ref['states' if not shape else 'weights']==measured['states']
    rows=[]
    for k in kinds:
        fresh=read(measured,k)
        old=read(ref,k)
        pos=slice(None) if shape else fresh['reused']
        for field in ('labels','ids','keys'):
            np.testing.assert_array_equal(old[field],fresh[field][pos])
        if not rows:
            ids,y=old['ids'],old['labels']
        np.testing.assert_array_equal(ids,old['ids'])
        np.testing.assert_array_equal(y,old['labels'])
        if shape:
            r.validate(ds,k,old,ids,y)
            g=old['probes'][np.arange(len(y)),old['moved'].astype(int)]
            np.testing.assert_array_equal(g[:,-1],fresh['base'][:,2])
        else:
            g=fresh['grad_probes']
            np.testing.assert_array_equal(fresh['prox_probes'][pos],old['prox_probes'])
        v=fresh['prox_probes'][pos]
        assert g.shape==v.shape==(len(y),3,r.DIMS[ds])
        rows.append(dict(grad_t0=g[:,-1],grad_pm=np.stack([mean_logprob(z) for z in g]),
                         prox_t0=v[:,-1],prox_pm=np.stack([mean_logprob(z) for z in v]),
                         cached_F=fresh['base'][pos,2]))
        np.testing.assert_array_equal(rows[-1]['prox_pm'].argmax(-1),fresh['variants'][pos,1].argmax(-1))
    groups=dict(core7=[kinds.index(k) for k in CORE[1:]])
    if shape:groups.update(p.GROUPS)
    scores={m:np.stack([v[m] for v in rows]) for m in rows[0]}
    pairs=[('prox_t0','grad_t0'),('prox_pm','grad_pm'),('prox_pm','prox_t0'),
           ('grad_pm','grad_t0'),('grad_t0','cached_F')]
    return r.paired(scores,y,pairs,ds,kinds,groups)


if __name__=='__main__':
    print(r.csv_text([v for ds in sys.argv[1:] for v in compare(ds)]),end='')
