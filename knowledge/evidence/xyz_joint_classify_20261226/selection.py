"""Offline selection control. Only scores of observed counterfactuals are used."""
from pathlib import Path
import sys
import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226 import report as r

def expected(deltas,available,kept,weights):
    # For each condition, draw as many interventions as the gate from the free PCA pool.
    # Uniform sampling without replacement has this exact expectation.
    sub=weights@kept
    total=weights@available
    assert np.all((0<=sub)&(sub<=total))
    ratio=np.divide(sub,total,out=np.zeros_like(sub,dtype=float),where=total>0)
    return ratio*(weights@deltas)


def score(parts,ds):
    assert len(parts)==len(r.KINDS)
    methods=tuple(parts[0]['methods'])
    y=parts[0]['labels']
    n=len(y)
    for k,b in zip(r.KINDS,parts):
        r.validate(ds,k,parts[0]['ids'],y,b)
        assert tuple(b['methods'])==methods
    correct=(np.stack([b['logits'].argmax(-1) for b in parts],axis=1)==y[:,None,None]).astype(float)
    moves=np.stack([b['moves'] for b in parts],axis=1)
    weights=np.vstack([np.ones(n),np.random.default_rng(20261229).multinomial(n,np.full(n,1/n),size=10000)])
    arms=[(0.5,1,2,3)] if methods==r.HALF else [(1.,1,2,3),(0.,4,5,6)]
    groups={'all15':list(range(1,16)),'rotation':[6],'other14':[j for j in range(1,16) if j!=6],'clean':[0]}
    assert r.KINDS[6]=='rotation'
    for rho,a,c,d in arms:
        free=correct[:,:,c]-correct[:,:,a]
        gated=correct[:,:,d]-correct[:,:,a]
        random_uplift=expected(free,moves[:,:,c],moves[:,:,d],weights)
        select_delta=weights@gated-random_uplift
        for name,ix in groups.items():
            count=n*len(ix)
            diff=100*select_delta[:,ix].sum(1)/count
            lo,hi=np.quantile(diff[1:],[.025,.975])
            baseline=int(correct[:,ix,a].sum())
            yield dict(dataset=ds,rho=rho,group=name,count=count,eligible=int(moves[:,ix,c].sum()),
                       chosen=int(moves[:,ix,d].sum()),no_pose=baseline,
                       random_expected=baseline+random_uplift[0,ix].sum(),surface=int(correct[:,ix,d].sum()),
                       selection_pp=diff[0],lo=lo,hi=hi)


def load(path,ds):
    rows=[]
    for k in r.KINDS:
        with np.load(path/ds/(k+'.npz'),allow_pickle=False) as data:
            rows.append(dict(data))
    return rows

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable verification')
    rows=[]
    for run in sys.argv[1:]:
        for ds in ('modelnet','scan'):
            rows.extend(score(load(Path(run),ds),ds))
    print(r.csv_text(rows),end='')
