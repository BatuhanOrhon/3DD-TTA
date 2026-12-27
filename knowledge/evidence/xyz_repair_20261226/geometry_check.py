"""Training diagnostic only. The generator appends the known injected points after the object."""
from pathlib import Path
import sys
import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text
from .rules import spatial


def pilot(y,ds):
    if ds=='shapenet':return np.arange(len(y))
    rng=np.random.default_rng(20261227)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(y==c),1 if ds=='modelnet' else 3,
                        replace=False) for c in np.unique(y)]))


def check(dg,shape):
    stats=[]
    for ds in ('modelnet','scan','shapenet'):
        with np.load(dg/(ds+'_dev.zip') if ds!='shapenet' else shape) as p:
            take=pilot(p['labels'],ds)
            for k in p.files:
                if k in ('ids','labels'):continue
                clouds=p[k][take]
                original=p['original'].shape[1] if k=='background' else clouds.shape[1]
                n=len(clouds)
                rows=[]
                for raw in clouds:
                    keep,partial,_=spatial(raw)
                    rows.append([not keep.all(),partial,(~keep[:original]).sum(),(~keep[original:]).sum()])
                changed,view,real,noise=map(int,np.sum(rows,axis=0))
                stats.append(dict(dataset=ds,condition=k,n=n,filtered=changed,second_view=view,
                              object_points=n*original,removed_object=real,injected=n*(clouds.shape[1]-original),
                              removed_injected=noise))
    return csv_text(stats)


if __name__=='__main__':print(check(*map(Path,sys.argv[1:])),end='')
