"""CPU reader parity and point-order sensitivity with the signed TRAIN assets."""
import csv
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

from .experiments import blind,expand,solve,Arm,w,x,live


def audit(folder):
    env = x.load(folder,'cpu')
    reader = env[1]
    for ds in ('modelnet','scan'):
        panel,_,_ = w.inputs(folder,ds,False)
        pilot = np.flatnonzero(np.isin(panel['ids'],w.CHECK[ds]['half_missing']))
        for kind in w.KINDS:
            block = panel[kind]
            changed = np.zeros(3,int)
            for i in pilot:
                raw = block[i]
                pts = raw[w.spatial(raw)[0]]
                base = x.read_input(pts,0,kind,0,reader,'cpu')
                ref = x.read_input(pts,0,'lidar',0,reader,'cpu')
                pure = blind(pts,reader.__globals__,'cpu',unique=False)
                assert all(torch.equal(a,b) for a,b in zip(ref,pure))
                unique = blind(pts,reader.__globals__,'cpu')
                tight = blind(pts,reader.__globals__,'cpu',tol=1.e-6)
                for j,(a,b) in enumerate(((base,pure),(pure,unique),(unique,tight))):
                    changed[j] += int(any(not torch.equal(v,t) for v,t in zip(a,b)))
            stats = dict(ds=ds,kind=kind,n=len(pilot),mask=changed[0],scale=changed[1],tol=changed[2])
            if kind in ('original','cutout','lidar','background','uniform'):
                raw = block[pilot[0]]
                pts = raw[w.spatial(raw)[0]]
                cloud,mask,_ = blind(pts,reader.__globals__,'cpu',tol=1.e-6)
                y = cloud[:,mask[0]]
                m = y.size(1)
                seed = int(panel['ids'][pilot[0]]) + 20270101
                order = torch.randperm(m,generator=torch.Generator().manual_seed(seed))
                def run(a):
                    prep = (a,torch.ones(1,m,dtype=torch.bool),torch.arange(m)[None])
                    pair,eps,_ = expand(a,seed)
                    q,_ = solve(env[0],prep,pair,eps,Arm(cap=True))
                    return q[0],pair[0]
                q,a = run(y)
                r,b = run(y[:,order])
                perm = torch.cat((order,torch.arange(m,len(q))))
                assert torch.equal(a[perm],b)
                drift = torch.linalg.vector_norm(q[perm]-r,dim=1)
                d1 = cKDTree(q).query(r)[0]
                d2 = cKDTree(r).query(q)[0]
                stats.update(uid=int(panel['ids'][pilot[0]]),m=m,n_out=len(q),mean_delta=float(drift.mean()),
                             max_delta=float(drift.max()),above1e4=int((drift>1.e-4).sum()),
                             mean_nn=float((d1.mean()+d2.mean())/2))
                if m>=1024:
                    p = (y,torch.ones(1,m,dtype=torch.bool),torch.arange(m)[None])
                    assert torch.equal(q,live.run(env[0],*p,'off')[0][0,2])
                    stats['bit_equal'] = 1
            print(stats,flush=True)
            yield stats
        panel.close()


if __name__=='__main__':
    with Path(sys.argv[1]).open('x') as f:
        writer = None
        for row in audit(Path(os.environ['P'])/'unpacked'):
            if writer is None:
                writer = csv.DictWriter(f,fieldnames=list(row)+([] if 'bit_equal' in row else ['bit_equal']),
                                        lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
