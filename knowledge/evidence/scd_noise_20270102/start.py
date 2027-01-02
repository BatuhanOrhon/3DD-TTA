"""Separate clean pilot at t60, then restart. No updates to weights or gradient calls."""
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from .impulse import IDS, blind, inputs, live, x, Arm, solve, _trimmed_matches


@torch.no_grad()
def start_scores(prior,y,mask):
    assert y.shape==(1,1024,3) and mask.all()
    t=y.new_full((1,1),60/500)
    gamma=prior.gamma(t)
    a=prior.alpha(gamma,target_tensor=y)
    s=prior.sigma(gamma,target_tensor=y)
    z=a*y
    q=(z-s*prior.phi(z,t,torch.ones_like(y[:,:,:1])))/a
    *_,f,r = _trimmed_matches(q,y,mask,.95)
    scores={'R':r[0],'F':f[0],'D':(q[0]-y[0]).square().sum(1),
            'L':torch.tensor(cKDTree(y[0].numpy()).query(y[0].numpy(),2)[0][:,1]**2)}
    assert all(torch.isfinite(v).all() for v in scores.values())
    return {k:v.argsort(descending=True,stable=True)[:52] for k,v in scores.items()},s


@torch.no_grad()
def run(env,ds,raw,seed):
    prep=blind(raw,env[1].__globals__,'cpu',unique=False)
    y=prep[0]
    ids,s=start_scores(env[0],y,prep[1])
    def vote(noise):
        cloud,info=solve(env[0],prep,y,noise,Arm(pose=True))
        z=live.classify(env,ds,cloud[:,None].expand(-1,3,-1,-1))
        return int(z.argmax()),info['moves']
    base,rot=vote(torch.zeros_like(y))
    rng=torch.Generator().manual_seed(seed)
    for draw in range(3):
        xi=torch.randn((52,3),generator=rng)
        ids['random']=torch.randperm(1024,generator=rng)[:52]
        energy=float((s*xi).square().sum())
        for arm,picked in ids.items():
            noise=torch.zeros_like(y)
            noise[0,picked]=xi
            assert torch.count_nonzero(noise.norm(dim=2))==52
            torch.testing.assert_close((s*noise).square().sum(),torch.tensor(energy))
            pred,moved=vote(noise)
            yield (draw,arm,base,pred,rot,int(torch.isin(picked,ids['R']).sum()),
                   int((picked==ids['R']).sum()),float(s.square()),energy,energy,moved)


def main(folder,ds,path):
    assert __debug__ and torch.get_num_threads()==3
    domain=('modelnet','scan').index(ds)
    env=x.load(folder,'cpu')
    with inputs(folder,ds,False)[0] as panel, path.open('x') as dest:
        w=csv.writer(dest,lineterminator='\n')
        w.writerow(['domain','uid','seed','label','draw','arm','zero','vote','rot','shared_R',
                    'same_rank_R','variance','innovation','change','moved'])
        raw=panel['impulse']
        for uid in IDS[ds]:
            start=time.monotonic()
            i=list(panel['ids']).index(uid)
            seed=20270102+1000000*domain+uid
            rows=list(run(env,ds,raw[i],seed))
            assert len(rows)==15
            for row in rows:
                w.writerow([ds,uid,seed,int(panel['labels'][i]),*row])
            dest.flush()
            print(ds,uid,round(time.monotonic()-start,3),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
