"""One stochastic 52→45 step, paired CPU check on previously seen TRAIN clouds."""
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch

from cloudfixer_diffusion import grid
from cloudfixer_rotation import OutputPose, SURFACE_ARM
from scripts.drn_kaggle_20270101.experiments import live, Arm, solve
from scripts.run_cloudfixer_point2vec import deterministic_proximal
from .probe import IDS, blind, gradient, inputs, x, _trimmed_matches

GRID = grid(steps=8, start=60)


def renew(eps, ids, noise, sigma, variance):
    assert len(set(ids.tolist())) == len(ids) == len(noise)
    sigma,variance = sigma.reshape(()),variance.reshape(())
    out = sigma*eps
    change = ((sigma.square()-variance).sqrt()-sigma)*eps[0,ids] + variance.sqrt()*noise
    out[0,ids] += change
    assert torch.isfinite(out).all()
    return out, float(change.square().sum())


@torch.no_grad()
def trial(env, ds, raw, seed, check):
    prep = blind(raw,env[1].__globals__,'cpu',unique=False)
    y,mask,idx = prep
    prior = env[0]
    assert mask.all() and len(raw)==1024
    node = torch.ones_like(y[:,:,:1])
    calls = 0
    def params(i):
        t = y.new_full((1,1),i/500.)
        g = prior.gamma(t)
        return t,prior.alpha(g,target_tensor=y),prior.sigma(g,target_tensor=y)
    def predict(z,i):
        nonlocal calls
        t,a,s = params(i)
        eps = prior.phi(z,t,node)
        calls += 1
        q = (z-s*eps)/a
        assert torch.isfinite(q).all()
        return q,eps
    def scd(q,ref):
        f,r,u,v,d,e = _trimmed_matches(q,ref,mask,.95)
        return gradient(q,ref,f,r,u,v,.1), d[0], e[0]
    def finish(z,ref):
        for i,j in zip(GRID[2:-1],GRID[3:]):
            q,eps = predict(z,i)
            _,a,s = params(j)
            z = a*scd(q,ref)[0]+s*eps
        q = predict(z,0)[0]
        logits = live.classify(env,ds,q[:,None].expand(-1,3,-1,-1))
        return q,int(logits.argmax())

    _,a,s = params(60)
    q,eps = predict(a*y,60)
    _,a,s = params(52)
    q,eps = predict(a*scd(q,y)[0]+s*eps,52)
    clean,f,r = scd(q,y)
    scores = {'R':r,'F':f,'D':(q[0]-y[0]).square().sum(1)}
    ids = {name:d.argsort(descending=True,stable=True)[:52] for name,d in scores.items()}
    rotation = OutputPose(y,mask,idx,SURFACE_ARM).pca(q,dict(index=52))
    ref = y
    if rotation is not None:
        clean,eps,ref = clean@rotation,eps@rotation,y@rotation
    _,a1,s1 = params(45)
    v = .25*s1.square()*(1-(a/a1).square())/s.square()
    assert 0 < v < s1.square()
    terminal,base = finish(a1*clean+s1*eps,ref)
    if check:
        old,meta = solve(prior,prep,y,torch.zeros_like(y),Arm(pose=True))
        assert torch.equal(old,terminal) and meta['moves']==int(rotation is not None)
        print('parity',ds,flush=True)
    rng = torch.Generator().manual_seed(seed)
    results = []
    for draw in range(3):
        xi = torch.randn((52,3),generator=rng)
        if rotation is not None:
            xi = xi@rotation
        ids['random'] = torch.randperm(len(raw),generator=rng)[:52]
        for arm,picked in ids.items():
            direction,energy = renew(eps,picked,xi,s1,v)
            _,vote = finish(a1*clean+direction,ref)
            results.append((draw,arm,base,vote,int(rotation is not None),
                            int(torch.isin(picked,ids['R']).sum()),int((picked==ids['R']).sum()),
                            float(v),float(v*xi.square().sum()),energy))
    assert calls == 2 + (1+len(results))*7
    return results


def main(folder,path):
    assert __debug__ and torch.get_num_threads()==3
    env = x.load(folder,'cpu')
    with path.open('x') as dest, deterministic_proximal():
        w = csv.writer(dest,lineterminator='\n')
        w.writerow(['domain','uid','seed','label','draw','arm','zero','vote','rot','shared_R',
                    'same_rank_R','variance','innovation','change'])
        for domain,ds in enumerate(('modelnet','scan')):
            with inputs(folder,ds,False)[0] as panel:
                cloud = panel['impulse']
                for j,uid in enumerate(IDS[ds]):
                    t = time.monotonic()
                    i = list(panel['ids']).index(uid)
                    seed = 20270102+1000000*domain+uid
                    results = trial(env,ds,cloud[i],seed,j==0)
                    for row in results:
                        w.writerow([ds,uid,seed,int(panel['labels'][i]),*row])
                    dest.flush()
                    print(ds,uid,round(time.monotonic()-t,3),flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
