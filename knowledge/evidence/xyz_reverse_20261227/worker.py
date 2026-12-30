"""Replicate the unexpected sign on complementary training rows only."""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from knowledge.evidence.xyz_direction_20261227.direction import GRIDS, sample
from knowledge.evidence.xyz_time_20261227 import pilot
from knowledge.evidence.xyz_time_20261227.pilot import KINDS, x, digest

FIRST = Path(__file__).resolve().parents[1]/'xyz_direction_20261227/ids.json'
METHODS = ('away10','random10','zero10','half10','damped10')
UPDATES = [8,8,9,9,9]
NOTES = 'Complement of direction pilot. Each arm costs ten denoiser calls. Same SCD reference.'


def settings():
    return dict(discovery_ids=digest(FIRST),direction=.5,grids={str(i):GRIDS[i] for i in (9,10)},
                pose=False,probes=[1,1,0,0,0],calls=10)


def select(panel,stride,ds):
    excluded = json.loads(FIRST.read_bytes())[ds]
    idx = np.flatnonzero(~np.isin(panel['ids'],excluded))
    target = (40,2) if ds=='modelnet' else (15,7)
    assert len(idx)==120-len(excluded)
    np.testing.assert_array_equal(np.bincount(panel['labels'][idx]),np.full(*target))
    return idx


def damped(prior,y,mask,g):
    correct = x.diffusion.correct
    applied = 0
    def step(q,reference,valid,**kwargs):
        nonlocal applied
        if kwargs['index']==80:
            assert reference is y
            q = q-.5*(q-y)
            applied += 1
        return correct(q,reference,valid,**kwargs)
    # Change only the first clean estimate on the zero10 trajectory.
    with patch.object(x.diffusion,'correct',step):
        result = sample(prior,y,mask,g,'zero10')
    assert applied==1
    return result


@torch.no_grad()
def predict(env,ds,raw,kind,key,guard,device='cuda'):
    prior,reader = env[:2]
    y,mask,_ = x.read_input(raw,0,kind,key,reader,'cpu')
    g = torch.randn(y.shape,generator=torch.Generator().manual_seed(key)).to(device)
    y,mask = y.to(device),mask.to(device)
    logits,calls,extra,seconds,peak = [],[],[],[],[]
    with x.source.deterministic_proximal(),patch.object(x.diffusion,'proximal_chamfer',x.gradient):
        for method in METHODS:
            guard()
            if device=='cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            out,n,c = (damped(prior,y,mask,g) if method=='damped10' else sample(prior,y,mask,g,method))
            logits.append(pilot.classify(env,ds,out))
            if device=='cuda':
                torch.cuda.synchronize()
                peak.append(torch.cuda.max_memory_allocated()/2**20)
            seconds.append(time.monotonic()-start)
            calls.append(c)
            extra.append(n)
            del out
    return dict(logits=np.stack(logits),calls=calls,extra=extra,seconds=seconds,peak_mib=peak)


def validate(b,ds,k,ids,labels):
    pilot.check(b,ds,k,ids,labels,METHODS,budgets=10)
    assert not set(ids).intersection(json.loads(FIRST.read_bytes())[ds])
    assert b['extra'].shape==b['calls'].shape and (b['extra']==[1,1,0,0,0]).all()


def tables(rid,ds,parts):
    return pilot.contrasts(rid,ds,parts,{'away10':METHODS[1:],'damped10':('zero10','half10')})


if __name__=='__main__':
    pilot.main(sys.modules[__name__])
