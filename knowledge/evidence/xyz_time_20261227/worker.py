"""All five fixed XYZ times. Adaptive and shuffled rows index these same predictions."""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from knowledge.evidence.xyz_pairs_20261227.pairs import coefficients, geometry, mix
from knowledge.evidence.xyz_pairs_20261227.worker import REF, REFERENCE
from . import pilot
from .pilot import KINDS, digest, x
from .selector import TIMES, NAMES

BASE = Path(__file__).resolve().parent
ID_FILE = BASE.parent/'xyz_direction_20261227/ids.json'
POLICY = BASE/'policy.json'
MODES = ('full','zero','pair')
METHODS = tuple(f'{m}_{t}' for m in MODES for t in TIMES)
GRIDS = {str(t):x.diffusion.grid(steps=8,start=t) for t in TIMES}
NOTES = '15 fixed B1 paths, no pose. CPU query time and training separate. Pair timing includes geometry.'
REFERENCE_DATA = json.loads(REF.read_bytes())
assert digest(REF)==REFERENCE and REFERENCE_DATA['inputs']==x.INPUT


def settings():
    p = json.loads(POLICY.read_bytes())
    assert p['times']==list(TIMES) and p['names']==list(NAMES) and p['kinds']==list(KINDS)
    return dict(policy=digest(POLICY),ids=digest(ID_FILE),reference=REFERENCE,fit=p['fit'],grids=GRIDS,
                pose=False,threshold=.5,none=80,matched_histogram='by domain and condition')


def select(panel,stride,ds):
    ids = json.loads(ID_FILE.read_bytes())[ds]
    take = np.searchsorted(panel['ids'],ids)
    assert panel['ids'][take].tolist()==ids and len(ids)==(40 if ds=='modelnet' else 15)
    return take


def noise(mode,t,ds,prior,cloud,mask,g):
    if mode=='full':
        return g
    if mode=='zero':
        return torch.zeros_like(g)
    assert mode=='pair'
    n,pairs,moments = geometry(cloud[0].numpy(),mask[0].numpy())
    if not len(pairs):
        return g*.5
    u = torch.tensor([[t/500]],device=next(prior.gamma.parameters()).device)
    gamma = prior.gamma(u)
    ratio = float((prior.alpha(gamma,u)/prior.sigma(gamma,u)).square().item())
    if t==80:
        np.testing.assert_allclose(ratio,REFERENCE_DATA['ratio'],rtol=1e-6)
    _,rho = coefficients(REFERENCE_DATA[ds]['table'][str(n)],moments,ratio)
    return torch.from_numpy(mix(g[0].numpy().astype(np.float64),pairs,*rho[:2])).float()[None]


@torch.no_grad()
def predict(env,ds,raw,kind,key,guard,device='cuda'):
    prior,reader = env[:2]
    raw_y,valid,_ = x.read_input(raw,0,kind,key,reader,'cpu')
    g = torch.randn(raw_y.shape,generator=torch.Generator().manual_seed(key))
    y,mask = raw_y.to(device),valid.to(device)
    logits,calls,seconds,peak = [],[],[],[]
    with x.source.deterministic_proximal(), patch.object(x.diffusion,'proximal_chamfer',x.gradient):
        for method in METHODS:
            guard()
            mode,index = method.split('_')
            grid = GRIDS[index]
            if device=='cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            z = noise(mode,int(index),ds,prior,raw_y,valid,g).to(device)
            with patch.object(prior,'phi',wraps=prior.phi) as phi:
                out,meta = x.diffusion.sample(prior,y,mask,z,steps=8,start=int(index),tau=.1,
                    retained=.95,probe_indices=grid[-3:])
                assert meta['indices']==grid and meta['candidate_indices']==grid[-3:]
                assert phi.call_count==meta['denoiser_calls']==9
                calls.append(phi.call_count)
            logits.append(pilot.classify(env,ds,out))
            if device=='cuda':
                torch.cuda.synchronize()
                peak.append(torch.cuda.max_memory_allocated()/2**20)
            seconds.append(time.monotonic()-start)
            del out,z
    return dict(logits=np.stack(logits),calls=calls,seconds=seconds,peak_mib=peak)


def validate(b,ds,k,ids,labels):
    pilot.check(b,ds,k,ids,labels,METHODS)
    assert sorted(labels.tolist())==list(range(len(ids)))


def policy(ds,ids):
    a = json.loads(POLICY.read_bytes())[ds]
    np.testing.assert_array_equal(a['ids'],ids)
    take = np.array(a['chosen'],dtype=int)
    missing = np.array(a['missing'],dtype=bool)
    order = np.array(a['order'],dtype=int)
    assert take.shape==missing.shape==(len(KINDS),len(ids),len(NAMES))
    assert np.isin(take,np.arange(len(TIMES))).all() and (take[missing]==TIMES.index(80)).all()
    assert order.shape==take.shape[:2] and (np.sort(order,axis=1)==np.arange(len(ids))).all()
    return take,missing,order


def gather(ds,parts):
    take,missing,order = policy(ds,parts['original']['ids'])
    result,contrasts = {},{}
    for j,k in enumerate(KINDS):
        b = parts[k]
        n = len(b['ids'])
        z = b['logits'].reshape(n,len(MODES),len(TIMES),-1)
        columns = {}
        for m,mode in enumerate(MODES):
            prefix = mode+'_'
            fixed = [prefix+str(t) for t in TIMES]
            for i,suffix in enumerate(('selected','clean_target','generated_clean')):
                name = prefix+suffix
                idx = take[j,:,i]
                columns[name] = z[np.arange(n),m,idx]
                columns[name+'_shuffle'] = z[np.arange(n),m,idx[order[j]]]
                contrasts[name] = [name+'_shuffle',*fixed]
                if i==0:
                    columns[prefix+'first'] = z[np.arange(n),m,np.where(missing[j,:,i],0,idx)]
                    contrasts[name].extend([prefix+'first',prefix+'clean_target'])
            for r,name in enumerate(fixed):
                columns[name] = z[:,m,r]
        result[k] = dict(b,methods=tuple(columns),logits=np.stack(list(columns.values()),axis=1))
    return result,contrasts


def tables(rid,ds,parts):
    return pilot.contrasts(rid,ds,*gather(ds,parts))


if __name__=='__main__':
    pilot.main(sys.modules[__name__])
