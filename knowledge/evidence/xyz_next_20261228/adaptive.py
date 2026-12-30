"""Pose-off B1 controls and independently timed V decisions. Calibration and choices precede all class scores."""
import csv
from hashlib import sha256
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w
from knowledge.evidence.xyz_pose_20261227.rotation import known_rotation
from .sampling import calibration, choose, path, probe, schedule

FIXED = dict(t60=(60,8,0.),half=(60,8,.5),full=(60,8,1.),t40=(40,8,0.),
             n4=(60,4,0.),merged=(60,4,0.),t40n7=(40,7,0.),t60n7=(60,7,0.),
             t40n9=(40,9,0.),t60n9=(60,9,0.))
POLICIES = ('T','N','T7','amplitude','shuffled','energy')
DRAWS = (20261228,20261229,20261230)
STRESS = ('clean','plane','line','cut','rotation','sparse','density')


def methods(plan):
    return tuple(FIXED)


def stress(y,key):
    """All nuisance controls preserve the coordinate system of the prepared clean cloud."""
    y=y[0]
    plane=y.clone()
    plane[:,2]=0.
    line=plane.clone()
    line[:,1]=0.
    n=len(y)
    order=y[:,0].argsort()
    rng=np.random.default_rng([20261230,key])
    subset=np.sort(rng.choice(n,n//2,replace=False))
    dense=np.r_[np.arange(n),order[:n//2].cpu().numpy()]
    return (y,plane,line,y[order[:3*n//4]],y@y.new_tensor(known_rotation(key,30)),y[subset],y[dense])


def amplitude(v,knots,rho):
    s=np.interp(v,knots,rho)
    return .5*np.sqrt(np.maximum(0.,1.-(s/rho[-1])**2))


def locked_choices(values,knots,rho):
    # One permutation of object profiles, reused for every condition within each domain.
    rng=np.random.default_rng(20261227)
    arms={}
    for ds,by_kind in values.items():
        matrix=np.array([list(v.values()) for v in by_kind.values()])
        amps=amplitude(matrix,knots,rho)
        perm=rng.permutation(amps.shape[1])
        assert np.isclose(np.square(amps).sum(),np.square(amps[:,perm]).sum())
        arms[ds]=(amps,perm)
    rms=float(np.sqrt(np.mean(np.concatenate([a.ravel() for a,_ in arms.values()])**2)))
    return arms,rms


def controls(prior,y,mask,key,rho):
    vals=[]
    for seed in DRAWS:
        g=np.random.default_rng([seed,key]).standard_normal(tuple(y.shape)).astype('f')
        draw=torch.as_tensor(g,device=y.device)
        vals.append([probe(prior,y+float(s)*draw,mask)[0] for s in rho])
    clean=y[0,mask[0]][None]
    nuis=[]
    for data in stress(clean,key):
        valid=torch.ones((1,len(data)),dtype=torch.bool,device=y.device)
        nuis.append(probe(prior,data[None],valid)[0])
    return vals,nuis


def prepare(plan,env,cf,folder,guard,device='cuda'):
    prior=env[0]
    rho=[0.]
    for index in (40,60):
        t=torch.tensor([[index/500]],device=device)
        gamma=prior.gamma(t)
        ref=t[...,None]
        rho.append(float((prior.sigma(gamma,target_tensor=ref)/prior.alpha(gamma,target_tensor=ref)).item()))
    assert 0<rho[1]<rho[2]
    rows=list(csv.DictReader((Path(__file__).parent/'decisions.csv').open()))
    h={(r['dataset'],int(r['key'])):float(r['H']) for r in rows}
    assert len(h)==3840
    samples,nuisance,values={},{},{}
    lookups={}
    for ds in plan['datasets']:
        ref=w.CHECK[ds]['half_missing']
        panel,_,stride=w.inputs(folder,ds,False)
        take=np.flatnonzero(np.isin(panel['ids'],ref))
        ids=panel['ids'][take]
        samples[ds],nuisance[ds],values[ds]=[],[],{}
        for j,kind in enumerate(w.KINDS):
            raw=panel[kind]
            block=values[ds][kind]={}
            for i,uid in zip(take,ids):
                guard()
                key=int(uid+j*stride)
                y,m,_=w.x.read_input(raw[i][w.spatial(raw[i])[0]],0,kind,key,env[1],device)
                if j==0:
                    v,z=controls(prior,y,m,key,rho)
                    samples[ds].append(v)
                    nuisance[ds].append(z)
                block[key]=probe(prior,y,m)[0]
                lookups[ds,key]=block[key]
            w.show('PRECOMPUTE_V',ds,kind,len(block))
        panel.close()
    measured=[np.asarray(samples[ds]).transpose(1,0,2) for ds in ('modelnet','scan')]
    try:
        knots=calibration(*measured)
    except ValueError as exc:
        if not str(exc).startswith('V ordering failed'):raise
        knots=None
    config=dict(seeds=DRAWS,rho=rho,samples=samples,stress=STRESS,nuisance=nuisance,
                controls=FIXED,policies=POLICIES if knots is not None else (),values=values,
                calibrated=knots is not None,extra_probes=55*(9+7)+880)
    shuffled={}
    if knots is not None:
        assignments,energy=locked_choices(values,knots,rho)
        config.update(knots=knots.tolist(),energy=energy,permutation={})
        for ds,(amps,perm) in assignments.items():
            config['permutation'][ds]=perm.tolist()
            for j,block in enumerate(values[ds].values()):
                for index,k in enumerate(block):
                    shuffled[ds,k]=float(amps[j,perm[index]])
    w.show('CALIBRATION',config['calibrated'],rho,config.get('knots'))
    return dict(config=config,v=lookups,knots=knots,shuffle=shuffled,h=h)


def decision(mode,v,ds,key,ctx):
    knots=ctx['knots']
    if mode in ('T','T7','N'):
        start,n=choose(v,knots,'T' if mode=='T7' else mode)
        return start,7 if mode=='T7' and start==40 else n,0.
    if mode=='amplitude':
        return 60,8,float(amplitude(v,knots,ctx['config']['rho']))
    if mode=='energy':
        return 60,8,ctx['config']['energy']
    if mode=='shuffled':
        return 60,8,ctx['shuffle'][ds,key]
    raise ValueError(mode)


def measure(env,cf,ds,kind,raw,key,guard,plan,context,device='cuda'):
    prior=env[0]
    start=monotonic()
    points=raw[w.spatial(raw)[0]]
    filter_sec=monotonic()-start
    result=dict(H=context['h'][ds,key],V=context['v'][ds,key],filter_sec=filter_sec)
    fixed={}
    for prefix,names in [('',tuple(FIXED)),('adaptive_',context['config']['policies'])]:
        if not names:continue
        outputs=[]
        for name in names:
            guard()
            if device=='cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start=monotonic()
            y,mask,_=w.x.read_input(points,0,kind,key,env[1],device)
            with patch.object(prior,'phi',wraps=prior.phi) as counter:
                first=None
                if prefix:
                    if name in ('energy','shuffled'):
                        v=result['V']
                    else:
                        v,first=probe(prior,y,mask)
                        assert v==result['V']
                    t,n,a=decision(name,v,ds,key,context)
                else:
                    t,n,a=FIXED[name]
                if a:
                    g=torch.randn(y.shape,generator=torch.Generator().manual_seed(key))
                    noise=(a*g).to(y.device)
                else:
                    noise=torch.zeros_like(y)
                trajectory,meta=path(prior,y,mask,noise,t,n,first=first,merge_guidance=name=='merged')
                assert meta['actual_calls']==counter.call_count and meta['candidate_indices'][-1]==0
            logits=w.pose.pilot.classify(env,ds,trajectory)
            if device=='cuda':torch.cuda.synchronize()
            sec=monotonic()-start+filter_sec
            peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0.
            if name!='merged':
                if (t,n,a) in fixed:
                    np.testing.assert_array_equal(logits,fixed[t,n,a])
                fixed[t,n,a]=logits
            grid=schedule(t,n)
            outputs.append(dict(logits=logits,calls=counter.call_count,seconds=sec,peak_mib=peak,
                                action=[t,n,a],grid=grid+[-1]*(10-len(grid)),shared=meta['probe_shared']))
        result.update({prefix+field:np.stack([r[field] for r in outputs]) for field in outputs[0]})
    result['g_sha']=sha256(g.numpy().tobytes()).hexdigest()
    return result
