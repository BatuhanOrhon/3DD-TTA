"""Same-VM diagnostic of repeated native and deterministic voxel averaging."""
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.scan_priors_20261220 import priors as p
from knowledge.evidence.scan_priors_20261220.priors import prepare, states

DIR = 'scan_voxel_20261220'
PASSES = ('nativeA','nativeB','orderedA','orderedB')
VIEWS = ('source',*(f'{k}_{v}' for k in PASSES for v in p.VIEWS[1:]))
ARMS = tuple(f'{k}_{v}' for k in PASSES for v in p.ARMS)
PROBES = ('calls','native_max','ordered_max','cross_max')
METRICS = tuple(f'{k}_{v}' for k in PASSES for v in (*p.METRICS,*PROBES))


def config(rid,digest,boot):
    cfg = p.config(rid,digest,boot)
    cfg.update(only_block='repeat_rotation_00.npz',conditions={'repeat':['rotation']},
               ids={'repeat':cfg['ids']['repeat'][:32]},views=VIEWS,metrics=METRICS,
               rule='Repeat native twice then deterministic scatter twice on the same 32 rows',
               acceptance=[f'{k}_{v}' for k in PASSES for v in cfg['acceptance']],
               fingerprints=[*cfg['fingerprints'],'rng_before_encode','rng_after_encode'],
               view_seeds={f'{k}_{v}':s for k in PASSES for v,s in cfg['view_seeds'].items()})
    return cfg


def ordered(features,coords,r):
    """Use the same cell and pre-scaled contributions as PVCNN vox.cu."""
    b,c,n = features.shape
    x,y,z = coords[:,:3].long().unbind(1)
    index = x*(r*r)+y*r+z
    with p.a.v.p.deterministic_proximal():
        counts = index.new_zeros((b,r**3)).scatter_add_(1,index,torch.ones_like(index))
        scale = counts.gather(1,index).to(features.dtype).reciprocal()
        out = features.new_zeros((b,c,r**3))
        out.scatter_add_(2,index[:,None].expand(b,c,n),features*scale[:,None])
    return out.view(b,c,r,r,r)


def one_pass(assets,args,stable,correction=False):
    import third_party.pvcnn.functional as ops
    from legacy_trajectory import rng_hash
    vae = assets[1].vae
    encode = vae.encode
    target,name,fixed = ops,'avg_voxelize',ordered
    if correction:
        import lion_surface_pm
        target,name = lion_surface_pm,'correct'
        def fixed(*args,**kwargs):
            with p.a.v.p.deterministic_proximal():
                return native(*args,**kwargs)
    native = getattr(target,name)
    rng,probe = [],[]
    calls = 0

    def record(x):
        before = rng_hash()
        value = encode(x)
        rng.append([before,rng_hash()])
        return value

    def probe_call(*inputs,**options):
        nonlocal calls
        calls += 1
        if calls!=1:
            return (fixed if stable else native)(*inputs,**options)
        a,b = native(*inputs,**options),fixed(*inputs,**options)
        probe.extend(float((u-v).abs().max()) for u,v in
                     [(a,native(*inputs,**options)),(b,fixed(*inputs,**options)),(a,b)])
        return b if stable else a

    with ExitStack() as stack:
        if correction:
            stack.enter_context(patch.object(ops,'avg_voxelize',ordered))
        stack.enter_context(patch.object(vae,'encode',record))
        stack.enter_context(patch.object(target,name,probe_call))
        frames,flags,metrics,trace = p.item(assets,*args)
    if len(rng)!=3 or not calls or len(probe)!=3 or (correction and calls!=24):
        raise ValueError('Missing operator or encoder diagnostic')
    return frames,flags,[*metrics,calls,*probe],[t+s for t,s in zip(trace,rng)]


def item(assets,*args,correction=False):
    out = [one_pass(assets,args,k.startswith('ordered'),correction) for k in PASSES]
    frames,flags,metrics,trace = zip(*out)
    return np.concatenate(frames),np.concatenate(flags),np.concatenate(metrics),trace


def part(row,i):
    start = 1+i*(len(p.VIEWS)-1)
    ids = [0,*range(start,start+len(p.VIEWS)-1)]
    return dict(row,logits=row['logits'][:,ids],accepted=row['accepted'][:,4*i:4*i+4],
                metrics=row['metrics'].reshape(len(row['ids']),4,-1)[:,i,:len(p.METRICS)],
                trace=row['trace'][:,i,:,:6])


def validate(row):
    if (len(row['ids'])!=32 or row['trace'].shape!=(32,4,3,8) or
            row['metrics'].shape!=(32,len(METRICS)) or row['accepted'].shape!=(32,16) or
            row['logits'].shape!=(3,len(VIEWS),32,15)):
        raise ValueError('Invalid repeat dimensions')
    m = row['metrics'].reshape(32,4,-1)[:,:,-len(PROBES):]
    if not np.isfinite(m).all() or (m<0).any() or (m[:,:,0]<1).any():
        raise ValueError('Invalid probe')
    for i in range(4):
        p.validate(part(row,i))
        for j in (0,1,6,7):
            np.testing.assert_array_equal(row['trace'][:,0,:,j],row['trace'][:,i,:,j])
        fixed = [j for j,v in enumerate(p.VIEWS) if not v.startswith(('vae','lion'))]
        np.testing.assert_array_equal(part(row,0)['logits'][:,fixed],part(row,i)['logits'][:,fixed])


def compare(row,reference):
    for i in range(4):
        p.compare(part(row,i),reference)


if __name__=='__main__':
    dest,package,machine,limit,prior = sys.argv[1:]
    p.e.execute(Path(dest),package,machine,int(limit),Path(prior),sys.modules[__name__])
