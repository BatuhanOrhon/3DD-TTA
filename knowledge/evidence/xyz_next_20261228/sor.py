"""Matched B1 XYZ/CF30. Primary order plain, gate8, SOR2. Second CF order reversed. No reused scores."""
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w
from .filters import paired_row, selections

FILTERS = ('plain','gate8','sor2')


def methods(plan):
    if plan['mode']=='controls':
        return ('cf2_sor2','cf2_gate8','cf2_plain','xyz_random','cf_random',
                'source_plain','source_sor2','source_random')
    if plan['mode']=='reverse':
        return ('cf2_sor2','cf2_gate8','cf2_plain')
    assert plan['mode'] in ('pilot','remaining')
    return tuple(m+'_'+name for name in FILTERS for m in ('xyz','cf'))


def observe(cf, draws):
    function, model = cf
    def recorded(args,wrapped,y,mask,idx):
        times,noise=[],[]
        def record(fn,store):
            def call(*args,**kwargs):
                out=fn(*args,**kwargs)
                store.append(out)
                return out
            return call
        with patch.object(torch,'rand',record(torch.rand,times)),patch.object(torch,'randn_like',record(torch.randn_like,noise)):
            result=function(args,wrapped,y,mask,idx)
        assert len(times)==len(noise)==30 and all(a.shape==y.shape for a in noise)
        draws.append((y,mask,idx,times,noise))
        return result
    return recorded,model


def metadata(draws):
    def h(a):
        return sha256(a.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return np.array([[h(y),h(mask),h(idx),h(torch.stack(times)),h(torch.stack(noise))]
                     for y,mask,idx,times,noise in draws])


@torch.no_grad()
def measure(env,cf,ds,kind,raw,key,guard,plan,context):
    draws=[]
    pair=observe(cf,draws)
    extra={}
    parts=[]
    filter_sec=[]
    if plan['mode'] in ('pilot','remaining'):
        results=paired_row(env,pair,ds,kind,raw,key,guard)
        assert tuple(results)==FILTERS
        for name,r in results.items():
            extra[name]=r['original_index'].astype('i4')
            filter_sec.append(r['filter_sec'])
            parts.append(r)
    else:
        control=plan['mode']=='controls'
        masks={name:(keep,elapsed) for name,keep,elapsed in selections(raw,key if control else None)}
        def run(name,arms):
            guard()
            keep,elapsed=masks[name]
            extra[name]=np.flatnonzero(keep).astype('i4')
            filter_sec.append(elapsed)
            parts.append(w.row(env,pair,ds,kind,raw,keep,key,arms,guard))
        for name in reversed(FILTERS):
            run(name,('cf_filtered',))
        if control:
            assert masks['random'][0].sum()==masks['sor2'][0].sum()
            run('random',('xyz_filtered','cf_filtered'))
            for name in ('plain','sor2','random'):
                run(name,('source_filtered',))
    joined={k:np.concatenate([r[k] for r in parts]) for k in ('logits','calls','seconds','peak_mib','angle')}
    budget=[30 if m.startswith('cf') else 9 if m.startswith('xyz') else 0 for m in methods(plan)]
    assert list(joined['calls'])==budget and len(draws)==budget.count(30)
    return dict(**joined,filter_sec=filter_sec,cf_sha=metadata(draws),extra=extra)
