"""B1 pose-off SCD. A persistent observation, fixed reference and live per-step x_t gradient are separate."""
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w
from knowledge.evidence.cf9_components_20261223.protocol import STEP
from .filters import selections

x=w.x
MAIN=('off','estimate','moving','fixed','latent_grad')
PROTECT=('raw','sor2','reference_only')


def methods(plan):
    return MAIN+PROTECT if plan['mode']=='protect' else MAIN


def observation_step(q,u,f,r,kf,kr,mask):
    forward=f.long()[...,None].expand(-1,-1,3)
    reverse=r.long()[...,None].expand(-1,-1,3)
    direction=(q.gather(1,reverse)-u)*kr[...,None]
    direction.scatter_add_(1,forward,(q-u.gather(1,forward))*kf[...,None])
    return STEP*direction*mask[...,None]


def objective(q,u,f,r,kf,kr):
    forward=f.long()[...,None].expand(-1,-1,3)
    reverse=r.long()[...,None].expand(-1,-1,3)
    return .5*(((q-u.gather(1,forward))**2*kf[...,None]).sum()
               +((u-q.gather(1,reverse))**2*kr[...,None]).sum())


@torch.no_grad()
def run(prior,y,mask,arm):
    assert arm in MAIN+PROTECT
    live={}
    moves=[]
    original=prior.phi
    calls=0
    u=y.clone()
    def phi(state,t,node):
        nonlocal calls
        calls+=1
        if arm!='latent_grad' or calls==9:
            return original(state,t,node)
        with torch.enable_grad():
            state=state.detach().requires_grad_()
            gamma=prior.gamma(t)
            a=prior.alpha(gamma,target_tensor=state)
            s=prior.sigma(gamma,target_tensor=state)
            eps=original(state,t,node)
            live.update(q=(state-s*eps)/a,state=state,alpha=a)
        return eps.detach()
    def reference(index,q):
        return u if arm=='moving' else y
    def correction(q,ref,f,r,kf,kr,tau):
        nonlocal u
        assert tau==.1
        if arm in ('moving','fixed'):
            change=observation_step(q,ref,f,r,kf,kr,mask)
            updated=u+change
            step=updated-u
            u=updated
        elif arm=='latent_grad':
            with torch.enable_grad():
                assert torch.equal(q,live['q'].detach())
                loss=objective(live['q'],ref,f,r,kf,kr)
                g,=torch.autograd.grad(loss,live['state'])
                step=(-STEP*g/live['alpha']).detach()
                live.clear()
        else:
            adjusted=x.gradient(q,ref,f,r,kf,kr,tau)
            moves.append(adjusted-q)
            return adjusted
        moves.append(step)
        return q+step
    with x.source.deterministic_proximal(),patch.object(prior,'phi',phi),patch.object(
            x.diffusion,'proximal_chamfer',correction):
        out,meta=x.diffusion.sample(prior,y,mask,torch.zeros_like(y),steps=8,start=60,
            tau=0. if arm=='off' else .1,retained=.95,probe_indices=[15,8,0],pose_reference=reference)
    assert calls==meta['denoiser_calls']==9 and meta['candidate_indices']==[15,8,0] and not live
    assert len(moves)==(0 if arm=='off' else 8)
    if arm in ('moving','fixed'):
        assert torch.count_nonzero((u-y)[~mask])==0
    all_moves=torch.stack(moves) if moves else y.new_zeros((8,*y.shape))
    return out,all_moves,u-y


def measure(env,cf,ds,kind,raw,key,guard,plan,context,device='cuda'):
    masks={k:(keep,t) for k,keep,t in selections(raw)}
    rows=[]
    for arm in methods(plan):
        guard()
        name='plain' if arm in ('raw','reference_only') else 'sor2' if arm=='sor2' else 'gate8'
        keep,filter_s=masks[name]
        if device=='cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start=monotonic()
        y,mask,idx=x.read_input(raw[keep],0,kind,key,env[1],device)
        if arm=='reference_only':
            select,filter_s=masks['sor2']
            assert len(select)==y.shape[1]
            mask=mask & torch.as_tensor(select,device=y.device)[None]
            assert mask.sum()>=9
        out,steps,change=run(env[0],y,mask,arm)
        z=w.pose.pilot.classify(env,ds,out)
        if device=='cuda':torch.cuda.synchronize()
        elapsed=monotonic()-start
        peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0.
        rms=steps.square().sum(-1).mean((1,2)).sqrt()
        cumulative=steps.cumsum(0).norm(dim=-1).amax((1,2))
        if arm in ('moving','fixed'):
            torch.testing.assert_close(steps.sum(0),change,atol=2.e-6,rtol=1.e-5)
        rows.append(dict(logits=z,seconds=elapsed+filter_s,filter_sec=filter_s,peak_mib=peak,calls=9,
                         backward=8 if arm=='latent_grad' else 0,step_rms=rms.cpu().numpy(),
                         cumulative_max=cumulative.cpu().numpy(),retained=int(mask.sum()),points=len(y[0])))
    return {k:np.stack([row[k] for row in rows]) for k in rows[0]}
