"""Frozen XYZ B1 variants. Inputs contain observations and indexed random draws only."""
from dataclasses import dataclass

import torch

from cloudfixer_diffusion import _trimmed_matches, grid
from cloudfixer_rotation import OutputPose, SURFACE_ARM
from knowledge.evidence.cf9_components_20261223.geometry import gradient
from pointcloud_proximal import proximal_chamfer
from scripts.run_cloudfixer_point2vec import deterministic_proximal


@dataclass(frozen=True)
class Arm:
    cap: bool = False
    lock: bool = False
    pose: bool = False
    prox: bool = False
    robust: bool = False
    beta: float = 0.
    power: float = 0.
    zeta: float = 0.
    p: int = 2
    blend: str = 'fresh'
    stop: bool = False
    safeguard: str = ""


def correct(q, ref, valid, arm, ratio, base, h):
    f,r,w,v,d,e = _trimmed_matches(q,ref,valid,.95)
    if arm.cap:
        n = (valid.sum(1)*.95).long()
        w = d.argsort(1).argsort(1) < n[:,None]
    degree = w.long().scatter_add_(1,r,v.long())
    if not arm.prox:
        out = gradient(q,ref,f,r,w,v,.1)
        if arm.safeguard:
            high = degree>12
            center = q+(out-q)*(12./degree.clamp_min(1))[...,None]
            gap = torch.linalg.vector_norm(out-center,dim=-1).masked_fill(~high,0.)
            if arm.safeguard=='limit':
                out = torch.where(high[...,None],center,out)
            elif arm.safeguard=='prox':
                out = torch.where(high[...,None],proximal_chamfer(q,ref,f,r,w,v,.1),out)
            elif arm.safeguard!='measure':
                raise ValueError(arm.safeguard)
    else:
        if arm.robust:
            scale2 = 4.*(ratio.square().reshape(1,1)+h*h)
            mult = torch.zeros_like(e).scatter_add_(1,f,w.float()).clamp_min_(1)
            w = w/(1+d/scale2)/mult.gather(1,f).pow(arm.beta)
            v = v/(1+e/scale2)
        out = proximal_chamfer(q,ref,f,r,w,v,.1*(ratio/base)**arm.power)
    summary = [degree.max(), (degree>12).sum(), (w>0).sum(), (v>0).sum()]
    if arm.safeguard:
        summary.extend([(gap>1.e-6).sum(), gap.max()])
    return out, torch.stack(summary)


@torch.no_grad()
def solve(model, prepared, initial, noise, arm, *, seed=0, h=0.):
    y,mask,idx = prepared
    m = y.shape[1]
    if (initial.ndim!=3 or initial.shape[0]!=1 or initial.shape[-1]!=3 or initial.shape!=noise.shape
            or initial.shape[1]<m or model.T!=500 or mask.shape!=y.shape[:2] or not torch.equal(y,initial[:,:m])
            or not 0<=arm.zeta<=1 or arm.p not in (0,1,2) or arm.blend not in ('fresh','same','shrink')
            or (arm.safeguard and arm.prox) or (arm.robust and (not arm.prox or h<=0)) or (arm.lock and arm.pose)):
        raise ValueError('Invalid B1 inputs or update')
    schedule = grid(steps=8,start=60)
    def coeff(i):
        t = y.new_full((1,1),i/500.)
        g = model.gamma(t)
        return t,model.alpha(g,target_tensor=y),model.sigma(g,target_tensor=y)
    def draw():
        xi = torch.randn(initial.shape,generator=gen).to(y.device)
        return xi-xi.mean(1,keepdim=True)
    gen = torch.Generator().manual_seed(seed)
    same = draw() if arm.blend=='same' else None
    t,a,s = coeff(60)
    base = s/a
    state = a*initial+s*noise
    if arm.lock:
        state[:,:m] = a*y
    ref = y
    node = torch.ones_like(state[...,:1])
    stats, checks, calls, moves = [], [], 0, 0
    with deterministic_proximal():
        for i,now in enumerate(schedule):
            eps = model.phi(state,t,node)
            calls += 1
            q = (state-s*eps)/a
            checks.extend((torch.isfinite(q).all(), (t*500).long().reshape(()) == now))
            if now==0:
                break
            pre = q
            q, stat = correct(q,ref,mask,arm,s/a,base,h)
            stats.append(stat)
            if now==52 and arm.pose:
                rotation = OutputPose(y,mask,idx,SURFACE_ARM).pca(pre[:,:m],dict(index=52))
                if rotation is not None:
                    q,eps,ref = q@rotation,eps@rotation,ref@rotation
                    moves = 1
            t,a,s = coeff(schedule[i+1])
            if arm.zeta and not (arm.stop and schedule[i+1]<=8):
                z = arm.zeta*((s/a)/base)**arm.p
                eps = (1-z).sqrt()*eps
                if arm.blend!='shrink':
                    eps = eps+z.sqrt()*(same if same is not None else draw())
            state = a*q+s*eps
            if arm.lock:
                state[:,:m] = a*y
        if arm.lock:
            q[:,:m] = y
    if calls!=9 or not torch.stack(checks).all():
        raise ValueError('Bad trajectory')
    stats = torch.stack(stats)
    degree, overshoot, fwd, rev = torch.stack((stats[:,0].max(),stats[:,1].sum(),stats[0,2],stats[0,3])).tolist()
    assert fwd == int(.95*(int(mask.sum()) if arm.cap else initial.size(1))) and rev == int(.95*int(mask.sum()))
    meta = dict(moves=moves,degree=degree,over12=overshoot,fwd=fwd,rev=rev,n=initial.size(1),anchors=int(mask.sum()))
    if arm.safeguard:
        meta.update(at_risk=int(stats[:,4].sum()),max_gap=float(stats[:,5].max()))
    return q,meta
