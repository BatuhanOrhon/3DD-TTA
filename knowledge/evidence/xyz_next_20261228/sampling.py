"""B1 schedule controls for phase 3B. A probe can replace only the identical first phi call."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_joint_classify_20261226 import inference as x

POSITIONS = {4: (0,1,3,5,8), 7: (0,1,2,3,4,5,6,8), 8: tuple(range(9))}


def schedule(start: int, steps: int) -> list:
    if start not in (40,60) or steps not in (*POSITIONS,9):
        raise ValueError('Unregistered start or transition count')
    if steps == 9:
        return x.diffusion.grid(steps=9,start=start)
    base = x.diffusion.grid(steps=8,start=start)
    return [base[i] for i in POSITIONS[steps]]


def calibration(modelnet: np.ndarray, scan: np.ndarray) -> np.ndarray:
    """V[draw,clean pilot object,added noise level], ordered by seeds 28, 29 and 30."""
    for v, n in [(modelnet,40),(scan,15)]:
        if v.shape != (3,n,3) or not np.isfinite(v).all() or (v<0).any():
            raise ValueError('Incomplete V calibration')
    both = np.concatenate([np.repeat(v[:2],120//v.shape[1],axis=1) for v in (modelnet,scan)],axis=1)
    knots = np.median(both,axis=(0,1))
    for medians in [knots,np.median(modelnet[2],axis=0),np.median(scan[2],axis=0)]:
        if not (np.diff(medians)>0).all():
            raise ValueError('V ordering failed. Do not select a path')
    return knots


def choose(v: float, knots: np.ndarray, factor: str) -> tuple:
    if (not np.isfinite(v) or v<0 or knots.shape!=(3,) or not np.isfinite(knots).all()
            or knots[0]<0 or not (np.diff(knots)>0).all()):
        raise ValueError('Invalid V or calibration')
    if factor == 'T':
        return (40 if v < knots[1:].mean() else 60), 8
    if factor == 'N':
        return 60, (4 if v < knots[:2].mean() else 8)
    raise ValueError('Test T and N separately')


@torch.no_grad()
def probe(prior, y: torch.Tensor, mask: torch.Tensor) -> tuple:
    if y.shape[0]!=1 or mask.shape!=y.shape[:2] or mask.dtype!=torch.bool or not mask.any():
        raise ValueError('Expected one prepared cloud with valid anchors')
    t = y.new_full((1,1),60/500)
    gamma = prior.gamma(t)
    alpha = prior.alpha(gamma,target_tensor=y)
    sigma = prior.sigma(gamma,target_tensor=y)
    state = alpha*y + sigma*torch.zeros_like(y)
    node = torch.ones_like(y[...,:1])
    eps = prior.phi(state,t,node)
    q = (state-sigma*eps)/alpha
    v = (q-y).norm(dim=-1)[mask].var(unbiased=False)
    if not torch.isfinite(v):
        raise ValueError('Nonfinite V')
    return float(v), (state,t,node,eps)


@torch.no_grad()
def path(prior, y: torch.Tensor, mask: torch.Tensor, noise: torch.Tensor, start: int, steps: int,
         *, first=None, merge_guidance=False, rotate=None) -> tuple:
    grid = schedule(start,steps)
    if merge_guidance and steps!=4:
        raise ValueError('Only the four-transition control merges SCD coefficients')
    if len(y)!=1:
        raise ValueError('The probe and call counts require B1')
    reused = first is not None and start==60 and torch.count_nonzero(noise).item()==0
    calls = int(first is not None)
    visited = []

    def measure(name, fn, *args):
        nonlocal calls
        if name == 'denoiser':
            visited.append(int((args[1]*500).long().item()))
            if reused and len(visited)==1:
                if any(not torch.equal(a,b) for a,b in zip(args,first[:3])):
                    raise ValueError('Probe input mismatch')
                return first[3]
            calls += 1
        return fn(*args)

    def scale(index, forward, reverse, keep_a, keep_b):
        i = grid.index(index)
        mult = POSITIONS[4][i+1]-POSITIONS[4][i]
        return forward, reverse, keep_a*mult, keep_b*mult

    with x.source.deterministic_proximal(), patch.object(x.diffusion,'proximal_chamfer',x.gradient):
        out, meta = x.diffusion.sample(prior,y,mask,noise,steps=steps,start=start,tau=.1,retained=.95,
                                      schedule=grid,probe_indices=grid[-3:],measure=measure,
                                      pair_transform=scale if merge_guidance else None,output_rotation=rotate)
    if (meta['indices']!=grid or visited!=grid or meta['candidate_indices']!=grid[-3:]
            or out.shape[1]!=3 or calls != steps+1+int(first is not None and not reused)):
        raise ValueError('Incorrect probes or call budget')
    return out, dict(meta,actual_calls=calls,probe_shared=reused)
