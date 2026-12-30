"""R0–R5 controls. R2 transfers the final CF matrix, never an alignment fit to its output."""
from __future__ import annotations

import torch

from knowledge.evidence.xyz_pose_20261227 import rotation as rigid
from .cf_trace import check_rotation
from .sampling import path, x

ARMS = dict(R0=('off','pca','surface'),
            R1=('r1','r1_surface','r8','r8_surface'),
            R2=('cf','cf_surface'),
            R3=('observation','rotation','shift','both','locked'),
            R4=('terminal_off','terminal_pca','fixed','refresh'),
            R5=('incremental',))


def decompose(y: torch.Tensor, trace: dict, locked: dict) -> dict:
    for run in (trace, locked):
        if not torch.equal(y.cpu(),run['y']):
            raise ValueError('CF input changed')
        check_rotation(run['R'])
    for i in range(30):
        for field in ('t','eps'):
            k = f'{i:02d}/{field}'
            if not torch.equal(trace[k],locked[k]):
                raise ValueError('Unmatched CF draws')
        if torch.count_nonzero(locked[f'{i:02d}/delta']):
            raise ValueError('Point offsets not locked throughout')
    r = trace['R'].to(y)
    shifted = y+trace['delta'].to(y)
    return dict(observation=y, rotation=y@r, shift=shifted, both=shifted@r, locked=y@locked['R'].to(y))


@torch.no_grad()
def run(prior, y: torch.Tensor, mask: torch.Tensor, idx: torch.Tensor, arm: str, *,
        cf_trace=None) -> tuple:
    if arm not in ARMS['R0']+ARMS['R1']+ARMS['R2']+ARMS['R4']+ARMS['R5']:
        raise ValueError('Expected an XYZ arm')
    if arm in ARMS['R2']:
        if cf_trace is None or not all(torch.equal(v.cpu(),cf_trace[k]) for k,v in
                                        [('y',y),('mask',mask),('idx',idx)]):
            raise ValueError('Expected matched CF30 trace')
        check_rotation(cf_trace['R'])
    steps, target = [], []
    if arm in ('refresh','incremental'):
        base = y.new_tensor([1,0,0,0,1,0])
        v = torch.nn.Parameter(torch.zeros_like(base))
        opt = torch.optim.Adamax([v],lr=.02,betas=(.9,.999),foreach=False)

    def update(t,q,ref):
        if t==52:
            target.append(q.detach())
        if arm in ('refresh','incremental'):
            old = steps[-1] if steps else torch.eye(3,device=y.device,dtype=y.dtype)
            with torch.enable_grad():
                opt.zero_grad(set_to_none=True)
                loss = rigid.chamfer(y[0].detach()@rigid.rotation6(base+v), q[0].detach())
                loss.backward()
                opt.step()
            r = rigid.rotation6(base+v)
            check_rotation(r)
            steps.append(r)
            return old.T@r if arm=='incremental' else None
        if arm=='fixed' and t==60:
            steps.append(rigid.optimize(y[0],q[0],8))
        if t!=52 or arm in ARMS['R4'] or arm=='off':
            return None
        if arm in ('pca','surface'):
            kind = x.SURFACE_ARM if arm=='surface' else 'pose_pca_t50'
            r = x.OutputPose(y,mask,idx,kind).pca(q,dict(index=t))
        elif arm in ARMS['R1']:
            r = rigid.propose(arm,y,mask,idx,q)
        else:
            r = cf_trace['R'][0].to(y)
            if arm=='cf_surface' and not rigid.accept(y,r):
                return None
        if r is not None:
            check_rotation(r)
            steps.append(r)
        return r

    out, meta = path(prior,y,mask,torch.zeros_like(y),60,8,rotate=update)
    if arm=='terminal_pca':
        r = x.OutputPose(y,mask,idx,'pose_pca_t50').pca(out[:,2],dict(index=0))
        if r is not None:
            steps.append(r)
    if arm in ARMS['R4'] and steps:
        out[:,2] = out[:,2]@steps[-1]
    if arm in ('refresh','incremental') and len(steps)!=8:
        raise ValueError('Expected one Adamax update per reverse transition')
    return out, dict(meta,q52=target[0],rotations=steps,total_calls=meta['actual_calls']+30*int(arm in ARMS['R2']))
