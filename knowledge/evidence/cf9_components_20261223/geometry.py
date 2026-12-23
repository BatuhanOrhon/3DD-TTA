"""Single-variable interventions on the frozen XYZ sampler, with no model retraining."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import cloudfixer_diffusion as diffusion
from cloudfixer_rotation import OutputPose, SURFACE_ARM

if __package__:
    from .protocol import STEP
else:
    from protocol import STEP


def gradient(q, reference, forward, reverse, keep_forward, keep_reverse, tau):
    """Explicit step on the same frozen half-sum, matched at edge count two."""
    assert tau == .1
    a = reference.gather(1,forward.long()[...,None].expand(-1,-1,3))
    back = reverse.long()[...,None].expand(-1,-1,3)
    direction = (a-q)*keep_forward[...,None]
    direction.scatter_add_(1,back,(reference-q.gather(1,back))*keep_reverse[...,None])
    return q + STEP*direction


def xyz(assets,raw,y,k,key,arm,policy,deterministic,plain=None):
    prior,reader,ops = assets
    ds = SimpleNamespace(pc_list=raw,label_list=y,corruption=k,rotate=True,
                         jitter=False,random_rotation=False,subsample=2048)
    np.random.seed(key)
    points,label,mask,index = reader(ds,0)
    assert label==y[0] and policy['tau']==.1
    torch.manual_seed(key)
    x = torch.as_tensor(points,dtype=torch.float32,device='cuda')[None]
    mask = torch.as_tensor(mask,device='cuda').reshape(1,-1).bool()
    idx = torch.as_tensor(index,device='cuda').reshape(1,-1)
    pose = None if arm=='no_pose' else OutputPose(x,mask,idx,'pose_pca_t50' if arm=='ungated' else SURFACE_ARM)
    # Only the observation-only rule can decide its rotation in advance.
    if plain is not None:
        assert arm=='observed'
        proposal = pose.update(50,x,x)
        if proposal is None:
            return plain,pose.updates[0]
    def turn(t,q,ref):
        if t==50:
            if plain is not None:
                return proposal
            return pose.update(t,x if arm=='observed' else q,ref)
    def frame(cloud):
        return ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](cloud),'x',np.pi/2)
    src = ops['scale_to_unit_cube_torch'](torch.as_tensor(raw[0],device='cuda')[None])
    torch.testing.assert_close(frame(x),src,rtol=3e-5,atol=3e-5)
    change = patch.object(diffusion,'proximal_chamfer',gradient) if arm=='gradient' else nullcontext()
    with deterministic(),change:
        cfg = dict(policy,tau=0.) if arm=='no_scd' else policy
        views,meta = diffusion.sample(prior,x,mask,torch.zeros_like(x),
                                      output_rotation=None if arm=='no_pose' else turn,**cfg)
    assert meta['candidate_indices']==[20,10,0] and meta['denoiser_calls']==9
    assert pose is None or len(pose.updates)==1
    views = frame(torch.cat([views[0],views[0,:1].expand(37,-1,-1)]))[:3]
    update = pose.updates[0] if pose is not None else dict(reason='disabled',applied_degrees=0.)
    return views,update


def shared_paths(generate):
    """No rotation can change the chain before t50. Reuse only mathematically identical paths."""
    full,info = generate('XYZ_PM')
    plain = generate('no_pose')[0] if info['reason']=='accepted' else full
    free,deg = full,info
    if info['reason'] in ('surface_support','surface_veto'):
        free,deg = generate('ungated')
    return [(full,info['applied_degrees']),(plain,0.),(free,deg['applied_degrees'])]
