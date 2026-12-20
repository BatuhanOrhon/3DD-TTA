"""Matched LION encodings, VAE-only controls and zero-initial-noise trajectories."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.scan_priors_20261220 import priors as p
from knowledge.evidence.scan_voxel_20261220.voxel import ordered
from cloudfixer_rotation import OutputPose, SURFACE_ARM

SEEDS = (0, 1, 2)
LATE = (20, 10, 0)
ARMS = ('xyz', 'mean', 'no_pose', 'draw0', 'draw1', 'draw2')
VIEWS = ('source','aligned',*(f'xyz_{t}' for t in LATE),'interp','B','C',
         *(f'{arm}_{t}' for arm in ('mean','no_pose') for t in LATE),
         *(k for s in SEEDS for k in (f'A{s}',*(f'draw{s}_{t}' for t in LATE))))
POSES = ('xyz','C','mean','draw0','draw1','draw2')


def encode(vae, x, keys, draw):
    # Keep both Gaussian vectors independent of the GPU batch and global RNG.
    streams = [] if draw is None else [
        torch.Generator().manual_seed(int(key)+100003*draw) for key in keys]

    def latent(dist):
        if draw is None:
            return dist.mean()
        noise = torch.stack([torch.randn(dist.mu.shape[1:],generator=g) for g in streams])
        return dist.sample_given_rho(noise.to(dist.mu))

    z = latent(vae.encode_global(x))
    # The local posterior must be evaluated again conditioned on this exact z.
    h = latent(vae.encode_local(x,vae.global2style(z)))
    return z[:,:,None,None], h[:,:,None,None]


@contextmanager
def stable_ops():
    import lion_surface_pm
    import third_party.pvcnn.functional as ops
    native = lion_surface_pm.correct

    def correct(*args,**kwargs):
        with p.a.v.p.deterministic_proximal():
            return native(*args,**kwargs)

    with patch.object(ops,'avg_voxelize',ordered), patch.object(lion_surface_pm,'correct',correct):
        yield


def pose_only(clouds,observed):
    result,angles = [],[]
    for q,raw in zip(clouds,observed):
        valid = torch.ones(1,len(q),device=q.device,dtype=torch.bool)
        pose = OutputPose(raw[None],valid,None,SURFACE_ARM)
        pose.update(50,q[None],raw[None])
        result.append(q @ pose.pose)
        angles.append(pose.updates[0]['applied_degrees'])
    return torch.stack(result),angles


def prepare_input(raw,keys,ops):
    norm,center,scale = ops['normalize'](torch.from_numpy(raw))
    points = []
    saved = np.random.get_state()
    try:
        for q,key in zip(norm.numpy(),keys):
            np.random.seed(int(key))
            points.append(ops['upsample_all'](q[None],2048)[0])
    finally:
        np.random.set_state(saved)
    x = ops['rotate_pointcloud'](torch.tensor(np.stack(points),dtype=torch.float32,device='cuda')*3.3885)
    observed = ops['rotate_pointcloud'](norm.cuda()*3.3885)
    torch.testing.assert_close(x[:,:raw.shape[1]],observed,rtol=0,atol=0)

    def geometry(q):
        inv = ops['rotateback_pointcloud'](q.clone())/3.3885
        return ops['unnormalize_data'](inv,scale,center)
    torch.testing.assert_close(geometry(observed),torch.from_numpy(raw).cuda(),rtol=2e-6,atol=2e-6)
    return x,observed,geometry


@torch.no_grad()
def lion_batch(assets,raw,keys):
    from lion_surface_pm import sample_surface
    from legacy_trajectory import _rng_state
    from scripts.run_lion_guidance_speed import pm_readout
    _,lion,ops = assets
    vae = lion.vae
    x,observed,invert = prepare_input(raw,keys,ops)
    outputs,angles = {'interp':invert(x)}, {}

    def decode(h,z):
        return vae.decoder(None,beta=None,context=h.flatten(1),style=z.flatten(1))

    def readout(h,z,terminal):
        return pm_readout(h,z,terminal,decode,lambda q:q.flatten(1),[vae,lion.priors])

    for s in (None,*SEEDS):
        z,h = encode(vae,x,keys,s)
        reconstructed = decode(h,z)
        if s is None:
            outputs['B'] = invert(reconstructed)
            rotated,angles['C'] = pose_only(reconstructed,observed)
            outputs['C'] = invert(rotated)
        else:
            outputs[f'A{s}'] = invert(reconstructed)
        state = dict(shape_latent=z,local_latent=h,noise=torch.zeros_like(h),rng_after_prepare=_rng_state())
        for arm in (('mean','no_pose') if s is None else (f'draw{s}',)):
            late,degrees = sample_surface(lion,state,observed,decode,readout,
                                           num_classes=2048*3,use_pose=arm!='no_pose')
            if arm!='no_pose':
                angles[arm]=degrees
            for t,cloud in zip(LATE,late.reshape(len(x),3,2048,3).unbind(1)):
                outputs[f'{arm}_{t}'] = invert(cloud)
    return torch.stack([outputs[k] for k in VIEWS[5:]]),np.array([angles[k] for k in POSES[1:]])


@torch.no_grad()
def frames(assets, raw, labels, kind, keys, batch):
    from pointnet2_ops.pointnet2_utils import furthest_point_sample
    ops = assets[0][2]
    n = raw.shape[1]

    def align(q):
        return p.match(q,n,ops['scale_to_unit_cube_torch'],furthest_point_sample)[0]

    xyz,accepted = zip(*(p.xyz_path(assets[0],raw,labels,kind,j,key) for j,key in enumerate(keys)))
    source = align(torch.from_numpy(raw).cuda()).unsqueeze(0)
    fixed = align(torch.cat(xyz)).reshape(len(raw),3,n,3).transpose(0,1)
    outputs,angles = [],[]
    for i in range(0,len(raw),batch):
        views,rot = lion_batch(assets,raw[i:i+batch],keys[i:i+batch])
        outputs.append(align(views.flatten(0,1)).reshape(len(views),-1,n,3))
        angles.append(rot)
    frames = torch.cat([source,fixed,torch.cat(outputs,dim=1)])
    return frames.cpu().numpy(),np.asarray(accepted),np.concatenate(angles,axis=1)
