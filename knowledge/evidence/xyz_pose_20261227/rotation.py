"""A rigid CloudFixer-style update. q stays fixed and the point offset is absent."""
import numpy as np
import torch

from cloudfixer_rotation import OutputPose, SURFACE_ARM
from knowledge.evidence.cloudfixer_rotation_refocus_20261122.frame_check import normal_patches, select

METHODS = ('off','pca','surface','r1','r1_surface','r8','r8_surface')
STEPS = (0,0,0,1,1,8,8)
ANGLES = (10,20,30)


def rotation6(v):
    # Same column convention as CloudFixer's compute_rotation_matrix_from_ortho6d.
    x = torch.nn.functional.normalize(v[:3],dim=0,eps=1e-8)
    z = torch.nn.functional.normalize(torch.linalg.cross(x,v[3:]),dim=0,eps=1e-8)
    return torch.stack((x,torch.linalg.cross(z,x),z),dim=1)


def chamfer(a,b):
    # Differentiate the matched residuals, recomputing nearest indices at every step.
    with torch.no_grad():
        d = torch.cdist(a,b,compute_mode='donot_use_mm_for_euclid_dist')
        f,r = d.argmin(1),d.argmin(0)
    return (a-b[f]).square().sum(1).mean()+(b-a[r]).square().sum(1).mean()


@torch.enable_grad()
def optimize(y,q,steps):
    if steps not in (1,8) or y.shape!=q.shape or y.ndim!=2 or y.shape[-1]!=3:
        raise ValueError('Expected a matched t50 cloud and declared update count')
    y,q = y.detach(),q.detach()
    base = y.new_tensor([1,0,0,0,1,0])
    v = torch.nn.Parameter(torch.zeros_like(base))
    opt = torch.optim.Adamax([v],lr=.02,betas=(.9,.999),weight_decay=0,foreach=False)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = chamfer(y@rotation6(base+v),q)
        loss.backward()
        opt.step()
    rot = rotation6(base+v.detach())
    assert torch.isfinite(rot).all()
    return rot


def accept(y,trial):
    observed = y[0].detach().cpu().numpy()
    if len(np.unique(observed,axis=0))<17:
        return False
    normals,weights = normal_patches(observed)
    return bool(select(normals,weights,np.stack((np.eye(3),trial.double().cpu().numpy()))))


def propose(method,y,mask,index,q):
    if method=='off':
        return None
    if method in ('pca','surface'):
        arm = SURFACE_ARM if method=='surface' else 'pose_pca_t50'
        return OutputPose(y,mask,index,arm).update(50,q,y)
    rot = optimize(y[0],q[0],STEPS[METHODS.index(method)])
    if method.endswith('_surface') and not accept(y,rot):
        return None
    return rot


def degrees(m):
    # atan2 stays accurate near identity.
    s = np.linalg.norm(m-m.swapaxes(-1,-2),axis=(-2,-1))/np.sqrt(8)
    c = (np.trace(m,axis1=-2,axis2=-1)-1)/2
    return np.rad2deg(np.arctan2(s,c))


def known_rotation(key,angle):
    v = np.random.default_rng([20261229,key,angle]).standard_normal(3)
    x,y,z = v/np.linalg.norm(v)
    k = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    a = np.deg2rad(angle)
    return np.eye(3)+np.sin(a)*k+(1-np.cos(a))*(k@k)
