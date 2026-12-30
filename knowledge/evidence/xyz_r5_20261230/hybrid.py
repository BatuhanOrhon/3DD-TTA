"""One chain. Project the first Adamax direction for a surface test, apply only the actual update."""
import numpy as np
import torch

from knowledge.evidence.xyz_next_20261228 import rotation as rot


def supported(y,r):
    observed=y[0].detach().cpu().numpy()
    if len(np.unique(observed,axis=0))<17:
        return False
    normal,w=rot.rigid.normal_patches(observed)
    trial=np.linalg.matrix_power(r.detach().cpu().double().numpy(),8)
    return bool(rot.rigid.select(normal,w,np.stack((np.eye(3),trial))))


@torch.no_grad()
def run(prior,y,mask,index,final=None):
    base=y.new_tensor([1,0,0,0,1,0])
    v=torch.nn.Parameter(torch.zeros_like(base))
    opt=torch.optim.Adamax([v],lr=.02,betas=(.9,.999),foreach=False)
    prev=torch.eye(3,device=y.device,dtype=y.dtype)
    use_r5=None
    count=0
    pca=False

    def update(t,q,ref):
        nonlocal prev,use_r5,count,pca
        if use_r5 is False:
            if t==52:
                r=rot.x.OutputPose(y,mask,index,rot.x.SURFACE_ARM).pca(q,dict(index=t))
                pca=r is not None
                if pca:
                    rot.check_rotation(r)
                    if final is not None:
                        final.append(r)
                return r
            return None
        with torch.enable_grad():
            opt.zero_grad(set_to_none=True)
            loss=rot.rigid.chamfer(y[0].detach()@rot.rigid.rotation6(base+v),q[0].detach())
            loss.backward()
            opt.step()
        count+=1
        r=rot.rigid.rotation6(base+v)
        rot.check_rotation(r)
        if use_r5 is None:
            assert t==60
            use_r5=supported(y,r)
            if not use_r5:
                return None
        step=prev.T@r
        prev=r
        return step

    out,meta=rot.path(prior,y,mask,torch.zeros_like(y),60,8,rotate=update)
    assert meta['actual_calls']==9 and count==(8 if use_r5 else 1)
    if use_r5 and final is not None:
        final.append(prev)
    return out,dict(arm='incremental' if use_r5 else 'surface',calls=meta['actual_calls'],
                    pose_steps=count,pca=pca)
