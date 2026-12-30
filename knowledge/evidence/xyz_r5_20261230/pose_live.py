"""Nine calls. Independent branches, an initial surface decision and reversible two-update proposals."""
from copy import deepcopy
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from knowledge.evidence.xyz_next_20261228.pose_study import w, measure_time
from knowledge.evidence.xyz_time_20261227.pilot import classify
from . import hybrid

rot=hybrid.rot
rigid=rot.rigid
ARMS=('off','surface','incremental','hybrid','shared','axis','axis_fast','normal','gate15','gate20')


def methods(plan):
    return ARMS


def surfaces(y):
    cloud=y[0].cpu().numpy()
    if len(np.unique(cloud,axis=0))<17:
        return None
    return rigid.normal_patches(cloud)


def axis_gate(surf,prev,turn):
    if surf is None:
        return False
    normal,weight=surf
    candidates=np.stack((prev,prev@turn,prev@turn.T))
    return rigid.select(normal,weight,candidates)==1 and rigid.select(normal,weight,candidates[[2,1,0]])==1


def normals(cloud):
    d=cloud-cloud.mean(1,keepdims=True)
    e,v=np.linalg.eigh(d.transpose(0,2,1)@d)
    return v[:,:,0],np.maximum(e[:,1]-e[:,0],0)/np.maximum(e[:,2],1.e-12)


def normal_gate(q,ref,pairs,turn):
    # Follow the reverse SCD matches from the current frame into the frozen target.
    _,idx,_,valid=pairs
    ids=valid[0].nonzero().flatten().cpu().numpy()
    anchors=ref[0].double().cpu().numpy()[ids]
    ids=ids[np.unique(anchors,axis=0,return_index=True)[1]]
    if len(ids)<32:
        return False
    src=ref[0].double().cpu().numpy()[ids]
    target=q[0,idx[0,ids]].double().cpu().numpy()
    chosen=np.random.default_rng(20261122).permutation(len(src))[:256]
    near=cKDTree(src).query(src[chosen],17)[1][:,1:]
    a,u=normals(src[near])
    b,v=normals(target[near])
    wt=u*v
    for h in np.array_split(np.arange(len(a)),2):
        if (wt[h]>.01).sum()<8:
            return False
        stay,plus,minus=[np.average(np.sum((a[h]@r)*b[h],axis=1)**2,weights=wt[h])
                         for r in (np.eye(3),turn,turn.T)]
        if plus-max(stay,minus)<=.015:
            return False
    return True


@torch.no_grad()
def paired(prior,y,mask,arm):
    assert arm in ('axis','axis_fast','normal')
    base=y.new_tensor([1,0,0,0,1,0])
    v=torch.nn.Parameter(torch.zeros_like(base))
    opt=torch.optim.Adamax([v],lr=.04 if arm=='axis_fast' else .02,betas=(.9,.999),foreach=False)
    accepted=torch.eye(3,device=y.device,dtype=y.dtype)
    surf=surfaces(y) if arm!='normal' else None
    record=[]
    distance=0.
    matching=rot.x.diffusion.trimmed_neighbors
    saved={}
    def capture(*args):
        saved['pairs']=matching(*args)
        return saved['pairs']

    def update(t,q,ref):
        nonlocal distance,accepted
        if len(record)%2==0:
            saved['v']=v.detach().clone()
            saved['opt']=deepcopy(opt.state_dict())
        with torch.enable_grad():
            opt.zero_grad(set_to_none=True)
            loss=rigid.chamfer(y[0]@rigid.rotation6(base+v),q[0].detach())
            loss.backward()
            opt.step()
        candidate=rigid.rotation6(base+v)
        rot.check_rotation(candidate)
        record.append(0)
        if len(record)%2:
            return None
        step=accepted.T@candidate
        vec=Rotation.from_matrix(step.cpu().double().numpy()).as_rotvec()
        angle=np.linalg.norm(vec)
        if angle>1.e-7 and distance+angle<=np.pi/6:
            turn=Rotation.from_rotvec(vec*(np.pi/12/angle)).as_matrix()
            approve=(normal_gate(q,ref,saved['pairs'],turn) if arm=='normal'
                     else axis_gate(surf,accepted.cpu().double().numpy(),turn))
            if approve:
                accepted=candidate
                distance+=angle
                record[-1]=1
                return step
        v.copy_(saved['v'])
        opt.load_state_dict(saved['opt'])
        return None

    with patch.object(rot.x.diffusion,'trimmed_neighbors',capture):
        out,info=rot.path(prior,y,mask,torch.zeros_like(y),60,8,rotate=update)
    assert info['actual_calls']==9 and len(record)==8 and distance<=np.pi/6
    return out,accepted,sum(record)


def shared_loss(a,b,d):
    f,r=d.argmin(0),d.argmin(1)
    return (a-b[f]).square().sum(1).mean()+(b-a[r]).square().sum(1).mean()


def shared(prior,y,mask,index,diagnostics=None):
    # Preserve the SCD distance kernel, including its rounding. Mask only after the full search.
    matched=rot.x.diffusion.trimmed_neighbors
    cdist=torch.cdist
    matrix=[]
    calls=[]
    def capture(*args,**kw):
        d=cdist(*args,**kw)
        matrix.append(d[0])
        return d
    def neighbors(*args):
        with patch.object(torch,'cdist',capture):
            return matched(*args)
    def loss(a,b):
        assert len(matrix)==1
        d=matrix.pop()
        calls.append(1)
        if diagnostics is not None:
            diagnostics.append((a.detach(),b.detach(),d))
        return shared_loss(a,b,d)
    with patch.object(rot.x.diffusion,'trimmed_neighbors',neighbors),patch.object(rigid,'chamfer',loss):
        out,info=rot.run(prior,y,mask,index,'incremental')
    assert len(calls)==8 and not matrix and info['total_calls']==9
    return out,info['rotations'][-1],8


def extension(y,r,factor):
    vec=Rotation.from_matrix(r.cpu().double().numpy()).as_rotvec()
    angle=np.linalg.norm(vec)
    surf=surfaces(y)
    if surf is None or angle<1.e-7:
        return None
    trial=Rotation.from_rotvec(vec*min(factor,np.pi/6/angle)).as_matrix()
    if rigid.select(*surf,np.stack((r.cpu().double().numpy(),trial))):
        return r.new_tensor(trial)


@torch.no_grad()
def run(prior,y,mask,index,arm):
    eye=torch.eye(3,device=y.device,dtype=y.dtype)
    if arm in ('off','surface','incremental'):
        out,info=rot.run(prior,y,mask,index,arm)
        seq=info['rotations']
        assert info['total_calls']==9
        return out,seq[-1] if seq else eye,len(seq)
    if arm=='shared':
        return shared(prior,y,mask,index)
    if arm in ('axis','axis_fast','normal'):
        return paired(prior,y,mask,arm)
    assert arm in ('hybrid','gate15','gate20')
    final=[]
    out,meta=hybrid.run(prior,y,mask,index,final=final)
    matrix=final[0] if final else eye
    code=8 if meta['arm']=='incremental' else int(meta['pca'])
    if arm!='hybrid' and code==8:
        extra=extension(y,matrix,1.5 if arm=='gate15' else 2)
        if extra is not None:
            out[:,2]=out[:,2]@(matrix.T@extra)
            matrix=extra
            code=9
    return out,matrix,code


def profile(y,steps):
    """Time eight replays on real pairs. All nearest indices are recomputed, or read from the SCD matrix."""
    stats=[]
    def match(a,b,d):
        return torch.cdist(a,b,compute_mode='donot_use_mm_for_euclid_dist').T if d is None else d
    def gradients(a,b,d):
        with torch.enable_grad():
            x=a.detach().requires_grad_()
            loss=shared_loss(x,b,match(x.detach(),b,d))
            return torch.autograd.grad(loss,x)[0]
    for a,b,d in steps:
        full=match(a,b,None)
        changed=sum(int((full.argmin(j)!=d.argmin(j)).sum()) for j in (0,1))
        with torch.enable_grad():
            v=a.new_tensor([1,0,0,0,1,0],requires_grad=True)
            x=a@rigid.rotation6(v)
            diff=gradients(a,b,d)-gradients(a,b,None)
            g=torch.autograd.grad(x,v,diff)[0]
        stats.append((changed,float(diff.abs().max()),float(g.abs().max())))
    times=[[],[]]
    rng=np.random.default_rng(20261230)
    for rep in range(8):
        for j in rng.permutation(2):
            _,sec,_=measure_time(y,lambda:[gradients(a,b,d if j else None) for a,b,d in steps])
            if rep:
                times[j].append(sec*1000.)
    return dict(index_changes=int(sum(s[0] for s in stats)),max_gradient=max(s[1] for s in stats),
                local6_gradient=max(s[2] for s in stats),full_ms=times[0],reused_ms=times[1])


def prepare(plan,env,cf,folder,guard):
    profiles=[]
    for ds in plan['datasets']:
        panel,_,stride=w.inputs(folder,ds,False)
        i=np.flatnonzero(np.isin(panel['ids'],w.CHECK[ds]['half_missing']))[0]
        for kind in ('original','rotation','lidar','upsampling'):
            guard()
            raw=panel[kind][i]
            key=int(panel['ids'][i]+stride*w.KINDS.index(kind))
            args=rot.x.read_input(raw[w.spatial(raw)[0]],0,kind,key,env[1],'cuda')
            steps=[]
            shared(env[0],*args,diagnostics=steps)
            assert len(steps)==8
            profiles.append(dict(ds=ds,kind=kind,key=key,n=args[0].shape[1],extra_calls=9,
                                 **profile(args[0],steps)))
            del steps
        panel.close()
    return dict(config=dict(profiles=profiles,margin=.015,angle_limit=30,trial=15))


@torch.no_grad()
def measure(env,cf,ds,kind,raw,key,guard,plan,context,device='cuda'):
    keep=w.spatial(raw)[0]
    args=rot.x.read_input(raw[keep],0,kind,key,env[1],device)
    values={}
    def forward():
        out,matrix,count=run(env[0],*args,arm)
        return out,matrix,count,classify(env,ds,out)
    for arm in ARMS:
        guard()
        (out,r,count,logits),sec,peak=measure_time(args[0],forward)
        values[arm]=(out,r,count,logits,sec,peak)
    out,matrix,count,logits,sec,peak=zip(*values.values())
    selected='incremental' if values['hybrid'][2]==8 else 'surface'
    def compare(a,b):
        left,right=values[a],values[b]
        return [float((left[k]-right[k]).abs().max()) for k in (0,1)]+[float(np.max(np.abs(left[3]-right[3])))]
    error=np.asarray([compare('hybrid',selected),compare('shared','incremental')])
    assert np.isfinite(error).all() and not error[0].any()
    return dict(logits=np.stack(logits),seconds=sec,peak_mib=peak,calls=[9]*len(ARMS),counts=count,
                matrices=torch.stack(matrix).cpu().numpy(),comparison=error,extra=dict(keep=keep))
