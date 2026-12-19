"""Test spatial allocation at fixed total first-step displacement, training rows only."""
import numpy as np
import torch
from knowledge.evidence.scan_guard_20261220 import guard as a

K = 16
ARMS = ('zero','limit','local','uniform')
VIEWS = (*a.VIEWS, 'local80','uniform80', *(f'{arm}_{t}' for arm in ARMS[2:] for t in a.p.LATE))
METRICS = (*a.METRICS,'weight_mean','weight_sd','uniform_weight','local_length',
           'uniform_length','mean_reallocated','local_rms','uniform_rms')


def weights(x,valid,index):
    anchors = a.deduplicated_mask(valid,index)[0]
    ref = x[:,anchors]
    d = torch.cdist(x,ref,compute_mode='donot_use_mm_for_euclid_dist')
    d.masked_fill_((d==0) | (index.unsqueeze(-1)==index[:,anchors].unsqueeze(1)),torch.inf)
    if (d.isfinite().sum(-1)<K).any():
        raise ValueError('Not enough distinct neighbors')
    # Stable ties follow the input order. Use double precision for small planar eigenvalues.
    idx = d[0].argsort(stable=True)[:,:K]
    patch = torch.cat([x[0,:,None],ref[0,idx]],dim=1).double()
    centered = patch-patch.mean(1,keepdim=True)
    cov = centered.transpose(1,2) @ centered
    eig = torch.linalg.eigvalsh(cov.cpu())
    trace = eig.sum(-1)
    if not (torch.isfinite(eig).all() and (trace>0).all()):
        raise ValueError('Degenerate neighborhood')
    return (3*eig[:,0]/trace).clamp(0,1).to(x).view(1,-1,1)


def interventions(x,post,bounded,w):
    if (x.shape!=post.shape or x.shape!=bounded.shape or x.shape[0]!=1 or
            w.shape!=(*x.shape[:2],1) or not ((w>=0)&(w<=1)).all()):
        raise ValueError('Invalid displacement field')
    excess = (post-bounded).double().norm(dim=-1,keepdim=True)
    total = excess.sum()
    coefficient = ((excess*w).sum()/total).to(x) if total>0 else w.new_zeros(())
    local,uniform = [torch.lerp(bounded,post,q) for q in (w,coefficient)]
    lengths = [(q-x).double().norm(dim=-1) for q in (local,uniform)]
    torch.testing.assert_close(lengths[0].sum(),lengths[1].sum(),rtol=2e-6,atol=2e-5)
    return (local,uniform),[float(v) for v in (w.mean(),w.std(unbiased=False),coefficient,
        *(r.sum() for r in lengths),(lengths[0]-lengths[1]).abs().mean(),
        *(r.square().mean().sqrt() for r in lengths))]


@torch.no_grad()
def paths(prior,x,mask,index):
    shared,flags,base = a.paths(prior,x,mask,index)
    candidates,metrics = interventions(x,shared[1:2],shared[2:3],weights(x,mask,index))
    late = []
    for candidate in candidates:
        pose = a.v.p.OutputPose(x,mask,index,a.v.p.SURFACE_ARM)
        calls = 0
        def measure(op,fn,*args,**kwargs):
            nonlocal calls
            result = fn(*args,**kwargs)
            if op=='proximal':
                calls += 1
                if calls==1:
                    torch.testing.assert_close(result,shared[1:2],rtol=0,atol=0)
                    return candidate
            return result
        def turn(t,q,ref):
            return pose.update(t,q,ref) if t==50 else None
        with a.v.p.deterministic_proximal():
            frames,meta = a.v.p.sample(prior,x,mask,torch.zeros_like(x),measure=measure,
                                      output_rotation=turn,**a.v.POLICY)
        if calls!=a.v.POLICY['steps'] or meta['candidate_indices']!=list(a.p.LATE) or len(pose.updates)!=1:
            raise ValueError('Different trajectory')
        flags += (pose.updates[0]['reason']=='accepted',)
        late.append(frames[0])
    return torch.cat([shared,*candidates,*late]),flags,base+metrics


def item(assets,raw,y,k,j,key,device='cuda'):
    prior,reader,ops = assets
    ds = a.v.SimpleNamespace(pc_list=raw,label_list=y,corruption=k,rotate=True,
                             jitter=False,random_rotation=False,subsample=2048)
    np.random.seed(int(key))
    points,label,mask,index = reader(ds,j)
    if label!=y[j]:
        raise ValueError('Misaligned label')
    torch.manual_seed(int(key))
    x = torch.as_tensor(points,dtype=torch.float32,device=device)[None]
    mask = torch.as_tensor(mask,device=device).reshape(1,-1).bool()
    idx = torch.as_tensor(index,device=device).reshape(1,-1)
    def frame(q):
        return ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](q),'x',np.pi/2)
    src = ops['scale_to_unit_cube_torch'](torch.as_tensor(raw[j],device=device)[None])
    torch.testing.assert_close(frame(x),src,rtol=3e-5,atol=3e-5)
    frames,flags,metrics = paths(prior,x,mask,idx)
    n = len(VIEWS)-1
    if len(frames)!=n or len(a.p.views(0))!=41:
        raise ValueError('Normalization shape changed')
    padded = torch.cat([frames,frames[:1].expand(40-n,-1,-1)])
    return frame(padded)[:n].cpu().numpy(),flags,metrics


def config(rid,digest,boot):
    cfg = a.config(rid,digest,boot)
    cfg.update(rule='local covariance vs matched total displacement',neighbors=K,
               weight='3*smallest_eigenvalue/trace',views=VIEWS,metrics=METRICS,acceptance=ARMS)
    return cfg


def validate(row):
    n = len(row['ids'])
    logits,m,flags = row['logits'],row['metrics'],row['accepted']
    if (logits.shape!=(3,len(VIEWS),n,15) or m.shape!=(n,len(METRICS)) or flags.shape!=(n,4)
            or not np.isfinite(logits).all() or not np.isfinite(m).all() or (m<0).any()
            or (m[:,6:9]>1).any() or not np.allclose(m[:,9],m[:,10],rtol=2e-6,atol=2e-5)
            or (m[:,12:14]>m[:,4:5]+1e-6).any() or (m[:,12:14]<m[:,5:6]-1e-6).any()):
        raise ValueError('Invalid local control block')
    a.validate(dict(row,logits=logits[:,:len(a.VIEWS)],metrics=m[:,:6],accepted=flags[:,:2]))


DIR = 'scan_adapt_20261220'
states = a.run.states


def prepare(xyz):
    return xyz


def compare(row,reference):
    np.testing.assert_array_equal(row['logits'][:,:len(a.VIEWS)],reference['logits'])
    np.testing.assert_array_equal(row['accepted'][:,:2],reference['accepted'])
    np.testing.assert_array_equal(row['metrics'][:,:6],reference['metrics'])
