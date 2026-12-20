"""Training-only, paired first-step displacement control for ScanObjectNN."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from cloudfixer_rotation import deduplicated_mask
from knowledge.evidence.scan_pca_20261219 import panel as p, run

v, g = p.v, p.g
EXTRA = tuple(v.metadata('completion')['conditions'][1:6])
KINDS = {'pilot': tuple(v.metadata('pilot')['conditions']) + EXTRA, 'repeat': p.KINDS}
VIEWS = ('source','pre80','post80','limited80','zero_20','zero_10','zero_0','limit_20','limit_10','limit_0')
METRICS = ('valid','clipped','points','radius_mean','original_rms','limited_rms')
IDS = {name:np.asarray(v.metadata(name)['ids']) for name in KINDS}


def schedule(conditions=KINDS):
    for name,kinds in conditions.items():
        for k in kinds:
            for i in range(0,len(IDS[name]),32):
                yield name,k,slice(i,min(i+32,len(IDS[name]))),f'{name}_{k}_{i:02}.npz'


def inputs(root, repeat_extra=()):
    panels = {}
    for name in ('pilot','completion','repeat'):
        m = v.metadata(name)
        path = root/(name+'.zip')
        if g.report.file_sha(path)!=m['archive'] or m['train']!=p.META['train'] or m['severity']!=5:
            raise ValueError('Wrong training panel')
        with ZipFile(path) as z:
            def read(k):
                data = z.read(k+'.npy')
                if g.sha(data)!=m['payloads'][k+'.npy']:
                    raise ValueError('Payload mismatch')
                return np.load(io.BytesIO(data),allow_pickle=False)
            y = read('labels')
            np.testing.assert_array_equal(read('ids'), m['ids'])
            np.testing.assert_array_equal(np.bincount(y), [len(y)//15]*15)
            if name=='completion':
                np.testing.assert_array_equal(y,panels['pilot'][0])
                panels['pilot'][1].update({k:read(k) for k in EXTRA})
            else:
                panels[name] = (y,{k:read(k) for k in m['conditions']
                                   if k in KINDS[name] or (name=='repeat' and k in repeat_extra)})
    if set(IDS['pilot']) & set(IDS['repeat']) or len(KINDS['pilot'])!=16:
        raise ValueError('Invalid cohorts')
    return panels


def identity(job, data):
    name,k,take,_ = job
    y,raw = data[name]
    slot = 33+EXTRA.index(k) if k in EXTRA else KINDS['pilot'].index(k)
    return dict(cohort=name,condition=k,ids=IDS[name][take],labels=y[take],
                keys=slot*2309+IDS[name][take],raw_sha=g.sha(raw[k][take].tobytes()))


def radii(x,valid,index):
    if x.ndim!=3 or x.shape[0]!=1 or x.shape[-1]!=3 or valid.shape!=x.shape[:2] or index.shape!=valid.shape:
        raise ValueError('Expected one point cloud with matching mask and indices')
    keep = deduplicated_mask(valid,index)[0]
    anchors = x[:,keep]
    if anchors.shape[1]<2:
        raise ValueError('Too few valid anchors')
    dist = torch.cdist(x,anchors,compute_mode='donot_use_mm_for_euclid_dist')
    dist.masked_fill_((dist==0) | (index.unsqueeze(-1)==index[:,keep].unsqueeze(1)),torch.inf)
    radius = dist.amin(2,keepdim=True)
    if not torch.isfinite(radius).all() or not (radius>0).all():
        raise ValueError('No distinct finite neighbor')
    return radius


def limit(x, result, radius):
    step = result-x
    length = torch.linalg.vector_norm(step,dim=-1,keepdim=True)
    return torch.where(length>radius,x+step*(radius/torch.maximum(length,radius)),result)


@torch.no_grad()
def paths(prior,x,mask,idx):
    radius = radii(x,mask,idx)
    noise = torch.zeros_like(x)
    def sample(restrict):
        trace, hits = [], 0
        pose = v.p.OutputPose(x,mask,idx,v.p.SURFACE_ARM)
        def measure(op,fn,*args,**kwargs):
            nonlocal hits
            result = fn(*args,**kwargs)
            if op=='proximal':
                hits += 1
                if hits==1:
                    return limit(x,result,radius)
            return result
        def observe(t,state,pre,post,alpha,sigma):
            if t==80:
                trace.extend((pre,post))
        def rotate(t,q,ref):
            return pose.update(t,q,ref) if t==50 else None
        frames,meta = v.p.sample(prior,x,mask,noise,observe=observe,output_rotation=rotate,
                                  measure=measure if restrict else None,**v.POLICY)
        if (meta['candidate_indices']!=list(p.LATE) or len(pose.updates)!=1 or len(trace)!=2
                or (restrict and hits!=v.POLICY['steps'])):
            raise ValueError('Unexpected trajectory')
        return trace,frames[0],pose.updates[0]['reason']=='accepted'
    with v.p.deterministic_proximal():
        (pre,post),zero,z = sample(False)
        (other,limited),test,l = sample(True)
    torch.testing.assert_close(pre,other,rtol=0,atol=0)
    torch.testing.assert_close(limit(x,post,radius),limited,rtol=0,atol=0)
    before,after = [torch.linalg.vector_norm(a-x,dim=-1,keepdim=True) for a in (post,limited)]
    if (after>radius+1e-6).any() or (after>before+1e-6).any():
        raise ValueError('Displacement bound violated')
    count = int((before>radius).sum())
    if not count:
        torch.testing.assert_close(zero,test,rtol=0,atol=0)
    stats = [int(mask.sum()),count,x.shape[1],float(radius.mean()),
             float(before.square().mean().sqrt()),float(after.square().mean().sqrt())]
    return torch.cat([pre,post,limited,zero,test]),(z,l),stats


def frame_like_reference(frame, views):
    # CUDA reductions on nine views changed t80 logits on the same A100. Match the old 40.
    count = len(p.views(0))-1
    if len(views)!=len(VIEWS)-1 or count!=40:
        raise ValueError('Unexpected number of normalized views')
    padded = torch.cat([views,views[:1].expand(count-len(views),-1,-1)])
    return frame(padded)[:len(views)]


def item(assets,raw,y,k,j,key,device='cuda'):
    prior,reader,ops = assets
    ds = v.SimpleNamespace(pc_list=raw,label_list=y,corruption=k,rotate=True,
                           jitter=False,random_rotation=False,subsample=2048)
    np.random.seed(int(key))
    points,label,mask,index = reader(ds,j)
    if label!=y[j]:
        raise ValueError('Misaligned label')
    torch.manual_seed(int(key))
    x = torch.as_tensor(points,dtype=torch.float32,device=device)[None]
    mask = torch.as_tensor(mask,device=device).reshape(1,-1).bool()
    idx = torch.as_tensor(index,device=device).reshape(1,-1)
    def frame(a):
        return ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](a),'x',np.pi/2)
    src = ops['scale_to_unit_cube_torch'](torch.as_tensor(raw[j],device=device)[None])
    torch.testing.assert_close(frame(x),src,rtol=3e-5,atol=3e-5)
    frames,accepted,metrics = paths(prior,x,mask,idx)
    return frame_like_reference(frame,frames).cpu().numpy(),accepted,metrics


def decisions(scores):
    out = dict(zip(VIEWS,scores.argmax(-1)))
    for a in ('zero','limit'):
        start = VIEWS.index(a+'_20')
        out[a] = g.probabilities(scores[start:start+3]).mean(0).argmax(-1)
    return out


def validate(row):
    n = len(row['ids'])
    logits,metrics,flags = row['logits'],row['metrics'],row['accepted']
    if (n not in (24,28,32) or logits.shape!=(3,len(VIEWS),n,15) or logits.dtype!=np.float32
            or metrics.shape!=(n,len(METRICS)) or flags.shape!=(n,2) or flags.dtype!=np.bool_
            or not np.isfinite(logits).all() or not np.isfinite(metrics).all()
            or (metrics<0).any() or (metrics[:,0]<2).any() or (metrics[:,:2]>metrics[:,2:3]).any()
            or (metrics[:,3]<=0).any() or (metrics[:,5]>metrics[:,4]+1e-6).any()
            or not all(0<row[k]<np.inf for k in ('seconds','peak_mib'))):
        raise ValueError('Invalid paired block')


def config(rid,digest,boot):
    return dict(run_id=rid,boot=boot,package=digest,states=p.REF['state_sha256'],heads=v.HEADS,
        dataset='ScanObjectNN_OBJ_BG_train',train=p.META['train'],severity=5,original_severity=0,
        conditions=KINDS,ids={k:x.tolist() for k,x in IDS.items()},geometry_batch=1,batch=32,
        data={n:v.metadata(n)['archive'] for n in ('pilot','completion','repeat')},
        starts='zero once',seed=0,policy=v.POLICY,pose_at=50,surface=v.p.SURFACE_ARM,angle_limits=[5,30],
        normalization_views=40,rule='cap first post-SCD displacement at nearest different valid input neighbor distance',
        views=VIEWS,metrics=METRICS,acceptance=['zero','limit'])
