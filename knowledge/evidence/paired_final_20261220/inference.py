"""One physical object at a time. An independent timed path never uses cached views."""
from contextlib import contextmanager
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from protocol import SETS, HEADS, METHODS, VIEWS, SEED, KINDS, selection, decisions
from scripts import eval_multibackbone_source as classifier
from scripts.cloudfixer_surface_four_runtime import repair_curvenet, shared_trajectory
from knowledge.evidence.scan_preserve_20261220 import control, latency
from knowledge.evidence.scan_preserve_20261220.run import protocol
from knowledge.evidence.scan_mean_20261220 import paths, study as s


def fps(points,count):
    from pointnet2_ops import pointnet2_utils as ops
    idx=ops.furthest_point_sample(points.contiguous(),count)
    return ops.gather_operation(points.transpose(1,2).contiguous(),idx).transpose(1,2).contiguous()


@contextmanager
def load(work,plan):
    with protocol(), paths.stable_ops(), torch.no_grad():
        core=s.e.run
        core.initialize(plan['boot'],plan['cutoff'],None)
        xyz,heads=core.DATA[:2]
        assets=paths.p.prepare(xyz)
        assert paths.p.states(assets,heads)==plan['states'] and list(s.KINDS)==list(KINDS)
        cf=(control.pilot.cloudfixer(),torch.nn.DataParallel(xyz[0]),SimpleNamespace(**control.pilot.CF_OPTIONS))
        folder=work/'modelnet'
        dg=json.loads((folder/'confirm_dgcnn.json').read_bytes())
        curve=json.loads((work/'assets.json').read_bytes())['curve']
        mn,cfgs=[],[]
        for name,man in zip(HEADS,(dg,curve)):
            cfg=dict(man['config'],asset_root=str(folder))
            assert cfg['backbone']==name and cfg['num_classes']==40
            model=classifier.load_classifier(cfg,man)
            assert classifier.state_hash(model)==man['state']
            mn.append(model)
            cfgs.append(cfg)
        # Distinct non-collinear points avoid ties in nearest-neighbour operations.
        probe=torch.randn((4,1024,3),device='cuda',generator=torch.Generator(device='cuda').manual_seed(SEED))
        ref=mn[1](probe)
        manifest={'files':{k:dict(sha256=h,bytes=(folder/k).stat().st_size) for k,h in curve['files'].items()}}
        _,changes=repair_curvenet(mn[1],folder,manifest)
        torch.testing.assert_close(mn[1](probe),ref,atol=0,rtol=0)
        assert mn[1](probe[:1]).shape==(1,40)
        assert s.HEADS[:2]==('curvenet','dgcnn')
        with latency.singleton_curve(heads[0],probe.transpose(1,2).contiguous()):
            def guard():
                core.guard(plan['boot'],plan['cutoff'])
                free,total=torch.cuda.mem_get_info()
                assert free>.2*total, 'insufficient memory headroom'
                assert paths.p.states(assets,heads)==plan['states']
                assert [classifier.state_hash(m) for m in mn]==[dg['state'],curve['state']]
            guard()
            info=dict(backend=core.ENVIRONMENT,curvenet=changes,cf=control.pilot.CF_OPTIONS,
                      policy=control.pilot.POLICY,modelnet=cfgs,states=plan['states'],memory=torch.cuda.mem_get_info())
            yield SimpleNamespace(assets=assets,cf=cf,scan=(heads[1],heads[0]),mn=mn,cfgs=cfgs,
                                  guard=guard,info=info,unit=xyz[2]['scale_to_unit_cube_torch'])


def noisy(xyz,raw,y,k,key):
    prior,reader,ops=xyz
    item=SimpleNamespace(pc_list=raw,label_list=y,corruption=k,rotate=True,
                         jitter=False,random_rotation=False,subsample=2048)
    np.random.seed(key)
    points,label,mask,indices=reader(item,0)
    assert label==y[0]
    x=torch.as_tensor(points,dtype=torch.float32,device='cuda')[None]
    valid=torch.as_tensor(mask,device='cuda').reshape(1,-1).bool()
    idx=torch.as_tensor(indices,device='cuda').reshape(1,-1)
    views,_,poses=shared_trajectory(prior,[(key,x,valid,idx)])
    # Same inverse frame and reference batch layout as the frozen zero-start implementation.
    q=ops['scale_to_unit_cube_torch'](torch.cat([views[0],views[0,:1].expand(37,-1,-1)]))
    return ops['rotate_shape_tensor'](q,'x',np.pi/2)[:3], poses[0]['reason']=='accepted'


def example(env,ds,k,raw,y,key,timed):
    from pc_utils import scale_to_unit_sphere_torch
    xyz=env.assets[0]
    n=raw.shape[1]
    c=SETS[ds][1]
    def read(h,q,native=False):
        if not native:
            q=latency.align(q,n,env.unit)
        if ds=='scan':
            if h==1:
                q=env.unit(q)
            out=env.scan[h](q.transpose(1,2).contiguous())
        else:
            pos,features=classifier.preprocess(q.contiguous(),env.cfgs[h],fps)
            out=env.mn[h](pos,features=features)
        v=out.cpu().numpy()
        assert v.shape==(len(q),c) and np.isfinite(v).all()
        return v
    def source():
        x=torch.from_numpy(raw)
        return scale_to_unit_sphere_torch(x).cuda() if ds=='scan' else env.unit(x.cuda())
    def aligned():
        return torch.from_numpy(raw).cuda()
    def cf():
        return latency.cloudfixer(xyz,env.cf,raw,y,k,0,key)
    def zero():
        return paths.p.xyz_path(xyz,raw,y,k,0,key)
    def lion():
        return latency.lion_g(env.assets,raw,key)
    def pm(logits):
        return int(s.g.probabilities(logits).mean(0).argmax())
    def standalone(h,m):
        if m=='source':
            return pm(read(h,source(),True)),False
        if m=='CF30':
            return pm(read(h,cf(),True)),False
        if m=='D':
            return pm(read(h,noisy(xyz,raw,y,k,key)[0])),False
        views,_=zero()
        if m=='XYZ_PM':
            return pm(read(h,views)),False
        last=pm(read(h,views[-1:]))
        if m=='XYZ_t0':
            return last,False
        assert m=='conditional'
        src=pm(read(h,aligned()))
        if src==last:
            return last,False
        return (src if src==pm(read(h,lion())) else last),True

    scores=np.zeros((2,len(VIEWS),c),np.float32)
    obs,a,f=source(),aligned(),cf()
    d,p1=noisy(xyz,raw,y,k,key)
    z,p2=zero()
    for h in range(2):
        scores[h,0]=read(h,obs,True)[0]
        scores[h,1]=read(h,a)[0]
        scores[h,2]=read(h,f,True)[0]
        scores[h,3:6]=read(h,d)
        scores[h,6:9]=read(h,z)
        scores[h,9]=read(h,z[-1:])[0]
    need=scores[:,1].argmax(-1)!=scores[:,9].argmax(-1)
    if need.any():
        g=lion()
        for h in np.flatnonzero(need):
            scores[h,10:13]=read(h,g)
    pred,call=decisions(scores)
    row=dict(logits=scores,call=call,pred=pred,poses=np.array([p1,p2],bool))
    if timed:
        ms=np.empty((2,6))
        separate=np.empty((2,6),int)
        calls=np.zeros(2,bool)
        for slot in np.random.default_rng(SEED+key).permutation(12):
            h,m=divmod(int(slot),6)
            torch.cuda.synchronize()
            t=time.perf_counter()
            pred,called=standalone(h,METHODS[m])
            torch.cuda.synchronize()
            ms[h,m]=(time.perf_counter()-t)*1000
            separate[h,m]=pred
            calls[h]|=called
        row.update(ms=ms,standalone=separate,standalone_calls=calls)
    return row


def compute(env,ds,k,data,labels,ix,config,guard):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    keys=ix+KINDS.index(k)*SETS[ds][0]
    timed=np.isin(ix,selection(ds))
    rows=[]
    for i,key,t in zip(ix,keys,timed):
        guard()
        rows.append(example(env,ds,k,data[i:i+1],labels[i:i+1],int(key),t))
    torch.cuda.synchronize()
    result=dict(dataset=ds,kind=k,ids=ix,labels=labels[ix],keys=keys,timed=timed,config=config,
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    for key in ('logits','call','pred','poses'):
        result[key]=np.stack([r[key] for r in rows])
    for key,shape,dtype in [('ms',(0,2,6),float),('standalone',(0,2,6),int),('standalone_calls',(0,2),bool)]:
        result[key]=np.stack([r[key] for r in rows if key in r]) if timed.any() else np.empty(shape,dtype=dtype)
    return result
