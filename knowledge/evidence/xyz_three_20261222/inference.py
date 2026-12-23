"""Shared geometry per object. Each classifier has its own gate and independent timed replay."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import torch
from scripts import eval_multibackbone_source as clf
from scripts.cloudfixer_surface_four_runtime import host_rng
from knowledge.evidence.scan_preserve_20261220 import latency
from knowledge.evidence.scan_preserve_20261220.run import protocol
from knowledge.evidence.scan_mean_20261220 import paths, study as s
import protocol as p


def fps(x,n):
    from pointnet2_ops import pointnet2_utils as ops
    ix=ops.furthest_point_sample(x.contiguous(),n)
    return ops.gather_operation(x.transpose(1,2).contiguous(),ix).transpose(1,2).contiguous()


@contextmanager
def author(work):
    cmd=['conda','run','--no-capture-output','-n','cf_point2vec','python','-B','-u',str(work/'author.py')]
    with subprocess.Popen(cmd,env=dict(os.environ,PYTHONPATH=str(work/'source')),stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as child:
        def receive():
            line=child.stdout.readline()
            if not line:
                raise RuntimeError('Author classifier stopped')
            return json.loads(line)
        def ask(key='guard',q=None,seeds=()):
            n=0 if q is None else q.shape[1]
            child.stdin.write(json.dumps([key,n,seeds]).encode()+b'\n')
            if q is not None:
                assert q.dtype==torch.float32 and q.shape==(len(seeds),n,3)
                child.stdin.write(q.cpu().numpy().tobytes())
            child.stdin.flush()
            return receive()
        try:
            yield ask,receive()
        finally:
            child.stdin.close()
            if child.wait()!=0:
                raise RuntimeError('Author environment failed')


@contextmanager
def load(work,plan):
    with protocol(), paths.stable_ops(), torch.no_grad():
        core=s.e.run
        core.initialize(plan['boot'],plan['cutoff'],None)
        xyz,heads=core.DATA[:2]
        assets=paths.p.prepare(xyz)
        assert s.HEADS[2]=='pointnext' and list(s.KINDS)==list(p.KINDS)
        root=Path('/content/xyz_three_assets')
        spec=json.loads((root/'manifest.json').read_bytes())
        cfgs=[
            dict(backbone='pointmae',dataset='scanobjectnn_c',num_classes=15,
                 pointmae_checkpoint='checkpoints/scanobject_jt.pth',pointmae_config='source_snapshot/cfgs/tta_scanobj.yaml'),
            dict(backbone='pointnext',dataset='modelnet40_c',num_classes=40,
                 checkpoint='checkpoints/pointnext_modelnet40.pth',pointnext_width=64)]
        spec['files'].update({name:{} for name in ('checkpoints/pointnext_modelnet40.pth','pointnext_modelnet_cfg.yaml')})
        for cfg in cfgs:cfg.update(input_layout='bnc',asset_root=str(root))
        models=[clf.load_classifier(cfg,spec) for cfg in cfgs]
        with author(work) as (ask,remote):
            def guard():
                core.guard(plan['boot'],plan['cutoff'])
                assert paths.p.states(assets,heads)==plan['states']
                assert [clf.state_hash(m) for m in models]==plan['frozen']['local_states']
                assert ask()['states']==remote['states']==plan['frozen']['author_states']
                free,total=torch.cuda.mem_get_info()
                assert free>.2*total,'insufficient memory headroom'
            guard()
            info=dict(backend=core.ENVIRONMENT,states=plan['states'],classifiers=cfgs,author=remote,
                      memory=torch.cuda.mem_get_info(),scan_pointnext='GSDTTA author BNC')
            print('THREE_HEADS_VERIFIED',info['memory'],flush=True)
            yield SimpleNamespace(assets=assets,scan_next=heads[2],models=models,cfgs=cfgs,
                                  unit=xyz[2]['scale_to_unit_cube_torch'],ask=ask,guard=guard,info=info)
            guard()


def example(env,ds,k,raw,y,key,timed):
    n,c=raw.shape[1],p.SETS[ds][1]
    draws=torch.randint(2**31,(501,),generator=torch.Generator().manual_seed(key))
    seeds=[int(draws[i]) for i in (20,10,0)]
    def read(h,views):
        q=latency.align(views,n,env.unit)
        use=seeds[-len(q):]
        if h==2 or (ds=='modelnet' and h==1):
            out=np.asarray(env.ask(ds+str(h),q,use),dtype=np.float32)
        else:
            rows=[]
            with host_rng(),torch.random.fork_rng(devices=[0]):
                for seed,x in zip(use,q.split(1)):
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if ds=='scan' and h==0:
                        rows.append(env.scan_next(x.contiguous()))
                    else:
                        i=int(ds=='modelnet')
                        pos,features=clf.preprocess(x.contiguous(),env.cfgs[i],fps)
                        rows.append(env.models[i](pos,features=features))
            out=torch.cat(rows).cpu().numpy()
        assert out.shape==(len(q),c) and out.dtype==np.float32 and np.isfinite(out).all()
        return out

    def zero():
        return paths.p.xyz_path(env.assets[0],raw,y,k,0,key)
    def aligned():
        return torch.from_numpy(raw).cuda()
    def lion():
        return latency.lion_g(env.assets,raw,key)
    def standalone(h,j):
        views,_=zero()
        if j==0:
            return p.pm(read(h,views)),False
        last=read(h,views[-1:]).argmax()
        src=read(h,aligned()).argmax()
        if src==last:
            return last,False
        return (src if p.pm(read(h,lion()))==src else last),True

    a=np.zeros((3,len(p.VIEWS),c),np.float32)
    z,pose=zero()
    for h in range(3):
        a[h,0]=read(h,aligned())[0]
        a[h,1:4]=read(h,z)
        a[h,4]=read(h,z[-1:])[0]
    need=a[:,0].argmax(-1)!=a[:,4].argmax(-1)
    if need.any():
        g=lion()
        for h in np.flatnonzero(need):
            a[h,5:]=read(int(h),g)
    pred,call=p.decisions(a)
    row=dict(logits=a,call=call,pred=pred,poses=pose)
    if timed:
        ms=np.empty((3,2))
        separate=np.empty((3,2),int)
        calls=np.zeros(3,bool)
        for slot in np.random.default_rng(p.SEED+key).permutation(6):
            h,j=divmod(int(slot),2)
            torch.cuda.synchronize()
            t=time.perf_counter()
            one,called=standalone(h,j)
            torch.cuda.synchronize()
            ms[h,j]=(time.perf_counter()-t)*1000
            separate[h,j]=one
            calls[h]|=called
        row.update(ms=ms,standalone=separate,standalone_calls=calls)
    return row


def compute(env,ds,k,data,labels,ix,config,guard):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    keys=ix+p.KINDS.index(k)*p.SETS[ds][0]
    timed=np.isin(ix,p.selection(ds))
    rows=[]
    for i,key,t in zip(ix,keys,timed):
        guard()
        rows.append(example(env,ds,k,data[i:i+1],labels[i:i+1],int(key),t))
    torch.cuda.synchronize()
    result=dict(dataset=ds,kind=k,ids=ix,labels=labels[ix],keys=keys,timed=timed,config=config,
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    for key in ('logits','call','pred','poses'):
        result[key]=np.stack([r[key] for r in rows])
    for key,shape,dtype in [('ms',(0,3,2),float),('standalone',(0,3,2),int),('standalone_calls',(0,3),bool)]:
        result[key]=np.stack([r[key] for r in rows if key in r]) if timed.any() else np.empty(shape,dtype=dtype)
    return result
