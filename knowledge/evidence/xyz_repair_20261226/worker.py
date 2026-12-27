"""Training-only interventions. Never inspect a true class to choose a path."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_transfer_20261226 import worker as transfer
from knowledge.evidence.xyz_transfer_20261226.camera import ROT
from . import tables as t
from .rules import ARMS,RULE,spatial,component_keep,mean_logprob

old,x,sh=transfer.old,transfer.x,transfer.shape
GAIN=dict(half=.5,double=2.)


def scale_pairs(arm):
    def scale(i,f,r,kf,kr):
        if arm=='obs_only':return f,r,torch.zeros_like(kf),kr
        return f,r,kf*GAIN[arm],kr*GAIN[arm]
    return scale if arm in (*GAIN,'obs_only') else None


@torch.no_grad()
def one(ds,env,raw,k,key,cache=None,only_f=False):
    is_shape=ds=='shapenet'
    if is_shape:
        from utils_mate.misc import fps
        unit=env.ops.scale_to_unit_cube_torch
        prior=env.prior
        rotate=env.ops.rotate_shape_tensor
        device=env.device
    else:
        prior=env[0]
        unit=env[2]['scale_to_unit_cube_torch']
        rotate=env[2]['rotate_shape_tensor']
        device='cuda'
    def prepare(points):
        if not is_shape:return x.read_input(points,0,k,key,env[1],device)
        np.random.seed(key)
        return tuple(torch.as_tensor(a,device=device)[None] for a in sh.prepare(points,k,env.ops))
    def read(points):
        if is_shape:
            aligned=unit(fps(unit(points).contiguous(),points.shape[1]))
            z=env.head(fps(aligned.contiguous(),1024)).cpu().numpy()
        else:
            z=x.classify(env,ds,x.aligned(env,ds,points))
        assert z.shape==(1,t.r.DIMS[ds]) and np.isfinite(z).all()
        return z[0]
    def frame(points):
        return rotate(unit(points),'x',np.pi/2)
    def predict(arm,prepared):
        p,mask,idx=prepared
        cfg=dict(sh.POLICY)
        prox=arm.startswith('prox')
        if arm in ('trim80','prox_trim80'):cfg['retained']=.80
        if arm=='prox_half':cfg['tau']=.05
        if arm=='off':cfg['tau']=0.
        pose=x.OutputPose(p,mask,idx,x.SURFACE_ARM)
        change=nullcontext() if prox else patch.object(x.diffusion,'proximal_chamfer',x.gradient)
        with sh.deterministic_proximal(),change:
            cloud,meta=sh.sample(prior,p,mask,torch.zeros_like(p),output_rotation=pose.update,
                                 pair_transform=scale_pairs(arm),**cfg)
        assert len(pose.updates)==1 and meta['denoiser_calls']==9 and meta['candidate_indices']==[20,10,0]
        if prox or only_f=='grad_trace':
            if is_shape:
                views=[frame(v) for v in cloud[0].split(1)]
            else:
                views=frame(torch.cat((cloud[0],cloud[0,:1].expand(37,-1,-1))))[:3].split(1)
            logits=np.stack([read(v) for v in views])
            if only_f in ('trace','grad_trace'):return logits
            if arm=='prox' and not only_f and prepared is base:
                assert 'prox_probes' not in diag
                diag['prox_probes']=logits
            return mean_logprob(logits)
        if is_shape:return read(frame(cloud[0,2:3]))
        # Match the registered DGCNN frame computation before the single B1 read.
        return read(frame(torch.cat((cloud[0],cloud[0,:1].expand(37,-1,-1))))[2:3])
    def cloudfixer():
        p,mask,idx=base
        torch.manual_seed(key)
        opts=SimpleNamespace(**dict(sh.CF_OPTIONS,n_update=30))
        function,wrapped=(env.cf,env.wrapped) if is_shape else cache
        with torch.enable_grad():
            cf=function(opts,wrapped,p,mask[...,None].float(),idx).detach()
        assert torch.isfinite(cf).all()
        return read(frame(cf))
    if only_f=='aligned':
        assert is_shape
        return read(torch.as_tensor(raw,device=device)[None])
    base=prepare(raw)
    if only_f=='equal':
        assert not is_shape and cache is not None
        orig=torch.as_tensor(raw,device=device)[None]
        torch.testing.assert_close(frame(base[0]),unit(orig),atol=3e-5,rtol=3e-5)
        return np.stack([read(orig),cloudfixer()])
    if only_f=='cf':return cloudfixer()
    if only_f:return predict('prox' if only_f in ('prox','trace') else 'F',base)
    keep,partial,diag=spatial(raw)
    if is_shape:
        assert cache is None
        p,mask,idx=base
        orig=torch.as_tensor(raw,device=device)[None]
        torch.testing.assert_close(frame(p),unit(orig),atol=3e-5,rtol=3e-5)
        aligned=read(orig)
        z=dict(aligned=aligned,CF30=cloudfixer(),F=predict('F',base))
    else:
        assert cache is not None and len(cache)==3
        z=dict(zip(ARMS[:3],cache))
    for arm in ('off','half','double','trim80','obs_only','prox','prox_half','prox_trim80'):
        z[arm]=predict(arm,base)
    z['prox_t0']=diag['prox_probes'][-1]
    diag['graph_removed']=0
    z['graph']=z['F']
    z['prox_graph']=z['prox_filtered']=z['prox_random']=z['prox']
    if keep.all():
        z['filtered']=z['random_drop']=z['F']
    else:
        cleaned=prepare(raw[keep])
        z['filtered']=predict('F',cleaned)
        z['prox_filtered']=predict('prox_filtered',cleaned)
        subset=np.sort(np.random.default_rng([20261231,key]).choice(len(raw),int(keep.sum()),replace=False))
        random=prepare(raw[subset])
        z['random_drop']=predict('F',random)
        z['prox_random']=predict('prox_random',random)
        keep2=component_keep(raw)
        diag['graph_removed']=int((~keep2).sum())
        if np.array_equal(keep2,keep):
            z['graph'],z['prox_graph']=z['filtered'],z['prox_filtered']
        elif not keep2.all():
            graph=prepare(raw[keep2])
            z['graph']=predict('F',graph)
            z['prox_graph']=predict('prox_graph',graph)
    inv=prepare(raw@ROT.T.astype('float32'))
    z['inverse']=predict('F',inv)
    z['prox_extra']=predict('prox_extra',inv) if partial else z['prox_filtered']
    diag.update(removed=int((~keep).sum()),partial=partial,length=len(raw))
    np.testing.assert_array_equal(z['prox'],mean_logprob(diag['prox_probes']))
    np.testing.assert_array_equal(z['prox_t0'],diag['prox_probes'][-1])
    return np.stack([z[m] for m in ARMS]),diag


def cache_for(parent,ds,k,idx,ids,y):
    assert parent['datasets']==['modelnet','scan']
    path=Path('/content')/('work_'+parent['rid'])/parent['rid']/ds/(k+'.npz')
    assert old.digest(path)==parent['domains'][ds]['sha'][path.name]
    with np.load(path) as b:
        t.r.validate(ds,k,b,b['ids'],b['labels'])
        np.testing.assert_array_equal(b['ids'][idx],ids)
        np.testing.assert_array_equal(b['labels'][idx],y)
        return b['logits'][idx][:,[t.r.methods(ds).index(m) for m in ARMS[:3]]]


def run(a):
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    def guard():
        assert time.time()<a.cutoff and Path('/content/drive').is_mount()
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==a.boot
    guard()
    assert __debug__ and torch.cuda.device_count()==1 and torch.version.cuda=='12.1'
    info=dict(boot=a.boot,python=sys.version,system=platform.platform(),torch=str(torch.__version__),
              cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),argv=sys.argv,
              backend=apply_backend_policy('controlled'),numpy=np.__version__)
    assert info['gpu']=='Tesla T4'
    np.random.seed(0)
    torch.manual_seed(0)
    spec=json.loads(Path('repair.json').read_text())
    assert spec['datasets']==a.datasets and spec['inputs']==a.inputs
    shape=a.datasets==['shapenet']
    if shape:
        root=Path('/content/shapenet_c')
        if not spec.get('check'):
            assert old.digest(a.folder/'train.npz')==a.inputs==spec['train']['sha256']
        info['assets']=transfer.assets.inventory(root,root/'official',t.r.KINDS if spec.get('check') else ())
        env=sh.load_models(root,root/'official',torch.device('cuda'))
        models=[env.prior,env.head]
        if spec.get('cross') in ('a','b'):
            from . import cross
            assert spec['check'] and x.source.model_hash(env.prior)==spec['parent']['domains']['shapenet']['weights'][0]
            cross.swap(env,Path('/content')/('work_'+spec['modelnet_rid'])/'inputs.zip',x.INPUT)
    else:
        assert a.datasets==['modelnet','scan'] and spec['parent']['inputs']==a.inputs
        assert a.boot==spec['parent']['boot']
        env=x.load(a.folder)
        models=[env[0],*env[3].values()]
    states=[x.source.model_hash(m) for m in models]
    assert states==spec['weights']
    info['memory']=torch.cuda.mem_get_info()
    old.show('TRAIN_MODELS',states,info['memory'])
    if spec.get('check'):
        if spec.get('equal'):
            from . import equal as replay
        elif spec.get('cross'):
            from . import cross as replay
        else:
            from . import replay
        replay.run(a,spec,info,env,guard,one)
        assert [x.source.model_hash(m) for m in models]==states
        old.show('WORKER_COMPLETE',a.output.name)
        return
    for ds in a.datasets:
        if shape:
            panel=np.load(a.folder/'train.npz')
            idx=np.arange(32)
            stride=t.SHAPE_STRIDE
        else:
            panel,idx,stride=old.inputs(a.folder,ds,True)
        ids=panel['ids'][idx]
        y=panel['labels'][idx]
        assert ids.tolist()==spec['selected'][ds]
        if spec.get('stress'):
            from . import stress_eval
            stress_eval.run(a,spec,info,env,guard,one,panel,idx,ds)
            panel.close()
            assert [x.source.model_hash(m) for m in models]==states
            continue
        out=a.output/ds
        out.mkdir()
        cfg=dict(run_id=a.output.name,dataset=ds,source=a.source,inputs=a.inputs,states=states,
                 ids=ids.tolist(),seed=0,stride=stride,methods=ARMS,kinds=spec['kinds'],
                 policy=sh.POLICY,cf=sh.CF_OPTIONS,step='.1/1.2',gains=GAIN,rule=RULE,
                 batch=1,severity=5,readout='t0',cutoff=a.cutoff,noise=0)
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
        (out/'environment.txt').write_text(json.dumps(info,indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (out/'notes.md').write_text('Training pilot. DGCNN source, CF30 and F are cached. ShapeNet uses separate training objects. Shared times. Inverse alone is a coordinate diagnostic. Prox scores use log mean probabilities of t20,t10,t0 except prox_t0. Prox_half uses tau=.05. Prox_trim80 retains .80. Graph removes components smaller than 1% at 1.25 times median 8-NN radius on flagged rows.\n')
        blocks={}
        for k in spec['kinds']:
            cache=None if shape else cache_for(spec['parent'],ds,k,idx,ids,y)
            points=panel[k][idx]
            assert np.isfinite(points).all()
            keys=ids+stride*t.r.KINDS.index(k)
            rows=[];z=[]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            for j,key in enumerate(keys):
                guard()
                then=time.monotonic()
                v,d=one(ds,env,points[j],k,int(key),None if shape else cache[j])
                z.append(v)
                rows.append(dict(d,elapsed=time.monotonic()-then))
                if j==0 or (j+1)%5==0 or j+1==len(ids):
                    old.show(ds,k,j+1,len(ids),round(time.monotonic()-start,1))
            b=blocks[k]=dict(dataset=ds,condition=k,ids=ids,labels=y,keys=keys,methods=ARMS,
                   logits=np.stack(z),seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                   **{key:np.array([d[key] for d in rows]) for key in rows[0]})
            t.validate(ds,k,b,ids,y)
            path=out/(k+'.npz')
            with path.open('xb') as f:np.savez_compressed(f,**b)
            old.show('BLOCK_READY',ds,k,old.digest(path))
        assert [x.source.model_hash(m) for m in models]==states
        for f,body in t.tables(ds,a.output.name,blocks).items():(out/f).write_text(body)
        panel.close()
        old.show('DOMAIN_READY',ds)
    old.show('WORKER_COMPLETE',a.output.name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('folder','output'):p.add_argument(name,type=Path)
    for name in ('source','inputs','boot'):p.add_argument('--'+name,required=True)
    p.add_argument('--cutoff',type=float,required=True)
    p.add_argument('--datasets',nargs='+',choices=list(t.r.DIMS),required=True)
    run(p.parse_args())
