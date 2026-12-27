"""B1 paired transfer. Frozen CloudFixer and XYZ evaluate identical inputs before scoring."""
import argparse
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from knowledge.evidence.xyz_joint_classify_20261226 import inference as x, worker as old
from scripts import shapenet_assets as assets, shapenet_inference as shape
from scripts.run_shapenet_c import load_array
from . import report
from .camera import ROT

show=old.show


def load_cf(official,prior):
    for path in ('adapt.py','utils/pc_utils.py'):
        assert old.digest(official/path)==assets.OFFICIAL[path][1]
    helpers=x.author_definitions(official/'utils/pc_utils.py',
        ('knn','normalize_vector','cross_product','compute_rotation_matrix_from_ortho6d'),
        dict(torch=torch,np=np,chamfer_dist_fn=shape.chamfer))
    return x.author_definitions(official/'adapt.py',('cloudfixer',),helpers)['cloudfixer'],shape.SingleDevice(prior).eval()


@torch.no_grad()
def geometry(env,cf,raw,kind,key,device):
    prior,reader,ops=env[:3]
    p,valid,idx=x.read_input(raw,0,kind,key,reader,device)
    unit=ops['scale_to_unit_cube_torch']
    def frame(a):
        return ops['rotate_shape_tensor'](unit(a),'x',np.pi/2)
    orig=torch.as_tensor(raw,device=device)[None]
    torch.testing.assert_close(frame(p),unit(orig),atol=3e-5,rtol=3e-5)
    views=[orig]
    for n in (9,30):
        torch.manual_seed(key)
        opts=SimpleNamespace(**dict(shape.CF_OPTIONS,n_update=n))
        with torch.enable_grad():
            fixed=cf[0](opts,cf[1],p,valid[...,None].float(),idx).detach()
        assert torch.isfinite(fixed).all()
        views.append(frame(fixed))
    # Record the standard and observed PCA proposals. Corrected poses are first
    # applied at the same t50, reusing the path only when the rotations match.
    choices=[]
    def run(rotation):
        def apply(t,q,ref):
            if t==50:
                if rotation is None:
                    for pts in (q,p):
                        choices.append(x.OutputPose(p,valid,idx,x.SURFACE_ARM).update(50,pts,p))
                return rotation
        out,meta=x.diffusion.sample(prior,p,valid,torch.zeros_like(p),output_rotation=apply,**shape.POLICY)
        assert meta['candidate_indices']==[20,10,0] and meta['denoiser_calls']==9
        return frame(torch.cat((out[0],out[0,:1].expand(37,-1,-1))))[2:3]
    with x.source.deterministic_proximal(),patch.object(x.diffusion,'proximal_chamfer',x.gradient):
        base=run(None)
        assert len(choices)==2
        cache={None:base}
        for rot in choices:
            sign=None if rot is None else rot.cpu().numpy().tobytes()
            if sign not in cache:
                cache[sign]=run(rot)
            views.append(cache[sign])
        views.append(base)
    if kind in ('occlusion','lidar'):
        views.append(orig@orig.new_tensor(ROT.T))
    return torch.cat(views),[r is not None for r in choices]


def init_shape(folder,device,parent=None):
    if device=='cuda':
        root=Path('/content/shapenet_c')
        if parent:
            assert parent['inputs']==assets.ARCHIVE['sha256'] and parent['datasets']==['shapenet']
            receipt=dict(assets.ARCHIVE,reused=True,verified_run=parent['rid'])
        else:
            show('SHAPENET_DRIVE_CHECK',assets.DRIVE_ZIP.name)
            receipt=assets.stage_drive_zip(assets.DRIVE_ZIP,root)
        show('SHAPENET_DRIVE_VERIFIED',receipt)
    else:
        root=folder
        receipt=None
    assert shape.POLICY==x.source.POLICIES['proximal_pm']
    spec=assets.inventory(root,root/'official',report.KINDS)
    labels=load_array(root,assets.LABEL).reshape(-1)
    np.testing.assert_array_equal(np.unique(labels),np.arange(55))
    env=shape.load_models(root,root/'official',torch.device(device))
    panel={k:load_array(root,assets.data_file(k)) for k in report.KINDS}
    return env,panel,report.SHAPE_IDS,labels[report.SHAPE_IDS],dict(archive=receipt,files=spec,schedule=env.schedule)


def block(ds,env,cf,k,ids,y,raw,guard,device,batch):
    moved,elapsed,scores=[],[],[]
    keys=ids+report.KINDS.index(k)*report.STRIDES[ds]
    if device=='cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for i,key in enumerate(keys):
        guard()
        t=time.monotonic()
        if ds=='shapenet':
            # Use the integration release, swapping only the SCD update. Retain the
            # direct and aligned source and CF9, CF30, t0. No PM in the comparison.
            with patch.object(x.diffusion,'proximal_chamfer',x.gradient):
                z,pred,meta,pose,_=shape.infer(env,raw[i],k,int(key))
            z=z[[0,1,2,3,6]]
            np.testing.assert_array_equal(z.argmax(1),pred[:5])
            moved.append(pose['reason']=='accepted')
        else:
            v,m=geometry(env,cf,raw[i],k,int(key),device)
            moved.append(m)
            # A veto is exactly the unrotated path. Avoid giving duplicate clouds
            # different kernels in the final, possibly shorter classifier batch.
            keep=[0,1,2]+[3+j for j,accepted in enumerate(m) if accepted]+list(range(5,len(v)))
            pts=x.aligned(env,ds,v[keep])
            unique=np.concatenate([x.classify(env,ds,part) for part in pts.split(batch)])
            z=unique[[keep.index(j if j in keep else 5) for j in range(len(v))]]
        scores.append(z)
        elapsed.append(time.monotonic()-t)
        if i==0 or (i+1)%8==0 or i==len(ids)-1:
            show(ds,k,i+1,len(ids),round(time.monotonic()-start,1))
    a=np.stack(scores)
    result=dict(dataset=ds,condition=k,methods=report.methods(ds),ids=ids,labels=y,keys=keys,
                moved=np.array(moved),logits=a[:,:len(report.methods(ds))],elapsed=elapsed,
                seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0.)
    if ds!='shapenet' and k in ('occlusion','lidar'):
        result['inverse']=a[:,6]
    result['elapsed']=np.array(elapsed)
    return result


def run(a):
    if not __debug__ or not a.boot or not torch.cuda.is_available():
        raise RuntimeError('One confirmed GPU is required')
    def guard():
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==a.boot
        assert time.time()<a.cutoff and Path('/content/drive').is_mount()
    guard()
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    info=dict(torch=str(torch.__version__),numpy=np.__version__,system=platform.platform(),python=sys.version,
              argv=sys.argv,device='cuda',backend=apply_backend_policy('controlled'),gpu=torch.cuda.get_device_name(),
              cuda=torch.version.cuda,boot=a.boot)
    assert torch.cuda.device_count()==1 and info['cuda']=='12.1'
    torch.manual_seed(0)
    np.random.seed(0)
    is_shape=a.datasets==['shapenet']
    parent=None
    if a.pca_check:
        from . import pose
        parent=json.loads(Path('parent.json').read_bytes())
        assert is_shape and parent['boot']==a.boot and parent['inputs']==a.inputs
        assert not parent.get('pm') and bool(parent.get('pca_check'))==a.output.name.endswith('_pm')
    if is_shape:
        env,panel,ids,y,extra=init_shape(a.folder,'cuda',parent)
        if parent:extra['paired_parent']=parent['rid']
        if parent and parent.get('pca_check'):
            extra['pm']=dict(probes=[20,10,0],rule='mean softmax',pose=['off','plain','surface'])
        cf=None
        models=[env.prior,env.head]
    else:
        assert all(ds in ('modelnet','scan') for ds in a.datasets)
        env=x.load(a.folder)
        cf=load_cf(a.folder/'official',env[0])
        models=[env[0],*env[3].values()]
        extra={'frozen_heads':x.STATES,'prior':x.source.AUTHOR_STATES['prior']}
    info['loaded_memory']=torch.cuda.mem_get_info()
    states=[x.source.model_hash(m) for m in models]
    show('LOADED',info['gpu'],info['loaded_memory'],states)
    for ds in a.datasets:
        if is_shape:
            # Point-MAE uses the fixed per-object FPS and forward of the released B1 protocol.
            batch=1
            info['head_calibration']='fixed B1, per-object classifier evaluation'
        else:
            panel,take,stride=old.inputs(a.folder,ds,False)
            assert np.array_equal(take,np.arange(len(take))) and report.STRIDES[ds]==stride
            ids,y=panel['ids'],panel['labels']
            _,trials=old.calibrate(env,ds,panel)
            info['head_calibration']=trials
            # Only select a measured size that fits the per-object view count.
            batch=max((t for t in trials if t['ok'] and t['batch']<=6),key=lambda t:t['rate'])['batch']
        out=a.output/ds
        out.mkdir()
        cfg=dict(run_id=a.output.name,dataset=ds,device='cuda',inputs=a.inputs,states=states,
                 methods=report.methods(ds),kinds=report.KINDS,ids=ids.tolist(),seed=0,
                 stride=report.STRIDES[ds],policy=shape.POLICY,cf=shape.CF_OPTIONS,
                 guidance='gradient .1 / 1.2',readout='t0',noise=0,geometry_batch=1,batch=batch,
                 severity=5,source=a.source,cutoff=a.cutoff,pilot=False,**extra)
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
        (out/'environment.txt').write_text(json.dumps(info,indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (out/'notes.md').write_text('XYZ probability mean and t0 by pose. Source, CF9, CF30, original times and flags copied from parent. Shared times cover XYZ replay.' if 'pm' in cfg else
            'Frozen ShapeNet PCA removal. Scores and per-object elapsed copied from parent. Shared times only cover replay.' if parent else ('ShapeNet-C partial test, 64 objects.' if is_shape else
             'Training development only. Inverse frame diagnostic separate.')+
             ' Shared elapsed seconds and peak MiB include controls. No standalone latency claim.')
        results={}
        for k in report.KINDS:
            if not is_shape and k in ('gaussian','rotation'):
                # Replay exactly the old nine-view workload for the user's T4/L4
                # comparison. Its runtime is never counted as a method latency.
                fixed=2 if ds=='modelnet' else 1
                assert any(t['ok'] and t['batch']==fixed for t in trials)
                timed=old.compute(env,ds,k,panel,take,stride,fixed,guard,True,False)
                old.r.validate(ds,k,ids,y,timed)
                timing=a.output/'timing'
                timing.mkdir(exist_ok=True)
                field=ds+'_'+k
                data=timing/(field+'.npz')
                with data.open('xb') as f:
                    np.savez_compressed(f,**timed,batch=fixed)
                show('TIMING',ds,k,fixed,timed['seconds'])
                show('BLOCK_READY','timing',field,old.digest(data))
            raw=panel[k][ids] if is_shape else panel[k]
            if parent:
                b=pose.replay(parent,k,env,ids,y,raw,guard)
            else:
                b=block(ds,env,cf,k,ids,y,raw,guard,'cuda',batch)
            report.validate(ds,k,b,ids,y)
            path=out/(k+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,**b)
            results[k]=b
            show('BLOCK_READY',ds,k,old.digest(path))
        assert states==[x.source.model_hash(m) for m in models]
        for f,body in report.tables(ds,a.output.name,results).items():
            (out/f).write_text(body)
        if not is_shape:
            panel.close()
        show('DOMAIN_READY',ds)
    show('WORKER_COMPLETE',a.output.name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--source',required=True)
    p.add_argument('--inputs',required=True)
    p.add_argument('--cutoff',type=float,required=True)
    p.add_argument('--boot',required=True)
    p.add_argument('--pca-check',action='store_true')
    p.add_argument('--datasets',nargs='+',choices=list(report.DIMS),required=True)
    run(p.parse_args())
