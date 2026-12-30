"""B1 audit, paired system and amplitude measurements on the locked training panels."""
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time
from unittest.mock import patch

import numpy as np
import scipy
import torch

from knowledge.evidence.xyz_joint_classify_20261226.worker import inputs, show, digest
from knowledge.evidence.xyz_pose52_20261228 import worker as pose
from knowledge.evidence.xyz_repair_20261226 import worker as repair
from knowledge.evidence.xyz_repair_20261226.rules import RULE, spatial
from knowledge.evidence.xyz_time_20261227 import worker as grid
from scripts.diagnose_decoded_spectral import apply_backend_policy
from .tables import AUDIT, KINDS, SYSTEM, NOISE, tables

x=pose.x
ROOT=Path(__file__).resolve().parent
CHECK=json.loads((ROOT/'audit.json').read_bytes())
ARMS=dict(parity=AUDIT,full=SYSTEM,changed=('xyz_filtered',),gap=NOISE,low=NOISE,
          cross=('half_pose','xyz_filtered','cf_filtered','zero_60','half_60'))


def mask_batch(raw):
    begin=time.monotonic()
    keep=np.stack([spatial(q)[0] for q in raw])
    return keep,time.monotonic()-begin


def half_pose(env,ds,points,k,key,guard,device='cuda'):
    original=x.diffusion.sample
    def sample(prior,y,mask,zero,**opts):
        assert opts['start']==60 and opts['output_rotation'] is not None
        g=torch.randn(y.shape,generator=torch.Generator().manual_seed(key))
        return original(prior,y,mask,(.5*g).to(y.device),**opts)
    with patch.object(x.diffusion,'sample',sample):
        return pose.predict(env,ds,points,k,key,guard,device)


@torch.no_grad()
def row(env,cf,ds,k,raw,keep,key,methods,guard):
    changed=not keep.all()
    clean=raw[keep] if changed else raw
    values={}
    def record(name,logits,sec,peak,calls,angle=0.):
        values[name]=(logits,sec,peak,calls,angle)
    if methods==AUDIT:
        for points in (raw,clean):
            p,mask,idx=x.read_input(points,0,k,key,env[1],'cuda')
            ops=env[2]
            unit=ops['scale_to_unit_cube_torch']
            torch.testing.assert_close(ops['rotate_shape_tensor'](unit(p),'x',np.pi/2),
                                       unit(torch.as_tensor(points,device='cuda')[None]),atol=3e-5,rtol=3e-5)
            assert mask.any() and idx.shape==mask.shape and len(points)==p.shape[1]
    for name,points in [('surface52',raw),('CF30',raw),('xyz_filtered',clean),('cf_filtered',clean),
                        ('aligned',raw),('source_filtered',clean)]:
        if name not in methods:
            continue
        base={'xyz_filtered':'surface52','cf_filtered':'CF30','source_filtered':'aligned'}.get(name,name)
        if not changed and base in values:
            old=values[base]
            record(name,old[0],0.,0.,0,old[4])
            continue
        guard()
        if base=='surface52':
            result=pose.predict(env,ds,points,k,key,guard)
            record(name,*(result[f][0] for f in ('logits','seconds','peak_mib','calls','angle')))
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            if base=='CF30':
                with patch.object(cf[1],'forward',wraps=cf[1].forward) as fn:
                    logits=repair.one(ds,env,points,k,key,cache=cf,only_f='cf')
                    assert fn.call_count==30
            else:
                pts=torch.as_tensor(points,device='cuda')[None]
                logits=x.classify(env,ds,x.aligned(env,ds,pts))[0]
            torch.cuda.synchronize()
            record(name,logits,time.monotonic()-start,torch.cuda.max_memory_allocated()/2**20,
                   30 if base=='CF30' else 0)
    crossed=methods==ARMS['cross']
    if crossed:
        result=half_pose(env,ds,clean,k,key,guard)
        record('half_pose',*(result[f][0] for f in ('logits','seconds','peak_mib','calls','angle')))
    if 'zero_60' in methods:
        off=NOISE[:2] if crossed else NOISE
        def fixed(mode,t,domain,prior,y,mask,g):
            assert t==60
            return g*{'zero':0.,'half':.5,'full':1.}[mode]
        with patch.object(grid,'METHODS',off),patch.object(grid,'noise',fixed):
            r=grid.predict(env,ds,clean if crossed else raw,k,key,guard)
        for i,name in enumerate(off):
            record(name,*(r[f][i] for f in ('logits','seconds','peak_mib','calls')))
    return {field:np.stack([values[m][i] for m in methods])
            for i,field in enumerate(('logits','seconds','peak_mib','calls','angle'))}


def main():
    folder,out=map(Path,sys.argv[1:3])
    plan=json.loads((out/'plan.json').read_bytes())
    phase=plan['mode']
    methods=ARMS[phase]
    def guard():
        if time.time()>=plan['cutoff']:
            raise TimeoutError('Phase deadline')
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot']
        assert Path('/content/drive').is_mount()
    guard()
    assert __debug__ and torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='NVIDIA L4'
    assert torch.version.cuda=='12.1' and plan['datasets']==['modelnet','scan'] and plan['inputs']==x.INPUT
    assert plan['rid']==out.name and plan['source']==digest(out/'source.zip')
    seed=20261226
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    info=dict(boot=plan['boot'],python=sys.version,system=platform.platform(),argv=sys.argv,
              torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name(),backend=apply_backend_policy('controlled'))
    env=x.load(folder,'cuda')
    info['loaded_memory']=torch.cuda.mem_get_info()
    cf=repair.transfer.load_cf(folder/'official',env[0])
    show('LOADED',info['loaded_memory'])
    for ds in plan['datasets']:
        ref=CHECK[ds]
        assert ref['prior']==x.source.AUTHOR_STATES['prior'] and ref['states']==x.STATES
        panel,_,stride=inputs(folder,ds,False)
        ids,y=panel['ids'],panel['labels']
        if phase=='low':
            data=folder/plan['extra'][ds]['name']
            assert digest(data)==plan['extra'][ds]['sha']
            panel.close()
            panel=np.load(data,allow_pickle=False)
            np.testing.assert_array_equal(ids,panel['ids'])
            np.testing.assert_array_equal(y,panel['labels'])
            assert tuple(panel.files[2:])==KINDS
        target=out/ds
        target.mkdir()
        cfg=dict(run_id=out.name,stage=phase,dataset=ds,methods=methods,seed=seed,ids=ids.tolist(),
                 states=x.STATES,prior=ref['prior'],inputs=x.INPUT,extra=plan.get('extra'),stride=stride,
                 noise='matched 0 and .5, pose on and off, filtered' if phase=='cross' else
                       'CPU generator per key, 0 / .5 / 1 at t60, pose off' if 'zero_60' in methods else 'zero',
                 keys='id + stride * condition index',kinds=KINDS,severity=plan['severity'],source=plan['source'],
                 rule=RULE if phase in ('parity','full','changed','cross') else None,cf=repair.sh.CF_OPTIONS,
                 grid=pose.GRID,pose=52 if 'surface52' in methods or 'xyz_filtered' in methods else None,
                 guidance='gradient .1 / 1.2',retained=.95,batch=1,readout='t0',bootstrap_seed=20261227)
        (target/'config.json').write_text(json.dumps(cfg,indent=2))
        (target/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (target/'notes.md').write_text('B1 training development. Accuracy in percent. Zero cost entries reuse identical raw inputs. Filter seconds per entire input block. Warm-up excluded.')
        warm=panel['upsampling'][0]
        key=int(ids[0]+stride*KINDS.index('upsampling'))
        r=row(env,cf,ds,'upsampling',warm,spatial(warm)[0],key,methods,guard)
        free,total=torch.cuda.mem_get_info()
        assert free>.2*total and np.isfinite(r['logits']).all()
        info['warmup']=dict(batch=1,peak_mib=float(r['peak_mib'].max()),seconds=r['seconds'].tolist(),
                            calls=r['calls'].tolist(),free=free,total=total,id=int(ids[0]))
        show('WARM',ds,info['warmup'])
        (target/'environment.txt').write_text(json.dumps(info,indent=2))
        blocks={}
        for j,k in enumerate(KINDS):
            guard()
            raw=panel[k]
            assert len(raw)==len(ids) and raw.dtype==np.float32 and np.isfinite(raw).all()
            take=np.arange(len(ids))
            if cfg['rule']:
                keep,filter_sec=mask_batch(raw)
                assert hashlib.sha256(keep.tobytes()).hexdigest()==ref['masks'][k]
                if phase=='parity':
                    take=np.flatnonzero(np.isin(ids,ref['parity'].get(k,[])))
                if phase=='changed':
                    take=np.flatnonzero(~keep.all(1))
            else:
                keep,filter_sec=np.ones(raw.shape[:2],bool),0.
                if phase=='gap':
                    take=np.flatnonzero(np.isin(ids,ref['half_missing']))
                if phase=='low' and not j:
                    continue
            if not len(take):
                continue
            keys=ids+stride*j
            start=time.monotonic()
            data=[]
            for pos,i in enumerate(take,1):
                data.append(row(env,cf,ds,k,raw[i],keep[i],int(keys[i]),methods,guard))
                if pos==1 or pos%8==0 or pos==len(take):
                    show(ds,k,pos,len(take),round(time.monotonic()-start,2))
            b=blocks[k]=dict(dataset=ds,condition=k,ids=ids[take],labels=y[take],keys=keys[take],methods=methods,
                removed=(~keep[take]).sum(1),filter_sec=filter_sec,elapsed=time.monotonic()-start,
                **{f:np.stack([a[f] for a in data]) for f in data[0]})
            assert b['logits'].shape==(len(take),len(methods),40 if ds=='modelnet' else 15)
            assert np.isfinite(b['logits']).all() and np.isfinite(b['angle']).all()
            file=target/(k+'.npz')
            with file.open('xb') as f:
                np.savez_compressed(f,**b)
            show('BLOCK_READY',ds,k,digest(file))
        assert x.classifier.state_hash(env[3][ds])==x.STATES[ds]
        assert x.source.model_hash(env[0])==ref['prior']
        for name,body in tables(out.name,ds,blocks).items():
            (target/name).write_text(body)
        panel.close()
        show('DOMAIN_READY',ds)
    show('WORKER_COMPLETE',out.name)


if __name__=='__main__':
    main()
