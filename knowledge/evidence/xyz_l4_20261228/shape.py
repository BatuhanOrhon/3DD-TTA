"""Apply the locked XYZ paths to SHREC training objects with the frozen 55-class head."""
import json
from pathlib import Path
import platform
import random
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
import scipy
import torch

from knowledge.evidence.xyz_repair_20261226.cross import swap
from scripts import shapenet_assets as assets
from . import worker as w
from .tables import SYSTEM, NOISE, KINDS, tables

DS='shapenet'
PRIOR='b06cec8f25456e182c469304d9bfac98ea673db693fe3f92e7a3ed2251aa5574'
HEAD='84bfa0812202b283689449a459d727c09d3ac04916c090d7d5913af59844844b'


def models(folder):
    # The distribution also holds benchmark inputs. Read only the pinned code and weights.
    root=folder/'shape_assets'
    files={name:assets.AUDIT['files'][name] for name in (assets.MAE,assets.XYZ)}
    for name,(n,h) in assets.OFFICIAL.items():
        files['official/'+name]=dict(bytes=n,sha256=h)
    assert assets.DRIVE_ZIP.stat().st_size==assets.ARCHIVE['bytes']
    with ZipFile(assets.DRIVE_ZIP) as z:
        for name,spec in files.items():
            assert z.namelist().count(name)==1 and z.getinfo(name).file_size==spec['bytes']
            path=root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:
                f.write(z.read(name))
            assert w.digest(path)==spec['sha256']
            w.show('ASSET',name,w.digest(path))
    env=w.repair.sh.load_models(root,root/'official',torch.device('cuda'))
    assert w.x.source.model_hash(env.prior)=='a357218f9455f7c2898ee8e61d1be20780b744352501f2154198adfd54f56527'
    swap(env,folder.parent/'inputs.zip',w.x.INPUT)
    assert w.x.source.model_hash(env.prior)==PRIOR and w.x.source.model_hash(env.head)==HEAD
    return env,{k:v['sha256'] for k,v in files.items()}


def read(raw,label,kind,key,ops,device):
    assert label==0
    np.random.seed(key)
    return tuple(torch.as_tensor(a,device=device)[None] for a in w.repair.sh.prepare(raw,kind,ops))


def classify(env,ds,out):
    from utils_mate.misc import fps
    assert ds==DS
    _,ops,head=env
    unit=ops.scale_to_unit_cube_torch
    frame=ops.rotate_shape_tensor(unit(out[0,2:3]),'x',np.pi/2)
    aligned=unit(fps(unit(frame).contiguous(),frame.shape[1]))
    return head(fps(aligned.contiguous(),1024)).cpu().numpy()[0]


def main():
    folder,out=map(Path,sys.argv[1:3])
    plan=json.loads((out/'plan.json').read_bytes())
    mode=plan['mode']
    assert mode in ('shape','shape_noise') and plan['datasets']==[DS]
    methods=SYSTEM if mode=='shape' else NOISE
    def guard():
        if time.time()>=plan['cutoff']:raise TimeoutError('ShapeNet deadline')
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot']
        assert Path('/content/drive').is_mount()
    guard()
    assert __debug__ and plan['rid']==out.name and plan['source']==w.digest(out/'source.zip')
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='NVIDIA L4' and torch.version.cuda=='12.1'
    seed=20261226
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    info=dict(boot=plan['boot'],python=sys.version,system=platform.platform(),argv=sys.argv,
              torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name(),backend=w.apply_backend_policy('controlled'))
    env,files=models(folder)
    info['loaded_memory']=torch.cuda.mem_get_info()
    spec=plan['extra'][DS]
    path=folder/spec['name']
    assert w.digest(path)==spec['sha']
    panel=np.load(path,allow_pickle=False)
    ids,y=panel['ids'],panel['labels']
    assert len(set(ids))==len(ids)==32 and np.unique(y,return_counts=True)[1].tolist()==[4]*8
    assert np.all((ids>=0)&(ids<100000)) and tuple(panel.files[2:])==KINDS
    target=out/DS
    target.mkdir()
    cfg=dict(run_id=out.name,stage=mode,dataset=DS,methods=methods,seed=seed,ids=ids.tolist(),states=[PRIOR,HEAD],
        prior=PRIOR,inputs=w.x.INPUT,files=files,extra=plan['extra'],stride=100000,kinds=KINDS,
        keys='id + stride * condition index',severity=plan['severity'],source=plan['source'],noise=0 if methods==SYSTEM else [0,.5,1],
        rule=w.RULE if methods==SYSTEM else None,cf=w.repair.sh.CF_OPTIONS,grid=w.pose.GRID,pose=52 if methods==SYSTEM else None,
        guidance='gradient .1 / 1.2',retained=.95,batch=1,readout='t0',bootstrap_seed=20261227)
    (target/'config.json').write_text(json.dumps(cfg,indent=2))
    (target/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
    (target/'notes.md').write_text('32 SHREC training objects, eight categories. B1 Point-MAE with ModelNet prior in both arms. Filter times per block. Shared rows have zero incremental cost.')
    old=w.repair.one
    def cf_only(ds,unused,points,k,key,cache,only_f):
        assert ds==DS and only_f=='cf'
        return old(ds,env,points,k,key,only_f='cf')
    def predict(raw,keep,k,key):
        return w.row((env.prior,env.ops,env.head),(env.cf,env.wrapped),DS,k,raw,keep,int(key),methods,guard)
    blocks={}
    with patch.object(w.x,'read_input',read),patch.object(w.pose.pilot,'classify',classify),patch.object(w.repair,'one',cf_only):
        warm=panel['upsampling'][0]
        r=predict(warm,w.spatial(warm)[0],'upsampling',ids[0]+100000*KINDS.index('upsampling'))
        free,total=torch.cuda.mem_get_info()
        assert free>.2*total and np.isfinite(r['logits']).all()
        info['warmup']=dict(batch=1,id=int(ids[0]),free=free,total=total,peak_mib=float(r['peak_mib'].max()),
                            seconds=r['seconds'].tolist(),calls=r['calls'].tolist())
        (target/'environment.txt').write_text(json.dumps(info,indent=2))
        w.show('WARM',DS,info['warmup'])
        for k in plan['kinds'][DS]:
            raw=panel[k]
            assert raw.dtype==np.float32 and np.isfinite(raw).all()
            keys=ids+100000*KINDS.index(k)
            keep,sec=w.mask_batch(raw) if methods==SYSTEM else (np.ones(raw.shape[:2],bool),0.)
            start=time.monotonic()
            rows=[]
            for i,key in enumerate(keys):
                rows.append(predict(raw[i],keep[i],k,key))
                if i%4==0 or i==31:w.show(DS,k,i+1,len(ids),round(time.monotonic()-start,2))
            b=blocks[k]=dict(dataset=DS,condition=k,ids=ids,labels=y,keys=keys,methods=methods,removed=(~keep).sum(1),
                elapsed=time.monotonic()-start,filter_sec=sec,**{f:np.stack([a[f] for a in rows]) for f in rows[0]})
            assert b['logits'].shape==(32,len(methods),55) and np.isfinite(b['logits']).all()
            dest=target/(k+'.npz')
            with dest.open('xb') as f:np.savez_compressed(f,**b)
            w.show('BLOCK_READY',DS,k,w.digest(dest))
    assert w.x.source.model_hash(env.prior)==PRIOR and w.x.source.model_hash(env.head)==HEAD
    for name,body in tables(out.name,DS,blocks).items():
        (target/name).write_text(body)
    w.show('DOMAIN_READY',DS)
    w.show('WORKER_COMPLETE',out.name)


if __name__=='__main__':
    main()
