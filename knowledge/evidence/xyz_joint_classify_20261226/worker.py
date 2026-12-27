"""One DGCNN, nine recorded decisions on each observation. Only t0 enters a classification."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch

from knowledge.evidence.xyz_joint_classify_20261226 import inference as x, report as r


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def show(*args):
    print(datetime.now(timezone.utc).isoformat(),*args,flush=True)


def inputs(folder,ds,pilot):
    ref=json.loads((folder/f'{ds}_receipt.json').read_bytes())
    manifest=folder/f'{ds}_split.json'
    assert digest(manifest)==ref['split_sha256'] and digest(folder/ref['archive'])==ref['archive_sha256']
    data=json.loads(manifest.read_bytes())
    assert tuple(data['conditions'])==r.KINDS and data['severity']==5 and data['dataset']==ds
    panel=np.load(folder/ref['archive'],allow_pickle=False)
    ids,y=panel['ids'],panel['labels']
    assert ids.tolist()==data['development'] and not set(ids).intersection(data['reserved'])
    take=np.arange(120)
    assert len(ids)==len(set(ids))==len(y)==120
    assert np.array_equal(np.bincount(y),np.full(40,3) if ds=='modelnet' else np.full(15,8))
    if pilot:
        rng=np.random.default_rng(20261227)
        take=np.sort(np.concatenate([rng.choice(np.flatnonzero(y==c),1 if ds=='modelnet' else 3,
                                    replace=False) for c in np.unique(y)]))
    return panel,take,data['source_size']


def compute(env,ds,k,arrays,take,stride,batch,guard,cuda,half):
    raw=arrays[k][take]
    ids,labels=arrays['ids'][take],arrays['labels'][take]
    keys=ids+stride*r.KINDS.index(k)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    scores,moves=[],[]
    for j in range(0,len(ids),8):
        links,points=[],[]
        for i in range(j,min(j+8,len(ids))):
            guard()
            v,l,m=x.clouds(env,raw[i],labels[i],k,int(keys[i]),verify=cuda and i==0,half=half)
            links.append(l+sum(map(len,points)))
            moves.append(m)
            points.append(x.aligned(env,ds,v))
        z=np.concatenate([x.classify(env,ds,p) for p in torch.cat(points).split(batch)])
        scores.extend(z[np.stack(links)])
        show(ds,k,len(scores),len(ids),round(time.monotonic()-start,1))
    return dict(dataset=ds,condition=k,methods=r.HALF if half else r.METHODS,ids=ids,labels=labels,keys=keys,
                logits=np.stack(scores),moves=np.stack(moves),seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else 0.)


def calibrate(env,ds,arrays):
    # Geometry remains B1. Check the largest classifier input and preserve prediction equivalence.
    points=x.aligned(env,ds,torch.tensor(arrays['upsampling'][:32],device='cuda'))
    ref=np.concatenate([x.classify(env,ds,row) for row in points.split(1)])
    trials=[]
    for b in (1,2,4,8,16,32):
        try:
            x.classify(env,ds,points[:b])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            z=np.concatenate([x.classify(env,ds,p) for p in points.split(b)])
            torch.cuda.synchronize()
            rate=len(z)/(time.monotonic()-start)
            free,total=torch.cuda.mem_get_info()
            ok=np.array_equal(z.argmax(1),ref.argmax(1)) and free>total*.2 and torch.cuda.max_memory_allocated()<total*.8
            trials.append(dict(batch=b,rate=rate,free=free,total=total,ok=bool(ok),peak=torch.cuda.max_memory_allocated()))
            if free<total*.2:break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            break
    show(ds,'calibration',trials)
    return max((t for t in trials if t['ok']),key=lambda t:t['rate'])['batch'],trials


def run(a):
    assert __debug__
    random.seed(20261226)
    np.random.seed(20261226)
    torch.manual_seed(20261226)
    cuda=a.device=='cuda'
    assert cuda==bool(a.boot) and (cuda or a.pilot)
    def guard():
        if time.time()>a.cutoff:raise TimeoutError('active run limit')
        if cuda:
            assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==a.boot
            assert Path('/content/drive').is_mount()
    guard()
    envinfo=dict(torch=str(torch.__version__),numpy=np.__version__,system=platform.platform(),
                 python=sys.version,argv=sys.argv,device=a.device)
    if cuda:
        from scripts.diagnose_decoded_spectral import apply_backend_policy
        envinfo.update(backend=apply_backend_policy('controlled'),gpu=torch.cuda.get_device_name(),
                       cuda=torch.version.cuda,boot=a.boot)
        assert envinfo['gpu']=='NVIDIA L4' and torch.cuda.device_count()==1 and envinfo['cuda']=='12.1'
    env=x.load(a.folder,a.device)
    if cuda:envinfo['loaded_memory']=torch.cuda.mem_get_info()
    kinds=('rotation','original','gaussian') if a.pilot else r.KINDS
    for ds in a.datasets:
        panel,take,stride=inputs(a.folder,ds,a.pilot)
        out=a.output/ds
        out.mkdir()
        batch,trials=calibrate(env,ds,panel) if cuda else (4,[])
        if cuda:
            envinfo['head_calibration']=trials
            if a.half:
                batch=2 if ds=='modelnet' else 1
                assert any(t['batch']==batch and t['ok'] for t in trials)
        (out/'environment.txt').write_text(json.dumps(envinfo,indent=2))
        config=dict(run_id=a.output.name,dataset=ds,device=a.device,inputs=x.INPUT,states=x.STATES,
                    prior=x.source.AUTHOR_STATES['prior'],methods=r.HALF if a.half else r.METHODS,kinds=kinds,ids=panel['ids'][take].tolist(),
                    stride=stride,seed=20261226,draw='CPU generator at stride*condition + train_id',
                    policy=x.source.POLICIES['proximal_pm'],guidance='gradient .1 / 1.2',readout='t0',
                    noise=[.5] if a.half else [1.,0.],geometry_batch=1,batch=batch,severity=5,source=a.source,cutoff=a.cutoff,pilot=a.pilot)
        (out/'config.json').write_text(json.dumps(config,indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (out/'notes.md').write_text('Training split only. Shared runtime in seconds across all decisions. Clean separate. '
                                    +('GPU peak in MiB.' if cuda else 'Local pilot, CPU FPS. CUDA peak is unavailable and encoded as 0.'))
        results={}
        for k in kinds:
            b=compute(env,ds,k,panel,take,stride,batch,guard,cuda,a.half)
            r.validate(ds,k,panel['ids'][take],panel['labels'][take],b)
            with (out/(k+'.npz')).open('xb') as f:np.savez_compressed(f,**b)
            results[k]=b
            show('BLOCK_READY',ds,k,digest(out/(k+'.npz')))
        assert x.classifier.state_hash(env[3][ds])==x.STATES[ds]
        for f,body in r.tables(ds,a.output.name,results).items():
            (out/f).write_text(body)
        panel.close()
        show('DOMAIN_READY',ds)
    show('WORKER_COMPLETE',a.output.name)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--source',required=True)
    ap.add_argument('--cutoff',type=int,required=True)
    ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--device',choices=['mps','cuda'],default='cuda')
    ap.add_argument('--datasets',nargs='+',choices=['scan','modelnet'],default=['modelnet','scan'])
    ap.add_argument('--half',action='store_true')
    ap.add_argument('--boot')
    run(ap.parse_args())
