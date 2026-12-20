"""Execute the prespecified B1 matrix with verified, immutable Drive checkpoints."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import time
import sys
import os
import io
import json
import shutil
import numpy as np
import torch

import protocol as p
import inference as model

WORK=Path(__file__).parent
PLAN=json.loads((WORK/'attempt.json').read_bytes())
OUT=Path(PLAN['out'])
RUN=PLAN['run_id']
CFG=PLAN['frozen']
ID=p.sha(p.dump(CFG))
PROOF=OUT/'attempts'/PLAN['attempt']


def guard():
    model.s.e.run.guard(PLAN['boot'],PLAN['cutoff'])
    if shutil.disk_usage('/content').free < 3*1024**3:
        raise RuntimeError('Insufficient scratch disk')


def put(path,b):
    guard()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        f.write(b)
    if p.sha(path.read_bytes())!=p.sha(b):
        raise IOError('Drive verification failed '+str(path))


def sealed(path):
    side=path.with_suffix('.sha256')
    if not path.is_file() or not side.is_file() or p.sha(path.read_bytes())!=side.read_text():
        raise ValueError('Incomplete checkpoint '+str(path))
    return side.read_text()


def condition(ds,k):
    spec=json.loads((WORK/'assets.json').read_bytes())[ds]
    n,c=p.SETS[ds]
    def read(name):
        b=(WORK/ds/name).read_bytes()
        assert len(b)==spec[name]['bytes'] and p.sha(b)==spec[name]['sha256']
        return np.load(io.BytesIO(b),allow_pickle=False)
    labels=read('label.npy').reshape(-1)
    name='data_original.npy' if k=='original' else 'data_'+k+'_5.npy'
    x=read(name)
    assert labels.shape==(n,) and labels.dtype.kind in 'iu' and set(labels.tolist())==set(range(c))
    assert x.shape==(n,(spec[name]['bytes']-128)//(12*n),3) and x.dtype==np.float32 and np.isfinite(x).all()
    return x,labels


def block(path,ds,k,start,labels):
    sealed(path)
    with np.load(io.BytesIO(path.read_bytes()),allow_pickle=False) as f:
        b=dict(f)
    p.validate(b,ds,k,start,labels,ID)
    return b


def archive(ds,k,folder,items,rows):
    name=RUN+'_'+ds+'_'+k+'.zip'
    target=OUT/'archives'/name
    if target.exists():
        print('PRIOR_ARCHIVE',name,sealed(target),flush=True)
        return
    staged=WORK/name
    summary=p.csv_bytes(rows)
    with ZipFile(staged,'x',ZIP_DEFLATED) as z:
        for f in ['command.txt','environment.txt','config.json','notes.md','attempt.json','backend.json',
                  'launch.py','stdout.log','setup.json','package.zip','science.zip']:
            z.write(PROOF/f,f)
        z.writestr('summary.csv',summary)
        z.writestr('per_corruption.csv',summary)
        z.writestr('index.json',p.dump(dict(run=RUN,dataset=ds,kind=k,config=ID,blocks=items)))
        for name,h in items.items():
            data=(folder/name).read_bytes()
            assert p.sha(data)==h
            z.writestr('blocks/'+name,data)
    with ZipFile(staged) as z:
        assert z.testzip() is None
    blob=staged.read_bytes()
    put(target,blob)
    put(target.with_suffix('.sha256'),p.sha(blob).encode())
    print('ARCHIVE_VERIFIED',ds,k,target.name,sealed(target),len(blob),flush=True)


def bench(env,ds):
    # Exercise both classifiers, the 2048-point input and the two priors before releasing any results.
    for k in ('upsampling','original'):
        x,y=condition(ds,k)
        key=p.KINDS.index(k)*len(y)
        torch.cuda.reset_peak_memory_stats()
        t=time.monotonic()
        row=model.example(env,ds,k,x[:1],y[:1],key,True)
        model.latency.lion_g(env.assets,x[:1],key)
        torch.cuda.synchronize()
        assert row['ms'].shape==(2,6) and np.isfinite(row['logits']).all()
        print('B1_WARM',ds,k,'seconds',round(time.monotonic()-t,3),'peak',torch.cuda.max_memory_allocated(),
              'free_total',torch.cuda.mem_get_info(),flush=True)
    env.guard()


def evaluate(env,ds):
    n,c=p.SETS[ds]
    bench(env,ds)
    aggregate=[]
    allrows=[]
    for k in p.KINDS:
        guard()
        x,y=condition(ds,k)
        folder=OUT/'blocks'/ds/k
        current=[]
        items={}
        for start in range(0,n,p.BLOCK):
            guard()
            path=folder/(str(start).zfill(4)+'.npz')
            if not path.exists() and not path.with_suffix('.sha256').exists():
                ix=np.arange(start,min(n,start+p.BLOCK))
                b=model.compute(env,ds,k,x,y,ix,ID,guard)
                b.update(attempt=PLAN['attempt'],boot=PLAN['boot'])
                p.validate(b,ds,k,start,y,ID)
                env.guard()
                f=io.BytesIO()
                np.savez_compressed(f,**b)
                put(path,f.getvalue())
                put(path.with_suffix('.sha256'),p.sha(f.getvalue()).encode())
            b=block(path,ds,k,start,y)
            items[path.name]=sealed(path)
            current.append(b)
            print('BLOCK_VERIFIED',ds,k,start,len(b['ids']),round(float(b['seconds']),2),
                  round(len(b['ids'])/float(b['seconds']),4),int(b['peak']),items[path.name],flush=True)
        rows=p.report(current,ds,[k],RUN)
        print('CONDITION_VERIFIED',ds,k,n,len(current),flush=True)
        archive(ds,k,folder,items,rows)
        aggregate.extend(current)
        allrows.extend(rows)
    assert sum(len(b['ids']) for b in aggregate)==n*16
    summary=p.report([b for b in aggregate if str(b['kind'])!='original'],ds,p.KINDS[1:],RUN)+allrows[:12]
    return {'per_corruption.csv':p.csv_bytes(allrows),'summary.csv':p.csv_bytes(summary),
            'paired.csv':p.csv_bytes(p.contrasts(aggregate,ds))}


def main():
    guard()
    assert CFG['conditions']==list(p.KINDS) and CFG['heads']==list(p.HEADS) and CFG['methods']==list(p.METHODS)
    assert CFG['timed']=={ds:p.selection(ds) for ds in p.SETS}
    print('START_B1',RUN,ID,os.getpid(),flush=True)
    with model.load(WORK,PLAN) as env:
        put(PROOF/'backend.json',p.dump(env.info))
        for ds in p.SETS:
            dest=OUT/'tables'/ds
            for key,body in evaluate(env,ds).items():
                f=dest/key
                if not f.exists():
                    put(f,body)
                assert f.read_bytes()==body
            print('DATASET_VERIFIED',ds,p.SETS[ds][0]*16,flush=True)
        env.guard()
    print('FINAL_MATRIX_VERIFIED',RUN,48784,flush=True)


if __name__=='__main__':
    main()
