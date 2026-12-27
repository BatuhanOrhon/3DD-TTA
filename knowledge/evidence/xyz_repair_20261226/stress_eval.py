"""Matched, training-only ablations. All comparators use one frozen gradient XYZ, t0."""
import json
import sys
import time
import numpy as np
from . import stress as s
from .rules import ARMS, RULE, decide
from .tables import r,SHAPE_STRIDE

CASES=s.TYPES+s.CAM


def tables(ds,rid,blocks):
    summary=[]; per=[]; paired=[]
    for kinds in (s.TYPES,s.CAM):
        y=blocks['original']['labels']
        data=[blocks[k] for k in kinds]
        scores=np.stack([v['logits'] for v in data])
        if kinds==s.CAM:
            values={m:scores[:,:,i] for i,m in enumerate(s.VIEWS)}
            flags=np.stack([v['active'] for v in data])
            pairs=[]
            for label,u,v,index in [('known','direct','aligned',0),('unknown','random','fixed',2),
                                    ('unrelated','random','other',2),('reverse','aligned','direct',1)]:
                a,b=values[u],values[v]
                values[label]=np.where(flags[:,:,index,None],decide(a,b),a)
                pairs.append((label,u))
            pairs.extend([('unknown','unrelated'),('aligned','direct'),('known','aligned')])
            groups=dict(camera=[0,1])
        else:
            values={m:scores[:,:,i] for i,m in enumerate(s.FILTERS)}
            pairs=[(m,'plain') for m in s.FILTERS[1:]]+[('gate8',m) for m in s.FILTERS[2:]]
            groups=dict(severities=list(range(1,6)),alternative=[6,7])
        paired.extend(r.paired(values,y,pairs,ds,kinds,groups))
        for tag,indices in {**{k:[i] for i,k in enumerate(kinds)},**groups}.items():
            for m,z in values.items():
                hit=z[indices].argmax(-1)==y[None,:]
                (per if tag in kinds else summary).append(dict(run_id=rid,dataset=ds,group=tag,method=m,
                    n=hit.size,correct=int(hit.sum()),accuracy_pct=round(100*float(hit.mean()),6),
                    new_calls=sum(int(data[i]['calls'].sum()) for i in indices),
                    shared_seconds=round(sum(float(data[i]['seconds']) for i in indices),4),
                    peak_mib_shared=max(float(data[i]['peak_mib']) for i in indices)))
    return dict(zip(('summary.csv','per_corruption.csv','paired.csv'),map(r.csv_text,(summary,per,paired))))


def target(k):
    return k if k=='original' or k in s.CAM else 'background'


def inputs(x,uid,k):
    if k in s.CAM:return s.cameras(x,uid,k)
    raw=s.background(x,uid,k)
    return raw,s.masks(raw)


def evaluate(z,mask,k,fn,cache):
    if k in s.CAM:
        return np.stack([cache[0],cache[1],*[fn(x) for x in z[2:]]]),3
    store={}
    if cache is not None:
        store[mask[0].tobytes()]=cache[0]
        if not mask[1].all():store[mask[1].tobytes()]=cache[1]
    start=len(store)
    outputs=[]
    for row in mask:
        token=row.tobytes()
        if token not in store:store[token]=fn(z[row])
        outputs.append(store[token])
    return np.stack(outputs),len(store)-start


def cached(spec,ds,k,ids,y,read):
    if k not in ('original','s5',*s.CAM):return None
    kind=target(k)
    pilot=read(spec['pilot'],ds,kind)
    for m,val in [('ids',ids),('labels',y)]:np.testing.assert_array_equal(val,pilot[m])
    if ds=='shapenet':base=pilot['logits'][:,ARMS.index('F')]
    else:
        check=read(spec['dgcheck'],ds,kind)
        for m,val in [('ids',ids),('labels',y)]:np.testing.assert_array_equal(val,check[m][check['reused']])
        base=check['grad_probes'][:,-1]
    extra=pilot['logits'][:,ARMS.index('inverse' if k in s.CAM else 'filtered')]
    return np.stack([base,extra],axis=1)


def run(a,spec,info,env,guard,one,panel,idx,ds):
    import torch
    from .replay import read,old,main
    ids=panel['ids'][idx]
    y=panel['labels'][idx]
    stride=SHAPE_STRIDE if ds=='shapenet' else r.STRIDES[ds]
    assert list(CASES)==spec['kinds'] and spec['pilot']['boot']==a.boot
    if ds!='shapenet':assert spec['dgcheck']['boot']==a.boot
    out=a.output/ds
    out.mkdir()
    cfg=dict(run_id=a.output.name,dataset=ds,source=a.source,inputs=a.inputs,states=spec['weights'],
             ids=ids.tolist(),seed=0,stride=stride,filters=s.FILTERS,views=s.VIEWS,kinds=CASES,
             policy=main.shape.POLICY,step='.1/1.2',rule=RULE,batch=1,severity=5,severities=[1,2,3,4,5],
             readout='t0',cutoff=a.cutoff,noise=0,noise_seed=s.SEED,camera_seed=20261231)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    (out/'environment.txt').write_text(json.dumps(info,indent=2))
    (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
    (out/'notes.md').write_text('Training ablations with gradient t0 only. Cases s1 to s5 use their named severity. Matched count for clusters and surface. Same-mask and cached B1 calls are excluded from times. Camera trials reuse partial cloud samples.\n')
    blocks={}
    for k in CASES:
        guard()
        cam=k in s.CAM
        key=ids+r.KINDS.index(target(k))*stride
        cached_z=cached(spec,ds,k,ids,y,read)
        x=panel[k if cam else 'original'][idx]
        bg=panel['background'][idx] if k=='s5' else None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        rows=[];active=[];calls=[];elapsed=[];masks=[]
        for i,uid in enumerate(ids):
            guard()
            then=time.monotonic()
            z,flags=inputs(x[i],uid,k)
            if bg is not None:np.testing.assert_array_equal(z,bg[i])
            def predict(pts):
                guard()
                return one(ds,env,pts,target(k),int(key[i]),only_f=True)
            scores,n=evaluate(z,flags,k,predict,None if cached_z is None else cached_z[i])
            assert np.isfinite(scores).all() and scores.shape==(len(s.VIEWS if cam else s.FILTERS),r.DIMS[ds])
            rows.append(scores);active.append(flags if cam else ~flags.all(1));calls.append(n)
            masks.append(np.asarray(z) if cam else np.packbits(flags,axis=1))
            elapsed.append(time.monotonic()-then)
            if i==0 or (i+1)%5==0 or i+1==len(ids):
                old.show('STRESS',ds,k,i+1,len(ids),sum(calls),round(time.monotonic()-start,1))
        b=blocks[k]=dict(ids=ids,labels=y,keys=key,condition=k,dataset=ds,logits=np.stack(rows),
                         methods=s.VIEWS if cam else s.FILTERS,active=np.stack(active),calls=np.array(calls),
                         audit=np.stack(masks),elapsed=elapsed,seconds=time.monotonic()-start,
                         peak_mib=torch.cuda.max_memory_allocated()/2**20)
        path=out/(k+'.npz')
        with path.open('xb') as f:np.savez_compressed(f,**b)
        old.show('BLOCK_READY',ds,k,old.digest(path))
    for name,body in tables(ds,a.output.name,blocks).items():(out/name).write_text(body)
    old.show('DOMAIN_READY',ds)
