"""Apply the identical fixed geometric prefilter to the two DGCNN comparators."""
import json
import sys
import time
import numpy as np
from . import policy as p
from .rules import spatial,RULE

r=p.r
METHODS=('aligned','CF30','source_filtered','cf_filtered','grad_filtered','prox_filtered')
COUNTS=dict(modelnet=92,scan=123)


def baseline(b):
    z=p.results(b['base'],b['extra'],b['filtered'],b['partial'],b['variants'])
    return np.stack([z[m] for m in ('aligned','CF30','aligned','CF30','filtered','prox_filtered')],axis=1)


def tables(ds,rid,blocks):
    x=np.stack([blocks[k]['logits'] for k in r.KINDS])
    scores={m:x[:,:,i] for i,m in enumerate(METHODS)}
    y=blocks['original']['labels']
    comparisons=[('source_filtered','aligned'),('cf_filtered','CF30')]
    comparisons.extend((m,ref) for m in ('grad_filtered','prox_filtered') for ref in ('cf_filtered','source_filtered'))
    pairs=r.paired(scores,y,comparisons,ds,groups=p.GROUPS)
    per=[];summary=[]
    for label,idx in {**{k:[i] for i,k in enumerate(r.KINDS)},**p.GROUPS}.items():
        samples=[blocks[r.KINDS[j]] for j in idx]
        for name,v in scores.items():
            hit=v[idx].argmax(-1)==y[None]
            (per if label in r.KINDS else summary).append(dict(run_id=rid,dataset=ds,group=label,method=name,
               n=hit.size,correct=int(hit.sum()),accuracy_pct=round(100*float(hit.mean()),6),
               filtered=sum(int(b['changed'].sum()) for b in samples),
               seconds_shared=round(sum(float(b['seconds']) for b in samples),4),
               peak_mib_shared=max(float(b['peak_mib']) for b in samples)))
    return dict(zip(('summary.csv','per_corruption.csv','paired.csv'),map(r.csv_text,(summary,per,pairs))))


def run(a,spec,info,env,guard,one):
    import torch
    from .replay import main,read,old
    x=main.x
    cf=main.load_cf(a.folder/'official',env[0])
    cache=spec['dgcheck']
    assert cache['boot']==a.boot and cache['inputs']==a.inputs and cache['datasets']==a.datasets==['modelnet','scan']
    for ds in a.datasets:
        panel,_,stride=old.inputs(a.folder,ds,False)
        ids,y=panel['ids'],panel['labels']
        out=a.output/ds
        out.mkdir()
        cfg=dict(run_id=a.output.name,dataset=ds,source=a.source,inputs=a.inputs,states=spec['weights'],
            ids=ids.tolist(),seed=0,stride=stride,methods=METHODS,kinds=r.KINDS,policy=main.shape.POLICY,
            step='.1/1.2',rule=RULE,batch=1,severity=5,readout='t0',cutoff=a.cutoff,noise=0,
            cf=main.shape.CF_OPTIONS,parent=cache['rid'])
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
        (out/'environment.txt').write_text(json.dumps(info,indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (out/'notes.md').write_text('Additional B1 filtered CF30 and source calls only on changed points. Both XYZ arms cached. Gradient reads t0. Proximal reads t20/10/0 mean probabilities. No camera.\n')
        blocks={}
        for k in r.KINDS:
            guard()
            saved=read(cache,ds,k)
            for tag,v in [('ids',ids),('labels',y),('keys',ids+stride*r.KINDS.index(k))]:
                np.testing.assert_array_equal(saved[tag],v)
            z=baseline(saved)
            raw=panel[k]
            changed=saved['filtered']
            active=np.flatnonzero(changed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            for j,i in enumerate(active):
                guard()
                keep,_,_=spatial(raw[i])
                assert not keep.all()
                z[i,2:4]=one(ds,env,raw[i][keep],k,int(saved['keys'][i]),cache=cf,only_f='equal')
                if j%10==0 or j+1==len(active):old.show('EQUAL',ds,k,j+1,len(active),round(time.monotonic()-start,1))
            assert np.isfinite(z).all()
            result=blocks[k]=dict(dataset=ds,condition=k,ids=ids,labels=y,keys=saved['keys'],methods=METHODS,
                  changed=changed,logits=z,seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            path=out/(k+'.npz')
            with path.open('xb') as f:np.savez_compressed(f,**result)
            old.show('BLOCK_READY',ds,k,old.digest(path))
        assert sum(b['changed'].sum() for b in blocks.values())==COUNTS[ds]
        for name,body in tables(ds,a.output.name,blocks).items():(out/name).write_text(body)
        panel.close()
        old.show('DOMAIN_READY',ds)


def verify(root,ds,plan,spec,cfg,log,panel):
    from .stress_verify import read
    from .submit import HERE
    old=spec['dgcheck']
    assert old==json.loads((HERE/'receipt_modelnet_check.json').read_bytes()) and old['rid']==cfg['parent']
    assert old['boot']==plan['boot'] and old['inputs']==plan['inputs'] and old['domains'][ds]['states']==cfg['states']
    assert tuple(cfg['methods'])==METHODS and cfg['cf']['n_update']==30 and cfg['cf']['vote']==1
    blocks={}
    with np.load(panel) as data:
        assert data['ids'].tolist()==cfg['ids']
        for k in r.KINDS:
            path=root/ds/(k+'.npz')
            token=' BLOCK_READY '+ds+' '+k+' '+p.digest(path)
            assert sum(l.endswith(token) for l in log)==1
            saved=read(old,ds,k)
            with np.load(path) as f:b=blocks[k]=dict(f)
            assert tuple(b['methods'])==METHODS and str(b['dataset'])==ds and str(b['condition'])==k
            for m in ('ids','labels','keys'):np.testing.assert_array_equal(saved[m],b[m])
            changed=np.array([not spatial(x)[0].all() for x in data[k]])
            np.testing.assert_array_equal(changed,b['changed'])
            np.testing.assert_array_equal(changed,saved['filtered'])
            u=baseline(saved)
            z=b['logits']
            assert z.shape==u.shape and np.isfinite(z).all() and z.dtype==np.float32
            assert 0<float(b['seconds'])<np.inf and 0<float(b['peak_mib'])<np.inf
            np.testing.assert_array_equal(z[~changed],u[~changed])
            np.testing.assert_array_equal(z[:,[0,1,4,5]],u[:,[0,1,4,5]])
    assert sum(b['changed'].sum() for b in blocks.values())==COUNTS[ds]
    for name,body in tables(ds,root.name,blocks).items():assert (root/ds/name).read_text()==body,name
    print('Equal prefilter',ds,COUNTS[ds],'verified')
