"""Score each additional trajectory once. Unchanged inputs always reuse the frozen parent."""
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch

from knowledge.evidence.xyz_transfer_20261226 import worker as main
from knowledge.evidence.xyz_transfer_20261226.camera import ROT
from . import policy as p
from .rules import ARMS,RULE,spatial,component_keep,mean_logprob
from .tables import validate

old=main.old


def read(receipt,ds,k):
    rid=receipt['rid']
    path=Path('/content')/('work_'+rid)/rid/ds/(k+'.npz')
    assert old.digest(path)==receipt['domains'][ds]['sha'][path.name]
    with np.load(path) as b:return dict(b)


def run(a,spec,info,env,guard,one):
    parent=spec['parent']
    assert parent['boot']==a.boot and parent['inputs']==a.inputs and parent['datasets']==a.datasets
    assert spec['choice']['winner'] in p.CAND and tuple(spec['kinds'])==p.r.KINDS
    for ds in a.datasets:
        shape=ds=='shapenet'
        if shape:
            root=Path('/content/shapenet_c')
            ids=p.r.SHAPE_IDS
            y=main.load_array(root,main.assets.LABEL).reshape(-1)[ids]
        else:
            panel,_,stride=old.inputs(a.folder,ds,False)
            ids,y=panel['ids'],panel['labels']
            assert stride==p.r.STRIDES[ds] and spec['pilot']['boot']==a.boot
        out=a.output/ds
        out.mkdir()
        cfg=dict(run_id=a.output.name,dataset=ds,source=a.source,inputs=a.inputs,states=spec['weights'],
            ids=ids.tolist(),seed=0,stride=p.r.STRIDES[ds],methods=[*p.BASE,*p.CAND,*p.CONTROLS],kinds=p.r.KINDS,
            policy=main.shape.POLICY,step='.1/1.2',rule=RULE,selection=spec['choice']['winner'],
            batch=1,severity=5,readout='t0',cutoff=a.cutoff,noise=0,parent=parent['rid'])
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
        (out/'environment.txt').write_text(json.dumps(info,indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (out/'notes.md').write_text('Fixed post-hoc replay. Cached source, CF30, F and matching pilot interventions. Times only cover added work. Prox uses t20, t10 and t0 mean probabilities with native proximal SCD. Source confidence controls are ineligible.\n')
        blocks={}
        for k in spec['kinds']:
            guard()
            ref=read(parent,ds,k)
            p.r.validate(ds,k,ref,ids,y)
            base=ref['logits'][:,[p.r.methods(ds).index(m) for m in p.BASE]]
            extra=base[:,2].copy()
            variants=[]
            probes=[]
            grad_probes=[]
            raw=main.load_array(root,main.assets.data_file(k))[ids] if shape else panel[k]
            reuse={}
            if not shape and k in spec['pilot']['kinds']:
                b=read(spec['pilot'],ds,k)
                pos=np.searchsorted(ids,b['ids'])
                validate(ds,k,b,ids[pos],y[pos])
                np.testing.assert_array_equal(base[pos],b['logits'][:,:3])
                reuse={j:i for i,j in enumerate(pos)}
            flags=[]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            for j,(cloud,key) in enumerate(zip(raw,ref['keys'])):
                guard()
                keep,partial,_=spatial(cloud)
                filtered=not keep.all()
                active=filtered or partial
                used=j in reuse
                if used:
                    idx=reuse[j]
                    assert b['partial'][idx]==partial and b['removed'][idx]==int((~keep).sum())
                    if active:extra[j]=b['logits'][idx,ARMS.index('filtered' if filtered else 'inverse')]
                    variants.append(b['logits'][idx,[ARMS.index(m) for m in p.EXTRA]])
                    probes.append(b['prox_probes'][idx])
                    grad_probes.append(one(ds,env,cloud,k,int(key),only_f='grad_trace'))
                else:
                    trace=one(ds,env,cloud,k,int(key),only_f='trace')
                    probes.append(trace)
                    pm=mean_logprob(trace)
                    pm_view=graph_pm=pm
                    graph=base[j,2]
                    if active:
                        points=cloud[keep] if filtered else cloud@ROT.T.astype('float32')
                        extra[j]=one(ds,env,points,k,int(key),only_f=True)
                        pm_view=one(ds,env,points,k,int(key),only_f='prox')
                    if filtered:
                        keep2=component_keep(cloud)
                        if np.array_equal(keep,keep2):
                            graph,graph_pm=extra[j],pm_view
                        elif not keep2.all():
                            graph=one(ds,env,cloud[keep2],k,int(key),only_f=True)
                            graph_pm=one(ds,env,cloud[keep2],k,int(key),only_f='prox')
                    variants.append(np.stack([graph,pm,pm_view,graph_pm]))
                flags.append((filtered,partial,used))
                if j==0 or (j+1)%8==0 or j+1==len(ids):
                    old.show('CHECK',ds,k,j+1,len(ids),np.sum(flags,0).tolist(),round(time.monotonic()-start,1))
            filtered,partial,used=np.asarray(flags,dtype=bool).T
            assert np.isfinite(extra).all() and not (filtered & partial).any()
            data=blocks[k]=dict(ids=ids,labels=y,keys=ref['keys'],condition=k,dataset=ds,base=base,extra=extra,
                variants=np.stack(variants),prox_probes=np.stack(probes),
                filtered=filtered,partial=partial,reused=used,seconds=time.monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
            if reuse:
                data['grad_probes']=np.stack(grad_probes)
                assert data['grad_probes'].shape==data['prox_probes'][used].shape and np.isfinite(data['grad_probes']).all()
            path=out/(k+'.npz')
            with path.open('xb') as f:np.savez_compressed(f,**data)
            old.show('BLOCK_READY',ds,k,old.digest(path))
        for f,body in p.tables(ds,a.output.name,blocks).items():(out/f).write_text(body)
        if not shape:panel.close()
        old.show('DOMAIN_READY',ds)
