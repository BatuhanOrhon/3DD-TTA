"""Prior transfer. Hold the ShapeNet head, geometry contract and 64 test IDs fixed."""
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile
from hashlib import sha256
import numpy as np
from . import policy as p
from .rules import component_keep,spatial

NAME='checkpoints/diffusion_model_transformer_modelnet40.npy'
WEIGHT='b64841d022e08b1a89f58dd9b16d9023e00be52fbca3dca735d5798362bb5a5a'
METHODS=('aligned','CF30_shape','XYZ_shape','CF30_mn','XYZ_mn')
FILTERED=('filtered_source','filtered_CF30_shape','XYZ_shape','filtered_CF30_mn','XYZ_mn')
SEED=20270102


def positions(half):
    assert half in ('a','b')
    order=np.random.default_rng(SEED).permutation(64)
    return np.sort(order[:32] if half=='a' else order[32:])


def swap(env,archive,expected):
    import torch
    assert env.wrapped.module is env.prior and p.digest(archive)==expected
    with ZipFile(archive) as z:
        assert z.namelist().count(NAME)==1 and z.getinfo(NAME).file_size==159801477
        contents=z.read(NAME)
    assert sha256(contents).hexdigest()==WEIGHT
    state=torch.load(io.BytesIO(contents),map_location='cpu',weights_only=True)
    assert len(state)==158 and torch.equal(state['gamma.gamma'],env.prior.gamma.gamma.detach().cpu())
    env.prior.load_state_dict(state,strict=True)
    assert not env.prior.training and not env.head.training


def modelnet_view(one,env,raw,k,key,winner):
    from knowledge.evidence.xyz_transfer_20261226.camera import ROT
    assert winner in p.CAND
    cf=one('shapenet',env,raw,k,key,only_f='cf')
    keep,partial,_=spatial(raw)
    use='prox' if winner.startswith('prox') else True
    if not keep.all() and winner.endswith('graph'):
        keep=component_keep(raw)
    if winner=='prox':keep=np.ones(len(raw),bool)
    z=one('shapenet',env,raw[keep],k,key,only_f=use)
    extra=partial and winner.endswith('combined')
    if extra:
        inv=one('shapenet',env,raw@ROT.T.astype('float32'),k,key,only_f=use)
        z=p.decide(z[None],inv[None])[0]
    return cf,z,int((~keep).sum()),bool(extra)


def original(b,winner,idx):
    scores=p.results(b['base'],b['extra'],b['filtered'],b['partial'],b['variants'])
    return np.stack([scores[m][idx] for m in ('aligned','CF30',winner)],axis=1)


def tables(rid,blocks,methods=METHODS):
    y=blocks['original']['labels']
    assert len(y) in (32,64)
    z=np.stack([blocks[k]['logits'] for k in p.r.KINDS])
    scores={m:z[:,:,j] for j,m in enumerate(methods)}
    pairs=[(methods[i],methods[j]) for i,j in ((2,1),(4,3),(4,2),(3,1))]
    if methods==FILTERED:pairs.extend((m,methods[0]) for m in methods[1:])
    paired=p.r.paired(scores,y,pairs,'shapenet',groups=p.GROUPS)
    hit=(z.argmax(-1)==y[None,:,None]).astype('int32')
    delta=hit[:,:,4]-hit[:,:,3]-hit[:,:,2]+hit[:,:,1]
    rng=np.random.default_rng(p.r.SEED)
    w=rng.multinomial(len(y),np.ones(len(y))/len(y),size=10000)/len(y)
    summary=[];per=[]
    for group,ix in {**{k:[i] for i,k in enumerate(p.r.KINDS)},**p.GROUPS}.items():
        d=100*delta[ix].mean(0)
        lo,hi=np.quantile(w@d,[.025,.975])
        items=[blocks[p.r.KINDS[i]] for i in ix]
        for j,m in enumerate(methods):
            v=hit[ix,:,j]
            (per if group in p.r.KINDS else summary).append(dict(run_id=rid,group=group,method=m,
                n=v.size,correct=int(v.sum()),accuracy_pct=round(float(v.mean()*100),6),
                change_in_gap_pp=round(float(d.mean()),6),change_lo=round(float(lo),6),change_hi=round(float(hi),6),
                seconds_shared=round(sum(float(b['seconds']) for b in items),4),
                peak_mib_shared=max(float(b['peak_mib']) for b in items)))
    return dict(zip(('summary.csv','per_corruption.csv','paired.csv'),map(p.r.csv_text,(summary,per,paired))))


def merge(parts):
    order=np.argsort(np.concatenate([b['ids'] for b in parts]))
    merged={m:np.concatenate([b[m] for b in parts])[order] for m in ('ids','labels','keys','logits')}
    np.testing.assert_array_equal(merged['ids'],p.r.SHAPE_IDS)
    return merged


def control(one,env,other,points,k,key,baseline):
    keep,_,_=spatial(points)
    row=baseline.copy()
    if not keep.all():
        for j,network,mode in [(0,env,'aligned'),(1,env,'cf'),(3,other,'cf')]:
            row[j]=one('shapenet',network,points[keep],k,key,only_f=mode)
    return row,int((~keep).sum())


def run(a,spec,info,env,guard,one):
    import torch
    from .replay import main,read,old
    ds='shapenet'
    parent=spec['matched']
    half=spec['cross']
    filtered=half=='filter'
    methods=FILTERED if filtered else METHODS
    idx=np.arange(64) if filtered else positions(half)
    if filtered:
        import copy
        other=copy.copy(env)
        other.wrapped=copy.deepcopy(env.wrapped)
        other.prior=other.wrapped.module
        swap(other,Path('/content')/('work_'+spec['modelnet_rid'])/'inputs.zip',main.x.INPUT)
        assert main.x.source.model_hash(other.prior)==spec['alt_states'][0]
        assert env.head is other.head and spec['weights'][1]==spec['alt_states'][1]
        assert all(m['boot']==a.boot and m['inputs']==a.inputs for m in spec['paired'])
    winner=spec['choice']['winner']
    assert parent['boot']==a.boot and parent['inputs']==a.inputs and parent['datasets']==[ds]
    assert parent['check'] and spec['prior_hash']==WEIGHT
    root=Path('/content/shapenet_c')
    ids=p.r.SHAPE_IDS[idx]
    y=main.load_array(root,main.assets.LABEL).reshape(-1)[ids]
    out=a.output/ds
    out.mkdir()
    cfg=dict(run_id=a.output.name,dataset=ds,source=a.source,inputs=a.inputs,states=spec['weights'],
             ids=ids.tolist(),seed=0,stride=p.r.STRIDES[ds],methods=methods,kinds=p.r.KINDS,
             policy=main.shape.POLICY,cf=main.shape.CF_OPTIONS,selection=winner,half=half,subset_seed=SEED,
             batch=1,severity=5,cutoff=a.cutoff,noise=0,parent=parent['rid'],weight=WEIGHT)
    if filtered:cfg.update(single='prox_filtered',alt_states=spec['alt_states'],paired=[m['rid'] for m in spec['paired']])
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    (out/'environment.txt').write_text(json.dumps(info,indent=2))
    (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
    (out/'notes.md').write_text('Equal prefilter on aligned source and both CF30 priors. Primary XYZ scores cached. Also record both priors without the camera alternative. Times cover new work only.\n' if filtered else 'Only the prior changed. Cached ShapeNetCore CF30 and selected XYZ, same frozen Point-MAE and input keys. Shared seconds cover only new prior.\n')
    blocks={}
    for k in p.r.KINDS:
        guard()
        b=read(parent,ds,k)
        raw=main.load_array(root,main.assets.data_file(k))[ids]
        for m,v in [('ids',ids),('labels',y),('keys',ids+p.r.STRIDES[ds]*p.r.KINDS.index(k))]:
            np.testing.assert_array_equal(b[m][idx],v)
        prior=original(b,winner,idx)
        if filtered:
            cached=merge([read(m,ds,k) for m in spec['paired']])
            for field in ('ids','labels','keys'):np.testing.assert_array_equal(b[field],cached[field])
            np.testing.assert_array_equal(cached['logits'][:,:3],prior)
            single=cached['logits'][:,[2,4]].copy()
            single[:,0]=original(b,'prox_filtered',idx)[:,2]
        keys=b['keys'][idx]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        rows=[];elapsed=[];removed=[];paired=[]
        for j,(key,points) in enumerate(zip(keys,raw)):
            guard()
            then=time.monotonic()
            if filtered:
                row,n=control(one,env,other,points,k,int(key),cached['logits'][j])
                if b['partial'][j]:
                    assert n==0
                    single[j,1]=one(ds,other,points,k,int(key),only_f='prox')
                extra=False
            else:
                cf,z,n,extra=modelnet_view(one,env,points,k,int(key),winner)
                row=np.concatenate([prior[j],np.stack([cf,z])])
            assert row.shape==(5,55) and np.isfinite(row).all()
            rows.append(row);removed.append(n);paired.append(extra)
            elapsed.append(time.monotonic()-then)
            if j==0 or (j+1)%4==0:old.show('TRANSFER',half,k,j+1,len(ids),round(time.monotonic()-start,1))
        result=blocks[k]=dict(ids=ids,labels=y,keys=keys,condition=k,methods=methods,
                logits=np.stack(rows),removed=removed,extra=paired,elapsed=elapsed,
                seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if filtered:
            assert np.isfinite(single).all()
            np.testing.assert_array_equal(single[~b['partial']],cached['logits'][~b['partial']][:,[2,4]])
            result.update(single=single,partial=b['partial'])
        path=out/(k+'.npz')
        with path.open('xb') as f:np.savez_compressed(f,**result)
        old.show('BLOCK_READY',ds,k,old.digest(path))
    if filtered:
        assert main.x.source.model_hash(other.prior)==spec['alt_states'][0]
        assert sum(np.count_nonzero(b['removed']) for b in blocks.values())==61
        assert sum(np.count_nonzero(b['partial']) for b in blocks.values())==189
    for name,body in tables(a.output.name,blocks,methods).items():(out/name).write_text(body)
    old.show('DOMAIN_READY',ds)
