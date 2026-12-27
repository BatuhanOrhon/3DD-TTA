"""Rebuild every paired comparison from prediction blocks. All views share object IDs."""
import numpy as np
from .scores import KINDS, SEED, GROUPS, csv_text, decide, paired

SHAPE_IDS = np.sort(np.random.default_rng(SEED).choice(np.arange(1,10261),64,replace=False))
BASE = ('aligned','CF9','CF30','F')
DIMS = {'modelnet':40,'scan':15,'shapenet':55}
STRIDES = {'modelnet':9840,'scan':2309,'shapenet':10261}


def methods(ds):
    return ('source',*BASE) if ds=='shapenet' else (*BASE,'observed','noPCA')


def probability_mean(z):
    assert z.shape[-2:]==(3,55) and np.isfinite(z).all()
    p=z.astype('float64')
    p=np.exp(p-p.max(-1,keepdims=True))
    return (p/p.sum(-1,keepdims=True)).mean(-2)


def validate(ds,kind,b,ids,labels):
    n=len(ids)
    assert n in (64,120) and np.all(np.diff(ids)>0) and 0<=ids.min()<=ids.max()<STRIDES[ds]
    assert str(b['dataset'])==ds and str(b['condition'])==kind and tuple(b['methods'])==methods(ds)
    if ds=='shapenet':
        np.testing.assert_array_equal(ids,SHAPE_IDS)
    for name,v in [('ids',ids),('labels',labels),('keys',ids+KINDS.index(kind)*STRIDES[ds])]:
        np.testing.assert_array_equal(b[name],v)
    assert labels.shape==(n,) and np.isin(labels,np.arange(DIMS[ds])).all()
    z=b['logits']
    assert z.shape==(n,len(methods(ds)),DIMS[ds]) and z.dtype==np.float32 and np.isfinite(z).all()
    assert b['elapsed'].shape==(n,) and (b['elapsed']>0).all() and np.isfinite(b['elapsed']).all()
    assert 0<float(b['seconds'])<np.inf and 0<=float(b['peak_mib'])<np.inf
    if ds=='shapenet':
        moved=b['moved']
        assert moved.shape==(n,) and moved.dtype==np.bool_
        if 'noPCA' in b:
            assert b['noPCA'].shape==(n,55) and np.isfinite(b['noPCA']).all()
            assert b['checked'].shape==(n,) and b['checked'].dtype==np.bool_
            assert np.all(b['checked'][moved]) and b['checked'].sum()==min(n,moved.sum()+1)
            np.testing.assert_array_equal(b['noPCA'][~moved],z[~moved,-1])
        if 'probes' in b:
            v,plain=b['probes'],b['plain_move']
            assert v.shape==(n,2,3,55) and v.dtype==np.float32 and np.isfinite(v).all()
            assert plain.shape==(n,) and plain.dtype==np.bool_ and (plain | ~moved).all()
            np.testing.assert_array_equal(v[~plain,1],v[~plain,0])
            np.testing.assert_array_equal(v[:,0,-1],b['noPCA'])
            np.testing.assert_array_equal(v[np.arange(n),moved.astype(int),-1],z[:,-1])
    else:
        assert b['moved'].shape==(n,2) and b['moved'].dtype==np.bool_
        for j in (0,1):
            same=~b['moved'][:,j]
            np.testing.assert_array_equal(z[same,3+j],z[same,5])
        if kind in ('occlusion','lidar'):
            assert b['inverse'].shape==(n,DIMS[ds]) and np.isfinite(b['inverse']).all()


def tables(ds,rid,blocks):
    names=methods(ds)
    y=blocks['original']['labels']
    a=np.stack([blocks[k]['logits'] for k in KINDS])
    scores={name:a[:,:,i] for i,name in enumerate(names)}
    for tag in ('CF9','CF30','F'):
        scores[tag+'_guard']=decide(scores['aligned'],scores[tag])
    contrasts=[('F','CF30'),('F','CF9'),('F','aligned'),('CF30','aligned'),('CF9','aligned'),
               ('F_guard','CF30'),('F_guard','CF30_guard'),('F_guard','CF9_guard'),('F_guard','F'),
               ('F_guard','aligned'),('CF30_guard','CF30')]
    if ds=='shapenet':
        if 'noPCA' in blocks['original']:
            scores['noPCA']=np.stack([blocks[k]['noPCA'] for k in KINDS])
            contrasts.append(('F','noPCA'))
        if 'probes' in blocks['original']:
            values=np.stack([blocks[k]['probes'] for k in KINDS])
            accepted=np.stack([blocks[k]['moved'] for k in KINDS])
            scores['plain']=values[:,:,1,-1]
            off,plain=probability_mean(values).transpose(2,0,1,3)
            scores.update(noPCA_PM=off,plain_PM=plain,F_PM=np.where(accepted[...,None],plain,off))
            contrasts.extend((m,'CF30') for m in ('noPCA','plain','noPCA_PM','plain_PM','F_PM'))
            contrasts.extend((m+'_PM',m) for m in ('noPCA','plain','F'))
            contrasts.extend([('F','plain'),('F_PM','plain_PM'),('F_PM','noPCA_PM')])
        contrasts.extend([('F','source'),('CF30','source'),('aligned','source')])
    else:
        contrasts.extend([('F','observed'),('F','noPCA'),('observed','noPCA')])
    summary,per=[],[]
    for g,ix in {**{k:[i] for i,k in enumerate(KINDS)},**GROUPS}.items():
        items=[blocks[KINDS[j]] for j in ix]
        for tag,v in scores.items():
            hit=v[ix].argmax(-1)==y[None,:]
            dest=per if g in KINDS else summary
            dest.append(dict(run_id=rid,dataset=ds,group=g,method=tag,n=hit.size,correct=int(hit.sum()),
                             accuracy_pct=round(100*float(hit.mean()),6),
                             seconds_shared=round(sum(float(b['seconds']) for b in items),4),
                             peak_mib_shared=max(float(b['peak_mib']) for b in items)))
    return {'summary.csv':csv_text(summary),'per_corruption.csv':csv_text(per),
            'paired.csv':csv_text(paired(scores,y,contrasts,ds))}
