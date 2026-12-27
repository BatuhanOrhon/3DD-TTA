"""Recompute top-1 and paired changes from the saved object scores, without a model."""
import csv
from io import StringIO

import numpy as np

METHODS = ('source','A','B','C','D','E','F','wide','rechecked')
HALF = ('source','G','H','I')
KINDS = ('original','uniform','gaussian','impulse','upsampling','background','rotation','shear',
         'cutout','density','density_inc','distortion','distortion_rbf','distortion_rbf_inv','occlusion','lidar')
CONTRASTS = (('D','A'),('F','C'),('C','A'),('F','D'),('C','B'),('F','E'),('E','D'),('B','A'),
             ('wide','F'),('rechecked','F'),('rechecked','wide'),('F','source'),('D','source'))


def csv_text(rows):
    f=StringIO()
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def validate(ds,k,ids,labels,b):
    n=len(ids)
    assert ds in ('modelnet','scan') and k in KINDS and n==len(set(ids))>0
    assert str(b['dataset'])==ds and str(b['condition'])==k
    assert np.array_equal(b['ids'],ids) and np.array_equal(b['labels'],labels)
    assert np.array_equal(b['keys'],np.asarray(ids)+KINDS.index(k)*(9840 if ds=='modelnet' else 2309))
    methods=tuple(b['methods'])
    assert methods in (METHODS,HALF)
    moves,z=b['moves'],b['logits']
    assert moves.shape==(n,len(methods)) and moves.dtype==np.bool_
    assert z.shape==(n,len(methods),40 if ds=='modelnet' else 15)
    assert z.dtype==np.float32 and np.isfinite(z).all() and np.isin(labels,np.arange(z.shape[2])).all()
    assert not moves[:,[0,1,4] if methods==METHODS else [0,1]].any()
    triples=((1,2,3),(4,5,6),(4,7,8)) if methods==METHODS else ((1,2,3),)
    for a,c,d in triples:
        assert (moves[:,c] | ~moves[:,d]).all()
        assert np.array_equal(z[:,d],np.where(moves[:,d,None],z[:,c],z[:,a]))
        assert np.array_equal(z[~moves[:,c],c],z[~moves[:,c],a])
    assert 0<float(b['seconds'])<np.inf and 0<=float(b['peak_mib'])<np.inf


def tables(ds,rid,parts):
    keys=tuple(k for k in KINDS if k in parts)
    assert len(keys)==len(parts)
    methods=tuple(parts[keys[0]]['methods'])
    assert methods in (METHODS,HALF) and all(tuple(parts[k]['methods'])==methods for k in keys)
    pairs=CONTRASTS if methods==METHODS else (('I','G'),('I','H'),('H','G'),('I','source'))
    hit=np.stack([parts[k]['logits'].argmax(-1)==parts[k]['labels'][:,None] for k in keys])
    moves=np.stack([parts[k]['moves'] for k in keys])
    for k in keys:
        assert np.array_equal(parts[k]['ids'],parts[keys[0]]['ids'])
        assert np.array_equal(parts[k]['labels'],parts[keys[0]]['labels'])
    groups={k:[k] for k in keys}
    if keys==KINDS:
        groups.update(all15=keys[1:],other14=[k for k in keys[1:] if k!='rotation'])
    per,summary,paired=[],[],[]
    n=hit.shape[1]
    draws=np.random.default_rng(20261229).multinomial(n,np.full(n,1/n),size=10000).astype(float)/n
    for name,items in groups.items():
        indices=[keys.index(k) for k in items]
        v=hit[indices]
        prefix=dict(run_id=rid,dataset=ds,group=name,n=n*len(items))
        base=dict(prefix,seconds_shared=sum(float(parts[k]['seconds']) for k in items),
                  peak_mib_shared=max(float(parts[k]['peak_mib']) for k in items))
        for j,m in enumerate(methods):
            row=dict(base,method=m,correct=int(v[:,:,j].sum()),accuracy_pct=100*v[:,:,j].mean(),
                     moved=int(moves[indices,:,j].sum()))
            if name in keys: per.append(row)
            if name not in keys or name=='original' or keys!=KINDS: summary.append(row)
        ij=np.array([[methods.index(a),methods.index(b)] for a,b in pairs])
        d=v[:,:,ij[:,0]].astype(int)-v[:,:,ij[:,1]]
        # F-D minus C-A, preserving all four decisions and every condition per object.
        changes=d
        comparisons=pairs
        if methods==METHODS:
            changes=np.concatenate([d,(d[:,:,3]-d[:,:,2])[:,:,None]],axis=2)
            comparisons=pairs+(('F-D','C-A'),)
        means=100*changes.mean(0)
        limits=np.quantile(draws@means,[.025,.975],axis=0)
        for j,(a,b) in enumerate(comparisons):
            paired.append(dict(prefix,method=a,reference=b,pp=means[:,j].mean(),
                    lo=limits[0,j],hi=limits[1,j],fixes=int((d[:,:,j]>0).sum()) if j<len(ij) else '',
                    losses=int((d[:,:,j]<0).sum()) if j<len(ij) else ''))
    return {name:csv_text(rows) for name,rows in
            [('per_corruption.csv',per),('summary.csv',summary),('paired.csv',paired)]}
