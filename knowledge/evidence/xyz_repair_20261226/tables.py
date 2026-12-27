"""Recompute the pilot counts from matched logits. Fixed labels appear only in evaluation."""
import numpy as np
from knowledge.evidence.xyz_transfer_20261226 import report as r
from .rules import ARMS,choices,mean_logprob

CORE=('original','background','cutout','occlusion','lidar','distortion_rbf','gaussian','rotation')
SHAPE_STRIDE=100000


def validate(ds,k,b,ids,y):
    n=len(ids)
    assert n==dict(modelnet=40,scan=45,shapenet=32)[ds] and len(np.unique(ids))==n
    assert str(b['dataset'])==ds and str(b['condition'])==k and tuple(b['methods'])==ARMS
    assert y.shape==(n,) and np.isin(y,np.arange(r.DIMS[ds])).all()
    stride=SHAPE_STRIDE if ds=='shapenet' else r.STRIDES[ds]
    assert 0<=min(ids)<=max(ids)<stride
    for item,data in [('ids',ids),('labels',y),('keys',ids+r.KINDS.index(k)*stride)]:
        np.testing.assert_array_equal(b[item],data)
    z=b['logits']
    assert z.shape==(n,len(ARMS),r.DIMS[ds]) and z.dtype==np.float32 and np.isfinite(z).all()
    assert b['prox_probes'].shape==(n,3,r.DIMS[ds]) and np.isfinite(b['prox_probes']).all()
    np.testing.assert_allclose(z[:,ARMS.index('prox')],np.stack([mean_logprob(v) for v in b['prox_probes']]),atol=1e-5)
    np.testing.assert_array_equal(z[:,ARMS.index('prox_t0')],b['prox_probes'][:,-1])
    for item in ('partial','removed','length','dup','tail','sparse','elapsed'):
        assert b[item].shape==(n,) and np.isfinite(b[item]).all()
    assert b['partial'].dtype==np.bool_ and (b['elapsed']>0).all()
    assert (b['removed']>=0).all() and (b['length']>b['removed']).all() and not (b['partial']&(b['removed']>0)).any()
    same=b['removed']==0
    for method in ('filtered','random_drop','graph'):
        np.testing.assert_array_equal(z[same,ARMS.index(method)],z[same,ARMS.index('F')])
    for method in ('prox_filtered','prox_random','prox_graph'):
        np.testing.assert_array_equal(z[same,ARMS.index(method)],z[same,ARMS.index('prox')])
    assert 0<float(b['seconds'])<np.inf and 0<float(b['peak_mib'])<np.inf


def tables(ds,rid,blocks):
    kinds=tuple(blocks)
    assert kinds[:len(CORE)]==CORE and len(set(kinds))==len(kinds)
    y=blocks['original']['labels']
    scores=choices(np.stack([b['logits'] for b in blocks.values()]),np.stack([b['partial'] for b in blocks.values()]))
    pairs=[(m,'F') for m in scores if m!='F']+[(m,'CF30') for m in scores if m not in ('CF30','aligned')]
    pairs.extend([('filtered','random_drop'),('combined_guard','CF30_guard')])
    pairs.extend((m,'prox') for m in ('prox_half','prox_trim80','prox_filtered','prox_graph','prox_combined'))
    pairs.extend([('prox','prox_t0'),('prox_filtered','prox_random'),('graph','filtered'),('prox_graph','prox_filtered')])
    groups={'core7':list(range(1,len(CORE)))}
    if len(kinds)>len(CORE):groups['focused']=list(range(1,len(kinds)))
    paired=r.paired(scores,y,pairs,ds,kinds,groups)
    summary=[];per=[]
    for g,ix in {**{k:[i] for i,k in enumerate(kinds)},**groups}.items():
        items=[blocks[kinds[i]] for i in ix]
        for name,z in scores.items():
            hit=z[ix].argmax(-1)==y[None]
            (per if g in kinds else summary).append(dict(run_id=rid,dataset=ds,group=g,method=name,
                n=hit.size,correct=int(hit.sum()),accuracy_pct=round(100*float(hit.mean()),6),
                filters=sum(int((b['removed']>0).sum()) for b in items),
                partial_views=sum(int(b['partial'].sum()) for b in items),
                seconds_shared=round(sum(float(b['seconds']) for b in items),4),
                peak_mib_shared=max(float(b['peak_mib']) for b in items)))
    return {name+'.csv':r.csv_text(data) for name,data in [('summary',summary),('per_corruption',per),('paired',paired)]}
