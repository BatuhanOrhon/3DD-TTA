"""Subject-paired top-1 transitions. Preserve every condition for each resampled subject."""
import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.report import KINDS, csv_text

SYSTEM=('xyz_filtered','cf_filtered','surface52','CF30')
NOISE=('zero_60','half_60','full_60')
AUDIT=('surface52','CF30','cf_filtered','aligned','source_filtered',*NOISE)
GROUPS={'all15':KINDS[1:],
        'no_rotation':[k for k in KINDS[1:] if k!='rotation'],
        'no_background':[k for k in KINDS[1:] if k!='background'],
        'no_camera':KINDS[1:-2]}


def tables(rid,ds,blocks):
    first=next(iter(blocks.values()))
    methods=tuple(first['methods'])
    balanced=tuple(blocks) in (KINDS,KINDS[1:]) and all(np.array_equal(b['ids'],first['ids']) for b in blocks.values())
    groups={k:[k] for k in blocks}
    if balanced:
        groups.update(GROUPS)
    comparisons=[(0,1),(2,3),(0,2),(1,3)] if methods==SYSTEM else [
        (i,j) for i in range(len(methods)) for j in range(i+1,len(methods))]
    per,summary,paired=[],[],[]
    draws={}
    for group,keys in groups.items():
        a=np.stack([blocks[k]['logits'].argmax(-1)==blocks[k]['labels'][:,None] for k in keys]).astype(int)
        n=a.shape[1]
        if n not in draws:
            draws[n]=np.random.default_rng(20261227).multinomial(n,np.full(n,1/n),size=10000)/n
        info=dict(run_id=rid,dataset=ds,group=group,objects=n,n=n*len(keys))
        for i,name in enumerate(methods):
            hit=a[:,:,i]
            row=dict(info,method=name,correct=int(hit.sum()),accuracy_pct=float(100*hit.mean()))
            if group in blocks:
                per.append(row)
            if group not in blocks or group=='original' or not balanced:
                summary.append(row)
        def contrast(left,right,d,transition=True):
            lo,hi=np.percentile(draws[n]@(100*d.mean(0)),[2.5,97.5])
            paired.append(dict(info,method=left,control=right,
                gain=int((d>0).sum()) if transition else '',loss=int((d<0).sum()) if transition else '',
                net=int(d.sum()),diff_pp=100*d.mean(),lo=lo,hi=hi))
        for i,j in comparisons:
            contrast(methods[i],methods[j],a[:,:,i]-a[:,:,j])
        if methods==SYSTEM:
            contrast('xyz_filter_effect','cf_filter_effect',a[:,:,0]-a[:,:,2]-a[:,:,1]+a[:,:,3],False)
    if not paired:
        paired=[dict(run_id=rid,dataset=ds,status='single arm, compare after matching')]
    return {k+'.csv':csv_text(v) for k,v in [('summary',summary),('per_corruption',per),('paired',paired)]}
