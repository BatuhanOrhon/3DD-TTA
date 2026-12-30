"""Apply the frozen choices to recorded branches. No intermediate counterfactual state is used."""
import csv
import json

import numpy as np
from knowledge.evidence.xyz_pose_20261227.rotation import degrees
from .decisions import ROOT, KINDS, NOISE, POSE, block, save, sha, csv_text

GROUPS={'all15':list(range(1,16)), 'rotation':[KINDS.index('rotation')],
        'other14':[i for i,k in enumerate(KINDS) if i and k!='rotation'], 'clean':[0]}
PATHS={'first':('surface','incremental','off'), 'projected':('surface','incremental','off'),
       'T':('t40','t60','t60'), 'N':('t60n7','t60n9','t60'),
       'TN':('t40n7','t60n9','t60'), 'amplitude':('t60','half','t60')}


def replay():
    with (ROOT/'choices.csv').open() as f:
        choices=list(csv.DictReader(f))
    cfg=json.loads((ROOT/'calibration.json').read_bytes())
    assert sha(ROOT/'decisions.py')==cfg['script'] and sha(ROOT/'choices.csv')==cfg['choices']
    contrasts,angles,support,timing,ablation,marginal=[],[],[],[],[],[]
    bounds,per_kind=[],[]
    for ds in ('modelnet','scan'):
        n=40 if ds=='modelnet' else 15
        rows=[r for r in choices if r['dataset']==ds]
        def values(key):
            return np.array([int(r[key]) for r in rows]).reshape(16,n).T
        hits,elapsed,calls,rotation={},{},{},{}
        for k,kind in enumerate(KINDS):
            for run in (POSE,NOISE):
                with block(run,ds,kind) as b:
                    assert np.array_equal(b['keys'],values('key')[:,k]) and np.array_equal(b['ids'],values('id')[:,k])
                    assert np.all(values('id')==values('id')[:,:1])
                    for j,arm in enumerate(b['methods']):
                        hits.setdefault(arm,[]).append((b['logits'][:,j].argmax(1)==b['labels']).astype(float))
                        elapsed.setdefault(arm,[]).append(b['seconds'][:,j]*1000.)
                        calls.setdefault(arm,[]).append(b['calls'][:,j])
                        if arm in ('cf','surface','incremental'):
                            rotation.setdefault(arm,[]).append(degrees(b['matrices'][:,j].astype('d')))
        def convert(d):
            return {a:np.stack(v,1) for a,v in d.items()}
        hits,elapsed,calls,rotation=map(convert,(hits,elapsed,calls,rotation))
        assert all(v.shape==(n,16) for v in hits.values())
        weights=np.random.default_rng(20261227).multinomial(n,np.full(n,1/n),size=10000)/n
        masks=dict(first=values('adjacent_bits')&1,projected=values('projected'),
                   T=values('high'),N=values('high'),TN=values('high'),amplitude=values('half'))
        for group,cols in dict(GROUPS,including_clean=list(range(16))).items():
            for arm,v in rotation.items():
                a=v[:,cols].ravel()
                angles.append(dict(dataset=ds,group=group,arm=arm,n=len(a),mean=a.mean(),
                    p50=np.median(a),p90=np.percentile(a,90),p95=np.percentile(a,95),max=a.max(),
                    over10=int((a>10).sum()),over20=int((a>20).sum())))
            for name in ('adjacent_bits','cumulative_bits'):
                accept=(values(name)[:,cols,None]>>np.arange(8))&1
                support.append(dict(dataset=ds,group=group,mode=name,n=n*len(cols),passed=accept.sum(),
                    any_accepted=accept.any(axis=-1).sum(),**{f'step{j+1}':a for j,a in enumerate(accept.sum((0,1)))}))
            for control in ('off','surface','refresh'):
                a,b=[elapsed[v][:,cols] for v in ('incremental',control)]
                d=a-b
                lo,hi=np.percentile(weights@d.mean(1),[2.5,97.5])
                timing.append(dict(dataset=ds,group=group,control=control,n=a.size,base_ms=b.mean(),r5_ms=a.mean(),
                    delta_ms=d.mean(),delta_pct=100*d.mean()/b.mean(),low=lo,high=hi,
                    base_p95=np.percentile(b,95),r5_p95=np.percentile(a,95)))
            # Fixed-target R1 and R8 differ by seven optimizer iterations, not seven model calls.
            per=(elapsed['r8'][:,cols]-elapsed['r1'][:,cols])/7
            low,high=np.percentile(weights@per.mean(1),[2.5,97.5])
            marginal.append(dict(dataset=ds,group=group,n=per.size,r1_ms=elapsed['r1'][:,cols].mean(),
                                 r8_ms=elapsed['r8'][:,cols].mean(),per_update_ms=per.mean(),low=low,high=high))
            if group=='including_clean':
                continue
            for name,(left,right,base) in PATHS.items():
                z=masks[name].astype(bool)
                score=np.where(z,hits[right],hits[left])[:,cols]
                count=np.where(z,calls[right],calls[left])[:,cols]
                if group=='all15':
                    for j,kind in enumerate(KINDS):
                        used=z[:,j]
                        per_kind.append(dict(dataset=ds,kind=kind,policy=name,n=n,right_selected=used.sum(),
                            correct=int(np.where(used,hits[right][:,j],hits[left][:,j]).sum()),
                            left=int(hits[left][:,j].sum()),right=int(hits[right][:,j].sum()),
                            base=int(hits[base][:,j].sum())))
                if group=='all15' and name!='first':
                    # Label-dependent headroom, for analysis only.
                    a,b=hits[left][:,cols],hits[right][:,cols]
                    upper=np.maximum(a,b).sum()
                    bounds.append(dict(dataset=ds,policy=name,n=a.size,left=left,right=right,
                        left_correct=int(a.sum()),right_correct=int(b.sum()),
                        right_only=int((b>a).sum()),left_only=int((a>b).sum()),
                        routed=int(score.sum()),oracle=int(upper),main=int(hits[base][:,cols].sum())))
                if name=='projected':
                    # Post hoc isolation of the fallback on the already frozen decision mask.
                    without=np.where(z,hits[right],hits['off'])[:,cols]
                    d=score-without
                    lo,hi=np.percentile(100*(weights@d.mean(1)),[2.5,97.5])
                    ablation.append(dict(dataset=ds,group=group,n=d.size,hybrid=int(score.sum()),
                        fallback_off=int(without.sum()),gain=int((d>0).sum()),loss=int((d<0).sum()),
                        pp=d.mean()*100,low=lo,high=hi))
                rivals={a:hits[a] for a in (left,right,base)}
                rivals['shuffle']=hits[left]+z.mean(0)*(hits[right]-hits[left])
                for rival,c in rivals.items():
                    delta=score-c[:,cols]
                    lo,hi=np.percentile(100*(weights@delta.mean(1)),[2.5,97.5])
                    contrasts.append(dict(dataset=ds,group=group,policy=name,control=rival,n=score.size,
                        right_selected=z[:,cols].sum(),calls=count.mean(),correct=int(score.sum()),
                        base=c[:,cols].sum(),gain='' if rival=='shuffle' else int((delta>0).sum()),
                        loss='' if rival=='shuffle' else int((delta<0).sum()),pp=100*delta.mean(),low=lo,high=hi))
    save('per_kind.csv',csv_text(per_kind))
    save('bounds.csv',csv_text(bounds))
    for name,data in [('contrasts',contrasts),('angles',angles),('support',support),('time',timing),('fallback',ablation),('marginal',marginal)]:
        save(name+'.csv',csv_text(data))


if __name__=='__main__':
    assert __debug__
    replay()
