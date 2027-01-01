"""Subject-paired TRAIN statistics. Keep all corruptions and paired draws together."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SEED = 20270101


def evidence(root,phase,ds):
    path = root/(phase+'.npz')
    receipt = json.loads(path.with_suffix('.json').read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['scores']
    with np.load(path,allow_pickle=False) as f:
        return {k[len(ds)+1:]:f[k] for k in f.files if k.startswith(ds+'_')}


def csvfile(root,name,values):
    with (root/(name+'.csv')).open('w') as f:
        table = csv.DictWriter(f,fieldnames=values[0].keys(),lineterminator='\n')
        table.writeheader()
        for row in values:
            table.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})


def ci(a):
    return tuple(np.quantile(a,[.025,.975]))


def draws(n,rng):
    return rng.integers(0,n,(10000,n))


def halves(root):
    summary,paired = [],[]
    rng = np.random.default_rng(SEED)
    overall = {}
    for ds in ('modelnet','scan','shapenet'):
        data = evidence(root,'half',ds)
        a = data['arms'].tolist()
        index = draws(len(data['ids']),rng)
        hits = data['pred'][:,0,:] == data['truth'][:,None]
        records = {}
        for name in a:
            if name.endswith('g1'):
                continue
            select = [a.index(name)]
            if name.endswith('g0'):
                select.append(a.index(name[:-1]+'1'))
                name = name[:-1]
            def metric(field):
                return data[field][:,0,select].astype(float).mean(1)
            h,f,z=metric('H'),metric('F'),hits[:,select].mean(1)
            summary.append(dict(ds=ds,arm=name,n=len(h),H=h.mean(),F=f.mean() if np.isfinite(f).all() else '',
                                C=metric('C').mean(),correct=z.sum(),percent=z.mean()*100,
                                mean_ms=metric('seconds').mean()*1e3))
            records[name] = (h,f,z)
        for state in ('locked','free'):
            for candidate,reference in (('cap_g','all_g'),('cap_g','cap_zero'),('all_g','all_zero'),
                                        ('cap_zero','all_zero'),('cap_g','all_zero')):
                h,f,z = records[state+'_'+candidate]
                b,v,t = records[state+'_'+reference]
                def measures(take):
                    def mean(x):
                        return x[take].mean(-1)
                    return np.stack((100*(1-mean(h)/mean(b)),mean(f-v),100*mean(z-t)))
                point = measures(np.arange(len(h)))
                boot = measures(index)
                key = state,candidate,reference
                overall.setdefault(key,[]).append((point,boot))
                paired.append(effect(ds,key,point,boot,len(h),int((f>v).sum()),int((h<b).sum())))
            # Are the effects of capping different under free noise and zero noise?
            gauss = overall[state,'cap_g','all_g'][-1]
            zero = overall[state,'cap_zero','all_zero'][-1]
            point,boot = [g-z for g,z in zip(gauss,zero)]
            key = state,'cap_effect_g','cap_effect_zero'
            overall.setdefault(key,[]).append((point,boot))
            paired.append(effect(ds,key,point,boot,len(h),'',''))
    for key,rows in overall.items():
        point,boot = (np.mean(group,axis=0) for group in zip(*rows))
        paired.append(effect('equal_domains',key,point,boot,117,'',''))
    csvfile(root,'half_summary',summary)
    csvfile(root,'half_paired',paired)


def effect(ds,key,point,bootstrap,n,worse,better):
    item=dict(ds=ds,state=key[0],candidate=key[1],control=key[2],n=n,H_better=better,F_worse=worse)
    for tag,value,reps in zip(('H_reduction_pct','F_increase','accuracy_pp'),point,bootstrap):
        item[tag]=value
        item[tag+'_lo'],item[tag+'_hi']=ci(reps)
    return item


def compare(root,phases):
    summary,contrasts,detail,gate,checks = [],[],[],[],[]
    for ds in ('modelnet','scan'):
        values, prior = {}, {}
        ids=truth=kinds=None
        for phase in phases:
            data=evidence(root,phase,ds)
            if ids is not None:
                for left,right in ((data['truth'],truth),(data['kinds'],kinds),(data['ids'],ids)):
                    np.testing.assert_array_equal(left,right)
            ids,truth,kinds=data['ids'],data['truth'],data['kinds']
            arms=data['arms'].tolist()
            for i,name in enumerate(arms):
                if name.endswith('_b'):
                    continue
                sel=[i]+([arms.index(name+'_b')] if name+'_b' in arms else [])
                pred=data['pred'][:,:,sel]
                votes=(pred==truth[:,None,None]).astype(float)
                mean=votes.mean(2)
                scores=100*votes[:,1:,:].mean((0,1))
                if name in values:
                    checks.append(dict(ds=ds,phase=phase,arm=name,different_votes=int((pred!=prior[name]).sum())))
                    continue
                if len(sel)>1:
                    values[name+'_draw0']=votes[:,:,0]
                prior[name]=pred
                values[name]=mean
                secs=data['seconds'][:,1:,sel]
                peak=data['peak'][:,1:,sel]
                actual=secs[secs>0]
                summary.append(dict(ds=ds,phase=phase,arm=name,objects=len(ids),all15=100*mean[:,1:].mean(),
                                    hits=mean[:,1:].sum(),clean=100*mean[:,0].mean(),draws=len(sel),draw0=scores[0],
                                    draw1=scores[1] if len(sel)>1 else '',std_pp=scores.std(ddof=1) if len(sel)>1 else '',
                                    timed=len(actual),mean_ms=actual.mean()*1000 if actual.size else '',
                                    p95_ms=np.quantile(actual,.95)*1000 if actual.size else '',peak_mib=peak.max(),
                                    max_degree=np.nanmax(data['degree'][:,:,sel]) if 'degree' in data and
                                    np.isfinite(data['degree'][:,:,sel]).any() else '',
                                    above12=np.nansum(data['over12'][:,:,sel]) if 'over12' in data else ''))
                for j,k in enumerate(kinds):
                    detail.append(dict(ds=ds,arm=name,kind=k,n=len(ids),correct=mean[:,j].sum(),acc=mean[:,j].mean()*100))
        if 'mask' in values and 'base' in values:
            for a,b in [('surface','mask'),('off','base')]:
                checks.append(dict(ds=ds,phase='cross',arm=a+'_vs_'+b,different_votes=int((prior[a]!=prior[b]).sum())))
        if 'measure' in values and 'surface' in values:
            checks.append(dict(ds=ds,phase='impact',arm='surface_vs_measure',
                               different_votes=int((prior['surface']!=prior['measure']).sum())))
        index=draws(len(ids),np.random.default_rng(SEED))
        primary = [('local_cap','local_surface'),('fresh_8_2','fresh_surface'),('robust_half','robust_surface')]
        effects={}
        def difference(a,b):
            d=values[a]-values[b]
            obj=100*d[:,1:].mean(1)
            lo,hi=ci(obj[index].mean(1))
            clean=100*d[:,0].mean()
            gain=obj.mean()
            contrasts.append(dict(ds=ds,arm=a,control=b,diff_pp=gain,lo=lo,hi=hi,clean_pp=clean,
                                  net=d[:,1:].sum(),wins=(d[:,1:]>0).sum(),losses=(d[:,1:]<0).sum()))
            effects[a,b]=(gain,lo,clean)
        for a in values:
            if a.endswith('_draw0'):
                continue
            for b in ('base','surface','legacy','cf9','cf30a','cf30b','cf_unique'):
                if b in values and a!=b:
                    difference(a,b)
        for a,b in [('high_limit','measure'),('high_prox','measure'),('mask','legacy'),('unique','mask'),('tight','unique'),('raw_mask','raw_legacy'),
                    ('raw_unique','raw_mask'),('raw_tight','raw_unique'),('cf30b','cf30a'),('compact','cap_only'),
                    ('local_cap','local_all'),('local_cap','zero_cap'),('local_cap','energy'),('local_cap','head_only'),
                    ('local_cap','shell'),('zero_cap','zero_all'),('local_all','zero_all'),('local_all','compact'),
                    ('fresh_8_2','same'),('fresh_8_2','shrink'),('fresh_8_2','full'),('fresh_8_2','stop'),
                    ('cauchy','prox'),('balanced','cauchy'),('robust_half','balanced'),('robust_half','prox')]:
            if a in values and b in values and (a,b) not in effects:
                difference(a,b)
                if a+'_draw0' in values and b+'_draw0' not in values:
                    difference(a+'_draw0',b)
        for a,s in primary:
            if a in values:
                for pair in ((a,'base'),(s,'surface')):
                    gain,lo,clean=effects[pair]
                    gate.append(dict(ds=ds,arm=pair[0],control=pair[1],gain=gain,lo=lo,clean=clean))
    for row in gate:
        group=[r for r in gate if r['arm']==row['arm']]
        assert len(group)==2
        row['pass_both']=int(min(x['clean'] for x in group)>=-1 and
             (min(x['gain'] for x in group)>1e-9 or
              (min(x['gain'] for x in group)>=-1e-9 and max(x['lo'] for x in group)>0)))
    for name,items in [('summary',summary),('per_corruption',detail),('paired',contrasts),('gates',gate),('parity',checks)]:
        if items:
            csvfile(root,name,items)


def degree_report(root):
    by_kind=[]
    for ds in ('modelnet','scan'):
        data=evidence(root,'impact',ds)
        arms=data['arms'].tolist()
        i=arms.index('measure')
        if (root/'transport.npz').exists():
            prior=evidence(root,'transport',ds)
            j=prior['arms'].tolist().index('surface')
            for field in ('n','degree','over12','moves','pred'):
                np.testing.assert_array_equal(data[field][:,:,i],prior[field][:,:,j])
        for k,kind in enumerate(data['kinds']):
            for arm in arms:
                j=arms.index(arm)
                p=data['pred'][:,k,j]
                old=data['pred'][:,k,i]
                changed=(p!=old)
                assert not changed[data['over12'][:,k,i]==0].any()
                by_kind.append(dict(ds=ds,kind=kind,arm=arm,rows=int(data['n'][:,k,j].sum()*8),
                                    over12=int(data['over12'][:,k,j].sum()),max_degree=int(data['degree'][:,k,j].max()),
                                    excess_before=int(data['at_risk'][:,k,j].sum()),max_gap_before=data['max_gap'][:,k,j].max(),
                                    inputs=int((data['over12'][:,k,j]>0).sum()),changed=int(changed.sum()),
                                    net=int((p==data['truth']).sum()-(old==data['truth']).sum())))
    csvfile(root,'degree',by_kind)


if __name__=='__main__':
    root=Path(sys.argv[1])
    if (root/'half.npz').exists():
        halves(root)
    if (root/'impact.npz').exists():
        degree_report(root)
    stages=[p for p in ('control','geometry','transport','impact') if (root/(p+'.npz')).exists()]
    if stages:
        compare(root,stages)
