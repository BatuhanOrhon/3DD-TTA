"""Rebuild the paired filter evidence, preserving the two CF30 orders and object pairing."""
import json
import sys

import numpy as np

from .audit import KINDS, ROOT, STRIDE, csv_text, panel, save, sha
from .filters import selections
from .sor import FILTERS, methods
from .verify import PREP

GROUPS = {**{k:(k,) for k in KINDS},'noise4':KINDS[1:5],'noise5':KINDS[1:6],
          'no_background':tuple(k for k in KINDS[1:] if k!='background'),'all15':KINDS[1:]}


def read(rid,ds):
    rc=json.loads((ROOT/(rid+'.json')).read_bytes())
    assert rc['status']=='complete' and rc['module']=='sor'
    arms=methods(rc)
    scores={a:[] for a in arms}
    timing={a:[] for a in arms}
    hashes={a:[] for a in arms if a.startswith('cf')}
    with panel(ds) as data:
        for j,k in enumerate(KINDS):
            p=PREP/rid/ds/(k+'.npz')
            assert sha(p)==rc['domains'][ds]['blocks'][k]
            with np.load(p,allow_pickle=False) as z:
                ids,keys,labels,logits,calls,sig,seconds,filters=[z[f] for f in
                    ('ids','keys','labels','logits','calls','cf_sha','seconds','filter_sec')]
                if j==0:
                    fixed=ids
                np.testing.assert_array_equal(ids,fixed)
                np.testing.assert_array_equal(keys,ids+j*STRIDE[ds])
                assert tuple(z['methods'])==arms and sig.shape==(len(ids),len(hashes),5)
                raw=data[k]
                for pos,i in enumerate(np.flatnonzero(np.isin(data['ids'],ids))):
                    assert data['ids'][i]==ids[pos] and data['labels'][i]==labels[pos]
                    for name,mask,_ in selections(raw[i],int(keys[pos]) if 'xyz_random' in arms else None):
                        np.testing.assert_array_equal(np.flatnonzero(mask),z[f'{i}_{name}'])
                for i,a in enumerate(arms):
                    scores[a].append(logits[:,i].argmax(-1)==labels)
                    assert np.all(calls[:,i]==(30 if a.startswith('cf') else 9 if a.startswith('xyz') else 0))
                    fi=i//2 if arms[0]=='xyz_plain' else (i if i<=3 else i-1)
                    timing[a].append(np.column_stack([seconds[:,i],filters[:,fi]]))
                for i,a in enumerate(hashes):
                    hashes[a].append(sig[:,i])
    return fixed,{a:np.array(x,dtype=int) for a,x in scores.items()},hashes,timing


def pairs(ds,part,scores):
    labels=list(scores)
    shape=scores['xyz_plain'].shape
    assert all(v.shape==shape for v in scores.values())
    n=shape[1]
    weights=np.random.default_rng(20261227).multinomial(n,np.full(n,1/n),size=10000)/n
    comparisons=[]
    for system in ('xyz','cf','cf2','source'):
        comparisons.extend((system+'_sor2',system+'_'+k) for k in ('plain','gate8','random'))
    for name in (*FILTERS,'random'):
        comparisons.extend(('xyz_'+name,cf+'_'+name) for cf in ('cf','cf2'))
        comparisons.append(('cf2_'+name,'cf_'+name))
    for group,kinds in GROUPS.items():
        select=[KINDS.index(k) for k in kinds]
        hits={a:scores[a][select] for a in labels}
        def summarize(left,right,d,interaction=False):
            lo,hi=np.percentile(100*(weights@d.mean(0)),[2.5,97.5])
            return dict(dataset=ds,panel=part,group=group,method=left,control=right,n=d.size,
                        hits='' if interaction else int(hits[left].sum()),base='' if interaction else int(hits[right].sum()),
                        gain='' if interaction else int((d>0).sum()),loss='' if interaction else int((d<0).sum()),
                        net=int(d.sum()),diff_pp=100*d.mean(),lo=lo,hi=hi)
        for left,right in comparisons:
            if left in hits and right in hits:
                yield summarize(left,right,hits[left]-hits[right])
        for cf in ('cf','cf2'):
            if cf+'_plain' in hits:
                d=hits['xyz_sor2']-hits['xyz_plain']-hits[cf+'_sor2']+hits[cf+'_plain']
                yield summarize('xyz_filter_effect',cf+'_filter_effect',d,True)


def report(rids):
    stats,cost=[],[]
    for ds in ('modelnet','scan'):
        parts={}
        for rid in rids:
            ids,hits,sig,timing=read(rid,ds)
            rc=json.loads((ROOT/(rid+'.json')).read_bytes())
            part=rc['panel']
            if part not in parts:
                parts[part]=(ids,{},{})
            ref,values,draws=parts[part]
            np.testing.assert_array_equal(ids,ref)
            assert not set(hits).intersection(values)
            values.update(hits)
            draws.update(sig)
            for a,t in timing.items():
                elapsed=np.concatenate(t)
                full=elapsed.sum(1)
                cost.append(dict(run=rid,dataset=ds,arm=a,n=len(full),net_s=elapsed[:,0].sum(),
                                 filter_s=elapsed[:,1].sum(),total_s=full.sum(),mean_ms=full.mean()*1e3,
                                 p95_ms=np.percentile(full,95)*1e3))
        for part,(ids,values,draws) in parts.items():
            for f in FILTERS:
                if 'cf2_'+f in draws:
                    np.testing.assert_array_equal(draws['cf_'+f],draws['cf2_'+f])
            stats.extend(pairs(ds,part,values))
        if set(parts)=={'pilot','remaining'}:
            left,right=parts['pilot'],parts['remaining']
            assert len(np.unique(np.r_[left[0],right[0]]))==120
            merged={a:np.concatenate([left[1][a],right[1][a]],axis=1) for a in left[1] if a in right[1]}
            stats.extend(pairs(ds,'development',merged))
    save(rids[-1]+'_filters.csv',csv_text(stats))
    save(rids[-1]+'_cost.csv',csv_text(cost))
    for row in stats:
        if row['group']=='all15' and row['method']=='xyz_sor2':
            print(row['dataset'],row['panel'],row['control'],row['hits'],row['base'],round(row['diff_pp'],3))


if __name__=='__main__':
    assert __debug__
    report(sys.argv[1:])
