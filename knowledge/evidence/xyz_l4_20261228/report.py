"""Recompute paired development counts and costs. Never subtract across runtimes."""
import csv
from io import StringIO
import json
import sys

import numpy as np
from knowledge.evidence.xyz_session_20261227.filter_margin import archive
from .audit import FILES, ROOT, block, score
from .tables import KINDS, NOISE, csv_text, tables
from .verify import CHECK, MODES, PREP, read, verify


def pairs(rid,ds,blocks,part):
    a=tables(rid,ds,blocks)
    rows=lambda what: list(csv.DictReader(StringIO(a[what+'.csv'])))
    hits={(r['group'],r['method']):r['correct'] for r in rows('per_corruption')+rows('summary')}
    for r in rows('paired'):
        left,right=[hits.get((r['group'],r[k]),'') for k in ('method','control')]
        if left:
            assert int(left)-int(right)==int(r['net'])==int(r['gain'])-int(r['loss'])
        else:
            assert r['method']=='xyz_filter_effect'
        yield dict(panel=part,**r,hits=left,baseline_hits=right)


def select(blocks,idx,methods):
    return {k:dict(ids=b['ids'][idx],labels=b['labels'][idx],methods=methods,
                   logits=np.stack([score(b,m)[idx] for m in methods],1)) for k,b in blocks.items()}


def legacy(ds):
    arms=('zero_60','full_60')
    with archive(FILES[-2]) as early,archive(FILES[-1]) as late:
        panels=[{k:block(z,ds,k) for k in KINDS} for z in (early,late)]
    pilot,rest=panels
    assert pilot['original']['ids'].tolist()==CHECK[ds]['half_missing']
    combined={}
    for k in KINDS:
        p,q=pilot[k],rest[k]
        ids=np.concatenate((p['ids'],q['ids']))
        assert len(ids)==len(set(ids))==120
        ix=ids.argsort()
        for b in panels:
            for f in ('ids','labels'):
                np.testing.assert_array_equal(b[k][f],b['original'][f])
        combined[k]=dict(ids=ids[ix],labels=np.concatenate((p['labels'],q['labels']))[ix],methods=arms,
            logits=np.stack([np.concatenate((score(p,m),score(q,m)))[ix] for m in arms],1))
    yield from pairs('xyz_time+xyz_short_T4',ds,combined,'development')
    yield from pairs('xyz_time_T4',ds,select(pilot,slice(None),arms),'pilot')
    yield from pairs('xyz_short_T4',ds,select(rest,slice(None),NOISE),'remainder')


def costs(rid,ds,blocks):
    methods=list(next(iter(blocks.values()))['methods'])
    for i,m in enumerate(methods):
        j=i if tuple(methods)==MODES['cross'] else methods.index({'xyz_filtered':'surface52','cf_filtered':'CF30'}.get(m,m))
        def column(f):
            return np.concatenate([np.where(b['seconds'][:,i]>0,b[f][:,i],b[f][:,j]) for b in blocks.values()])
        sec=column('seconds')
        calls=column('calls')
        assert (sec>0).all() and (calls==(8 if tuple(methods)==MODES['lion'] else 30 if m in ('cf_filtered','CF30') else 9)).all()
        mask=sum(float(b['filter_sec']) for b in blocks.values()) if i!=j or tuple(methods)==MODES['cross'] else 0.
        yield dict(run_id=rid,dataset=ds,method=m,n=len(sec),calls=int(calls.sum()),ms=float(1000*sec.mean()),
                   filter_ms=1000*mask/len(sec),p95_ms=float(1000*np.percentile(sec,95)),
                   peak_mib=float(column('peak_mib').max()),pose=int((column('angle')>0).sum()))


def report(rid):
    rows,perf=[],[]
    if rid=='legacy':
        for ds in ('modelnet','scan'):
            rows.extend(legacy(ds))
    else:
        meta=verify(rid)
        assert meta['status']=='complete' and json.loads((ROOT/(rid+'.json')).read_bytes())==json.loads(json.dumps(meta))
        assert meta['mode'] in ('full','gap','low','shape','shape_noise','lion','cross')
        for ds in meta['domains']:
            blocks=read(PREP/rid,ds)
            perf.extend(costs(rid,ds,blocks))
            first=next(iter(blocks.values()))
            ids=first['ids']
            part='pilot' if meta['mode']=='gap' else 'development'
            rows.extend(pairs(rid,ds,blocks,part))
            if len(ids)==120:
                pilot=np.isin(ids,CHECK[ds]['half_missing'])
                assert pilot.sum()==len(CHECK[ds]['half_missing'])
                for name,idx in [('pilot',pilot),('remainder',~pilot)]:
                    rows.extend(pairs(rid,ds,select(blocks,idx,tuple(first['methods'])),name))
                if ds=='scan' and meta['mode'] in ('low','lion'):
                    assert (ids==1206).sum()==1
                    rows.extend(pairs(rid,ds,select(blocks,ids!=1206,tuple(first['methods'])),'exclude_1206'))
    for data,kind in [(rows,'pairs'),(perf,'costs')]:
        if data:
            dest=ROOT/(rid+'_'+kind+'.csv')
            body=csv_text(data)
            if not dest.exists():
                with dest.open('x') as f:
                    f.write(body)
            assert dest.read_text()==body
    for r in rows:
        if r['group']=='all15' and r['panel']!='exclude_1206' and r['control']!='cf_filter_effect':
            print(r['dataset'],r['panel'],r['method'],r['control'],r['hits'],r['baseline_hits'],
                  *(round(float(r[k]),2) for k in ('diff_pp','lo','hi')))


if __name__=='__main__':
    assert __debug__
    report(sys.argv[1])
