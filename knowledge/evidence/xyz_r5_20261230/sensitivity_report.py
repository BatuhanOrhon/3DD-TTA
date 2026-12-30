"""Reduce matched CPU results. Neither arm borrows CUDA predictions."""
import csv
from pathlib import Path
import sys

import numpy as np

from .decisions import KINDS, CHECK, STRIDE, csv_text, save


def read(folder, ds, job):
    base = folder/(job+'_'+ds)
    with base.with_suffix('.csv').open() as f:
        rows = list(csv.DictReader(f))
    z = np.load(base.with_suffix('.npy'), allow_pickle=False)
    assert z.shape == (len(rows), 2, 40 if ds=='modelnet' else 15) and np.isfinite(z).all()
    groups = {}
    for r,pred in zip(rows, z.argmax(2)):
        uid,kind = int(r['uid']),r['kind']
        assert r['dataset']==ds and uid in CHECK[ds]['half_missing']
        assert int(r['key'])==uid+KINDS.index(kind)*STRIDE[ds]
        assert tuple(pred)==(int(r['hybrid']),int(r['gate20']))
        assert int(r['route']) in (0,1,8) and (not int(r['extended']) or int(r['route'])==8)
        assert int(r['extended']) or pred[0]==pred[1]
        row = groups.setdefault((uid,kind), {})
        assert r['case'] not in row
        row[r['case']] = r
    return groups


def filtered(pairs, ds):
    ids = sorted(CHECK[ds]['half_missing'])
    diff = np.zeros((len(ids),len(KINDS)), dtype=int)
    touched = np.zeros_like(diff)
    for (uid,k), pair in pairs.items():
        assert set(pair)=={'plain','filtered'}
        a,b = pair['plain'],pair['filtered']
        assert a['label']==b['label'] and a['dropped']==b['dropped'] and int(a['dropped'])>0
        i,j=ids.index(uid), KINDS.index(k)
        touched[i,j]=1
        diff[i,j]=int(b['gate20']==b['label'])-int(a['gate20']==a['label'])
    assert touched.sum()==(30 if ds=='modelnet' else 14) and not touched[:,0].any()
    weights=np.random.default_rng(20261227).multinomial(len(ids), np.full(len(ids),1/len(ids)), size=10000)/len(ids)
    bg=KINDS.index('background')
    for group, cols in [('all15',list(range(1,16))),('background',[bg]),('no_background',[i for i in range(1,16) if i!=bg])]:
        d=diff[:,cols]
        lo,hi=np.percentile(weights@(100*d.mean(1)),[2.5,97.5])
        yield dict(dataset=ds,group=group,n=d.size,changed=touched[:,cols].sum(),gain=(d>0).sum(),
                   loss=(d<0).sum(),pp=100*d.mean(),low=lo,high=hi)


def angles(pairs, ds):
    cases=('native','matched','small','large')
    assert len(pairs)==len(CHECK[ds]['half_missing'])
    for (_,kind),p in pairs.items():
        assert kind=='rotation' and set(p)==set(cases) and len({v['label'] for v in p.values()})==1
        a=[float(p[key]['initial']) for key in cases]
        np.testing.assert_allclose(a[1:], [a[0],10,45], atol=1.e-5)
    for case in cases:
        rows=[p[case] for p in pairs.values()]
        def column(key):
            return np.array([float(r[key]) for r in rows])
        diff=column('after')-column('before')
        hit=column('hybrid')==column('label')
        final=column('gate20')==column('label')
        assert np.isfinite(diff).all()
        yield dict(dataset=ds,case=case,n=len(rows),r5=(column('route')==8).sum(),pca=(column('route')==1).sum(),
                   capped=((column('route')==8)&(column('angle')>15)).sum(),extended=int(column('extended').sum()),
                   initial=column('initial').mean(),before=column('before').mean(),after=column('after').mean(),
                   better=(diff < -1.e-5).sum(),worse=(diff > 1.e-5).sum(),
                   hybrid=hit.sum(),gate20=final.sum(),gain=(~hit&final).sum(),loss=(hit&~final).sum())


if __name__=='__main__':
    assert __debug__
    for job,report in [('filter',filtered),('axes',angles)]:
        results=[]
        for ds in ('modelnet','scan'):
            results.extend(report(read(Path(sys.argv[1]),ds,job),ds))
        body=csv_text(results)
        print(body)
        save('sensitivity_'+job+'.csv', body)
