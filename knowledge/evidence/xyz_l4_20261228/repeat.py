"""Check repeated L4 scores on exactly matching keys, with no model selection."""
import json
import sys
import numpy as np
from .audit import ROOT,score
from .verify import PREP,read,sha
from .tables import csv_text


def panel(rid,ds):
    meta=json.loads((ROOT/(rid+'.json')).read_bytes())
    assert meta['status']=='complete' and meta['severity']==5 and meta['boot']=='462de78b-c3a4-4b5f-b648-d34a9cb000a1'
    root=PREP/rid
    data=read(root,ds)
    assert {k:sha(root/ds/(k+'.npz')) for k in data}==meta['domains'][ds]['hashes']
    return data


def compare(a,b):
    rows=[]
    for ds in ('modelnet','scan'):
        p,q=panel(a,ds),panel(b,ds)
        for k in p.keys() & q.keys():
            x,y=p[k],q[k]
            ids,i,j=np.intersect1d(x['ids'],y['ids'],assume_unique=True,return_indices=True)
            for f in ('keys','labels'):
                np.testing.assert_array_equal(x[f][i],y[f][j])
            for m in sorted(set(x['methods']) & set(y['methods'])):
                u,v=score(x,m)[i],score(y,m)[j]
                for t,uid in enumerate(ids):
                    first,last=int(u[t].argmax()),int(v[t].argmax())
                    label=int(x['labels'][i[t]])
                    rows.append(dict(ds=ds,arm=m,kind=k,id=int(uid),max_abs=float(abs(u[t]-v[t]).max()),
                                     mismatch=int(first!=last),net=int(last==label)-int(first==label)))
    assert rows
    for ds,m in sorted(set((r['ds'],r['arm']) for r in rows)):
        sub=[r for r in rows if (r['ds'],r['arm'])==(ds,m)]
        print(ds,m,len(sub),max(r['max_abs'] for r in sub),sum(r['mismatch'] for r in sub),sum(r['net'] for r in sub))
    body=csv_text(sorted(rows,key=lambda r:(r['ds'],r['arm'],r['kind'],r['id'])))
    dest=ROOT/(a+'_'+b+'.csv')
    if not dest.exists():
        with dest.open('x') as f:
            f.write(body)
    assert dest.read_text()==body


if __name__=='__main__':
    assert __debug__
    compare(*sys.argv[1:])
