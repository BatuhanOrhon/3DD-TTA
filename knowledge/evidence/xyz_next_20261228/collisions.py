"""Diagnose the first GPU derivative difference using its two sets of stored Chamfer matches."""
import csv
from itertools import permutations
import json
import sys

import numpy as np

from .audit import csv_text, digest, panel, save
from .verify import PREP, ROOT, sha


def possible(initial, contributions):
    return {np.add.accumulate(np.array((initial,*p),dtype='f'))[-1] for p in permutations(contributions)}


def check(rid):
    receipt=json.loads((ROOT/(rid+'.json')).read_bytes())
    assert receipt['status']=='complete' and receipt['module']=='diagnostic'
    with (ROOT/(rid+'_trace.csv')).open() as f:
        fields={(r['dataset'],int(r['key']),r['comparison']):r['first'] for r in csv.DictReader(f)}
    rows=[]
    for ds,domain in receipt['domains'].items():
        with panel(ds) as data:
            for k,h in domain['blocks'].items():
                f=PREP/rid/ds/(k+'.npz')
                assert sha(f)==h
                with np.load(f,allow_pickle=False) as b:
                    for obj,key in zip(b['ids'],b['keys']):
                        i,=np.flatnonzero(data['ids']==obj)
                        mapping=json.loads(str(b[str(i)+'_trace']))['mapping']
                        def load(field):
                            h,dtype,shape=field
                            a=b[str(i)+'_'+h]
                            assert digest(a.tobytes())==h
                            return a.view(dtype).reshape(shape)[0]
                        for name,left,right in [('repeat','first','second'),('prefix','second','full'),('order','full','cross')]:
                            first=fields[ds,key,name]
                            step,op=first.split('/')
                            assert op=='chamfer_grad'
                            a,c=mapping[left],mapping[right]
                            x,y,forward,reverse=[load(a[step+'/'+part]) for part in ('x_trans','x_trans_est','forward','reverse')]
                            assert all(a[step+'/'+part]==c[step+'/'+part] for part in ('x_trans','x_trans_est','forward','reverse','loss'))
                            l,r=load(a[first]),load(c[first])
                            diffs=np.argwhere(l!=r)
                            count=np.bincount(reverse,minlength=len(x))
                            direct=np.float32(2/len(x))*(x-y[forward])
                            back=np.float32(2/len(y))*(x[reverse]-y)
                            matched=tried=0
                            for idx,axis in diffs:
                                if count[idx]<=8:
                                    tried+=1
                                    outcomes=possible(direct[idx,axis],back[reverse==idx,axis])
                                    matched+=int(l[idx,axis] in outcomes and r[idx,axis] in outcomes)
                            rows.append(dict(dataset=ds,condition=k,id=obj,key=key,comparison=name,step=step,
                                scalars=l.size,changed=len(diffs),destinations=len(np.unique(diffs[:,0])),
                                multi=int((count>=2).sum()),single_changes=int((count[diffs[:,0]]<2).sum()),
                                max_multiplicity=int(count[diffs[:,0]].max()),enumerated=tried,both_matched=matched))
    assert len(rows)==78
    for c in ('repeat','prefix','order'):
        print(c,{key:sum(r[key] for r in rows if r['comparison']==c)
                 for key in ('scalars','changed','destinations','single_changes','enumerated','both_matched')})
    save(rid+'_collisions.csv',csv_text(rows))


if __name__=='__main__':
    assert __debug__
    check(sys.argv[1])
