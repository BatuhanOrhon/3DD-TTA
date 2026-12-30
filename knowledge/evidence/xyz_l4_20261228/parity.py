"""Audit the preselected B1 rows against the archived scores without using true classes."""
from contextlib import ExitStack
import sys
import numpy as np
from knowledge.evidence.xyz_session_20261227.filter_margin import archive
from .audit import FILES, block, score, ROOT
from .verify import read, PREP, verify
from .tables import AUDIT, csv_text


def compare(rid):
    receipt=verify(rid)
    assert receipt['mode']=='parity' and receipt['status']=='complete'
    records=[]
    with ExitStack() as stack:
        pose,equal,transfer,early,late=[stack.enter_context(archive(f)) for f in FILES]
        for ds in receipt['domains']:
            for k,b in read(PREP/rid,ds).items():
                p,q,c,u,v=[block(z,ds,k) for z in (pose,equal,transfer,early,late)]
                for i,uid in enumerate(b['ids']):
                    for j,m in enumerate(AUDIT):
                        old=p if m=='surface52' else q if m in ('cf_filtered','source_filtered') else c
                        if m.endswith('_60'):
                            old=u if uid in u['ids'] else v
                            if m not in old['methods']:
                                assert m=='half_60' and old is u
                                continue
                        idx,=np.flatnonzero(old['ids']==uid)
                        assert b['keys'][i]==old['keys'][idx] and b['labels'][i]==old['labels'][idx]
                        a=score(old,m)[idx]
                        now=b['logits'][i,j]
                        diff=np.abs(a-now)
                        angle=float(p['angle'][idx,0]) if m=='surface52' else 0.
                        new=float(b['angle'][i,j])
                        records.append(dict(dataset=ds,condition=k,uid=int(uid),method=m,
                            changed=int(b['removed'][i]>0),max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                            agree=int(a.argmax()==now.argmax()),angle_old=angle,angle_new=new,
                            acceptance_mismatch=int((angle>0)!=(new>0))))
    for ds in ('modelnet','scan'):
        for m in AUDIT:
            rows=[r for r in records if r['dataset']==ds and r['method']==m]
            print(ds,m,len(rows),max(r['max_abs'] for r in rows),sum(1-r['agree'] for r in rows),
                  sum(r['acceptance_mismatch'] for r in rows),sum(r['angle_old']>0 for r in rows))
    return csv_text(records)


if __name__=='__main__':
    body=compare(sys.argv[1])
    f=ROOT/'parity.csv'
    if not f.exists():
        with f.open('x') as out:out.write(body)
    assert f.read_text()==body
