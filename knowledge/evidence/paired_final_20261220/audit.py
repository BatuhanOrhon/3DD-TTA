"""Offline checks for a completed dataset and descriptive timing sensitivity."""
import json
import sys

import numpy as np

from verify import HERE, PREP, p, verify


def audit(ds,attempt):
    plan=json.loads((PREP/f'plan_{attempt}.json').read_bytes())
    receipts=[]
    blocks=[]
    rows=[]
    for k in p.KINDS:
        rec=json.loads((PREP/f'{ds}_{k}_verified.json').read_bytes())
        part=verify(HERE.parents[2]/rec['local'],plan,ds,k,rec['sha256'])
        if 'recovered' not in rec:
            assert p.sha((PREP/'drive'/rec['name']).read_bytes())==rec['sha256']
        assert rec['n']==p.SETS[ds][0] and rec['blocks']==len(part)
        receipts.append(rec)
        blocks.extend(part)
        rows.extend(p.report(part,ds,[k],plan['run_id']))
    noisy=blocks[receipts[0]['blocks']:]
    summary=p.report(noisy,ds,p.KINDS[1:],plan['run_id'])+rows[:12]
    files={'receipts.json':(json.dumps(receipts,indent=2,sort_keys=True)+'\n').encode()}
    for name,data in (('per_corruption',rows),('summary',summary),('paired',p.contrasts(blocks,ds))):
        blob=p.csv_bytes(data)
        assert blob==(PREP/'recount'/ds/(name+'.csv')).read_bytes()
        files[name+'.csv']=blob

    # Preserve the 15 observations of each timed object in every draw.
    def join(key):
        return np.concatenate([b[key] for b in noisy])
    ids=join('ids')[join('timed')].reshape(15,p.TIMED)
    assert np.all(ids==sorted(p.selection(ds)))
    times=join('ms').reshape(15,p.TIMED,2,6)
    w=np.random.default_rng(p.SEED+1).multinomial(p.TIMED,np.full(p.TIMED,1/p.TIMED),10000)
    ok=join('pred')==join('labels')[:,None,None]
    sensitivity=[]
    for i,h in enumerate(p.HEADS):
        t=times[:,:,i].mean(0)
        for j in (3,4,5):
            ratio=(w@t[:,1])/(w@t[:,j])
            lo,hi=np.quantile(ratio,[.025,.975])
            np.testing.assert_allclose(t[:,1].mean()/t[:,j].mean(),summary[6*i+j]['speedup'])
            sensitivity.append(dict(head=h,method=p.METHODS[j],timed_ids=p.TIMED,
                speedup=summary[6*i+j]['speedup'],lo=lo,hi=hi,
                faster=int((times[:,:,i,j]<times[:,:,i,1]).sum()),
                timed_calls=int(join('standalone_calls')[:,i].sum()) if j==5 else 0))
        print(h,'CF30 replay net correct',int((join('standalone')[:,i,1]==join('labels')[join('timed')]).sum()
              -ok[join('timed'),i,1].sum()))
        for label,sl in [('noise4',slice(0,4)),('other11',slice(4,None)),('all15',slice(None))]:
            a=ok[:,i].reshape(15,-1,6)[sl].reshape(-1,6)
            fixed=int((a[:,5]&~a[:,4]).sum())
            lost=int((~a[:,5]&a[:,4]).sum())
            print(label,'CF30, PM, t0, conditional',np.round(a[:,[1,3,4,5]].mean(0)*100,3),'fix/loss',fixed,lost)
    files['timing.csv']=p.csv_bytes(sensitivity)
    for name,data in files.items():
        path=HERE/f'{ds}_{name}'
        if not path.exists():
            with path.open('xb') as f:
                f.write(data)
        assert path.read_bytes()==data
    print(ds,len(blocks),'blocks',round(sum(float(b['seconds']) for b in blocks),2),'seconds',
          max(int(b['peak']) for b in blocks),'bytes',sum(r['bytes'] for r in receipts),'archive bytes')


if __name__=='__main__':
    audit(*sys.argv[1:])
