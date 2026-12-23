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
    sources={}
    for b in blocks:
        key=str(b['attempt'])
        if key not in sources:
            assert key.startswith('r') and key[1:].isdigit()
            src=json.loads((PREP/f'plan_{key}.json').read_bytes())
            assert src['attempt']==key and src['run_id']==plan['run_id'] and src['frozen']==plan['frozen']
            sources[key]=src
        assert str(b['boot'])==sources[key]['boot']
    split=len(sources)>1
    files={'receipts.json':(json.dumps(receipts,indent=2,sort_keys=True)+'\n').encode()}
    for name,data in (('per_corruption',rows),('summary',summary),('paired',p.contrasts(blocks,ds))):
        blob=p.csv_bytes(data)
        assert blob==(PREP/'recount'/ds/(name+'.csv')).read_bytes()
        # Validate the original tables verbatim, but publish timings separately across runs.
        if split and name!='paired':
            blob=p.csv_bytes([{k:v for k,v in r.items() if k not in ('mean_ms','p95_ms','speedup')} for r in data])
        files[name+'.csv']=blob

    # Resample objects together with all their measured conditions in each run.
    def join(key):
        return np.concatenate([b[key] for b in noisy])
    ids=join('ids')[join('timed')].reshape(15,p.TIMED)
    assert np.all(ids==sorted(p.selection(ds)))
    times=join('ms').reshape(15,p.TIMED,2,6)
    owners=np.array([str(b['attempt']) for b in noisy for _ in b['ms']]).reshape(ids.shape)
    calls=join('standalone_calls').reshape(15,p.TIMED,2)
    ok=join('pred')==join('labels')[:,None,None]
    sensitivity=[]
    for i,h in enumerate(p.HEADS):
        for key in dict.fromkeys(owners.flat):
            mask=owners==key
            sample=times[:,:,i][mask]
            # Sum each object's durations so a partial set of conditions retains its weight.
            t=(times[:,:,i]*mask[:,:,None]).sum(0)[mask.any(0)] if split else times[:,:,i].mean(0)
            n=len(t)
            w=np.random.default_rng(p.SEED+1).multinomial(n,np.full(n,1/n),10000)
            for j in (range(len(p.METHODS)) if split else (3,4,5)):
                ratio=(w@t[:,1])/(w@t[:,j])
                lo,hi=np.quantile(ratio,[.025,.975])
                speed=sample[:,1].mean()/sample[:,j].mean() if split else summary[6*i+j]['speedup']
                np.testing.assert_allclose(t[:,1].mean()/t[:,j].mean(),speed)
                row=dict(head=h,method=p.METHODS[j],timed_ids=n,speedup=speed,lo=lo,hi=hi,
                         faster=int((sample[:,j]<sample[:,1]).sum()),
                         timed_calls=int(calls[:,:,i][mask].sum()) if j==5 else 0)
                if split:
                    row.update(attempt=key,gpu=sources[key].get('gpu','NVIDIA L4'),n=len(sample),
                               mean_ms=sample[:,j].mean(),p95_ms=np.quantile(sample[:,j],.95))
                sensitivity.append(row)
        print(h,'CF30 replay net correct',int((join('standalone')[:,i,1]==join('labels')[join('timed')]).sum()
              -ok[join('timed'),i,1].sum()))
        for label,sl in [('noise4',slice(0,4)),('other11',slice(4,None)),('all15',slice(None))]:
            a=ok[:,i].reshape(15,-1,6)[sl].reshape(-1,6)
            fixed=int((a[:,5]&~a[:,4]).sum())
            lost=int((~a[:,5]&a[:,4]).sum())
            print(label,'CF30, PM, t0, conditional',np.round(a[:,[1,3,4,5]].mean(0)*100,3),'fix/loss',fixed,lost)
    if split:
        for h in p.HEADS:
            for m in p.METHODS:
                assert sum(r['n'] for r in sensitivity if r['head']==h and r['method']==m)==ids.size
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
