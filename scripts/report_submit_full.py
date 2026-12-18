"""Validate one complete paired ModelNet40-C seed and recount all original IDs."""
from pathlib import Path
import io
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudfixer_store import MountStore, sha
from scripts.submit_full import PLAN, ARMS, HEADS, schedule, validate
from scripts.report_publication_tests import checked, csv_bytes
from scripts.report_submit_axis import pairs, verify
from scripts.publication_protocol import probabilities


def recount(read):
    raw=checked(read,'config.json')
    cfg=json.loads(raw)
    if cfg['plan']!=PLAN or any(cfg['weights'][k]!=v for k,v in PLAN['weights'].items()):
        raise ValueError('Wrong configuration')
    seed,batch=cfg['seed'],cfg['batch']
    blocks,truth={},{}
    results={c:[] for c in PLAN['conditions']}
    for cond,ids,order,name in schedule(seed,batch):
        payload=checked(read,name)
        blocks[name]=sha(payload)
        with np.load(io.BytesIO(payload),allow_pickle=False) as z:
            row=dict(z)
        if (row['config']!=sha(raw) or row['seed']!=seed or row['ids'].tolist()!=ids
                or row['condition']!=cond or row['order']!=order or not str(row['producer_boot'])):
            raise ValueError('Block identity mismatch '+name)
        validate(row)
        for i,y in zip(ids,row['labels']):
            if not 0<=y<40 or truth.setdefault(i,y)!=y:
                raise ValueError('Label drift')
        parts=np.split(row['logits'], np.cumsum(PLAN['views'])[:-1],axis=2)
        pred=np.stack([probabilities(x).mean(2).argmax(-1) for x in parts],axis=2)
        terminal=np.stack([x[:,:,-1].argmax(-1) for x in parts],axis=2)
        results[cond].append((pred,terminal,row['ms'],row['peak_mib']))
    if json.loads(checked(read,'complete.json'))!=dict(blocks=blocks,config=sha(raw)):
        raise ValueError('Incomplete manifest')
    y=np.array([truth[i] for i in range(PLAN['n'])])
    draws=np.random.default_rng(PLAN['bootstrap_seed']).integers(len(y),size=(10000,len(y)))
    rows=[]
    groups={c:[c] for c in results}
    groups['all15']=list(results)
    groups['other14']=[c for c in results if c!='rotation_5']
    for group,conditions in groups.items():
        pred,t0,ms,peak=zip(*(r for c in conditions for r in results[c]))
        shape=(len(conditions),len(y),len(HEADS),len(ARMS))
        ok=np.concatenate(pred).reshape(shape)==y[None,:,None,None]
        terminal=np.concatenate(t0).reshape(shape)==y[None,:,None,None]
        total=np.sum(ms,axis=0)
        high=np.max(peak,axis=0)
        for h,head in enumerate(HEADS):
            for a,ref in enumerate(ARMS):
                if ref=='D':
                    continue
                j=ARMS.index('D')
                def latency(i):
                    return (total[i,0]+total[i,h+1])/(len(conditions)*len(y))
                rows.append(dict(run_id=cfg['run_id'],seed=seed,batch=batch,group=group,head=head,
                                 arm='D',reference=ref,**pairs(ok[:,:,h,j],ok[:,:,h,a],draws),
                                 t0=int(terminal[:,:,h,j].sum()),ref_t0=int(terminal[:,:,h,a].sum()),
                                 ms=latency(j),ref_ms=latency(a),
                                 peak_mib=max(high[j,0],high[j,h+1]),
                                 ref_peak_mib=max(high[a,0],high[a,h+1])))
    summary=[r for r in rows if r['group'] in ('rotation_5','all15','other14')]
    return {'summary.csv':csv_bytes(summary),'per_corruption.csv':csv_bytes(rows)},cfg


if __name__=='__main__':
    if sys.argv[1]=='--write':
        store=MountStore(Path(sys.argv[2]))
        docs,cfg=recount(store.get)
        for name,value in docs.items():
            store.put(name,value)
    else:
        cfg=verify(Path(sys.argv[1]),count=recount,marker=b'FULL_RUN_COMPLETE')
    print('FULL_RECOUNT_VERIFIED',cfg['run_id'])
