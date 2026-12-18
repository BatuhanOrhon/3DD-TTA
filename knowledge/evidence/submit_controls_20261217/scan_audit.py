"""Secondary Scan diagnostics on the verified archive. Unit of resampling is the object."""
from pathlib import Path
import csv
import io
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts.report_submit_scan import verify, pairs
from scripts.submit_scan import schedule, PLAN
from scripts.publication_protocol import probabilities


def audit(path):
    verify(path)
    rows={}
    timers=[]
    source_logits={}
    with ZipFile(path) as z:
        for cond,seed,ids,suffix in schedule():
            with np.load(io.BytesIO(z.read('score_'+suffix))) as score, np.load(
                    io.BytesIO(z.read('xyz_'+suffix))) as xyz:
                for key in ('rng','ids','condition','raw_sha','labels','config','seed'):
                    assert np.array_equal(score[key],xyz[key])
                raw=score['logits'][:,0]
                assert np.array_equal(source_logits.setdefault((cond,tuple(ids)),raw),raw)
                assert xyz['views'].shape[1]==4
                if cond=='original':
                    continue
                rows.setdefault((cond,seed),[]).append((score['logits'],score['labels']))
                p=score['peak_mib']
                q=xyz['peak_mib']
                m=score['source_ms']
                age=score['ms']
                geo=xyz['ms']
                timers.append((np.stack([m[:,0],geo[:,1]+m[:,1],geo[:,0]+m[:,2:].sum(1),
                                         age[:,1],age[:,0]],axis=1),
                               np.stack([q[:,1],q[:,0],p[:,1],p[:,0]],axis=1)))
    decisions=[]
    for blocks in rows.values():
        a,b=zip(*blocks)
        y=np.concatenate(b)
        splits=np.split(np.concatenate(a),np.cumsum(PLAN['views'])[:-1],axis=1)
        decisions.append({name:probabilities(x).mean(1).argmax(-1)==y for name,x in zip(PLAN['arms'],splits)})
    times,peak=map(np.concatenate,zip(*timers))
    draws=np.random.default_rng(PLAN['bootstrap_seed']).integers(len(y),size=(10000,len(y)))
    for i,arm in enumerate(PLAN['arms']):
        correct=np.stack([d[arm] for d in decisions])
        by_seed=correct.reshape(-1,3,len(y)).sum((0,2))
        d=pairs(correct,np.stack([a['source'] for a in decisions]),draws)
        yield dict(arm=arm,**d,by_seed='|'.join(map(str,by_seed)),ms_p50=np.median(times[:,i]),
                   ms_p95=np.percentile(times[:,i],95),peak_mib=peak[:,i-1].max() if i else '')


if __name__=='__main__':
    rows=list(audit(Path(sys.argv[1])))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
