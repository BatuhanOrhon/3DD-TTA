"""Compare only native XYZ and source decisions across the repeated L4 and A100 rows."""
import argparse
import io
import json
from pathlib import Path

import numpy as np

from knowledge.evidence.scan_adapt_20261220 import audit, experiment as e
from knowledge.evidence.scan_development_20261219 import compare
from knowledge.evidence.scan_pca_20261219.replay import archive
from knowledge.evidence.scan_priors_20261220 import priors
from . import shared


def changes(root,legacy):
    a = e.a
    a.p.require_repeat()
    meta = a.v.metadata('repeat')
    cfg,old = compare.load(legacy,'repeat')
    if (cfg['data']!=meta['archive'] or cfg['ids']!=a.IDS['repeat'].tolist()
            or cfg['labels_sha']!=meta['payloads']['labels.npy']):
        raise ValueError('L4 inputs changed')
    scores = {}
    with archive(root,e.REF) as ref:
        with np.load(io.BytesIO(ref.read('proof/pilot.zip')),allow_pickle=False) as z:
            labels = z['labels']
        for exp in (priors,shared):
            receipt = json.loads(Path(exp.__file__).with_name('receipt.json').read_bytes())
            with archive(root,receipt) as z:
                files,(plan,now,*_) = audit.recount(z,ref,exp,root,descriptive=exp is shared)
                if (plan['states'][:4]!=cfg['states'] or plan['data']['repeat']!=cfg['data']
                        or any(plan[k]!=cfg[k] for k in ('heads','batch','geometry_batch','policy'))
                        or {k:e.g.sha(v) for k,v in files.items()}!=receipt['outputs']
                        or scores.keys() & now.keys()):
                    raise ValueError('Different A100 inputs, methods or coverage')
                scores.update(now)
    totals = {}
    receipt = json.loads((compare.ROOT/'repeat'/'receipt.json').read_bytes())
    with archive(legacy,receipt) as z:
        for seed,k,take,name in a.v.schedule(a.v.SEEDS):
            if seed!=0:
                continue
            with np.load(io.BytesIO(a.g.checked(z.read,name)),allow_pickle=False) as row:
                t = labels[take]
                np.testing.assert_array_equal(row['ids'],a.IDS['repeat'][take])
                np.testing.assert_array_equal(row['labels'],t)
                for h,logits in zip(a.v.HEADS,row['logits']):
                    pred = a.v.decision(logits,seed,False)
                    for arm,current in [('source','source'),('zero','native')]:
                        x,y = pred[arm],scores['repeat',k,h,current][take]
                        np.testing.assert_array_equal(x==t,old[k,h,arm,0][take])
                        if (y<0).any():
                            raise ValueError('Missing A100 rows')
                        counts = [len(t),sum(x!=y),sum((x==t)&(y!=t)),sum((x!=t)&(y==t)),sum(x==t),sum(y==t)]
                        for group in ([k,'all10'] if k!='original' else [k]):
                            totals.setdefault((h,arm,group),np.zeros(6,int))[:] += counts
    fields = ('n','changed','lost','fixed','L4','A100')
    return e.g.csv_bytes([dict(head=h,arm=m,group=k,**dict(zip(fields,v)))
                          for (h,m,k),v in sorted(totals.items())]).replace(b'\r\n',b'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--legacy',type=Path,required=True)
    args = parser.parse_args()
    if changes(args.root,args.legacy)!=Path(__file__).with_name('devices.csv').read_bytes():
        raise ValueError('Device comparison changed')
    print('DEVICE_COUNTS_MATCH')
