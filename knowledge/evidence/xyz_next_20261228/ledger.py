"""Count executed prior calls once, including shared pose traces, calibration and warm-ups."""
import csv
import json

import numpy as np

from .audit import ROOT, csv_text, save, sha
from .verify import PREP

EXPECTED = dict(trace=5460, pilot=102960, controls=113520, remaining=346320,
                reverse=266400, pose=225225, adaptive=121147, protect=63360)


def entry(path):
    r=json.loads(path.read_bytes())
    rid,mode=r['rid'],r['mode']
    folder=PREP/rid
    z=PREP/r['archive']
    assert path.stem==rid and r['status']=='complete' and z.name==rid+'_complete.zip'
    assert r['drive'].endswith('/'+rid+'/'+z.name) and z.stat().st_size==r['bytes'] and sha(z)==r['sha256']
    assert sha(folder/'source.zip')==r['source'] and sha(folder/'phase.py')==r['phase']
    assert r['started']<r['finished']<=r['cutoff'] and set(r['domains'])=={'scan','modelnet'}
    seconds=r['finished']-r['started']
    blocks=inputs=calls=warmups=0
    for ds,d in r['domains'].items():
        for k,h in d['blocks'].items():
            assert sha(folder/ds/(k+'.npz'))==h
        blocks+=len(d['blocks'])
        inputs+=d['n']
        calls+=sum(c['calls'] for c in d['costs'].values())
        warmups+=sum(json.loads((folder/ds/'environment.txt').read_bytes())['warmup']['calls'])
    if mode=='pose':
        assert calls==inputs*345 and inputs==880
        calls=(inputs+55*5)*(15*9+2*30)
    if mode=='adaptive':
        extra=json.loads((folder/'modelnet/config.json').read_bytes())['extra']
        with (ROOT/(rid+'_timing.csv')).open() as f:
            times=list(csv.DictReader(f))
        assert calls==sum(int(t['calls']) for t in times if t['arm'] in extra['controls'])
        calls=sum(int(t['calls']) for t in times)+extra['extra_probes']
    assert calls==EXPECTED[mode] and warmups==78 and blocks==(11 if mode=='trace' else 32)
    row=dict(run_id=rid,mode=mode,git=r['local_head'],elapsed_seconds=round(seconds,2),
             estimated_cu=round(seconds*2.73/3600,4),blocks=blocks,inputs=inputs,prior_calls=calls,
             warmup=warmups,backward_scd=8*inputs if mode=='protect' else 0,
             samples=0,util_pct='',peak_used_mib='',min_free_mib='')
    if mode!='trace':
        with (folder/'utilization.csv').open() as f:
            stats=np.array([[int(x) for x in t[1:]] for t in csv.reader(f) if len(t)==4])
        assert (stats>=0).all() and (stats[:,0]<=100).all()
        row.update(samples=len(stats),util_pct=round(stats[:,0].mean(),3),
                   peak_used_mib=stats[:,1].max(),min_free_mib=stats[:,2].min())
    return dict(row,source=r['source'],phase=r['phase'],archive=z.name,bytes=r['bytes'],
                sha256=r['sha256'],drive=r['drive'])


if __name__=='__main__':
    assert __debug__
    rows=[entry(p) for p in sorted(ROOT.glob('202*_xyz_*.json'))]
    assert [r['mode'] for r in rows]==list(EXPECTED)
    save('runs.csv',csv_text(rows))
    print({k:round(sum(r[k] for r in rows),2) for k in
           ('elapsed_seconds','estimated_cu','blocks','inputs','prior_calls','warmup','backward_scd','bytes','samples')})
    print('GPU %',round(sum(r['samples']*r['util_pct'] for r in rows[1:])/sum(r['samples'] for r in rows),2))
