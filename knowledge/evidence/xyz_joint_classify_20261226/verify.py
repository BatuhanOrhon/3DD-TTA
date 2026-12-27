"""Check the object keys, labels, geometry decisions and score counts independently of PyTorch."""
from hashlib import sha256
import csv
import json
from pathlib import Path
import sys

import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226 import report as r

def verify(run,inputs,ds):
    out=run/ds
    cfg=json.loads((out/'config.json').read_bytes())
    pilot=cfg['pilot']
    assert cfg['dataset']==ds and cfg['run_id']==run.name and cfg['methods']==list(r.HALF if cfg.get('noise')==[.5] else r.METHODS)
    assert cfg['policy']['start']==80 and cfg['policy']['tau']==.1 and cfg['policy']['steps']==8
    assert cfg['guidance']=='gradient .1 / 1.2' and cfg['readout']=='t0'
    kinds=['rotation','original','gaussian'] if pilot else list(r.KINDS)
    assert cfg['kinds']==kinds and cfg['severity']==5
    registry=Path(__file__).resolve().parents[1]/'xyz_joint_20261226'
    split=json.loads((registry/f'{ds}_split.json').read_bytes())
    path=inputs/f'{ds}_dev.zip'
    ref=json.loads((registry/f'{ds}_receipt.json').read_bytes())
    assert sha256(path.read_bytes()).hexdigest()==ref['archive_sha256']
    with np.load(path,allow_pickle=False) as a:
        ids,y=a['ids'],a['labels']
    assert ids.tolist()==split['development'] and cfg['stride']==split['source_size']
    assert not set(ids).intersection(split['reserved'])
    if pilot:
        with (registry/'pilot.csv').open() as f:
            raw={(int(b['object_id']),b['condition'],b['start']):b for b in csv.DictReader(f) if b['dataset']==ds}
        with (registry/'wide.csv').open() as f:
            wide={(int(b['object_id']),b['condition']):b for b in csv.DictReader(f) if b['dataset']==ds}
        mask=np.isin(ids,[i for i,k,g in raw])
        ids,y=ids[mask],y[mask]
    assert ids.tolist()==cfg['ids'] and {p.stem for p in out.glob('*.npz')}==set(kinds)
    parts={}
    log=(run/'stdout.log').read_text().splitlines()
    for k in kinds:
        blob=out/(k+'.npz')
        with np.load(blob,allow_pickle=False) as a:
            b=dict(a)
        r.validate(ds,k,ids,y,b)
        assert list(b['methods'])==cfg['methods']
        token=f" BLOCK_READY {ds} {k} "+sha256(blob.read_bytes()).hexdigest()
        assert sum(l.endswith(token) for l in log)==1
        if pilot:
            for i,num in enumerate(ids):
                expected=[False]
                for g in ('gaussian','zero'):
                    u=raw[num,k,g]
                    expected.extend([False,u['unverified']=='accepted',u['verified']=='accepted'])
                expected.extend(wide[num,k][m]=='accepted' for m in ('wide','rechecked'))
                assert np.array_equal(expected,b['moves'][i]),(num,k)
        parts[k]=b
    stats=r.tables(ds,run.name,parts)
    for name,text in stats.items():
        orig=list(csv.DictReader((out/name).read_text().splitlines()))
        rebuilt=list(csv.DictReader(text.splitlines()))
        assert len(orig)==len(rebuilt)
        for row,q in zip(orig,rebuilt):
            assert row.keys()==q.keys()
            for key,v in row.items():
                if v!=q[key]:assert abs(float(v)-float(q[key]))<1e-8,(key,v,q[key])
    assert any(l.endswith(' DOMAIN_READY '+ds) for l in log)
    print(ds,len(ids),len(kinds),len(ids)*len(kinds)*len(cfg['methods']),'verified')
    return stats

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable checks')
    for ds in sys.argv[3:]:
        verify(Path(sys.argv[1]),Path(sys.argv[2]),ds)
