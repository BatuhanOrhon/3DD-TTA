"""Check each native sample and its audit split before fitting any selector."""
from pathlib import Path
import json
import sys

import numpy as np

from .generate import N, SEED, BLOCK, KINDS, digest, validate, x


def source(root):
    receipt=json.loads(root.with_suffix('.receipt.json').read_bytes())
    assert receipt['rid']==root.name and receipt['datasets']==['synthetic']
    assert digest(root.with_name(receipt['archive']))==receipt['sha256']
    assert receipt['inputs']==x.INPUT and digest(root/'source.zip')==receipt['source']
    base=root/'synthetic'
    cfg=json.loads((base/'config.json').read_bytes())
    assert cfg==dict(run_id=root.name,inputs=x.INPUT,prior=x.source.AUTHOR_STATES['prior'],
                     source=receipt['source'],cutoff=receipt['cutoff'],sampler='official.sample',
                     nodes=1024,steps=500,seed_start=SEED,train=64,audit=32,batch=1,
                     chain_calls=501,blocks=KINDS,block_size=BLOCK)
    manifest=json.loads((base/'manifest.json').read_bytes())
    assert list(manifest)==KINDS and {p.stem for p in base.glob('*.npz')}==set(KINDS)
    log=(root/'stdout.log').read_text().splitlines()
    parts=[]
    for i,k in enumerate(KINDS):
        file=base/(k+'.npz')
        assert digest(file)==manifest[k]
        assert sum(line.endswith(' BLOCK_READY synthetic '+k+' '+manifest[k]) for line in log)==1
        with np.load(file,allow_pickle=False) as b:
            validate(b,i)
            parts.append(dict(b))
    a={field:np.concatenate([b[field] for b in parts]) for field in parts[0]}
    assert len({r.tobytes() for r in a['points']})==N
    receipt.update(config=cfg,manifest=manifest,calls=int(a['calls'].sum()),peak_mib=float(a['peak_mib'].max()),
                   seconds_B1_mean=float(a['seconds'].mean()),seconds_B1_median=float(np.median(a['seconds'])),
                   sample_std=float(a['points'].std()))
    return a['points'],receipt


if __name__=='__main__':
    points,record=source(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(record,f,indent=2)
        f.write('\n')
    print(points.shape,record['calls'],record['seconds_B1_mean'],record['peak_mib'],record['sample_std'])
