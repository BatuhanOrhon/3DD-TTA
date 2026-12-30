"""Exercise the two routes on the first pilot rotation of each type, without classification."""
import csv
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_next_20261228.audit import BASE, panel
from .decisions import ROOT, POSE, block, spatial, csv_text, x
from .hybrid import rot, run


def check(dest):
    torch.manual_seed(20261226)
    torch.set_num_threads(2)
    prior,reader,*_=x.load(BASE/'unpacked','cpu')
    with (ROOT/'choices.csv').open() as f:
        rows=list(csv.DictReader(f))
    results=[]
    for ds in ('modelnet','scan'):
        cases={}
        with block(POSE,ds,'rotation') as z:
            pca=z['applied'][:,list(z['methods']).index('surface')]
            choices=[r for r in rows if r['dataset']==ds and r['kind']=='rotation']
            for r,active in zip(choices,pca,strict=True):
                cases.setdefault('r5' if int(r['projected']) else ('pca' if active else 'off'),r)
        with panel(ds) as data:
            for route,r in cases.items():
                i,=np.flatnonzero(data['ids']==int(r['id']))
                raw=data['rotation'][i]
                args=x.read_input(raw[spatial(raw)[0]],0,'rotation',int(r['key']),reader,'cpu')
                with patch.object(prior,'phi',wraps=prior.phi) as network:
                    out,decision=run(prior,*args)
                assert network.call_count==9
                reference,_=rot.run(prior,*args,decision['arm'])
                assert torch.equal(out,reference) and torch.isfinite(out).all()
                actual='r5' if decision['arm']=='incremental' else 'pca' if decision['pca'] else 'off'
                assert actual==route
                result=dict(dataset=ds,id=r['id'],key=r['key'],archive_route=route,cpu_route=actual,
                            **decision,bit_equal=int(torch.equal(out,reference)))
                results.append(result)
                print(result,flush=True)
    assert {r['arm'] for r in results}=={'incremental','surface'}
    with dest.open('x') as f:
        f.write(csv_text(results))


if __name__=='__main__':
    assert __debug__
    check(Path(sys.argv[1]))
