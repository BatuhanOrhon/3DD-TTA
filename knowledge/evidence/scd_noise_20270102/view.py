"""Prepare a private, offline HTML example for the first signed training object in each domain."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .probe import KINDS, panels, score, signals, target, x


def build(folder,shape,dest):
    root=Path(__file__).parent
    assert torch.get_num_threads()==1
    prior,reader=x.load(folder,'cpu')[:2]
    examples=[]
    with (root/'points.csv').open() as f:
        table={(r['domain'],int(r['uid']),r['kind'],r['signal']):r for r in csv.DictReader(f)}
    for ds,ids,data in panels(folder,shape):
        for k in KINDS:
            raw=data[k][0]
            values=signals(raw,prior,reader.__globals__)
            truth=target(ids[0],k,data['original'][0],raw)
            for m,arr in values.items():
                ref=table[ds,ids[0],k,m]
                np.testing.assert_allclose(score(arr,truth),[float(ref['auc']),float(ref['precision'])],atol=1.e-10)
            examples.append(dict(ds=ds,id=ids[0],kind=k,points=raw.astype(float).round(5).tolist(),
                                 truth=np.flatnonzero(truth).tolist(),
                                 order={m:np.argsort(-v,kind='stable').tolist() for m,v in values.items()}))
    assert len(examples)==12
    page=(root/'view.html.in').read_text()
    assert page.count('EXAMPLE_DATA')==1
    with dest.open('x') as f:
        f.write(page.replace('EXAMPLE_DATA',json.dumps(examples,separators=(',',':'),allow_nan=False)))


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
