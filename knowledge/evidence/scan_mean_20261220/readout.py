"""Post hoc matched PM vs terminal by method. Raw study and registered comparisons stay frozen."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.scan_mean_20261220 import analysis as a, study as s


def main():
    r = json.loads((s.HERE/'receipt.json').read_bytes())
    path = Path(r['local'])
    if s.g.report.file_sha(path)!=r['sha256']:
        raise ValueError('Unknown archive')
    meta = json.loads((s.HERE/'sample.json').read_bytes())
    with ZipFile(path) as z:
        raw = z.read('proof/sample.zip')
        if s.g.sha(raw)!=meta['archive']:
            raise ValueError('Unknown panel')
        with np.load(io.BytesIO(raw),allow_pickle=False) as inputs:
            data = dict(inputs)
        _,scores,_,_ = s.recount(z.read,meta,data)
    w,boot = a.weights(meta,data['strata'])
    for head in s.HEADS:
        for pm,end in [('XYZ','XYZ_terminal'),('D','D_terminal'),('E_pm','E'),('G','F')]:
            def acc(key):
                return np.mean([scores[head,m][1:]==data['labels'] for m in a.METHODS[key]],axis=(0,1))
            diff=acc(pm)-acc(end)
            lo,hi=np.quantile(100*(boot@diff),[.025,.975])
            print(head,pm,end, *(f'{f:.4f}' for f in (100*diff@w,lo,hi)))


if __name__=='__main__':
    main()
