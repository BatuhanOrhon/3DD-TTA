"""Reuse the 384-object panel to pair the two contenders and check the B1 subsample."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.scan_preserve_20261220.compare import analysis, control, csv, protocol, s
from knowledge.evidence.dgcnn_gate_20261220.verify import HERE, PREV, check, sha


def recount(root):
    meta, data = s.inputs(root/'result/preparation'/PREV.name/'sample.zip')
    scores = {}
    for name, fn in [('receipt.json',s.recount),('cf_receipt.json',control.recount)]:
        record = json.loads((PREV/name).read_bytes())
        path = root/record['local']
        assert sha(path.read_bytes()) == record['sha256']
        with ZipFile(path) as z:
            check(z)
            cfg, pred, _, _ = fn(z.read,meta,data)
        assert cfg['ids'] == meta['ids']
        for (head,method), values in pred.items():
            if head == 'dgcnn':
                if method in scores:
                    np.testing.assert_array_equal(scores[method],values)
                scores[method] = values
    return meta, data, scores


def pairs(meta,data,scores):
    w, draws = analysis.weights(meta,data['strata'])
    rows = []
    for group in ('all15','original','noise4','other11','rotation'):
        ix = [s.KINDS.index(k) for k in analysis.GROUPS[group]]
        y = data['labels']
        for a,b in [('preserve','xyz'),('preserve','xyz_0'),('mean','xyz'),('B','interp')]:
            new, old = (scores[m][ix]==y for m in (a,b))
            change = (new.mean(0)-old.mean(0))*100
            lo,hi = np.quantile(draws@change,[.025,.975])
            rows.append(dict(group=group,method=a,base=b,n=new.size,fixes=(new & ~old).sum(),
                             losses=(old & ~new).sum(),pp=change@w,lo=lo,hi=hi))
    return csv(rows)


def timed(scores,meta):
    receipt = json.loads((HERE/'scan_receipt.json').read_bytes())
    path = Path(receipt['local'])
    assert sha(path.read_bytes()) == receipt['sha256']
    result = []
    ix = [meta['ids'].index(i) for i in receipt['ids']]
    with ZipFile(path) as z:
        blocks = [json.loads(z.read(k+'.json')) for k in s.KINDS]
    source = np.array([[r['trials']['conditional']['source'] for r in b] for b in blocks])
    np.testing.assert_array_equal(source,scores['aligned'][:,ix])
    for m,name in [('CF30_native','CF30_native'),('XYZ_PM','xyz'),('XYZ_t0','xyz_0'),
                   ('LION_G','mean'),('conditional','preserve')]:
        old = scores[name][:,ix]
        new = np.array([[r['trials'][m]['pred'] for r in b] for b in blocks])
        y = np.array([[r['label'] for r in b] for b in blocks])
        for key,i in [('clean',slice(1)),('all15',slice(1,None))]:
            result.append(dict(method=m,group=key,n=new[i].size,changed=(old[i]!=new[i]).sum(),
                          net_correct=(new[i]==y[i]).sum()-(old[i]==y[i]).sum()))
    return csv(result)


if __name__ == '__main__':
    with protocol():
        meta, data, scores = recount(Path(sys.argv[1]))
    assert (HERE/'scan_pairs.csv').read_bytes() == pairs(meta,data,scores)
    assert (HERE/'scan_sensitivity.csv').read_bytes() == timed(scores,meta)
    print('SCAN_DGCNN_PAIRED_VERIFIED')
