"""CPU check of the two within-row prefixes up to the filtered CF30 read."""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w
from .audit import BASE, CHECK, KINDS, ROOT, STRIDE, csv_text, digest, panel, save
from .cf_trace import compare
from .masks import OFFICIAL
from .smoke import host_cf


def inputs():
    with (ROOT/'parity.csv').open() as f:
        rows = list(csv.DictReader(f))
    for ds in ('modelnet','scan'):
        with panel(ds) as data:
            for j, kind in enumerate(KINDS):
                ids = CHECK[ds]['parity'].get(kind, [])
                if not ids:
                    continue
                raw = data[kind]
                for i in np.flatnonzero(np.isin(data['ids'], ids)):
                    record = rows.pop(0)
                    uid = int(data['ids'][i])
                    key = uid + STRIDE[ds]*j
                    assert (ds,kind,uid,key) == (record['dataset'],record['condition'],int(record['id']),int(record['key']))
                    keep = w.spatial(raw[i])[0]
                    assert digest(raw[i].tobytes()) == record['raw_sha256']
                    assert digest(keep.tobytes()) == record['mask_sha256']
                    yield ds, kind, uid, key, raw[i], keep
    assert not rows


@torch.no_grad()
def orders(out: Path) -> None:
    out.mkdir()
    torch.set_num_threads(2)
    env = w.x.load(BASE/'unpacked', 'cpu')
    cf = w.repair.transfer.load_cf(OFFICIAL, env[0].model)
    summary = []
    for ds, kind, uid, key, raw, keep in inputs():
        def read(points, trace=True):
            return host_cf(env,cf,ds,points,kind,key,trace=trace)

        def xyz(points):
            result = w.pose.predict(env,ds,points,kind,key,lambda:None,'cpu')
            assert result['calls']==[9] and np.isfinite(result['logits']).all()
            return result

        points = raw[keep] if not keep.all() else raw
        plain = read(points, False)
        first, second = read(points), read(points)
        # The original full worker reused the raw pair when the mask removed nothing.
        if not keep.all():
            xyz(raw)
            read(raw, False)
        pose_b, full = xyz(points), read(points)
        pose_c, cross = xyz(points), read(points)
        for k in ('angle','logits'):
            np.testing.assert_array_equal(pose_b[k],pose_c[k])
        prefix = out/f'{ds}_{key}'
        for name, trace in [('plain',plain),('first',first),('second',second),('full',full),('cross',cross)]:
            with Path(f'{prefix}_{name}.npz').open('xb') as f:
                np.savez(f, **{k:v.numpy() for k,v in trace.items()})
        result = dict(dataset=ds,condition=kind,id=uid,key=key,changed=int(not keep.all()),
                      pose_deg=pose_b['angle'][0],fields=len(full))
        for pair, a, b in [('observer',plain,{k:first[k] for k in plain}),
                           ('repeat',first,second),('prefix',second,full),('order',full,cross)]:
            rows = compare(a,b)
            Path(f'{prefix}_{pair}.csv').write_text(csv_text(rows))
            differences = [r for r in rows if r['first_sha256']!=r['second_sha256']]
            result[pair+'_first'] = differences[0]['field'] if differences else ''
            result[pair+'_max'] = max(r['max_abs'] for r in rows)
        print(ds,kind,key,len(summary)+1,result['order_max'],flush=True)
        summary.append(result)
    assert len(summary)==26 and all(r['fields']==701 for r in summary)
    save('host_orders.csv',csv_text(summary))


if __name__ == '__main__':
    assert __debug__ and len(sys.argv)==2
    orders(Path(sys.argv[1]))
