"""Match prior-specific zero versus full effects without mixing discovery and replication."""
import csv
from pathlib import Path
import sys

import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text
from knowledge.evidence.xyz_pairs_20261227.report import tables, KINDS
from .pool import load


def run(fixed,short,channel,dest):
    rows=[]
    for ds in ('modelnet','scan'):
        t80=load('pairs',fixed,ds,('zero','full'))
        t60=load('short',short,ds,('zero_60','full_60'))
        latent=load('channels',channel,ds,('zero','full'),day='20261228')
        for k in KINDS:
            take=np.searchsorted(t80[k]['ids'],latent[k]['ids'])
            t80[k]={f:v[take] for f,v in t80[k].items()}
            for b in (t80[k],t60[k]):
                for key in ('ids','keys','labels'):
                    np.testing.assert_array_equal(b[key],latent[k][key])
        for name,data in (('XYZ80',t80),('XYZ60',t60),('LION8',latent)):
            parts={k:dict(b,methods=('zero','full')) for k,b in data.items()}
            out=tables(name,ds,parts)
            by_group={x['group']:x for x in csv.DictReader(out['paired.csv'].splitlines())}
            for key in ('original','rotation','other14','all15'):
                row=by_group[key]
                assert abs((int(row['gain'])-int(row['loss']))*100/int(row['n'])-float(row['diff_pp'])) < 1e-8
                rows.append(row)
    with dest.open('x') as f:f.write(csv_text(rows))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
