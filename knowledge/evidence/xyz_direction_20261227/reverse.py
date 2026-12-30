"""Post-hoc reverse-sign check. This cannot confirm a candidate on the discovery rows."""
import csv
from pathlib import Path
import sys
import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text
from knowledge.evidence.xyz_pairs_20261227.report import tables
from .report import KINDS, METHODS

NAMES = ('away10','zero10','half10','random10','invert10','toward10','guide10','zero9','half9')


def reverse(root,dest):
    for ds in ('modelnet','scan'):
        parts = {}
        for k in KINDS:
            with np.load(root/ds/(k+'.npz'),allow_pickle=False) as b:
                assert tuple(b['methods'])==METHODS and (b['calls'][:,1]==10).all()
                z = b['logits'][:,[METHODS.index(m) for m in NAMES]]
                parts[k]=dict(methods=NAMES,labels=b['labels'],logits=z)
        text = tables(root.name,ds,parts)['paired.csv']
        rows = list(csv.DictReader(text.splitlines()))
        for row in rows:
            row.update(analysis='post-hoc',equal_budget=int(row['control'].endswith('10')))
            if row['group']=='all15':
                print(ds,row['control'],row['gain'],row['loss'],*[round(float(row[k]),2) for k in ('diff_pp','lo','hi')])
        with (dest/(ds+'_reverse.csv')).open('x') as f:
            f.write(csv_text(rows))


if __name__=='__main__':
    reverse(*map(Path,sys.argv[1:]))
