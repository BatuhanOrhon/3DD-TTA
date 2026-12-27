"""Matched comparisons across the archived six-arm run and the extra half-noise run."""
import argparse
from pathlib import Path
import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226 import report as r, selection

PAIRS=(('G','A'),('D','G'),('I','C'),('F','I'),('I','G'),('F','A'),('I','source'))
GROUPS={k:[i] for i,k in enumerate(r.KINDS)}
GROUPS.update(all15=list(range(1,16)),other14=[i for i in range(1,16) if i!=6])

def compare(ds,first,half):
    rows=[]
    for a,h in zip(first,half):
        for k in ('keys','ids','labels','condition','dataset'):
            assert np.array_equal(a[k],h[k])
        np.testing.assert_array_equal(a['logits'][:,0],h['logits'][:,0])
    y=first[0]['labels']
    correct={}
    for blocks in (first,half):
        for j,key in enumerate(blocks[0]['methods']):
            hit=np.stack([b['logits'][:,j].argmax(-1)==y for b in blocks])
            if key in correct:np.testing.assert_array_equal(correct[key],hit)
            correct[key]=hit
    n=len(y)
    w=np.random.default_rng(20261229).multinomial(n,np.full(n,1/n),size=10000).astype(float)/n
    for name,ix in GROUPS.items():
        for arm,ref in PAIRS:
            diff=correct[arm][ix].astype(int)-correct[ref][ix].astype(int)
            lo,hi=np.quantile(w@(100*diff.mean(0)),[.025,.975])
            rows.append(dict(dataset=ds,group=name,n=diff.size,method=arm,reference=ref,
                             pp=100*diff.mean(),lo=lo,hi=hi,fixes=(diff>0).sum(),losses=(diff<0).sum()))
    return rows

def run(folder,first,second):
    matched,selection_rows=[],[]
    for ds in ('modelnet','scan'):
        a,h=(selection.load(run,ds) for run in (first,second))
        for blocks in (a,h):
            selection_rows.extend(selection.score(blocks,ds))
        matched.extend(compare(ds,a,h))
        for f in ('paired','summary','per_corruption'):
            save(folder/('half_'+ds+'_'+f+'.csv'),(second/ds/(f+'.csv')).read_text())
    save(folder/'selection.csv',r.csv_text(selection_rows))
    save(folder/'noise.csv',r.csv_text(matched))

def save(path,text):
    if path.exists():
        assert path.read_text()==text
    else:
        with path.open('x') as f:f.write(text)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable checks')
    ap=argparse.ArgumentParser()
    for key in ['folder','first','second']:ap.add_argument(key,type=Path)
    a=ap.parse_args()
    run(a.folder,a.first,a.second)
