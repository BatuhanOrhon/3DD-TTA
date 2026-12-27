"""Paired score analysis. The selector never receives labels or a corruption ID."""
from pathlib import Path
import sys
import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.report import KINDS, csv_text

SEED = 20261230
GROUPS = dict(clean=[0], rotation=[6], other14=[i for i in range(1,16) if i != 6], all15=list(range(1,16)))


def decide(src, xyz, criterion='pmax'):
    if src.shape != xyz.shape or src.shape[-1] < 2 or not np.isfinite([src, xyz]).all():
        raise ValueError('Invalid paired logits')
    def score(z):
        z = z.astype('float64')
        z -= z.max(-1, keepdims=True)
        if criterion == 'margin':
            return -np.partition(z, -2, axis=-1)[..., -2]
        p = np.exp(z)
        total = p.sum(-1)
        if criterion == 'entropy':
            return (p*z).sum(-1)/total - np.log(total)
        if criterion != 'pmax':
            raise ValueError(criterion)
        return 1/total
    return np.where((score(src) >= score(xyz))[...,None], src, xyz)


def paired(logits, y, comparisons, ds, kinds=KINDS, groups=GROUPS):
    assert len(y)>0 and y.ndim==1
    assert all(z.shape[:2]==(len(kinds),len(y)) and np.isfinite(z).all() for z in logits.values())
    rng=np.random.default_rng(SEED)
    w=rng.multinomial(len(y),np.ones(len(y))/len(y),size=10000)/len(y)
    acc={m:z.argmax(-1)==y[None] for m,z in logits.items()}
    rows=[]
    for name,take in {**{k:[i] for i,k in enumerate(kinds)},**groups}.items():
        d=np.stack([acc[a][take].astype(int)-acc[b][take] for a,b in comparisons],axis=-1)
        m=d.mean(0)*100
        lo,hi=np.quantile(w@m,[.025,.975],axis=0)
        for j,(a,b) in enumerate(comparisons):
            rows.append(dict(dataset=ds,group=name,method=a,reference=b,n=len(y)*len(take),
                             correct=int(acc[a][take].sum()),baseline=int(acc[b][take].sum()),
                             fixes=int((d[:,:,j]>0).sum()),losses=int((d[:,:,j]<0).sum()),
                             pp=round(float(m[:,j].mean()),6),lo=round(float(lo[j]),6),hi=round(float(hi[j]),6)))
    return rows


def screen(root,ds):
    by_kind=[]
    for k in KINDS:
        with np.load(root/ds/(k+'.npz'),allow_pickle=False) as a:
            if not by_kind:
                ids,y=a['ids'],a['labels']
            np.testing.assert_array_equal(ids,a['ids'])
            np.testing.assert_array_equal(y,a['labels'])
            assert str(a['condition'])==k and str(a['dataset'])==ds and a['methods'][6]=='F'
            by_kind.append(a['logits'][:,[0,6]])
    src,xyz=np.stack(by_kind).transpose(2,0,1,3)
    assert len(ids)==120
    names=('pmax','margin','entropy')
    z={'source':src,'F':xyz,**{n:decide(src,xyz,n) for n in names}}
    return paired(z,y,[('F','source')]+[(n,'F') for n in names],ds)


if __name__=='__main__':
    print(csv_text([r for ds in ('modelnet','scan') for r in screen(Path(sys.argv[1]),ds)]),end='')
