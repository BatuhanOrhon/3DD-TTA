"""Count genuine deletions only where the training generator proves row provenance."""
import numpy as np
from knowledge.evidence.xyz_repair_20261226.stress import background
from .audit import PILOT, KINDS, STRIDE, csv_text, panel, save
from .filters import selections


def counts(ds):
    with panel(ds) as f:
        ids,clean,observed=f['ids'],f['original'],f['background']
        sizes=clean.shape[1]
        for name in ('s5','clusters','surface'):
            for rep in range(3):
                stats=[]
                for uid,x,z in zip(ids,clean,observed):
                    raw=background(x,int(uid),name,rep)
                    if name=='s5' and not rep:
                        np.testing.assert_array_equal(z,raw)
                    masks=np.stack([mask for _,mask,_ in selections(raw,int(uid)+KINDS.index('background')*STRIDE[ds]+rep*100000)])[1:]
                    assert masks[-1].sum()==masks[-2].sum()
                    stats.append(np.column_stack([(~masks[:,:sizes]).sum(1),(~masks[:,sizes:]).sum(1)]))
                for group in (('development',) if ds=='shapenet' else ('pilot','remaining','development')):
                    take=np.ones(len(ids),bool)
                    if group!='development':
                        take=np.isin(ids,PILOT[ds])==(group=='pilot')
                    n=int(take.sum())
                    for label,(lost,removed) in zip(('gate8','sor2','random'),np.array(stats)[take].sum(0)):
                        yield dict(dataset=ds,panel=group,case=name,repeat=rep,filter=label,n=n,
                                   observed=n*sizes,lost=lost,added=n*(len(raw)-sizes),removed=removed)


if __name__=='__main__':
    assert __debug__
    rows=[]
    for ds in ('modelnet','scan','shapenet'):
        rows.extend(counts(ds))
        print(ds,len(rows),flush=True)
    save('stress.csv',csv_text(rows))
