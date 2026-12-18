"""Independently check online vs offline choices, then tabulate both signs by seed."""
import csv
import io
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.axis_gate_replay import prefer_wide
from scripts.report_submit_axis import verify
from scripts.publication_protocol import probabilities


def audit(path):
    plan=verify(path)['plan']
    assert plan['arms']==['D','axis','F','move60']
    with ZipFile(path) as z:
        for c in plan['conditions']:
            for seed in plan['seeds']:
                blocks=[]
                for i in range(0,len(plan['ids']),plan['block']):
                    with np.load(io.BytesIO(z.read(f'{c}_s{seed}_b{i:03d}.npz')),allow_pickle=False) as f:
                        blocks.append(dict(f))
                def cat(k):
                    return np.concatenate([row[k] for row in blocks])
                pose,logits,y=map(cat,('pose','logits','labels'))
                select=prefer_wide(pose[:,3])
                choice=np.where(select,3,0)
                idx=np.arange(len(y))
                assert np.array_equal(pose[:,1],pose[idx,choice])
                scores=probabilities(logits).mean(-2).argmax(-1)
                assert np.array_equal(scores[:,1],scores[idx,choice])
                for h,head in enumerate(plan['heads']):
                    a=scores[:,1,h]
                    d=scores[:,0,h]
                    yield dict(condition=c,seed=seed,head=head,n=len(y),wide=select.sum(),
                               changes=(a!=d).sum(),fixes=((a==y)&(d!=y)).sum(),
                               losses=((a!=y)&(d==y)).sum(),online_correct=(a==y).sum(),
                               base_correct=(d==y).sum(),replay_logit_max_abs=np.abs(
                                   logits[:,1,h]-logits[idx,choice,h]).max())


if __name__=='__main__':
    rows=list(audit(Path(sys.argv[1])))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
