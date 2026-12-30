"""CPU classification on all archived R5 selections. No CUDA/CPU score pooling."""
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch
from knowledge.evidence.xyz_next_20261228.audit import BASE
from knowledge.evidence.xyz_time_20261227.pilot import classify
from .decisions import KINDS, ROOT, POSE, block, panel, spatial, x
from .extend import propose
from .hybrid import rot, supported


@torch.no_grad()
def run(output):
    torch.manual_seed(20261226)
    torch.set_num_threads(2)
    with (ROOT/'choices.csv').open() as f:
        selected={(r['dataset'],int(r['key'])) for r in csv.DictReader(f) if int(r['projected'])}
    assert len(selected)==85
    env=x.load(BASE/'unpacked','cpu')
    writer=None
    for ds in ('modelnet','scan'):
        with panel(ds) as data:
            for kind in KINDS:
                raw=data[kind]
                with block(POSE,ds,kind) as b:
                    for j,key in enumerate(b['keys']):
                        if (ds,key) not in selected:
                            continue
                        start=time.monotonic()
                        i,=np.flatnonzero(data['ids']==b['ids'][j])
                        keep=spatial(raw[i])[0]
                        np.testing.assert_array_equal(keep,b[f'{i}_keep'])
                        y,mask,idx=x.read_input(raw[i][keep],0,kind,key,env[1],'cpu')
                        out,meta=rot.run(env[0],y,mask,idx,'incremental')
                        seq=meta['rotations']
                        assert len(seq)==8 and meta['total_calls']==9
                        last=seq[-1].double().numpy()
                        trial=propose(y[0].numpy(),dict(incremental=last),True)
                        row=dict(dataset=ds,id=b['ids'][j],kind=kind,key=key,cpu_gate=int(supported(y,seq[0])),
                                 label=b['labels'][j],l4=b['logits'][j,list(b['methods']).index('incremental')].argmax(),
                                 cpu=classify(env,ds,out).argmax())
                        for k in ('1.5','2'):
                            full=out.clone()
                            full[:,2]=out[:,2]@out.new_tensor(last.T@trial['scale'+k][0])
                            row['scale'+k]=classify(env,ds,full).argmax()
                            row['accepted'+k]=int(trial['gate'+k][2])
                            row['gate'+k]=row['scale'+k] if row['accepted'+k] else row['cpu']
                        if writer is None:
                            writer=csv.DictWriter(output,fieldnames=list(row),lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(row)
                        output.flush()
                        selected.remove((ds,key))
                        print(ds,kind,key,len(selected),round(time.monotonic()-start,3),flush=True)
    assert not selected


if __name__=='__main__':
    assert __debug__
    with Path(sys.argv[1]).open('x') as out:
        run(out)
