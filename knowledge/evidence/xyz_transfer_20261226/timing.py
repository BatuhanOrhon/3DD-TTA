"""Real throughput on a fixed workload, including CPU work but excluding setup and transfer."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226 import report as old


def timings(l4,t4):
    rows=[]
    for ds in ('modelnet','scan'):
        assert json.loads((l4/ds/'environment.txt').read_bytes())['gpu']=='NVIDIA L4'
        assert json.loads((t4/ds/'environment.txt').read_bytes())['gpu']=='Tesla T4'
        cfg=json.loads((l4/ds/'config.json').read_bytes())
        assert cfg['inputs']==json.loads((t4/ds/'config.json').read_bytes())['inputs']
        for kind in ('gaussian','rotation'):
            f=l4/ds/(kind+'.npz')
            g=t4/'timing'/(ds+'_'+kind+'.npz')
            with np.load(f) as a,np.load(g) as b:
                assert int(b['batch'])==cfg['batch'] and len(a['ids'])==120
                for root,tag,path,z in ((l4,ds+' '+kind,f,a),(t4,'timing '+g.stem,g,b)):
                    old.validate(ds,kind,a['ids'],a['labels'],z)
                    assert tuple(z['methods'])==old.METHODS
                    token=' BLOCK_READY '+tag+' '+sha256(path.read_bytes()).hexdigest()
                    assert sum(line.endswith(token) for line in (root/'stdout.log').read_text().splitlines())==1
                t,u=float(a['seconds']),float(b['seconds'])
                rows.append(dict(dataset=ds,kind=kind,n=len(a['ids']),batch=cfg['batch'],L4_seconds=t,T4_seconds=u,
                                 L4_faster_pct=100*(u/t-1),L4_time_saved_pct=100*(1-t/u),
                                 different_moves=int((a['moves']!=b['moves']).sum()),
                                 different_classes=int((a['logits'].argmax(-1)!=b['logits'].argmax(-1)).sum())))
    t=sum(v['L4_seconds'] for v in rows)
    u=sum(v['T4_seconds'] for v in rows)
    rows.append(dict(dataset='both',kind='all_four',n=480,batch='',L4_seconds=t,T4_seconds=u,
            L4_faster_pct=100*(u/t-1),L4_time_saved_pct=100*(1-t/u),
            different_moves=sum(v['different_moves'] for v in rows),
            different_classes=sum(v['different_classes'] for v in rows)))
    return old.csv_text(rows)


if __name__=='__main__':
    print(timings(*map(Path,sys.argv[1:])),end='')
