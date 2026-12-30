"""Only synthetic nuisances and prepared clean pilot inputs. No class or archived score access."""
from pathlib import Path
import json
import numpy as np
from knowledge.evidence.xyz_next_20261228.adaptive import stress, STRESS
from .adaptive_live import draws,dimensions,calibrate,options
from .decisions import panel, readers, x, CHECK, spatial, csv_text, save, ROOT


def main():
    chunks=[]
    records=[]
    rho=json.loads((ROOT/'calibration.json').read_bytes())['rho']
    reader=readers()[0]
    for ds in ('modelnet','scan'):
        vals=[]
        with panel(ds) as p:
            raw=p['original']
            for i in np.flatnonzero(np.isin(p['ids'],CHECK[ds]['half_missing'])):
                uid=int(p['ids'][i])
                y,m,_=x.read_input(raw[i][spatial(raw[i])[0]],0,'original',uid,reader,'cpu')
                pts=y[m]
                vals.append(draws(pts.numpy(),uid,rho))
                for name,cloud in zip(STRESS,stress(pts[None],uid)):
                    noisy=cloud.numpy()+rho[-1]*np.random.default_rng([20261230,uid]).standard_normal(cloud.shape).astype('f')
                    for level,data in ((0.,cloud.numpy()),(rho[-1],noisy)):
                        feat=dimensions(data)
                        records.append(dict(ds=ds,id=uid,kind=name,sigma=level,k8=feat[0],k16=feat[1]))
        chunks.append(np.asarray(vals))
    cfg=calibrate(chunks,[np.zeros((40,2)),np.zeros((15,2))],rho)
    for k in ('steps','threshold','pilot_calibration_calls','grid','short'):
        cfg.pop(k)
    print(cfg,flush=True)
    for r in records:
        t,a,b,ok=options([r['k8'],r['k16']],cfg)
        r.update(time=t,a=a,joint_a=b,confident=int(ok))
    assert len(records)==770
    save('start_calibration.json',json.dumps(cfg,indent=2)+'\n')
    save('start_stress.csv',csv_text(records))
    for r in records:
        t,a,b,ok=options([r['k8'],r['k16']],dict(cfg,scale16=True))
        r.update(time=t,a=a,joint_a=b,confident=int(ok))
    save('k16_stress.csv',csv_text(records))


if __name__=='__main__':
    main()
