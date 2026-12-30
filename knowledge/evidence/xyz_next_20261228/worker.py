"""B1 worker for the registered ModelNet40 and ScanObjectNN training panels."""
import importlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import scipy
import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w


def utilization():
    return subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.free',
                                    '--format=csv,noheader,nounits'],text=True).strip()


@torch.no_grad()
def main():
    folder,out = map(Path,sys.argv[1:])
    plan = json.loads((out/'plan.json').read_bytes())
    exp = importlib.import_module('.'+plan['module'], __package__)
    def guard():
        if time.time() >= plan['cutoff']:
            raise TimeoutError('Phase cutoff')
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot']
        assert Path('/content/drive').is_mount()
    guard()
    assert __debug__ and torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='NVIDIA L4'
    assert torch.version.cuda=='12.1' and plan['datasets']==['modelnet','scan']
    assert plan['inputs']==w.x.INPUT and plan['rid']==out.name and plan['source']==w.digest(out/'source.zip')
    seed = 20261226
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    info = dict(boot=plan['boot'],python=sys.version,system=platform.platform(),argv=sys.argv,
                torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),backend=w.apply_backend_policy('controlled'))
    env = w.x.load(folder,'cuda')
    info['loaded_memory'] = torch.cuda.mem_get_info()
    cf = w.repair.transfer.load_cf(folder/'official',env[0])
    w.show('LOADED',info['loaded_memory'],utilization())
    context = exp.prepare(plan,env,cf,folder,guard) if hasattr(exp,'prepare') else {}
    methods = exp.methods(plan)
    assert len(set(methods))==len(methods)
    for ds in plan['datasets']:
        ref = w.CHECK[ds]
        assert ref['prior']==w.x.source.AUTHOR_STATES['prior'] and ref['states']==w.x.STATES
        panel,_,stride = w.inputs(folder,ds,False)
        ids,labels = panel['ids'],panel['labels']
        selected = np.isin(ids, ref['half_missing'])
        assert selected.sum()==(40 if ds=='modelnet' else 15)
        if plan['panel']=='remaining':
            selected = ~selected
        elif plan['panel'] in ('parity','all'):
            selected[:] = True
        else:
            assert plan['panel']=='pilot'
        target = out/ds
        target.mkdir()
        cfg = dict(run_id=out.name,stage=plan['mode'],dataset=ds,methods=methods,seed=seed,
                   panel=plan['panel'],states=w.x.STATES,prior=ref['prior'],inputs=w.x.INPUT,stride=stride,
                   keys='id + stride * condition index',kinds=plan['kinds'][ds],severity=5,
                   source=plan['source'],rule=w.RULE,cf=w.repair.sh.CF_OPTIONS,grid=w.pose.GRID,
                   guidance='gradient .1 / 1.2',retained=.95,batch=1,readout='t0',bootstrap_seed=20261227,
                   selected={k:ref['parity'][k] if plan['panel']=='parity' else ids[selected].tolist()
                             for k in plan['kinds'][ds]},extra=context.get('config'))
        (target/'config.json').write_text(json.dumps(cfg,indent=2))
        (target/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (target/'notes.md').write_text(exp.__doc__+'\nTraining only. B1. Warm-up excluded. Times in seconds, memory in MiB.')
        warm_id = np.flatnonzero(np.isin(ids,cfg['selected']['upsampling']))[0]
        warm = panel['upsampling'][warm_id]
        key = int(ids[warm_id]+stride*w.KINDS.index('upsampling'))
        r = w.row(env,cf,ds,'upsampling',warm,w.spatial(warm)[0],key,('xyz_filtered','cf_filtered'),guard)
        free,total = torch.cuda.mem_get_info()
        assert free>.2*total and np.isfinite(r['logits']).all() and list(r['calls'])==[9,30]
        info['warmup'] = dict(batch=1,peak_mib=float(r['peak_mib'].max()),seconds=r['seconds'].tolist(),
                              calls=r['calls'].tolist(),free=free,total=total,id=int(ids[warm_id]),
                              utilization_used_free=utilization())
        w.show('WARM',ds,info['warmup'])
        (target/'environment.txt').write_text(json.dumps(info,indent=2))
        blocks = {}
        for kind in plan['kinds'][ds]:
            guard()
            started = time.monotonic()
            raw = panel[kind]
            assert len(raw)==len(ids) and raw.dtype==np.float32 and np.isfinite(raw).all()
            take = np.flatnonzero(np.isin(ids,cfg['selected'][kind]))
            assert len(take)==len(cfg['selected'][kind]) and len(take)>0
            keys = ids+stride*w.KINDS.index(kind)
            load_s = time.monotonic()-started
            data = []
            extra = {}
            for pos,i in enumerate(take,1):
                guard()
                row = exp.measure(env,cf,ds,kind,raw[i],int(keys[i]),guard,plan,context)
                assert row['logits'].shape==(len(methods),40 if ds=='modelnet' else 15)
                assert np.isfinite(row['logits']).all() and np.isfinite(row['seconds']).all()
                for k,v in row.pop('extra',{}).items():
                    extra[str(i)+'_'+k]=v
                data.append(row)
                if pos==1 or pos%12==0 or pos==len(take):
                    w.show(ds,kind,pos,len(take),round(time.monotonic()-started,2),utilization())
            block = dict(dataset=ds,condition=kind,ids=ids[take],labels=labels[take],keys=keys[take],
                         methods=methods,load_s=load_s,elapsed=time.monotonic()-started,
                         **{f:np.stack([a[f] for a in data]) for f in data[0]})
            file=target/(kind+'.npz')
            with file.open('xb') as f:
                np.savez_compressed(f,**block,**extra)
            blocks[kind]={k:block[k] for k in ('ids','labels','logits','methods')}
            w.show('BLOCK_READY',ds,kind,w.digest(file))
            del extra,data,block
        assert w.x.classifier.state_hash(env[3][ds])==w.x.STATES[ds]
        assert w.x.source.model_hash(env[0])==ref['prior']
        for name,body in w.tables(out.name,ds,blocks).items():
            (target/name).write_text(body)
        panel.close()
        w.show('DOMAIN_READY',ds)
    w.show('WORKER_COMPLETE',out.name)


if __name__=='__main__':
    target=Path(sys.argv[2])/'utilization.csv'
    with target.open('x') as stream:
        monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,memory.free',
                                  '--format=csv,noheader,nounits','-l','5'],stdout=stream)
        try:
            main()
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
