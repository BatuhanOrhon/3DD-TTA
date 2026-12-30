"""B1 classification on locked training rows. The GPU worker never fits a model."""
import argparse
import json
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import scipy
import torch
from knowledge.evidence.xyz_joint_classify_20261226 import inference as x
from knowledge.evidence.xyz_joint_classify_20261226.worker import calibrate, digest, inputs, show
from knowledge.evidence.xyz_joint_classify_20261226.report import KINDS
from knowledge.evidence.xyz_pairs_20261227.report import tables as paired


def classify(env, ds, out):
    ops = env[2]
    # Preserve the archived rotation kernel shape and terminal position.
    v = torch.cat((out[0],out[0,:1].expand(37,-1,-1)))
    v = ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](v), 'x', np.pi/2)[2:3]
    return x.classify(env,ds,x.aligned(env,ds,v))[0]


def contrasts(rid, ds, parts, controls):
    methods = tuple(parts['original']['methods'])
    result = paired(rid,ds,parts)
    rows = []
    for main,others in controls.items():
        names = (main,*others)
        cols = [methods.index(m) for m in names]
        view = {k:dict(b,methods=names,logits=b['logits'][:,cols]) for k,b in parts.items()}
        rows.extend(paired(rid,ds,view)['paired.csv'].splitlines()[1:])
    result['paired.csv'] = result['paired.csv'].splitlines()[0]+'\n'+'\n'.join(rows)+'\n'
    return result


def check(b,ds,k,ids,labels,methods,budgets=9):
    n,c = len(ids),40 if ds=='modelnet' else 15
    assert str(b['dataset'])==ds and str(b['condition'])==k and tuple(b['methods'])==methods
    assert n==len(set(ids)) and np.isin(labels,np.arange(c)).all()
    np.testing.assert_array_equal(b['ids'],ids)
    np.testing.assert_array_equal(b['labels'],labels)
    np.testing.assert_array_equal(b['keys'],ids+KINDS.index(k)*(9840 if ds=='modelnet' else 2309))
    assert b['logits'].shape==(n,len(methods),c) and b['logits'].dtype==np.float32
    assert np.isfinite(b['logits']).all() and b['elapsed']>0 and (b['calls']==budgets).all()
    for key in ('seconds','calls','peak_mib'):
        a = b[key]
        assert a.shape==(n,len(methods)) and (a>0).all() and np.isfinite(a).all()


def main(spec):
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',required=True)
    parser.add_argument('--cutoff',type=int,required=True)
    parser.add_argument('--datasets',nargs='+',required=True)
    parser.add_argument('--boot',required=True)
    a = parser.parse_args()
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    def guard():
        if time.time()>=a.cutoff:
            raise TimeoutError('Pilot deadline')
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==a.boot
        assert Path('/content/drive').is_mount()
    guard()
    assert __debug__ and torch.cuda.device_count()==1 and a.datasets==['modelnet','scan']
    seed = 20261226
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    info = dict(device='cuda',torch=str(torch.__version__),numpy=np.__version__,scipy=scipy.__version__,
                system=platform.platform(),python=sys.version,argv=sys.argv,boot=a.boot,
                backend=apply_backend_policy('controlled'),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda)
    assert info['gpu']=='Tesla T4' and info['cuda']=='12.1'
    env = x.load(a.folder,'cuda')
    info['loaded_memory'] = torch.cuda.mem_get_info()
    panels = {}
    for ds in a.datasets:
        panel,_,stride = inputs(a.folder,ds,False)
        take = spec.select(panel,stride,ds)
        ids,labels = panel['ids'][take],panel['labels'][take]
        out = a.output/ds
        out.mkdir()
        _,trials = calibrate(env,ds,panel)
        assert trials[0]['batch']==1 and trials[0]['ok']
        info['head_calibration'] = trials
        (out/'environment.txt').write_text(json.dumps(info,indent=2))
        cfg = dict(run_id=a.output.name,stage='pilot',dataset=ds,device='cuda',inputs=x.INPUT,
                   states=x.STATES,prior=x.source.AUTHOR_STATES['prior'],methods=spec.METHODS,kinds=KINDS,
                   ids=ids.tolist(),stride=stride,seed=seed,draw='CPU generator at stride*condition + train_id',
                   retained=.95,guidance='gradient .1 / 1.2',readout='t0',steps=getattr(spec,'UPDATES',8),batch=1,severity=5,
                   source=a.source,cutoff=a.cutoff,pilot=True,bootstrap_seed=20261227,study=spec.settings())
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (out/'notes.md').write_text(spec.NOTES+' Training development, B1 seconds through decision, '
            'peak allocated MiB. Clean separate. Accuracy in percent. Partial evidence for method selection.')
        panels[ds] = panel,take,stride,ids,labels,out,{}
        show('DOMAIN',ds,ids.tolist())
    for k in KINDS:
        for ds,(panel,take,stride,ids,labels,out,parts) in panels.items():
            keys = ids+stride*KINDS.index(k)
            start = time.monotonic()
            rows = []
            for j,(raw,key) in enumerate(zip(panel[k][take],keys),1):
                guard()
                rows.append(spec.predict(env,ds,raw,k,int(key),guard))
                if j==1 or j%4==0 or j==len(ids):
                    show(ds,k,j,len(ids),round(time.monotonic()-start,1))
            arrays = {f:np.stack([r[f] for r in rows]) for f in rows[0]}
            b = dict(dataset=ds,condition=k,ids=ids,labels=labels,keys=keys,methods=spec.METHODS,
                     elapsed=time.monotonic()-start,**arrays)
            spec.validate(b,ds,k,ids,labels)
            path = out/(k+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,**b)
            parts[k] = b
            show('BLOCK_READY',ds,k,digest(path))
    assert x.source.model_hash(env[0])==x.source.AUTHOR_STATES['prior']
    for ds,(panel,_,_,_,_,out,parts) in panels.items():
        assert x.classifier.state_hash(env[3][ds])==x.STATES[ds]
        for filename,content in spec.tables(a.output.name,ds,parts).items():
            (out/filename).write_text(content)
        panel.close()
        show('DOMAIN_READY',ds)
    show('WORKER_COMPLETE',a.output.name)
