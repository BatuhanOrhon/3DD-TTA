"""Source-like XYZ samples. Each shape has its own seed and full native reverse chain."""
import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_joint_classify_20261226 import inference as x
from knowledge.evidence.xyz_joint_classify_20261226.worker import digest, show

SEED = 27012000
BLOCK = 6
N = 96
KINDS = ['source_%02d'%i for i in range(N//BLOCK)]


def validate(b, i):
    offsets = i*BLOCK+np.arange(BLOCK)
    np.testing.assert_array_equal(b['seeds'], SEED+offsets)
    assert (b['calls']==501).all() and b['calls'].shape==(BLOCK,)
    points = b['points']
    assert points.shape == (BLOCK,1024,3) and points.dtype==np.float32 and np.isfinite(points).all()
    assert all(len(np.unique(row,axis=0))==1024 for row in points)
    for field in ('seconds','peak_mib'):
        assert b[field].shape==(BLOCK,) and np.isfinite(b[field]).all() and (b[field]>0).all()


@torch.no_grad()
def run(a):
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    def guard():
        if time.time()>=a.cutoff:
            raise TimeoutError('Source generation limit')
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==a.boot
        assert Path('/content/drive').is_mount()
    guard()
    assert __debug__ and a.datasets==['synthetic'] and torch.cuda.device_count()==1
    info = dict(device='cuda',gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                python=sys.version,torch=str(torch.__version__),numpy=np.__version__,argv=sys.argv,
                boot=a.boot,backend=apply_backend_policy('controlled'))
    assert info['gpu']=='Tesla T4' and info['cuda']=='12.1'
    inputs = a.folder.parent/'inputs.zip'
    assert digest(inputs)==x.INPUT
    z,spec = x.scan_archive(inputs)
    with z:
        prior = x.author_prior(a.folder/'official',z,spec,'cuda')
    expected = x.source.AUTHOR_STATES['prior']
    assert not prior.training and x.source.model_hash(prior)==expected and prior.T==500
    info['loaded_memory']=torch.cuda.mem_get_info()
    out=a.output/'synthetic'
    out.mkdir()
    (out/'environment.txt').write_text(json.dumps(info,indent=2))
    cfg=dict(run_id=a.output.name,inputs=x.INPUT,prior=expected,source=a.source,cutoff=a.cutoff,
             sampler='official.sample',nodes=1024,steps=500,seed_start=SEED,train=64,audit=32,
             batch=1,chain_calls=501,blocks=KINDS,block_size=BLOCK)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
    (out/'notes.md').write_text('Data preparation. Frozen ModelNet prior. Timed independent B1 streams. '
        'One contiguous RNG stream per seed, including initial and intermediate draws. No real target input.')
    mask=torch.ones(1,1024,1,device='cuda')
    manifest={}
    for i,kind in enumerate(KINDS):
        seeds=SEED+i*BLOCK+np.arange(BLOCK)
        points,seconds,calls,peak=[],[],[],[]
        for seed in seeds:
            guard()
            torch.manual_seed(int(seed))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            with patch.object(prior,'phi',wraps=prior.phi) as phi:
                data=prior.sample(1,1024,mask)
                calls.append(phi.call_count)
            torch.cuda.synchronize()
            seconds.append(time.monotonic()-start)
            peak.append(torch.cuda.max_memory_allocated()/2**20)
            assert calls[-1]==501 and torch.isfinite(data).all()
            points.append(data[0].cpu().numpy())
            show('synthetic',int(seed)-SEED+1,N,round(seconds[-1],2),float(data.std()))
        b=dict(seeds=seeds,points=np.stack(points),calls=np.array(calls),
               seconds=np.array(seconds),peak_mib=np.array(peak))
        validate(b,i)
        path=out/(kind+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,**b)
        manifest[kind]=digest(path)
        show('BLOCK_READY','synthetic',kind,manifest[kind])
    assert x.source.model_hash(prior)==expected
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    show('DOMAIN_READY','synthetic')
    show('WORKER_COMPLETE',a.output.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',required=True)
    parser.add_argument('--cutoff',type=int,required=True)
    parser.add_argument('--datasets',nargs='+',required=True)
    parser.add_argument('--boot',required=True)
    run(parser.parse_args())
