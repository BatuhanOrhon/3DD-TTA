"""Hold LION's fourth-channel noise fixed within each matched XYZ contrast."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from knowledge.evidence.xyz_lion_20261227 import worker as lion
from knowledge.evidence.xyz_lion_20261227.latent import points
from knowledge.evidence.xyz_reverse_20261227.worker import select
from knowledge.evidence.xyz_time_20261227 import pilot

SCALES = {'zero': (0., 1.), 'half': (.5, 1.), 'full': (1., 1.),
          'zero_no4': (0., 0.), 'full_no4': (1., 0.)}
METHODS = tuple(SCALES)
CONTROLS = {'zero': ('full', 'half', 'zero_no4'), 'half': ('full',),
            'zero_no4': ('full_no4',), 'full': ('full_no4',)}
KINDS = pilot.KINDS


def settings():
    return dict(weights=lion.WEIGHTS, yaml=lion.YAML, states=lion.STATES, heads=lion.x.STATES,
                ema=False, excluded=lion.digest(lion.DISCOVERY), times=lion.TIMES, readout='terminal',
                scd='cheap', retained=.95, tau=.1, style='fixed', pm=False,
                scales={m:list(s) for m,s in SCALES.items()})


def scaled(noise, method):
    xyz, last = SCALES[method]
    result = noise.clone()
    p = points(result)
    p[:, :3].mul_(xyz)
    p[:, 3].mul_(last)
    return result


def predict(env, ds, raw, key, guard):
    model, _, _, heads = env
    modules = model.priors[1], model.vae.decoder, heads[ds]
    def count(i):
        def hook(*args):
            executed[i] += 1
        return hook
    executed = [0,0,0]
    hooks = [m.register_forward_hook(count(i)) for i,m in enumerate(modules)]
    try:
        torch.cuda.reset_peak_memory_stats()
        start = lion.stamp()
        state, center, scale = lion.state_for(raw, key, model, env[1])
        shared = lion.stamp()-start
        shared_peak = torch.cuda.max_memory_allocated()
        assert executed == [0,0,0]
        h, z, g = (state[k] for k in ('local_latent','shape_latent','noise'))
        def hashes():
            return [lion.tensor_hash(v) for v in (z,h,g,model.vae.global2style(z),points(h)[:,3],points(g)[:,3])]
        common = hashes()
        logits, seconds, peaks, norms = [], [], [], []
        for method in METHODS:
            guard()
            lion._restore_rng(state['rng_after_prepare'])
            torch.cuda.reset_peak_memory_stats()
            before = executed.copy()
            start = lion.stamp()
            noise = scaled(g, method)
            logits.append(lion.decode(env,ds,dict(state,noise=noise),center,scale))
            seconds.append(shared+lion.stamp()-start)
            peaks.append(max(shared_peak,torch.cuda.max_memory_allocated())/2**20)
            assert [u-v for u,v in zip(executed,before)] == [8,1,1]
            a,b = points(noise),points(g)
            xyz,last = SCALES[method]
            assert torch.equal(a[:,:3],b[:,:3]*xyz) and torch.equal(a[:,3],b[:,3]*last)
            norms.append([float(a[:,:3].norm()),float(a[:,3].norm())])
        assert common == hashes()
        return dict(logits=logits, calls=[8]*len(METHODS), executed=executed, seconds=seconds,
                    peak_mib=peaks, norms=norms, shared_sha256=common, encode_seconds=shared)
    finally:
        for hnd in hooks:
            hnd.remove()


def validate(b,ds,k,ids,labels):
    pilot.check(b,ds,k,ids,labels,METHODS,budgets=8)
    n = len(ids)
    assert n == (80 if ds=='modelnet' else 105)
    assert not set(ids).intersection(json.loads(lion.DISCOVERY.read_bytes())[ds])
    np.testing.assert_array_equal(b['executed'],np.tile([40,5,5],(n,1)))
    assert b['norms'].shape==(n,5,2) and (b['norms'][:,2]>0).all()
    np.testing.assert_allclose(b['norms'],b['norms'][:,2:3]*np.array(list(SCALES.values())),rtol=2e-5)
    assert b['shared_sha256'].shape==(n,6) and len(set(b['shared_sha256'][:,1]))==n
    assert all(len(x)==64 for x in b['shared_sha256'].ravel())
    assert np.all(b['encode_seconds']>0) and np.all(b['seconds']>b['encode_seconds'][:,None])


@torch.no_grad()
def run(a):
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    def guard():
        if time.time() >= a.cutoff:
            raise TimeoutError('LION channel deadline')
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==a.boot
        assert Path('/content/drive').is_mount()
    guard()
    assert __debug__ and torch.cuda.device_count()==1 and a.datasets==['modelnet','scan']
    assert lion.digest(a.folder.parent/'inputs.zip')==lion.x.INPUT
    info = dict(boot=a.boot,device='cuda',gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                backend=apply_backend_policy('controlled'),python=sys.version,torch=str(torch.__version__),
                numpy=np.__version__,argv=sys.argv)
    assert info['gpu']=='Tesla T4' and info['cuda']=='12.1'
    lion.seed_inference(20261227)
    lion.show('LOADING_LION')
    env = lion.load(a.folder)
    info['loaded_memory'] = torch.cuda.mem_get_info()
    lion.show('LION_READY',lion.STATES,info['loaded_memory'])
    panels = {}
    for ds in a.datasets:
        p,_,stride = lion.inputs(a.folder,ds,False)
        take = select(p,stride,ds)
        ids,labels = p['ids'][take],p['labels'][take]
        out = a.output/ds
        out.mkdir()
        i = json.loads(lion.DISCOVERY.read_bytes())[ds][0]
        row = np.searchsorted(p['ids'],i)
        assert p['ids'][row]==i and row not in take
        key = i+stride*KINDS.index('upsampling')
        warm = predict(env,ds,p['upsampling'][row],key,guard)
        free,total = torch.cuda.mem_get_info()
        assert free>.2*total and np.isfinite(warm['logits']).all() and warm['executed']==[40,5,5]
        info['warmup'] = dict(free=free,total=total,peak=max(warm['peak_mib']),executed=warm['executed'],
                              seconds=warm['seconds'],id=i,key=key,kind='upsampling',
                              hashes=warm['shared_sha256'],logits=np.asarray(warm['logits']).tolist())
        lion.show('WARMUP_READY',ds,free,total,warm['seconds'])
        (out/'environment.txt').write_text(json.dumps(info,indent=2))
        cfg = dict(run_id=a.output.name, dataset=ds, device='cuda', inputs=lion.x.INPUT,
                   source=a.source, cutoff=a.cutoff, methods=METHODS, kinds=KINDS, ids=ids.tolist(),
                   stride=stride, seed='identity + stride * condition ordinal', severity=5, batch=1,
                   alpha_bar=float(env[2]), study=settings(), bootstrap_seed=20261227)
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (out/'notes.md').write_text('Development complement. XYZ and fourth-channel additive noise scales. '
            'Shared preparation included in each synchronized B1 time. Peak is an upper bound. Warm-ups excluded.')
        panels[ds] = p,take,stride,ids,labels,out,{}
    for j,k in enumerate(KINDS):
        for ds,(p,take,stride,ids,labels,out,parts) in panels.items():
            keys = ids+stride*j
            start = lion.stamp()
            rows = []
            for n,(raw,key) in enumerate(zip(p[k][take],keys),1):
                guard()
                rows.append(predict(env,ds,raw,int(key),guard))
                if n==1 or n%4==0 or n==len(ids):
                    lion.show(ds,k,n,len(ids),round(lion.stamp()-start,1))
            arrays = {f:np.stack([r[f] for r in rows]) for f in rows[0]}
            b = dict(dataset=ds,condition=k,ids=ids,labels=labels,keys=keys,methods=METHODS,
                     elapsed=lion.stamp()-start,**arrays)
            validate(b,ds,k,ids,labels)
            path = out/(k+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,**b)
            parts[k] = b
            lion.show('BLOCK_READY',ds,k,lion.digest(path))
    lion.validate_models(env[0],env[3])
    for ds,(p,_,_,_,_,out,parts) in panels.items():
        for name,body in pilot.contrasts(a.output.name,ds,parts,CONTROLS).items():
            (out/name).write_text(body)
        p.close()
        lion.show('DOMAIN_READY',ds)
    lion.show('WORKER_COMPLETE',a.output.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',required=True)
    parser.add_argument('--cutoff',type=int,required=True)
    parser.add_argument('--datasets',nargs='+',required=True)
    parser.add_argument('--boot',required=True)
    run(parser.parse_args())
