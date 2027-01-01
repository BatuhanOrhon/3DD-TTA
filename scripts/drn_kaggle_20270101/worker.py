"""B1 development worker. One visible device. No class labels in sampling or selection."""
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy
import torch

from knowledge.evidence.xyz_r5_20261230 import pose_live as live
from knowledge.evidence.xyz_l4_20261228 import worker as w
from scripts.diagnose_decoded_spectral import apply_backend_policy
from .reader import blind

x = w.x


def timed(fn, device):
    if device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = fn()
    if device == 'cuda':
        torch.cuda.synchronize()
    return result, time.monotonic()-start, torch.cuda.max_memory_allocated()/2**20 if device == 'cuda' else 0.


def record(logits, seconds, peak, calls, **fields):
    assert logits.ndim == 1 and len(logits) in (15,40,55) and np.isfinite(logits).all()
    return dict(pred=int(logits.argmax()), logits=logits.tolist(), seconds=seconds, peak=peak, calls=calls, **fields)


def alias(rows, orig):
    return dict(rows[orig], reuse=orig, seconds=0., peak=0., calls=0)


@torch.no_grad()
def cf_vote(env, ds, cf, inputs, seed, steps):
    y, mask, idx = inputs
    torch.manual_seed(seed)
    opts = SimpleNamespace(**dict(w.repair.sh.CF_OPTIONS,n_update=steps))
    with torch.enable_grad(), patch.object(cf[1], 'forward', wraps=cf[1].forward) as fn:
        out = cf[0](opts,cf[1],y,mask[...,None].float(),idx).detach()
        assert fn.call_count == steps and torch.isfinite(out).all()
    ops = env[2]
    v = ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](out), 'x', np.pi/2)
    return x.classify(env, ds, x.aligned(env,ds,v))[0]


@torch.no_grad()
def control(env, ds, raw, kind, seed, cf, device):
    rows = {}
    filtered, filt, _ = timed(lambda: raw[w.spatial(raw)[0]], device)
    def reader(points, mode):
        if mode == 'legacy':
            return x.read_input(points,0,kind,seed,env[1],device)
        return blind(points, env[1].__globals__, device, unique=mode!='mask',tol=1.e-6 if mode=='tight' else 1.e-4)
    def vote(p, arm):
        out, _, moves = live.run(env[0],*p,arm)
        return live.classify(env,ds,out), moves
    def same(a,b):
        return all(torch.equal(i,j) for i,j in zip(a,b))
    for prefix,points in (('',filtered),('raw_',raw)):
        prev = None
        for mode in ('legacy','mask','unique','tight'):
            name = prefix+mode
            if prefix and len(filtered)==len(raw):
                rows[name] = alias(rows,mode)
                continue
            p, prep, _ = timed(lambda: reader(points,mode),device)
            prep += 0. if prefix else filt
            if prev and same(prev[0],p):
                rows[name] = alias(rows,prev[1])
            else:
                (z, moves), secs, peak = timed(lambda: vote(p,'surface'),device)
                rows[name] = record(z,secs+prep,peak,9,prep=prep,anchors=int(p[1].sum()),moves=moves)
                prev = p,name
            if prefix:
                continue
            if mode == 'legacy':
                (z, _), secs, peak = timed(lambda: vote(p,'off'),device)
                rows['off'] = record(z,secs+prep,peak,9,prep=prep)
                hist = p
                if not rows[name]['moves']:
                    np.testing.assert_array_equal(z,rows[name]['logits'])
            if cf and mode in ('legacy','unique'):
                arms = [('cf9',9),('cf30a',30),('cf30b',30)] if mode=='legacy' else [('cf_unique',30)]
                for key,steps in arms:
                    if mode == 'unique' and same(p,hist):
                        rows[key] = alias(rows,'cf30a')
                        continue
                    z, secs, peak = timed(lambda: cf_vote(env,ds,cf,p,seed,steps),device)
                    rows[key] = record(z,secs+prep,peak,steps,prep=prep)
    return rows


def main(rank, deadline, out):
    from .native import native
    config = json.loads((out/'config.json').read_bytes())
    phase = config['phase']
    assert __debug__ and torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name()
    assert config['inputs'] == x.INPUT
    random.seed(20270101)
    np.random.seed(20270101)
    torch.manual_seed(20270101)
    info = dict(backend=apply_backend_policy('controlled'), python=sys.version, platform=platform.platform(),
                cuda=torch.version.cuda, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                numpy=np.__version__, scipy=scipy.__version__, prior=x.source.AUTHOR_STATES['prior'],heads=x.STATES)
    fps = native(phase=='control')
    x.fps_indices = lambda cloud,n: fps(cloud.contiguous(),n)
    folder = Path('unpacked').resolve()
    env = x.load(folder)
    for model in (env[0], *env[3].values()):
        model.requires_grad_(False)
        assert not model.training
    if phase=='control':
        cf = w.repair.transfer.load_cf(folder/'official',env[0])
        def run(ds, raw, kind, uid, seed):
            return control(env,ds,raw,kind,seed,cf,'cuda')
    else:
        from .experiments import execute
        def run(ds, raw, kind, uid, seed):
            return execute(phase,env,ds,raw,uid,seed,'cuda')
    info.update(rank=rank, phase=phase, device=os.environ['CUDA_VISIBLE_DEVICES'])
    print('LOADED',info,flush=True)
    domains = ('modelnet','scan')
    if phase=='half':
        from scripts.xyz_completion_20261231.data import panels, DOMAINS
        from scripts.xyz_pilot_20261231.shape_head import load_head, HEAD
        source, = Path('/kaggle/input').rglob('shrec_train.bin')
        weight, = Path('/kaggle/input').rglob('shapenet_jt.pth')
        domains, data = DOMAINS, panels(folder,source)
        env[3]['shapenet'] = load_head(weight,'cuda')
        info['shape_head'] = HEAD
        print('SHREC_OK',rank,HEAD,flush=True)
    for d,ds in enumerate(domains):
        if phase=='half':
            panel = data[ds]
            indices = np.arange(len(panel['ids']))
        else:
            panel, _, _ = w.inputs(folder, ds, False)
            indices = np.flatnonzero(np.isin(panel['ids'],w.CHECK[ds]['half_missing']))
            assert len(indices) == (40 if ds=='modelnet' else 15)
        ids = panel['ids']
        if phase.startswith('extend'):
            indices = np.setdiff1d(np.arange(len(ids)),indices)
        indices = indices[rank::2]
        kinds = ('original',) if phase=='half' else w.KINDS
        def evaluate(raw,kind,i):
            uid = int(ids[i])
            if time.time() >= deadline:
                raise TimeoutError('Stopped before submission timeout')
            seed = 20270101 + d*100000 + uid
            rows = run(ds,raw,kind,uid,seed)
            return dict(uid=uid,seed=seed,rows=rows)
        warm_kind = 'original' if phase=='half' else 'upsampling'
        warm = evaluate(panel[warm_kind][indices[0]],warm_kind,indices[0])
        free, total = torch.cuda.mem_get_info()
        assert free > total*.2
        info[ds] = dict(ids=ids[indices].tolist(), free=free,total=total,warm=warm)
        (out/f'env{rank}.json').write_text(json.dumps(info,allow_nan=False))
        print('WARM',rank,ds,round(sum(r['seconds'] for r in warm['rows'].values()),2),free,flush=True)
        for kind in kinds:
            block = panel[kind]
            start = time.monotonic()
            results = [evaluate(block[i],kind,i) for i in indices]
            dest = out/f'{ds}_{kind}_{rank}.json'
            temp = dest.with_suffix('.tmp')
            temp.write_text(json.dumps(dict(ds=ds,kind=kind,rank=rank,results=results),allow_nan=False))
            temp.replace(dest)
            print('BLOCK',phase,rank,ds,kind,len(results),round(time.monotonic()-start,2),flush=True)
        if phase!='half':
            panel.close()
    assert all(p.grad is None for m in (env[0],*env[3].values()) for p in m.parameters())


if __name__ == '__main__':
    main(int(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
