"""Train-only B1 XYZ pilot with the previous reader, noise keys, SCD and t0 classifier."""
import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
import torch

from knowledge.evidence.xyz_joint_classify_20261226 import inference as x
from knowledge.evidence.xyz_joint_classify_20261226.worker import calibrate, digest, inputs, show
from .pairs import coefficients, draw, geometry
from .report import ARMS, CONTROLS, FIELDS, KINDS, tables, validate

REF = Path(__file__).with_name('reference.json')
REFERENCE = 'ab0d17bd02913c165973b51db9a96570fdfe2a96971e7de154e404b83f93aba3'
POLICY = x.source.POLICIES['proximal_pm']


@torch.no_grad()
def predict(env, ds, raw, kind, key, ref, arms, batch, device, guard):
    prior, reader, ops = env[:3]
    cloud, mask, _ = x.read_input(raw, 0, kind, key, reader, 'cpu')
    n, p, e = geometry(cloud[0].numpy(), mask[0].numpy())
    var, rho = (coefficients(ref[ds]['table'][str(n)], e, ref['ratio']) if len(p)
                else (np.full(3, .25), np.full(3, .5)))
    g = torch.randn(cloud.shape, generator=torch.Generator().manual_seed(key))[0].numpy()
    variants = draw(g.astype(np.float64), p, rho, key)
    norms = [np.linalg.norm(a) for a in [g.astype(np.float64), *variants.values()]]
    diag = [mask.sum().item(), n, len(p), *e, *var, *rho, *norms]
    variants.update(zero=np.zeros_like(g), half=g*.5, full=g)
    target = 'cuda' if device == 'cuda' else 'cpu'
    cloud, mask = cloud.to(target), mask.to(target)
    unit = ops['scale_to_unit_cube_torch']
    def frame(z):
        return ops['rotate_shape_tensor'](unit(z), 'x', np.pi/2)
    torch.testing.assert_close(frame(cloud), unit(torch.as_tensor(raw, device=target)[None]),
                               atol=3e-5, rtol=3e-5)
    points, times, calls = [], [], []
    with x.source.deterministic_proximal(), patch.object(x.diffusion, 'proximal_chamfer', x.gradient):
        for name in arms:
            guard()
            noise = torch.as_tensor(variants[name], dtype=cloud.dtype, device=target)[None]
            if target == 'cuda':
                torch.cuda.synchronize()
            start = time.monotonic()
            with patch.object(prior, 'phi', wraps=prior.phi) as phi:
                out, meta = x.diffusion.sample(prior, cloud, mask, noise, **POLICY)
                assert phi.call_count == meta['denoiser_calls'] == 9
                calls.append(phi.call_count)
            assert meta['indices'] == list(range(80, -1, -10)) and meta['candidate_indices'] == [20, 10, 0]
            views = frame(torch.cat((out[0], out[0, :1].expand(37, -1, -1))))[2:3]
            points.append(x.aligned(env, ds, views))
            if target == 'cuda':
                torch.cuda.synchronize()
            times.append(time.monotonic()-start)
    scores = np.concatenate([x.classify(env, ds, a) for a in torch.cat(points).split(batch)])
    return scores, diag, times, calls


def run(a):
    if not __debug__ or (a.device == 'cuda') != bool(a.boot):
        raise ValueError('Expected checks enabled and a boot id only for CUDA')
    cuda = a.device == 'cuda'
    def guard():
        if time.time() >= a.cutoff:
            raise TimeoutError('Pilot deadline')
        if cuda:
            assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == a.boot
            assert Path('/content/drive').is_mount()
    guard()
    assert digest(REF) == REFERENCE
    ref = json.loads(REF.read_bytes())
    assert ref['inputs'] == x.INPUT and ref['prior'] == x.source.AUTHOR_STATES['prior']
    seed = 20261226
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    info = dict(device=a.device, torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.platform(), python=sys.version, argv=sys.argv, threads=torch.get_num_threads())
    if cuda:
        from scripts.diagnose_decoded_spectral import apply_backend_policy
        info.update(backend=apply_backend_policy('controlled'), gpu=torch.cuda.get_device_name(),
                    cuda=torch.version.cuda, boot=a.boot)
        assert info['gpu'] in ('NVIDIA L4', 'Tesla T4') and torch.cuda.device_count() == 1 and info['cuda'] == '12.1'
    env = x.load(a.folder, a.device)
    if cuda:
        info['loaded_memory'] = torch.cuda.mem_get_info()
    t = torch.tensor([[80/500]], device='cuda' if cuda else 'cpu')
    gamma = env[0].gamma(t)
    ratio = float((env[0].alpha(gamma, t)/env[0].sigma(gamma, t)).square().item())
    np.testing.assert_allclose(ratio, ref['ratio'], rtol=1e-6)
    assert POLICY == dict(start=80, steps=8, tau=.1, retained=.95, probe_indices=[20, 10, 0])
    # Only the L4 has complete, matched archived fixed-amplitude baselines.
    archived = cuda and info['gpu'] == 'NVIDIA L4'
    arms = ARMS if archived else ARMS+CONTROLS
    panels = {}
    for ds in a.datasets:
        panel, take, stride = inputs(a.folder, ds, False)
        split = json.loads((a.folder/(ds+'_split.json')).read_bytes())
        assert not set(ref[ds]['ids']).intersection(split['development']+split['reserved'])
        assert len(set(ref[ds]['ids'])) == 120 and ref[ds]['training'] == split['source_sha256']
        assert ref[ds]['panel'] == digest(a.folder/(ds+'_dev.zip'))
        if not cuda:
            take = np.sort(np.random.default_rng([20261227, stride]).choice(take, 3, replace=False))
        ids, labels = panel['ids'][take], panel['labels'][take]
        out = a.output/ds
        out.mkdir()
        batch = 1
        if cuda:
            batch, trials = calibrate(env, ds, panel)
            if archived:
                batch = 2 if ds == 'modelnet' else 1
            assert any(row['batch'] == batch and row['ok'] for row in trials)
            info['head_calibration'] = trials
        (out/'environment.txt').write_text(json.dumps(info, indent=2))
        config = dict(run_id=a.output.name, stage='pilot', dataset=ds, device=a.device, inputs=x.INPUT,
                      states=x.STATES, prior=ref['prior'], methods=arms, kinds=KINDS, ids=ids.tolist(),
                      stride=stride, seed=seed, draw='CPU generator at stride*condition + train_id',
                      policy=POLICY, guidance='gradient .1 / 1.2', readout='t0', reference=REFERENCE,
                      ratio=ratio, fallback=.5, geometry_batch=1, batch=batch, severity=5,
                      source=a.source, cutoff=a.cutoff, pilot=True, bootstrap_seed=20261227)
        (out/'config.json').write_text(json.dumps(config, indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable, *sys.argv])+'\n')
        (out/'notes.md').write_text('Development only. Clean separate. Accuracy in percent. '
            'Seconds cover sampling through alignment, excluding calibration, initial noise and classifier. '
            'Peak allocated CUDA memory in MiB when available. CPU FPS has a different tie order.')
        panels[ds] = panel, take, stride, ids, labels, batch, out, {}
        show('DOMAIN', ds, ids.tolist())
    for k in KINDS:
        for ds, (panel, take, stride, ids, labels, batch, out, parts) in panels.items():
            guard()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            keys = ids+stride*KINDS.index(k)
            rows = []
            for j, (raw, key) in enumerate(zip(panel[k][take], keys), 1):
                rows.append(predict(env, ds, raw, k, int(key), ref, arms, batch, a.device, guard))
                if not cuda or j%8 == 0:
                    show(ds, k, j, len(ids), round(time.monotonic()-start, 1))
            logits, diag, secs, calls = map(np.stack, zip(*rows))
            block = dict(dataset=ds, condition=k, ids=ids, labels=labels, keys=keys, methods=arms,
                         logits=logits, diagnostics=diag, fields=FIELDS, seconds=secs, calls=calls,
                         elapsed=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else -1.)
            validate(block, ids, labels, ds, k, arms)
            dest = out/(k+'.npz')
            with dest.open('xb') as f:
                np.savez_compressed(f, **block)
            parts[k] = block
            show('BLOCK_READY', ds, k, digest(dest))
    for ds, (panel, _, _, _, _, _, out, parts) in panels.items():
        assert x.classifier.state_hash(env[3][ds]) == x.STATES[ds]
        for filename, content in tables(a.output.name, ds, parts).items():
            (out/filename).write_text(content)
        panel.close()
        show('DOMAIN_READY', ds)
    show('WORKER_COMPLETE', a.output.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', required=True)
    parser.add_argument('--cutoff', type=int, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--datasets', nargs='+', choices=['scan', 'modelnet'], default=['modelnet', 'scan'])
    parser.add_argument('--boot')
    run(parser.parse_args())
