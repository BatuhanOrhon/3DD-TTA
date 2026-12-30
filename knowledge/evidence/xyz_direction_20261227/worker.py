"""B1 direction, inversion and first-step guidance on the same training objects."""
import argparse
import json
from pathlib import Path
import platform
import random
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_joint_classify_20261226 import inference as x
from knowledge.evidence.xyz_joint_classify_20261226.worker import calibrate, digest, inputs, show
from .direction import GRIDS, METHODS, sample
from .report import KINDS, selection, tables, validate


@torch.no_grad()
def predict(env, ds, raw, kind, key, guard):
    prior, reader, ops = env[:3]
    unit = ops['scale_to_unit_cube_torch']
    def frame(z):
        return ops['rotate_shape_tensor'](unit(z), 'x', np.pi/2)
    cloud, mask, _ = x.read_input(raw, 0, kind, key, reader, 'cpu')
    g = torch.randn(cloud.shape, generator=torch.Generator().manual_seed(key)).cuda()
    cloud, mask = cloud.cuda(), mask.cuda()
    torch.testing.assert_close(frame(cloud), unit(torch.as_tensor(raw, device='cuda')[None]),
                               atol=3e-5, rtol=3e-5)
    scores, costs, extra, times, peaks = [], [], [], [], []
    with x.source.deterministic_proximal(), patch.object(x.diffusion, 'proximal_chamfer', x.gradient):
        for method in METHODS:
            guard()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            out, probes, calls = sample(prior, cloud, mask, g, method)
            views = frame(torch.cat((out[0], out[0, :1].expand(37, -1, -1))))[2:3]
            scores.append(x.classify(env, ds, x.aligned(env, ds, views))[0])
            torch.cuda.synchronize()
            times.append(time.monotonic()-start)
            peaks.append(torch.cuda.max_memory_allocated()/2**20)
            costs.append(calls)
            extra.append(probes)
            del views, out
    return np.stack(scores), costs, extra, times, peaks


def run(a):
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    def guard():
        if time.time() >= a.cutoff:
            raise TimeoutError('Pilot deadline')
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == a.boot
        assert Path('/content/drive').is_mount()
    guard()
    assert __debug__ and torch.cuda.device_count() == 1
    seed = 20261226
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    info = dict(device='cuda', torch=str(torch.__version__), numpy=np.__version__, system=platform.platform(),
                python=sys.version, argv=sys.argv, backend=apply_backend_policy('controlled'), boot=a.boot,
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    assert info['gpu'] == 'Tesla T4' and info['cuda'] == '12.1'
    env = x.load(a.folder, 'cuda')
    info['loaded_memory'] = torch.cuda.mem_get_info()
    panels = {}
    for ds in a.datasets:
        panel, _, stride = inputs(a.folder, ds, False)
        take = selection(panel['labels'], stride)
        ids, labels = panel['ids'][take], panel['labels'][take]
        assert ids.tolist() == json.loads(Path(__file__).with_name('ids.json').read_bytes())[ds]
        out = a.output/ds
        out.mkdir()
        _, trials = calibrate(env, ds, panel)
        assert trials[0]['batch'] == 1 and trials[0]['ok']
        info['head_calibration'] = trials
        (out/'environment.txt').write_text(json.dumps(info, indent=2))
        cfg = dict(run_id=a.output.name, stage='pilot', dataset=ds, device='cuda', inputs=x.INPUT,
                   states=x.STATES, prior=x.source.AUTHOR_STATES['prior'], methods=METHODS, kinds=KINDS,
                   ids=ids.tolist(), stride=stride, seed=seed, draw='CPU generator at stride*condition + train_id',
                   grids=GRIDS, inversion=[0,40,80], weight=.5, reference='fixed input', retained=.95,
                   guidance='gradient .1 / 1.2', readout='t0', geometry_batch=1, batch=1, severity=5,
                   source=a.source, cutoff=a.cutoff, pilot=True, selection_seed=20261227, bootstrap_seed=20261227)
        (out/'config.json').write_text(json.dumps(cfg, indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable, *sys.argv])+'\n')
        (out/'notes.md').write_text('One training object per class. B1 seconds from the normalized tensor '
            'and shared draw through classification, including forward queries. Peak allocated MiB. '
            'Clean separate. Accuracy in percent. Paired contrasts have equal denoiser calls.')
        panels[ds] = panel, take, stride, ids, labels, out, {}
        show('DOMAIN', ds, ids.tolist())
    for k in KINDS:
        for ds, (panel, take, stride, ids, labels, out, parts) in panels.items():
            keys = ids+stride*KINDS.index(k)
            start = time.monotonic()
            rows = []
            for j, (raw, key) in enumerate(zip(panel[k][take], keys), 1):
                rows.append(predict(env, ds, raw, k, int(key), guard))
                if j == 1 or j%4 == 0 or j == len(ids):
                    show(ds, k, j, len(ids), round(time.monotonic()-start, 1))
            scores, calls, extra, seconds, peaks = map(np.stack, zip(*rows))
            b = dict(dataset=ds, condition=k, ids=ids, labels=labels, keys=keys, methods=METHODS,
                     logits=scores, calls=calls, extra=extra, seconds=seconds, peak_mib=peaks,
                     elapsed=time.monotonic()-start)
            validate(b, ds, k, ids, labels)
            dest = out/(k+'.npz')
            with dest.open('xb') as f:
                np.savez_compressed(f, **b)
            parts[k] = b
            show('BLOCK_READY', ds, k, digest(dest))
    for ds, (panel, _, _, _, _, out, parts) in panels.items():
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
    parser.add_argument('--datasets', nargs='+', choices=['scan', 'modelnet'], required=True)
    parser.add_argument('--boot', required=True)
    run(parser.parse_args())
