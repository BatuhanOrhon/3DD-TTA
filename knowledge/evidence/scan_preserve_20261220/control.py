"""Matched single-output CloudFixer control on the same development panel."""
import inspect
import io
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.scan_mean_20261220 import paths, run, study as s
from knowledge.evidence.scan_preserve_20261220 import latency
from knowledge.evidence.scan_preserve_20261220.run import protocol

g = s.g
pilot = s.e.a.v
VIEWS = ('source', 'aligned', 'CF30', 'CF30_native')


def config(name, digest, boot, meta):
    return dict(run_id=name, package=digest, boot=boot, dataset='ScanObjectNN_OBJ_BG_train',
                data=meta['archive'], train=meta['train'], conditions=s.KINDS, ids=meta['ids'],
                views=VIEWS, heads=s.HEADS, states=s.e.REF['states']+paths.p.LION_STATES,
                geometry_batch=1, batch=s.BLOCK, severity=5, clean_severity=0, seed=0,
                rng='2309 * condition index + train row', cloudfixer=pilot.CF_OPTIONS,
                timing=dict(head='curvenet', seed=latency.SEED, methods=latency.METHODS, batch=1))


def validate(row):
    logits = row['logits']
    if (logits.shape != (3, len(VIEWS), s.BLOCK, 15) or logits.dtype != np.float32
            or not np.isfinite(logits).all() or not all(0 < float(row[k]) < np.inf
                                                       for k in ('seconds', 'peak_mib'))):
        raise ValueError('Invalid CF30 block')


def recount(read, meta, data):
    raw = g.checked(read, 'config.json')
    cfg = json.loads(raw)
    expected = config(cfg['run_id'], cfg['package'], cfg['boot'], meta)
    done = json.loads(g.checked(read, 'complete.json'))
    if (cfg != json.loads(json.dumps(expected)) or done['config'] != g.sha(raw)
            or set(done['blocks']) != {job[2] for job in s.jobs()}):
        raise ValueError('CF30 configuration or coverage changed')
    scores, timings = {}, {}
    for kind, take, name in s.jobs():
        blob = g.checked(read, name)
        if g.sha(blob) != done['blocks'][name]:
            raise ValueError('CF30 hash mismatch')
        with np.load(io.BytesIO(blob), allow_pickle=False) as f:
            row = dict(f)
        validate(row)
        for key, value in s.identity(data, kind, take, g.sha(raw), cfg['boot']).items():
            np.testing.assert_array_equal(row[key], value)
        timings.setdefault(kind, []).append((float(row['seconds']), float(row['peak_mib'])))
        for head, views in zip(s.HEADS, row['logits']):
            for method, logits in zip(VIEWS, views):
                a = scores.setdefault((head, method), np.full((len(s.KINDS), s.N), -1, int))
                a[s.KINDS.index(kind), take] = logits.argmax(-1)
    if any((a < 0).any() for a in scores.values()):
        raise ValueError('CF30 missing scores')
    return cfg, scores, timings, {}


def probe(cf, log):
    """Observe the native optimizer during calibration only. Do not change its gradients."""
    fn, model, options = cf
    namespace = inspect.unwrap(fn).__globals__
    distances = namespace['chamfer_dist_fn']
    steps = log['steps']

    def digest(x):
        return g.sha(x.detach().cpu().numpy().tobytes())

    def trace(a, b):
        result = distances(a, b)
        step = dict(x=digest(a), estimate=digest(b), left=digest(result[0]), right=digest(result[1]))
        a.register_hook(lambda grad: step.update(gradient=digest(grad)))
        steps.append(step)
        return result

    def observed(args, wrapped, x, mask, idx):
        def state():
            return [digest(torch.get_rng_state()), digest(torch.cuda.get_rng_state())]
        signature = [digest(x), digest(mask), digest(idx), *state()]
        if not log['checks']:
            with patch.dict(namespace, chamfer_dist_fn=trace):
                fixed = fn(args, wrapped, x, mask, idx)
        else:
            fixed = fn(args, wrapped, x, mask, idx)
        log['checks'].append(signature + state())
        return fixed

    return observed, model, options


def compare_repeats(a, b):
    if (len(a['checks']) != s.BLOCK or a['checks'] != b['checks']
            or any(len(r['steps']) != pilot.CF_OPTIONS['n_update'] for r in (a, b))
            or any('gradient' not in step for r in (a, b) for step in r['steps'])):
        raise ValueError('CF30 input, random state or trace changed')
    np.testing.assert_array_equal(a['logits'][:, :2], b['logits'][:, :2])
    changes = (a['logits'].argmax(-1) != b['logits'].argmax(-1)).sum(-1)
    first = next(((i, [k for k in x if x[k] != y[k]])
                  for i, (x,y) in enumerate(zip(a['steps'], b['steps']), 1) if x != y), None)
    return dict(first=first, by_view=changes.tolist(), flips=int(changes.sum()),
                max_abs=float(np.abs(a['logits']-b['logits']).max()))


def execute(out, digest, boot, cutoff, meta, data, assets, heads, frozen):
    core = s.e.run
    free, total = torch.cuda.mem_get_info()
    xyz = assets[0]
    if s.HEADS[0] != 'curvenet' or free < total*.2:
        raise ValueError('Wrong timing head or insufficient memory')
    cf = pilot.cloudfixer(), torch.nn.DataParallel(xyz[0]), SimpleNamespace(**pilot.CF_OPTIONS)
    cfg = g.store.seal_json(out, 'config.json', config(out.name, digest, boot, meta))

    def compute(kind, take, keys, audit=False):
        core.guard(boot, cutoff)
        raw, labels = data[kind][take], data['labels'][take]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        log = dict(checks=[], steps=[]) if audit else {}
        method = probe(cf, log) if audit else cf
        fixed = torch.cat([latency.cloudfixer(xyz, method, raw, labels, kind, i, k) for i,k in enumerate(keys)])
        align = lambda q: latency.align(q, raw.shape[1], xyz[2]['scale_to_unit_cube_torch'])
        views = [align(torch.from_numpy(raw).cuda()), align(fixed), fixed]
        peak = torch.cuda.max_memory_allocated()/2**20
        inputs = [q.cpu().numpy() for q in views]
        logits, head_peak = core.readouts(heads, raw, inputs)
        if audit:
            np.testing.assert_array_equal(logits, core.readouts(heads, raw, inputs)[0])
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        if paths.p.states(assets, heads) != frozen or torch.cuda.mem_get_info()[0] < total*.2:
            raise ValueError('Weights changed or insufficient headroom')
        row = dict(logits=logits, peak_mib=max(peak, head_peak), seconds=elapsed, **log)
        validate(row)
        return row

    profile = []
    for k in ('upsampling', 'rotation'):
        take = slice(0, s.BLOCK)
        keys = s.identity(data, k, take, cfg, boot)['keys']
        a, b = [compute(k, take, keys, audit=True) for _ in range(2)]
        checks = compare_repeats(a, b)
        g.store.seal_json(out, 'repeat_'+k+'.json', [dict(r, logits=r['logits'].tolist()) for r in (a,b)])
        profile.append(dict(kind=k, seconds=[a['seconds'], b['seconds']], batch=1,
                            peak_mib=max(a['peak_mib'], b['peak_mib']), **checks))
        print('CF_REPEAT', profile[-1], flush=True)
        print('SMOKE_PASSED', k, flush=True)
    g.store.seal_json(out, 'hardware_'+str(time.time_ns())+'.json',
                      dict(core.ENVIRONMENT, after_load=[free,total], states=frozen, chosen=1, profile=profile))
    inputs = xyz[2]['scale_to_unit_cube_torch'](torch.from_numpy(data['original'][:4]).cuda())
    with latency.singleton_curve(heads[0], inputs.transpose(1, 2).contiguous()):
        latency_rows = latency.benchmark(assets, cf, heads[0], data, boot, cutoff)
    g.store.seal_json(out, 'latency.json', latency_rows)
    print('LATENCY_VERIFIED', len(latency_rows), flush=True)
    hashes = {}
    for k, take, name in s.jobs():
        core.guard(boot, cutoff)
        info = s.identity(data, k, take, cfg, boot)
        row, sha = g.store.publish_block(out, name, info, lambda:compute(k, take, info['keys']),
                                        validate, producer_boot=boot)
        if g.sha(g.store.contents(out, name)) != sha:
            raise ValueError('Invalid CF30 receipt')
        hashes[name] = sha
        print('SEALED', time.strftime('%FT%TZ', time.gmtime()), len(hashes), name, float(row['seconds']),
              float(row['peak_mib']), flush=True)
    g.store.seal_json(out, 'complete.json', dict(config=cfg, blocks=hashes))
    result = recount(lambda k:(out/k).read_bytes(), meta, data)
    for name, blob in s.reports(result, data['labels']).items():
        g.store.sealed(out/name, blob)
    print('PANEL_VERIFIED', len(hashes), out.name, flush=True)


if __name__ == '__main__':
    dest, package, machine, limit = sys.argv[1:]
    with protocol(), patch.object(run, 'execute', execute):
        run.main(Path(dest), package, machine, int(limit))
