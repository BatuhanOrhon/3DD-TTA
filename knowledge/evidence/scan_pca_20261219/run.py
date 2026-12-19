"""A100-only, repeat-panel PCA experiment. Each worker owns whole B1/B32 blocks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from knowledge.evidence.scan_pca_20261219 import panel as p
from scripts.diagnose_decoded_spectral import apply_backend_policy

v, g = p.v, p.g
ROOT = v.ROOT
DRIVE = Path('/content/drive')
GPU = 'NVIDIA A100-SXM4-40GB'
SMOKE = ('rotation_0_00.npz', 'rotation_0_96.npz')


def guard(boot, cutoff):
    if (time.time() >= cutoff or not DRIVE.is_mount()
            or Path('/proc/sys/kernel/random/boot_id').read_text().strip() != boot):
        raise RuntimeError('Deadline, Drive or VM changed')


def states(assets, heads):
    return [v.p.model_hash(assets[0])] + [g.scan.source.state_hash(m) for m in heads]


def config(run_id, digest, boot):
    return dict(run_id=run_id, boot=boot, package=digest, data=p.META['archive'],
                reference=p.REF['sha256'], states=p.REF['state_sha256'], heads=v.HEADS,
                policy=v.POLICY, ids=p.IDS.tolist(), conditions=p.KINDS, slots=p.SLOTS,
                seeds=v.SEEDS, geometry_batch=1, batch=32, starts=[p.starts(i) for i in v.SEEDS],
                arms=p.ARMS, pose_at=50, stages=p.STAGES, reasons=p.REASONS,
                views=[p.views(i) for i in v.SEEDS], state80='z80 / alpha80',
                dataset='ScanObjectNN_OBJ_BG_train', severity=5, clean_severity=0,
                draw='(seed*11+slot)*2309+h5_row', surface_arm=v.p.SURFACE_ARM,
                angle_limits=[5,30], pm_indices=p.LATE,
                metrics=['relative_gap', 'half_degrees', 'pca_degrees', 'rms_to_input'])


def initialize(boot, cutoff, barrier):
    global DATA, BARRIER, ENVIRONMENT
    guard(boot, cutoff)
    p.require_repeat()
    backend = apply_backend_policy('controlled')
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != GPU or torch.version.cuda != '12.1':
        raise RuntimeError('Expected assigned A100 and CUDA 12.1')
    prior_zip = Path('/content/lion_scan_inputs.zip')
    if g.report.file_sha(prior_zip) != g.scan.ASSETS['input_sha256']:
        raise ValueError('Prior archive changed')
    labels, raw = v.read_inputs(ROOT/'pilot.zip')
    assets = v.p.read_assets(v.OFFICIAL, prior_zip, 'cuda')
    models = [g.load_model(h, 'author', ROOT/'model') for h in v.HEADS]
    if states(assets, models) != p.REF['state_sha256']:
        raise ValueError('Unexpected prior or classifier weights')
    memory = torch.cuda.mem_get_info()
    DATA = (assets, models, labels, raw, boot, cutoff)
    BARRIER = barrier
    print('READY', os.getpid(), memory, flush=True)
    ENVIRONMENT = dict(memory=memory, backend=backend, torch=str(torch.__version__),
                gpu=GPU, cuda=torch.version.cuda, boot=boot, python=sys.version, command=sys.argv)


def readouts(models, source, frames):
    scores = []
    peak = torch.cuda.max_memory_allocated() / 2**20
    for h, m in zip(v.HEADS, models):
        measure = g.measure(h, [m], source, frames)
        # Drop the two auxiliary DGCNN FPS diagnostics, as in the L4 reference.
        x = measure['logits'][0]
        scores.append(x[[0, *range(len(g.fields(h, 'original')), len(x))]])
        peak = max(peak, measure['peak_mib'])
    return np.stack(scores), peak


def warm():
    assets, models, labels, raw, boot, cutoff = DATA
    guard(boot, cutoff)
    x = raw['upsampling']
    if x.shape != (120, 2048, 3):
        raise ValueError('Expected the worst case shape')
    def measure():
        torch.cuda.reset_peak_memory_stats()
        batch = [p.materialize(assets, x, labels, i, 'upsampling', 0)[0] for i in (0, 1)]
        scores, peak = readouts(models, x[:32], [x[:32]] * 3)
        return peak, g.sha(np.stack(batch).tobytes() + scores.tobytes())
    measure()
    torch.cuda.synchronize()
    BARRIER.wait(timeout=180)
    start = time.monotonic()
    peak, digest = measure()
    torch.cuda.synchronize()
    end = time.monotonic()
    BARRIER.wait(timeout=180)
    free, total = torch.cuda.mem_get_info()
    return dict(environment=ENVIRONMENT, start=start, end=end, free=free, total=total, peak_mib=peak, digest=digest,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20, pid=os.getpid())


def compute(job, reference):
    seed, kind, take, name = job
    assets, models, labels, raw, boot, cutoff = DATA
    x = raw[kind]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    items = []
    for j in range(take.start, take.stop):
        guard(boot, cutoff)
        items.append(p.materialize(assets, x, labels, j, kind, seed, reference=reference))
    frames = list(np.stack([a[0] for a in items], axis=1))
    scores, peak = readouts(models, x[take], frames)
    result = {k: np.stack([a[1][k] for a in items]) for k in items[0][1]}
    if states(assets, models) != p.REF['state_sha256']:
        raise ValueError('Model changed during evaluation')
    return dict(result, logits=scores, peak_mib=peak, seconds=time.monotonic() - start)


def block(job, out, cfg, reference=False):
    seed, kind, take, name = job
    _, _, labels, raw, boot, cutoff = DATA
    guard(boot, cutoff)
    meta = dict(config=cfg, **p.identity(seed, kind, take, raw[kind], labels))
    with ZipFile(ROOT/'controls.zip') as z, np.load(io.BytesIO(z.read(name)), allow_pickle=False) as zrow:
        old = dict(zrow)
    if any(not np.array_equal(meta[k], old[k]) for k in ('ids','labels','seed','condition','raw_sha')):
        raise ValueError('Inputs do not match L4')
    target = 'ref_' + name if reference else name
    row, digest = g.store.publish_block(out, target, meta, lambda: compute(job, reference),
        lambda r: p.validate(r, reference), producer_boot=boot)
    if g.sha(g.store.contents(out, target)) != digest or row['producer_boot'] != boot:
        raise ValueError('Readback failed')
    diff, accept = p.compare_reference(row, old, reference)
    if not reference and name in SMOKE:
        with np.load(io.BytesIO(g.store.contents(out, 'ref_'+name)), allow_pickle=False) as ref:
            for a, b in zip(p.controls(row), p.controls(ref, True)):
                np.testing.assert_array_equal(a, b)
    print('SEALED', time.strftime('%FT%TZ', time.gmtime()), target, float(row['seconds']),
          float(row['peak_mib']), 'L4 differences', len(diff), len(accept), flush=True)
    return dict(name=target, digest=digest, seconds=float(row['seconds']), peak_mib=float(row['peak_mib']),
                changed_predictions=diff.tolist(), changed_acceptance=accept.tolist())


def pool(n, boot, cutoff):
    ctx = mp.get_context('spawn')
    return ProcessPoolExecutor(n, mp_context=ctx, initializer=initialize,
                               initargs=(boot, cutoff, ctx.Barrier(n)))


def calibrate(out, boot, cutoff):
    # Fixed B1 geometry and B32 readouts. Scale only the number of independent processes.
    trials = []
    expected = None
    for n in (1, 2, 3, 4):
        guard(boot, cutoff)
        try:
            with pool(n, boot, cutoff) as workers:
                results = [f.result() for f in [workers.submit(warm) for _ in range(n)]]
        except Exception as error:
            if n == 1 or 'out of memory' not in str(error).lower():
                raise
            print('OOM', n, flush=True)
            g.store.seal_json(out, f'oom_{time.time_ns()}.json', dict(workers=n, error=str(error)))
            break
        if expected is None:
            expected = results[0]['digest']
        if any(a['digest'] != expected for a in results) or len({a['pid'] for a in results}) != n:
            raise ValueError('Concurrent control differed from serial computation')
        elapsed = max(a['end'] for a in results) - min(a['start'] for a in results)
        free = min(a['free']/a['total'] for a in results)
        trial = dict(workers=n, objects_per_second=2*n/elapsed, free_fraction=free, results=results)
        print('PROFILE', n, trial['objects_per_second'], free, max(a['peak_mib'] for a in results), flush=True)
        g.store.seal_json(out, f'profile_{time.time_ns()}.json', trial)
        if free < .20:
            break
        trials.append(trial)
        if (1-free)*(n+1)/n > .8:
            break
    if not trials:
        raise RuntimeError('Insufficient GPU headroom')
    return max(trials, key=lambda t: t['objects_per_second'])['workers']


def run(out, digest, boot, cutoff, mode):
    guard(boot, cutoff)
    p.require_repeat()
    if (out.resolve().parent != DRIVE/'MyDrive/thesis/result/scan_pca_20261219'
            or mode not in ('smoke', 'panel')):
        raise ValueError('Unexpected destination or phase')
    cfg = g.store.seal_json(out, 'config.json', config(out.name, digest, boot))
    jobs = list(p.schedule())
    smoke = [job for job in jobs if job[-1] in SMOKE]
    if mode == 'smoke':
        n = calibrate(out, boot, cutoff)
        with pool(1, boot, cutoff) as workers:
            refs = [workers.submit(block, j, out, cfg, True).result() for j in smoke]
            first = [workers.submit(block, j, out, cfg).result() for j in smoke]
        g.store.seal_json(out, 'smoke.json', dict(config=cfg, workers=n, refs=refs, first=first))
        print('SMOKE_VERIFIED', n, out.name, flush=True)
        return

    check = json.loads(g.store.contents(out, 'smoke.json'))
    if check['config'] != cfg or check['workers'] not in (1, 2, 3, 4):
        raise ValueError('Smoke test not verified')
    for row in check['refs'] + check['first']:
        if g.sha(g.store.contents(out, row['name'])) != row['digest']:
            raise ValueError('Smoke block changed')
    n = check['workers']
    complete = {}
    # Begin with the heaviest shape. The two verified smoke blocks are read back, not rerun.
    jobs.sort(key=lambda j: j[1] != 'upsampling')
    with pool(n, boot, cutoff) as workers:
        pending = {}
        def dispatch():
            if jobs:
                guard(boot, cutoff)
                job = jobs.pop(0)
                pending[workers.submit(block, job, out, cfg)] = job[-1]
        for _ in range(n):
            dispatch()
        while pending:
            future = next(as_completed(pending))
            name = pending.pop(future)
            result = future.result()
            if result['name'] != name or name in complete:
                raise ValueError('Block name mismatch')
            complete[name] = result
            dispatch()
    g.store.seal_json(out, 'complete.json', dict(config=cfg, blocks=complete))
    from knowledge.evidence.scan_pca_20261219.report import reports
    for name, payload in reports(lambda k: (out/k).read_bytes()).items():
        g.store.sealed(out/name, payload)
    print('PANEL_VERIFIED', len(complete), out.name, flush=True)


if __name__ == '__main__':
    directory, package, boot_id, deadline, phase = sys.argv[1:]
    run(Path(directory), package, boot_id, int(deadline), phase)
