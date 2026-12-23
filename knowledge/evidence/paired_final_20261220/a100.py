"""Calibrate independent B1 work. Only the parent times methods or publishes blocks."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
import multiprocessing as mp
from multiprocessing.util import Finalize
import time
from unittest.mock import patch

import numpy as np


def initialize():
    import run
    global env
    stack = ExitStack()
    Finalize(None, stack.close, exitpriority=1)
    env = stack.enter_context(run.model.load(run.WORK, run.PLAN))


@lru_cache(maxsize=2)
def inputs(kind):
    import run
    return run.condition('modelnet', kind)


def part(kind, ix):
    import run
    if 'env' not in globals():
        initialize()
    x, y = inputs(kind)
    b = run.model.compute(env, 'modelnet', kind, x, y, ix, run.ID, run.guard)
    env.guard()
    return b


def join(parts, elapsed):
    result = dict(parts[0], seconds=elapsed, peak=max(b['peak'] for b in parts))
    for key in ('ids', 'labels', 'keys', 'timed', 'logits', 'pred', 'poses', 'call'):
        result[key] = np.concatenate([b[key] for b in parts])
    assert not result['timed'].any()
    return result


def calibrate(run, parent, serial, stack):
    torch = run.torch
    ix = np.arange(2)
    assert not np.isin(ix, run.p.selection('modelnet')).any()
    samples = {k: run.condition('modelnet', k) for k in ('upsampling', 'original')}
    pools, trials = [], []
    best, rate = 1, 0
    for n in range(1, 5):
        try:
            if n > 1:
                pool = ProcessPoolExecutor(1, mp_context=mp.get_context('spawn'))
                pools.append(stack.enter_context(pool))
                for k in samples:
                    pool.submit(part, k, ix).result()
            torch.cuda.synchronize()
            start = time.monotonic()
            results = []
            for k, (x, y) in samples.items():
                jobs = [worker.submit(part, k, ix) for worker in pools]
                one = serial(parent, 'modelnet', k, x, y, ix, run.ID, run.guard)
                parent.guard()
                results.append([one] + [job.result() for job in jobs])
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
        except Exception as exc:
            if n == 1 or not any(t in str(exc).lower() for t in ('out of memory', 'insufficient memory headroom')):
                raise
            print('B1_MEMORY_LIMIT', n, str(exc)[:160], flush=True)
            torch.cuda.empty_cache()
            break
        if n == 1:
            reference = [rows[0] for rows in results]
        same = all(np.array_equal(b[key], ref[key]) for ref, rows in zip(reference, results)
                   for b in rows for key in ('ids', 'keys', 'pred', 'call', 'poses'))
        free, total = torch.cuda.mem_get_info()
        peak = max(b['peak'] for rows in results for b in rows)
        speed = len(samples) * len(ix) * n / elapsed
        trial = dict(processes=n, per_second=speed, free=free, total=total, peak_per_process=peak, matched=same)
        print('B1_PROFILE', trial, flush=True)
        trials.append(trial)
        if free >= .2 * total and same and speed > rate:
            best, rate = n, speed
        if (total-free)*(n+1)/n > .8*total or n-best >= 2:
            break
    if not rate:
        raise RuntimeError('Insufficient headroom at B1')
    for pool in pools[best-1:]:
        pool.shutdown()
    torch.cuda.empty_cache()
    parent.guard()
    run.put(run.PROOF/'profile.json', run.p.dump(dict(chosen=best, trials=trials)))
    print('B1_SELECTED', best, rate, torch.cuda.mem_get_info(), flush=True)
    return pools[:best-1]


def main():
    import run
    serial = run.model.compute
    pools = None

    def compute(parent, ds, kind, x, y, ix, config, guard):
        nonlocal pools
        if ds != 'modelnet':
            raise RuntimeError('Missing a previously completed Scan block')
        if pools is None:
            pools = calibrate(run, parent, serial, stack)
        # Leave the device free of concurrent inference for the entire timing block.
        if not pools or len(ix) <= len(pools) or np.isin(ix, run.p.selection(ds)).any():
            return serial(parent, ds, kind, x, y, ix, config, guard)
        chunks = np.array_split(ix, 1+len(pools))
        start = time.monotonic()
        jobs = [pool.submit(part, kind, ids) for pool, ids in zip(pools, chunks[1:])]
        first = serial(parent, ds, kind, x, y, chunks[0], config, guard)
        parts = [first] + [job.result() for job in jobs]
        return join(parts, time.monotonic()-start)

    with ExitStack() as stack, patch.object(run.model, 'compute', compute):
        run.main()


if __name__ == '__main__':
    main()
