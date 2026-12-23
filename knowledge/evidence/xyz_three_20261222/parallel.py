"""Calibrate independent B1 workers. The parent alone times methods and commits results."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
import multiprocessing as mp
from multiprocessing.util import Finalize
import time
from unittest.mock import patch
import numpy as np


@lru_cache(maxsize=2)
def load_inputs(ds,k):
    import run
    return run.condition(ds,k)


def part(ds,k,ids):
    import run
    global env
    if 'env' not in globals():
        stack=ExitStack()
        Finalize(None,stack.close,exitpriority=1)
        env=stack.enter_context(run.model.load(run.WORK,run.PLAN))
    x,y=load_inputs(ds,k)
    b=run.model.compute(env,ds,k,x,y,ids,run.ID,run.guard)
    env.guard()
    return b


def join(parts,elapsed):
    result=dict(parts[0],seconds=elapsed,peak=max(b['peak'] for b in parts))
    for key in ('ids','labels','keys','timed','logits','pred','poses','call'):
        result[key]=np.concatenate([b[key] for b in parts])
    assert not result['timed'].any()
    return result


def calibrate(run,ds,env,serial,stack):
    torch=run.torch
    ix=np.arange(2)
    assert not np.isin(ix,run.p.selection(ds)).any()
    samples={k:run.condition(ds,k) for k in ('upsampling','original')}
    pools,trials=[],[]
    best,rate=1,0
    for n in range(1,5):
        try:
            if n>1:
                pool=ProcessPoolExecutor(1,mp_context=mp.get_context('spawn'))
                pools.append(stack.enter_context(pool))
                for k in samples:
                    pool.submit(part,ds,k,ix).result()
            torch.cuda.synchronize()
            start=time.monotonic()
            results=[]
            for k,(x,y) in samples.items():
                jobs=[worker.submit(part,ds,k,ix) for worker in pools]
                one=serial(env,ds,k,x,y,ix,run.ID,run.guard)
                env.guard()
                results.append([one]+[job.result() for job in jobs])
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
        except Exception as exc:
            if n==1 or not any(t in str(exc).lower() for t in ('out of memory','insufficient memory headroom')):
                raise
            print('B1_MEMORY_LIMIT',ds,n,str(exc)[:160],flush=True)
            torch.cuda.empty_cache()
            break
        if n==1:
            reference=[rows[0] for rows in results]
        same=all(np.array_equal(b[key],ref[key]) for ref,rows in zip(reference,results)
                 for b in rows for key in ('ids','keys','pred','call','poses'))
        free,total=torch.cuda.mem_get_info()
        speed=len(samples)*len(ix)*n/elapsed
        trial=dict(processes=n,per_second=speed,free=free,total=total,matched=same,
                   peak_parent=max(b['peak'] for rows in results for b in rows),
                   peak_author=env.ask()['peak'])
        print('B1_PROFILE',ds,trial,flush=True)
        trials.append(trial)
        if free>=.2*total and same and speed>rate:
            best,rate=n,speed
        if (total-free)*(n+1)/n>.8*total or n-best>=2 or not same:
            break
    if not rate:
        raise RuntimeError('Insufficient headroom at B1')
    for pool in pools[best-1:]:
        pool.shutdown()
    torch.cuda.empty_cache()
    env.guard()
    run.put(run.PROOF/(ds+'_profile.json'),run.p.dump(dict(chosen=best,trials=trials)))
    print('B1_SELECTED',ds,best,rate,torch.cuda.mem_get_info(),flush=True)
    return pools[:best-1]


def main():
    import run
    serial=run.model.compute
    active=None
    pools=[]
    def compute(parent,ds,kind,x,y,ix,config,guard):
        nonlocal pools,active
        if ds!=active:
            stack.close()
            pools=calibrate(run,ds,parent,serial,stack)
            active=ds
        if not pools or len(ix)<=len(pools) or np.isin(ix,run.p.selection(ds)).any():
            return serial(parent,ds,kind,x,y,ix,config,guard)
        chunks=np.array_split(ix,1+len(pools))
        start=time.monotonic()
        jobs=[pool.submit(part,ds,kind,ids) for pool,ids in zip(pools,chunks[1:])]
        first=serial(parent,ds,kind,x,y,chunks[0],config,guard)
        return join([first]+[job.result() for job in jobs],time.monotonic()-start)
    with ExitStack() as stack,patch.object(run.model,'compute',compute):
        run.main()


if __name__=='__main__':
    main()
