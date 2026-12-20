"""Run the complete 384-row study in immutable, restartable A100 blocks."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from knowledge.evidence.scan_mean_20261220 import study as s, paths

run,g = s.e.run,s.g


def calibrate(assets,raw,keys):
    measurements = []
    free,total = torch.cuda.mem_get_info()
    print('READY GPU',free,total,flush=True)
    for b in s.BATCHES:
        try:
            torch.cuda.empty_cache()
            paths.lion_batch(assets,raw[:b],keys[:b])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            output,angles = paths.lion_batch(assets,raw[:b],keys[:b])
            torch.cuda.synchronize()
            elapsed = time.monotonic()-start
            if not torch.isfinite(output).all() or not np.isfinite(angles).all():
                raise ValueError('Nonfinite calibration')
            del output
            avail = torch.cuda.mem_get_info()[0]
            item = dict(batch=b,seconds=elapsed,rate=b/elapsed,free=avail,
                        peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
            print('PROFILE',item,flush=True)
            measurements.append(item)
            if avail < total*.2:
                break
        except torch.cuda.OutOfMemoryError:
            print('PROFILE OOM',b,flush=True)
            break
    torch.cuda.empty_cache()
    chosen = max((m for m in measurements if m['free']>=total*.2),key=lambda m:m['rate'])
    return chosen['batch'],measurements


@torch.no_grad()
def main(out,digest,boot,cutoff):
    run.guard(boot,cutoff)
    if out.parent.resolve()!=run.DRIVE/'MyDrive/thesis/result'/s.DIR:
        raise ValueError('Destination mismatch')
    meta,data = s.inputs(run.ROOT/'sample.zip')
    run.initialize(boot,cutoff,None)
    xyz,heads = run.DATA[:2]
    assets = paths.p.prepare(xyz)
    frozen = paths.p.states(assets,heads)
    if frozen!=s.e.REF['states']+paths.p.LION_STATES:
        raise ValueError('Frozen weights changed')
    with paths.stable_ops():
        execute(out,digest,boot,cutoff,meta,data,assets,heads,frozen)


def execute(out,digest,boot,cutoff,meta,data,assets,heads,frozen):
    free,total = torch.cuda.mem_get_info()
    run.ENVIRONMENT.update(after_load=[free,total],states=frozen)
    jobs = list(s.jobs())
    first = next(j for j in jobs if j[0]=='upsampling')
    jobs.remove(first)
    jobs.insert(0,first)
    ids = s.identity(data,*first[:2],digest,boot)['keys']
    batch,profile = calibrate(assets,data[first[0]][first[1]],ids)
    plan = s.config(out.name,digest,boot,meta,batch)
    cfg = g.store.seal_json(out,'config.json',plan)

    def compute(kind,take,keys):
        run.guard(boot,cutoff)
        raw = data[kind][take]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        views,flags,angles = paths.frames(assets,raw,data['labels'][take],kind,keys,batch)
        peak = torch.cuda.max_memory_allocated()/2**20
        logits,head_peak = run.readouts(heads,raw,list(views))
        torch.cuda.synchronize()
        if paths.p.states(assets,heads)!=frozen or torch.cuda.mem_get_info()[0]<.2*total:
            raise ValueError('Changed parameters or insufficient headroom')
        row = dict(logits=logits,xyz_accepted=flags,angles=angles,seconds=time.monotonic()-start,
                   peak_mib=max(peak,head_peak))
        s.validate(row)
        return row

    # Ensure identical full readout after different global random states, including interpolation.
    for k in ('upsampling','rotation'):
        take = slice(0,s.BLOCK)
        keys = s.identity(data,k,take,cfg,boot)['keys']
        ref = compute(k,take,keys)
        print('SMOKE_FIRST',k,ref['seconds'],ref['peak_mib'],flush=True)
        torch.manual_seed(913)
        np.random.seed(913)
        repeat = compute(k,take,keys)
        for field in ('logits','angles','xyz_accepted'):
            np.testing.assert_array_equal(ref[field],repeat[field])
        print('SMOKE_PASSED',k,repeat['seconds'],repeat['peak_mib'],flush=True)
    g.store.seal_json(out,'hardware_'+str(time.time_ns())+'.json',
                      dict(run.ENVIRONMENT,profile=profile,chosen=batch,repeat=['upsampling','rotation']))

    hashes = {}
    for kind,take,name in jobs:
        run.guard(boot,cutoff)
        info = s.identity(data,kind,take,cfg,boot)
        row,sha = g.store.publish_block(out,name,info,lambda:compute(kind,take,info['keys']),s.validate,
                                        producer_boot=boot)
        if g.sha(g.store.contents(out,name))!=sha or row['producer_boot']!=boot:
            raise ValueError('Invalid block receipt')
        hashes[name]=sha
        print('SEALED',time.strftime('%FT%TZ',time.gmtime()),len(hashes),name,float(row['seconds']),
              float(row['peak_mib']),flush=True)
    g.store.seal_json(out,'complete.json',dict(config=cfg,blocks=hashes))
    result = s.recount(lambda k:(out/k).read_bytes(),meta,data)
    for name,blob in s.reports(result,data['labels']).items():
        g.store.sealed(out/name,blob)
    print('PANEL_VERIFIED',len(hashes),out.name,flush=True)


if __name__=='__main__':
    dest,package,machine,limit = sys.argv[1:]
    main(Path(dest),package,machine,int(limit))
