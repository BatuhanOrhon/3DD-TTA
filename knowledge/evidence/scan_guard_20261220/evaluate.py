"""Run the paired zero-start controls and recount sealed blocks on either host."""
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from knowledge.evidence.scan_guard_20261220 import guard as a

g,p,v,run = a.g,a.p,a.v,a.run
REFERENCE = json.loads((Path(p.__file__).parent/'panel/receipt.json').read_bytes())


def check_repeat(row, read, start):
    name = f"{row['condition']}_0_{start:02}.npz"
    with np.load(io.BytesIO(g.checked(read,name)),allow_pickle=False) as before:
        for k in ('ids','labels','keys','condition','raw_sha','producer_boot'):
            np.testing.assert_array_equal(row[k],before[k])
        common = [p.views(0).index(k) for k in ('source','zero_pre80','zero_post80',
                                              'zero_d_20','zero_d_10','zero_d_0')]
        np.testing.assert_array_equal(row['logits'][:,[0,1,2,4,5,6]],before['logits'][:,common])
        np.testing.assert_array_equal(row['accepted'][:,0],before['reason'][:,1,3]==0)


def recount(read, data, previous):
    raw = g.checked(read,'config.json')
    cfg = json.loads(raw)
    if cfg!=json.loads(json.dumps(a.config(cfg['run_id'],cfg['package'],cfg['boot']))):
        raise ValueError('Unexpected guard configuration')
    done = json.loads(g.checked(read,'complete.json'))
    if done['config']!=g.sha(raw) or set(done['blocks'])!={job[3] for job in a.schedule()}:
        raise ValueError('Incomplete panel')
    scores, metrics, poses, costs = {},{},{},{}
    for job in a.schedule():
        group,k,take,name = job
        blob = g.checked(read,name)
        if g.sha(blob)!=done['blocks'][name]:
            raise ValueError('Different block')
        with np.load(io.BytesIO(blob),allow_pickle=False) as packet:
            row = dict(packet)
        a.validate(row)
        for key,val in dict(a.identity(job,data),config=done['config'],producer_boot=cfg['boot']).items():
            np.testing.assert_array_equal(row[key],val)
        if group=='repeat':
            check_repeat(row,previous,take.start)
        n = len(a.IDS[group])
        metrics.setdefault((group,k),np.empty((n,len(a.METRICS))))[take] = row['metrics']
        poses.setdefault((group,k),np.empty((n,2),bool))[take] = row['accepted']
        costs.setdefault((group,k),[]).append((float(row['seconds']),float(row['peak_mib'])))
        for head,logits in zip(v.HEADS,row['logits']):
            for arm,pred in a.decisions(logits).items():
                scores.setdefault((group,k,head,arm),np.full(n,-1))[take] = pred
    if any((x<0).any() for x in scores.values()):
        raise ValueError('Missing predictions')
    return cfg,scores,metrics,poses,costs


def reports(result, data):
    cfg,scores,_,_,costs = result
    per,summary = [],[]
    for group,kinds in a.KINDS.items():
        y = data[group][0]
        for h in v.HEADS:
            for arm in ('source','zero','limit','pre80','post80','limited80','zero_0','limit_0'):
                identity = dict(run_id=cfg['run_id'],dataset=cfg['dataset']+'_'+group,method=h+'_'+arm,seed=0)
                rows = []
                for k in kinds:
                    correct = int((scores[group,k,h,arm]==y).sum())
                    sec,mem = zip(*costs[group,k])
                    row = dict(identity,severity=0 if k=='original' else 5,corruption=k,
                               n_examples=len(y),n_correct=correct,accuracy=correct/len(y),
                               runtime_seconds=sum(sec),peak_gpu_memory_mb=max(mem),status='partial')
                    per.append(row)
                    if k!='original':
                        rows.append(row)
                hits = sum(r['n_correct'] for r in rows)
                total = len(rows)*len(y)
                summary.append(dict(identity,severity=5,n_corruptions=len(rows),macro_accuracy=hits/total,
                    total_examples=total,total_correct=hits,micro_accuracy=hits/total,
                    total_runtime_seconds=sum(r['runtime_seconds'] for r in rows),status='partial'))
    return {'summary.csv':g.csv_bytes(summary),'per_corruption.csv':g.csv_bytes(per)}


def execute(out,digest,boot,cutoff,archive):
    run.guard(boot,cutoff)
    p.require_repeat()
    if (out.parent.resolve()!=run.DRIVE/'MyDrive/thesis/result/scan_guard_20261220'
            or boot!=REFERENCE['boot'] or g.report.file_sha(archive)!=REFERENCE['sha256']):
        raise ValueError('Different destination, host or prior panel')
    cfg = g.store.seal_json(out,'config.json',a.config(out.name,digest,boot))
    data = a.inputs(run.ROOT/'panels')
    run.initialize(boot,cutoff,None)
    assets,heads,_,_,_,_ = run.DATA
    jobs = list(a.schedule())
    def compute(job):
        group,k,take,name = job
        y,x = data[group]
        keys = a.identity(job,data)['keys']
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        series,flags,stats = [],[],[]
        for j,key in enumerate(keys,take.start):
            run.guard(boot,cutoff)
            frames,accepted,metrics = a.item(assets,x[k],y,k,j,key)
            series.append(frames)
            flags.append(accepted)
            stats.append(metrics)
        logits,peak = run.readouts(heads,x[k][take],list(np.stack(series,axis=1)))
        if run.states(assets,heads)!=p.REF['state_sha256']:
            raise ValueError('Frozen parameters changed')
        return dict(logits=logits,accepted=np.asarray(flags,bool),metrics=np.array(stats),
                    seconds=time.monotonic()-t,peak_mib=peak)
    y,x = data['pilot']
    torch.cuda.reset_peak_memory_stats()
    a.item(assets,x['upsampling'],y,'upsampling',0,4*2309+a.IDS['pilot'][0])
    _,peak = run.readouts(heads,x['upsampling'][:32],[x['upsampling'][:32]]*(len(a.VIEWS)-1))
    free,total = torch.cuda.mem_get_info()
    if free<total*.2:
        raise ValueError('Insufficient GPU headroom')
    g.store.seal_json(out,'hardware_'+str(time.time_ns())+'.json',
                      dict(run.ENVIRONMENT,warm_peak=peak,free=free,total=total))
    print('WARM',peak,free,total,flush=True)
    first = ('repeat_rotation_00.npz','repeat_rotation_96.npz','pilot_upsampling_00.npz')
    blocks = {}
    with ZipFile(archive) as older:
        for job in sorted(jobs,key=lambda j:first.index(j[3]) if j[3] in first else 3):
            run.guard(boot,cutoff)
            group,k,take,name = job
            meta = dict(a.identity(job,data),config=cfg)
            row,h = g.store.publish_block(out,name,meta,lambda:compute(job),a.validate,producer_boot=boot)
            if g.sha(g.store.contents(out,name))!=h or row['producer_boot']!=boot:
                raise ValueError('Failed Drive readback')
            if group=='repeat':
                check_repeat(row,older.read,take.start)
            if torch.cuda.mem_get_info()[0]<.2*total:
                raise ValueError('Insufficient GPU headroom')
            blocks[name] = h
            print('SEALED',time.strftime('%FT%TZ',time.gmtime()),name,float(row['seconds']),
                  float(row['peak_mib']),flush=True)
        g.store.seal_json(out,'complete.json',dict(config=cfg,blocks=blocks))
        result = recount(lambda k:(out/k).read_bytes(),data,older.read)
    for file,blob in reports(result,data).items():
        g.store.sealed(out/file,blob)
    print('GUARD_VERIFIED',len(blocks),out.name,flush=True)


if __name__=='__main__':
    dest,package,machine,limit,prior = sys.argv[1:]
    execute(Path(dest),package,machine,int(limit),Path(prior))
