"""Run and audit paired training panels on the assigned A100."""
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from knowledge.evidence.scan_guard_20261220 import guard as a
from knowledge.evidence.scan_adapt_20261220 import local

g,run = a.g,a.run
REF = json.loads((Path(a.__file__).parent/'receipt.json').read_bytes())


def check_parent(row,read,name,exp):
    with np.load(io.BytesIO(g.checked(read,name)),allow_pickle=False) as z:
        for field in ('cohort','condition','ids','labels','keys','raw_sha'):
            np.testing.assert_array_equal(z[field],row[field])
        if str(z['producer_boot'])!=REF['boot']:
            raise ValueError('Unrecognized reference runtime')
        exp.compare(row,z)


def decisions(s,exp):
    scores = dict(zip(exp.VIEWS,s.argmax(-1)))
    for arm in exp.ARMS:
        views = [exp.VIEWS.index(f'{arm}_{t}') for t in a.p.LATE]
        scores[arm] = g.probabilities(s[views]).mean(0).argmax(-1)
    return scores


def jobs(plan):
    if 'reference_block' in plan:
        yield next(j for j in a.schedule() if j[-1]==plan['reference_block'])
    for job in a.schedule(plan['conditions']):
        if job[-1]==plan.get('only_block',job[-1]):
            yield job


def recount(read,data,previous,exp=local):
    raw = g.checked(read,'config.json')
    cfg = json.loads(raw)
    if cfg!=json.loads(json.dumps(exp.config(cfg['run_id'],cfg['package'],cfg['boot']))):
        raise ValueError('Configuration mismatch')
    done = json.loads(g.checked(read,'complete.json'))
    if done['config']!=g.sha(raw) or set(done['blocks'])!={j[-1] for j in jobs(cfg)}:
        raise ValueError('Incomplete panel')
    scores,metrics,poses,costs = {},{},{},{}
    for job in jobs(cfg):
        c,k,take,name = job
        blob = g.checked(read,name)
        if done['blocks'][name]!=g.sha(blob):
            raise ValueError('Block changed')
        with np.load(io.BytesIO(blob),allow_pickle=False) as saved:
            row = dict(saved)
        exp.validate(row)
        for key,val in dict(a.identity(job,data),config=done['config'],producer_boot=cfg['boot']).items():
            np.testing.assert_array_equal(row[key],val)
        if name==cfg.get('reference_block',name):
            check_parent(row,previous,name,exp)
        if name==cfg.get('reference_block'):
            continue  # A repeated control is never a new measurement.
        n = len(cfg['ids'][c])
        metrics.setdefault((c,k),np.empty((n,len(exp.METRICS))))[take] = row['metrics']
        poses.setdefault((c,k),np.empty((n,row['accepted'].shape[1]),bool))[take] = row['accepted']
        costs.setdefault((c,k),[]).append((float(row['seconds']),float(row['peak_mib'])))
        for head,logits in zip(a.v.HEADS,row['logits']):
            for arm,pred in decisions(logits,exp).items():
                scores.setdefault((c,k,head,arm),np.full(n,-1))[take] = pred
    if any((q<0).any() for q in scores.values()):
        raise ValueError('Missing predictions')
    return cfg,scores,metrics,poses,costs


def reports(result,data,exp=local):
    cfg,scores,_,_,costs = result
    per,summary = [],[]
    for c,kinds in cfg['conditions'].items():
        y = data[c][0][:len(cfg['ids'][c])]
        for h in a.v.HEADS:
            for arm in (*exp.VIEWS,*exp.ARMS):
                group = dict(run_id=cfg['run_id'],dataset=cfg['dataset']+'_'+c,method=h+'_'+arm,
                             seed=cfg.get('view_seeds',{}).get(arm,0))
                rows = []
                for k in kinds:
                    correct = int((scores[c,k,h,arm]==y).sum())
                    sec,mem = zip(*costs[c,k])
                    row = dict(group,severity=0 if k=='original' else 5,corruption=k,n_examples=len(y),
                               n_correct=correct,accuracy=correct/len(y),runtime_seconds=sum(sec),
                               peak_gpu_memory_mb=max(mem),status='partial')
                    per.append(row)
                    if k!='original':
                        rows.append(row)
                hits = sum(r['n_correct'] for r in rows)
                total = len(rows)*len(y)
                summary.append(dict(group,severity=5,n_corruptions=len(rows),macro_accuracy=hits/total,
                    total_examples=total,total_correct=hits,micro_accuracy=hits/total,
                    total_runtime_seconds=sum(r['runtime_seconds'] for r in rows),status='partial'))
    return {'summary.csv':g.csv_bytes(summary),'per_corruption.csv':g.csv_bytes(per)}


def execute(out,digest,boot,cutoff,archive,exp=local):
    run.guard(boot,cutoff)
    a.p.require_repeat()
    if (out.parent.resolve()!=run.DRIVE/'MyDrive/thesis/result'/exp.DIR or
            boot==REF['boot'] or g.report.file_sha(archive)!=REF['sha256']):
        raise ValueError('Unexpected destination, boot or parent')
    plan = exp.config(out.name,digest,boot)
    cfg = g.store.seal_json(out,'config.json',plan)
    data = a.inputs(run.ROOT/'panels',plan['conditions']['repeat'])
    run.initialize(boot,cutoff,None)
    xyz,heads,_,_,_,_ = run.DATA
    assets = exp.prepare(xyz)
    frozen = exp.states(assets,heads)
    if frozen[:4]!=REF['states']:
        raise ValueError('Different initial models')

    def compute(job):
        group,k,take,name = job
        y,x = data[group]
        keys = a.identity(job,data)['keys']
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        series,flags,stats,trace = [],[],[],[]
        for j,key in enumerate(keys,take.start):
            run.guard(boot,cutoff)
            frames,accepted,metrics,*fingerprints = exp.item(assets,x[k],y,k,j,key)
            series.append(frames)
            flags.append(accepted)
            stats.append(metrics)
            trace.extend(fingerprints)
        logits,peak = run.readouts(heads,x[k][take],list(np.stack(series,axis=1)))
        if exp.states(assets,heads)!=frozen:
            raise ValueError('Frozen parameters changed')
        torch.cuda.synchronize()
        row = dict(logits=logits,accepted=np.asarray(flags,bool),metrics=np.array(stats),
                   seconds=time.monotonic()-start,peak_mib=peak)
        if trace:
            row['trace'] = np.array(trace)
        return row

    y,x = data['pilot']
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    exp.item(assets,x['upsampling'],y,'upsampling',0,4*2309+a.IDS['pilot'][0])
    _,peak = run.readouts(heads,x['upsampling'][:32],[x['upsampling'][:32]]*(len(exp.VIEWS)-1))
    torch.cuda.synchronize()
    free,total = torch.cuda.mem_get_info()
    if free<total*.2:
        raise ValueError('Insufficient GPU headroom')
    g.store.seal_json(out,'hardware_'+str(time.time_ns())+'.json',
        dict(run.ENVIRONMENT,warm_peak=peak,free=free,total=total,states=frozen,warm_seconds=time.monotonic()-start))
    print('WARM',peak,free,total,flush=True)
    first = ('repeat_rotation_00.npz','repeat_rotation_96.npz','pilot_upsampling_00.npz')
    blocks = {}
    with ZipFile(archive) as old:
        for job in sorted(jobs(plan),key=lambda j:first.index(j[-1]) if j[-1] in first else 3):
            run.guard(boot,cutoff)
            name = job[-1]
            meta = dict(a.identity(job,data),config=cfg)
            row,h = g.store.publish_block(out,name,meta,lambda:compute(job),exp.validate,producer_boot=boot)
            if g.sha(g.store.contents(out,name))!=h or row['producer_boot']!=boot:
                raise ValueError('Different Drive block')
            if name==plan.get('reference_block',name):
                check_parent(row,old.read,name,exp)
            if torch.cuda.mem_get_info()[0]<.2*total:
                raise ValueError('Insufficient GPU headroom')
            blocks[name] = h
            print('SEALED',time.strftime('%FT%TZ',time.gmtime()),name,float(row['seconds']),
                  float(row['peak_mib']),flush=True)
        g.store.seal_json(out,'complete.json',dict(config=cfg,blocks=blocks))
        result = recount(lambda k:(out/k).read_bytes(),data,old.read,exp)
    for file,blob in reports(result,data,exp).items():
        g.store.sealed(out/file,blob)
    print('PANEL_VERIFIED',len(blocks),out.name,flush=True)


if __name__=='__main__':
    dest,package,machine,limit,prior = sys.argv[1:]
    execute(Path(dest),package,machine,int(limit),Path(prior))
