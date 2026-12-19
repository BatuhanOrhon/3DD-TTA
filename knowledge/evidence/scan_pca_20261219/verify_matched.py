"""Device-paired audit. Select full blocks only by L4/A100 disagreement, never by accuracy."""
import io
import json
from pathlib import Path
import sys
import time
from types import ModuleType
from zipfile import ZipFile

import torch

import numpy as np

from knowledge.evidence.scan_pca_20261219 import panel as p, run

g = p.g


PILOT_SHA = 'f42a95d3ba116626598576a8e64f5e2b6a2656251678344fa3a3eb096f56f4c5'


def original_pilot(archive):
    """Load only the pinned pilot from the exact L4 repeat, with its original manifests."""
    if archive.stat().st_size != p.REF['bytes'] or g.report.file_sha(archive) != p.REF['sha256']:
        raise ValueError('Unexpected repeat archive')
    with ZipFile(archive) as previous:
        source = previous.read('proof/science.zip')
    if g.sha(source) != p.REF['package']:
        raise ValueError('Wrong L4 science package')
    path = Path(p.v.__file__)
    with ZipFile(io.BytesIO(source)) as science:
        for name in ('development.json', 'repeat/development.json'):
            if science.read('knowledge/evidence/scan_development_20261219/'+name) != (path.parent/name).read_bytes():
                raise ValueError('Changed L4 manifest')
        code = science.read('knowledge/evidence/scan_development_20261219/pilot.py')
    if g.sha(code) != PILOT_SHA:
        raise ValueError('Unexpected L4 pilot source')
    module = ModuleType('archived_pilot')
    module.__file__ = str(path.with_name('pilot_'+PILOT_SHA[:12]+'.py'))
    exec(compile(code,module.__file__,'exec'), module.__dict__)
    if (module.META != p.META or module.HEADS != p.v.HEADS or module.POLICY != p.v.POLICY
            or module.KINDS != p.v.KINDS or any(module.views(s)!=p.v.views(s) for s in p.v.SEEDS)):
        raise ValueError('Different pilot settings')
    return module


def common_views(pilot, seed):
    names = pilot.views(seed)
    arms = ('d','off') if seed else ('d','off','zero','zero_off')
    return [names.index('source')] + [names.index(a+'_'+str(t)) for a in arms for t in p.LATE]


def pilot_block(job, out, cfg, pilot, assets):
    seed, kind, take, name = job
    original, heads, y, raw, boot, cutoff = run.DATA
    x = raw[kind]
    meta = dict(config=cfg, **p.identity(seed,kind,take,x,y))
    common = common_views(pilot,seed)

    def compute():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        series, flags = [], []
        for j in range(take.start,take.stop):
            run.guard(boot,cutoff)
            frames, accept = pilot.materialize(assets,x,y,j,kind,seed)
            series.append(frames)
            flags.append(accept)
        scores, peak = run.readouts(heads,x[take],list(np.stack(series,axis=1)))
        return dict(pilot_logits=scores,pilot_accepted=np.array(flags,dtype=bool),
                    logits=scores[:,common],accepted=np.array(flags,dtype=bool)[:,::2],
                    seconds=time.monotonic()-start,peak_mib=peak)

    def validate(row):
        p.validate(row,True)
        full = dict(row,logits=row['pilot_logits'],accepted=row['pilot_accepted'])
        pilot.validate(full)
        np.testing.assert_array_equal(row['logits'],full['logits'][:,common])
        np.testing.assert_array_equal(row['accepted'],full['accepted'][:,::2])

    target = 'ref_'+name
    row,digest = g.store.publish_block(out,target,meta,compute,validate,producer_boot=boot)
    if (row['producer_boot']!=boot or g.sha(g.store.contents(out,target))!=digest
            or run.states(original,heads)!=p.REF['state_sha256']):
        raise ValueError('Invalid archived replay block')
    print('SEALED', time.strftime('%FT%TZ', time.gmtime()),target,float(row['seconds']),float(row['peak_mib']),flush=True)
    return dict(name=target,digest=digest,seconds=float(row['seconds']),peak_mib=float(row['peak_mib']))


def compare(old, new):
    for k in ('ids','labels','condition','raw_sha','seed','keys','producer_boot'):
        if not np.array_equal(old[k],new[k]):
            raise ValueError('Different controls: '+k)
    p.validate(old, True)
    p.validate(new)
    expected, accepted = p.controls(new)
    actual, flags = p.controls(old, True)
    return np.argwhere(actual != expected).tolist(), np.argwhere(flags != accepted).tolist()


def check(read, parent, cfg):
    rows, summary, diffs = [], [], {}
    for name in cfg['selected']:
        with np.load(io.BytesIO(g.checked(read, 'ref_'+name)), allow_pickle=False) as old, \
                np.load(io.BytesIO(g.checked(parent, name)), allow_pickle=False) as new:
            if (old['config']!=p.g.sha(g.checked(read,'config.json')) or new['config']!=cfg['parent_config']
                    or p.g.sha(g.checked(parent,name))!=cfg['selected'][name]):
                raise ValueError('Unpaired configuration')
            mismatches,flips = compare(old,new)
            seed = int(old['seed'])
            views = p.views(seed)
            indices = [0]+[views.index(s+'_'+a+'_'+str(t)) for s in p.starts(seed)
                           for a in ('d','off') for t in p.LATE]
            x, y = old['logits'], new['logits'][:,indices]
            diffs[name] = dict(predictions=mismatches,acceptance=flips,vectors=x.size//15,
                               argmax_changes=int((x.argmax(-1)!=y.argmax(-1)).sum()),
                               max_abs_logit=float(np.abs(x-y).max()))
            pred,_ = p.controls(old, True)
            labels = old['labels']
            # This is a parity check on selected blocks. Never pool their accuracy into a benchmark.
            for j,h in enumerate(p.v.HEADS):
                for i,method in enumerate(('source','d','off','zero_d','zero_off')[:pred.shape[1]]):
                    hit = int((pred[j,i]==labels).sum())
                    common=dict(run_id=cfg['run_id'],dataset='ScanObjectNN_OBJ_BG_train_discrepancy',
                        severity=0 if old['condition']=='original' else 5,method=h+'_'+method,seed=int(old['seed']),
                        block=name,status='partial')
                    rows.append(dict(common,corruption=str(old['condition']),n_examples=len(labels),
                        n_correct=hit,accuracy=hit/len(labels),runtime_seconds=float(old['seconds']),
                        peak_gpu_memory_mb=float(old['peak_mib'])))
                    summary.append(dict(common,n_corruptions=1,total_examples=len(labels),total_correct=hit,
                        macro_accuracy=hit/len(labels),micro_accuracy=hit/len(labels),
                        total_runtime_seconds=float(old['seconds'])))
    return {'per_corruption.csv':g.csv_bytes(rows),'summary.csv':g.csv_bytes(summary),
            'agreement.json':(json.dumps(diffs,sort_keys=True,indent=2)+'\n').encode()}


def selection(blocks):
    return {job[3]:blocks[job[3]]['digest'] for job in p.schedule()
            if blocks[job[3]]['changed_predictions'] or blocks[job[3]]['changed_acceptance']}


def audit(out, digest, boot, cutoff, parent):
    run.guard(boot,cutoff)
    p.require_repeat()
    if (out.parent.resolve()!=run.DRIVE/'MyDrive/thesis/result/scan_pca_20261219'
            or parent.resolve().parent!=out.parent.resolve() or parent.name==out.name):
        raise ValueError('Unexpected audit path')
    base = g.store.contents(parent,'config.json')
    if json.loads(base)!=json.loads(json.dumps(run.config(parent.name,digest,boot))):
        raise ValueError('Unmatched parent')
    complete = json.loads(g.store.contents(parent,'complete.json'))
    if complete['config']!=g.sha(base) or len(complete['blocks'])!=72:
        raise ValueError('Incomplete parent')
    selected = selection(complete['blocks'])
    if not selected:
        raise ValueError('Nothing to verify')
    cfg = dict(json.loads(base),run_id=out.name,parent=parent.name,parent_config=g.sha(base),
               selected=selected,verifier=g.report.file_sha(Path(__file__)),mode='archived_pilot',pilot_sha=PILOT_SHA)
    cfg.pop('views')
    key = g.store.seal_json(out,'config.json',cfg)
    run.initialize(boot,cutoff,None)
    g.store.seal_json(out,'hardware.json',run.ENVIRONMENT)
    print('WARM',run.ENVIRONMENT['memory'],len(selected),flush=True)
    pilot = original_pilot(run.DRIVE / p.REF['drive'])
    original = run.DATA[0]
    assets = (*original,pilot.cloudfixer(),torch.nn.DataParallel(original[0]))
    reports = {}
    for j in p.schedule():
        if j[3] in selected:
            reports[j[3]] = pilot_block(j,out,key,pilot,assets)
    g.store.seal_json(out,'complete.json',dict(config=key,blocks=reports))
    answers = check(lambda n:(out/n).read_bytes(),lambda n:(parent/n).read_bytes(),cfg)
    for k,b in answers.items():
        g.store.sealed(out/k,b)
    counts = [sum(len(v[k]) for v in json.loads(answers['agreement.json']).values())
              for k in ('predictions','acceptance')]
    print('AUDIT_RECOUNTED', len(selected), *counts, out.name,flush=True)


if __name__=='__main__':
    output, package, boot_id, stop, main = sys.argv[1:]
    audit(Path(output),package,boot_id,int(stop),Path(main))
