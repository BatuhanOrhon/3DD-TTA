"""Device-paired audit. Select full blocks only by L4/A100 disagreement, never by accuracy."""
import io
import json
from pathlib import Path
import sys

import numpy as np

from knowledge.evidence.scan_pca_20261219 import panel as p, run

g = p.g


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
            diffs[name] = dict(predictions=mismatches,acceptance=flips)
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
               selected=selected,verifier=g.report.file_sha(Path(__file__)),mode='reference_only')
    cfg.pop('views')
    key = g.store.seal_json(out,'config.json',cfg)
    run.initialize(boot,cutoff,None)
    g.store.seal_json(out,'hardware.json',run.ENVIRONMENT)
    print('WARM',run.ENVIRONMENT['memory'],len(selected),flush=True)
    reports = {}
    for j in p.schedule():
        if j[3] in selected:
            reports[j[3]] = run.block(j,out,key,True)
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
