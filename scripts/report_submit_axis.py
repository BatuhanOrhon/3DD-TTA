"""Recount single-trajectory control blocks without treating repeated probes as objects."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudfixer_store import sha, MountStore
from scripts.report_publication_tests import csv_bytes, checked
from scripts.run_submit_axis import PLAN, p, validate


def pairs(a, b, draws):
    diff = a.astype(float)-b
    effect = 100*diff.mean(axis=0)
    lo, hi = np.quantile(effect[draws].mean(axis=1), [.025, .975])
    return dict(n=a.size,correct=int(a.sum()),reference_correct=int(b.sum()),accuracy=a.mean(),
                fixes=int((diff==1).sum()),losses=int((diff==-1).sum()),pp=effect.mean(),lo=lo,hi=hi)


def recount(read):
    raw = checked(read,'config.json')
    cfg = json.loads(raw)
    complete = json.loads(checked(read,'complete.json'))
    if (cfg['plan'] != PLAN or complete['config'] != sha(raw) or cfg['batch'] != 1
            or cfg['denoiser_calls']!=9 or tuple(cfg['probes'])!=p.PROBES):
        raise ValueError('Configuration mismatch')
    ids, arms, heads = PLAN['ids'], PLAN['arms'], PLAN['heads']
    groups, blocks, truth = {}, {}, {}
    for cond in PLAN['conditions']:
        samples = []
        for seed in PLAN['seeds']:
            for pos in range(0,len(ids),PLAN['block']):
                name = f'{cond}_s{seed}_b{pos:03d}.npz'
                data = checked(read,name)
                blocks[name] = sha(data)
                with np.load(io.BytesIO(data),allow_pickle=False) as z:
                    row = dict(z)
                if (row['config']!=sha(raw) or row['seed']!=seed or row['condition']!=cond
                        or row['ids'].tolist()!=ids[pos:pos+PLAN['block']] or not str(row['producer_boot'])
                        or not np.array_equal(row['order'], (np.arange(pos,pos+PLAN['block'])+seed)%4)):
                    raise ValueError('Block identity mismatch '+name)
                validate(row)
                for i,label in zip(row['ids'],row['labels']):
                    if not 0 <= label < 40 or truth.setdefault(i,label)!=label:
                        raise ValueError('Label drift')
                samples.append(row)
        groups[cond] = samples
    if blocks != complete['blocks']:
        raise ValueError('Block inventory mismatch')
    draws = np.random.default_rng(PLAN['bootstrap_seed']).integers(len(ids), size=(PLAN['bootstrap_draws'],len(ids)))
    results = []
    for cond in PLAN['conditions']:
        if cond.endswith('_pos'):
            groups[cond[:-4]] = groups[cond]+groups[cond[:-4]+'_neg']
    for group,rows in groups.items():
        def cat(key):
            return np.concatenate([row[key] for row in rows])
        labels, ms, peak = cat('labels'),cat('ms'),cat('peak_mib')
        logits = cat('logits')
        pm = p.probabilities(logits).mean(-2).argmax(-1)
        t0 = logits[:,:,:,-1].argmax(-1)
        angles = p.degrees(cat('transform')[:,None] @ cat('pose'))
        residual = cat('residual_nn')
        for h,head in enumerate(heads):
            for j,arm in enumerate(arms):
                a,b = [(pm[:,k,h]==labels).reshape(-1,len(ids)) for k in (j,0)]
                times = ms[:,j,0]+ms[:,j,h+1]
                known = group not in ('original','rotation_5')
                results.append(dict(run_id=cfg['run_id'],head=head,group=group,arm=arm,reference='D',
                                    **pairs(a,b,draws),t0=int((t0[:,j,h]==labels).sum()),
                                    p50_ms=np.median(times),p95_ms=np.percentile(times,95),
                                    peak_mib=peak[:,j,[0,h+1]].max(),
                                    angle_deg=angles[:,j].mean() if known else '',
                                    relative_nn=residual[:,j].mean() if known else ''))
    summary = [r for r in results if not r['group'].endswith(('_pos','_neg'))]
    for h,head in enumerate(heads):
        for j,arm in enumerate(arms):
            ms = np.concatenate([row['ms'][:,j] for c in PLAN['conditions'] for row in groups[c]])
            total = ms[:,0]+ms[:,h+1]
            summary.append({**dict.fromkeys(results[0],''), 'head':head,'arm':arm,'group':'timing_all',
                            'run_id':cfg['run_id'],'n':len(total),'p50_ms':np.median(total),
                            'p95_ms':np.percentile(total,95)})
    return {'summary.csv':csv_bytes(summary),'per_corruption.csv':csv_bytes(results)}, cfg


def verify(path, *, count=recount, marker=b'AXIS_RUN_COMPLETE'):
    if path.with_suffix('.sha256').read_text().strip()!=sha(path.read_bytes()):
        raise ValueError('Archive digest mismatch')
    with ZipFile(path) as z:
        members = z.infolist()
        if (len(z.namelist())!=len(set(z.namelist())) or sum(i.file_size for i in members)>2**30
                or any(Path(i.filename).name!=i.filename or i.filename=='..' or chr(92) in i.filename
                       or (i.external_attr>>16)&0o170000==0o120000 for i in members) or z.testzip()):
            raise ValueError('Invalid ZIP')
        docs,cfg = count(z.read)
        for name,data in docs.items():
            if data!=z.read(name):
                raise ValueError('Recount differs from '+name)
        if (cfg['run_id'].encode() not in z.read('command.txt') or cfg['package_sha'].encode() not in z.read('command.txt')
                or not z.read('environment.txt') or not z.read('notes.md') or marker not in z.read('stdout.log')):
            raise ValueError('Missing evidence')
        return cfg


if __name__ == '__main__':
    if sys.argv[1]=='--write':
        store=MountStore(Path(sys.argv[2]))
        docs,cfg = recount(store.get)
        for key,data in docs.items():
            store.put(key,data)
    else:
        cfg=verify(Path(sys.argv[1]))
    print('AXIS_RECOUNT_VERIFIED',cfg['run_id'])
