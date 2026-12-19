"""Recount only sealed PCA blocks. Corresponding originals are used here, never in sampling."""
import io
import json

import numpy as np

from knowledge.evidence.scan_pca_20261219 import panel as p
from knowledge.evidence.scan_pca_20261219.run import config, SMOKE

v, g = p.v, p.g


def correction_target(rotated, original):
    """Right multiply row vectors to undo only the known synthetic rigid rotation."""
    def unit(x):
        a = x.astype(np.float64)
        a -= a.mean(1, keepdims=True)
        return a / np.linalg.norm(a, axis=(1, 2), keepdims=True)
    x, y = unit(rotated), unit(original)
    u, _, vt = np.linalg.svd(x.transpose(0, 2, 1) @ y)
    target = u @ vt
    if np.any(np.linalg.det(target) <= 0) or np.max(np.linalg.norm(x @ target-y, axis=(1, 2))) > 1e-6:
        raise ValueError('Rotation rows are not paired rigid transforms')
    return target


def read_panel(read):
    p.require_repeat()
    raw = g.checked(read, 'config.json')
    cfg = json.loads(raw)
    expected = config(cfg['run_id'], cfg['package'], cfg['boot'])
    if json.loads(json.dumps(expected)) != cfg:
        raise ValueError('Changed experiment settings')
    complete = json.loads(g.checked(read, 'complete.json'))
    smoke = json.loads(g.checked(read, 'smoke.json'))
    if (smoke['config'] != g.sha(raw) or complete['config'] != g.sha(raw)
            or set(complete['blocks']) != {j[-1] for j in p.schedule()}):
        raise ValueError('Incomplete run')
    scores, inputs, angles, stages = {}, {}, {}, {}
    labels = np.full(len(p.IDS), -1)
    for seed, kind, take, name in p.schedule():
        blob = g.checked(read, name)
        if g.sha(blob) != complete['blocks'][name]['digest']:
            raise ValueError('Bad block digest')
        with np.load(io.BytesIO(blob), allow_pickle=False) as block:
            row = dict(block)
        p.validate(row)
        if name in SMOKE:
            with np.load(io.BytesIO(g.checked(read, 'ref_'+name)), allow_pickle=False) as ref:
                p.validate(ref, True)
                for a, b in zip(p.controls(row), p.controls(ref, True)):
                    np.testing.assert_array_equal(a, b)
        if seed == 0 and kind == p.KINDS[0]:
            labels[take] = row['labels']
        if (row['config'] != g.sha(raw) or row['seed'] != seed or row['condition'] != kind
                or row['producer_boot'] != cfg['boot'] or not np.array_equal(row['ids'], p.IDS[take])
                or not np.array_equal(row['labels'], labels[take])
                or not np.array_equal(row['keys'], [p.key(seed,kind,i) for i in range(take.start,take.stop)])):
            raise ValueError('Object or draw mismatch')
        if kind in ('original', 'rotation'):
            inputs.setdefault(kind, np.empty((120, 1024, 3), np.float32))
            if seed == 0:
                inputs[kind][take] = row['clouds'][:, 0, 0]
            else:
                np.testing.assert_array_equal(inputs[kind][take], row['clouds'][:, 0, 0])
        for j, start in enumerate(p.starts(seed)):
            stages.setdefault((seed,kind,start), np.empty((120,6,4)))[take] = row['metrics'][:,j]
            angles.setdefault((seed,kind,start), np.empty((120,4,3,3)))[take] = row['rotation'][:,j]
        for head, logits in zip(v.HEADS, row['logits']):
            for arm, pred in p.predictions(logits, seed).items():
                scores.setdefault((seed,kind,head,arm), np.full(len(labels), -1))[take] = pred
    if not np.array_equal(np.bincount(labels), [8]*15) or any((x < 0).any() for x in scores.values()):
        raise ValueError('Unbalanced labels or missing predictions')
    for k in p.KINDS:
        for h in v.HEADS:
            for s in (1,2):
                np.testing.assert_array_equal(scores[0,k,h,'source'],scores[s,k,h,'source'])
    target = correction_target(inputs['rotation'], inputs['original'])
    return cfg, labels, scores, target, angles, stages, complete['blocks']


def reports(read):
    cfg, y, scores, target, angles, stages, blocks = read_panel(read)
    per, summary = [], []
    for seed in v.SEEDS:
        for h in v.HEADS:
            for arm in p.views(seed) + tuple(s+'_'+a for s in p.starts(seed) for a in p.ARMS):
                identity = dict(run_id=cfg['run_id'], dataset='ScanObjectNN_OBJ_BG_train', method=h+'_'+arm, seed=seed)
                result = []
                for kind in p.KINDS:
                    correct = int((scores[seed,kind,h,arm] == y).sum())
                    subset = [blocks[n] for s,k,t,n in p.schedule() if s==seed and k==kind]
                    seconds = sum(b['seconds'] for b in subset)
                    row = dict(identity, severity=0 if kind=='original' else 5,
                        corruption=kind, n_examples=len(y), n_correct=correct, accuracy=correct/len(y),
                        runtime_seconds=seconds, peak_gpu_memory_mb=max(b['peak_mib'] for b in subset),
                        status='partial')
                    per.append(row)
                    if kind!='original':
                        result.append(row)
                hits = sum(r['n_correct'] for r in result)
                size = len(result)*len(y)
                summary.append(dict(identity, severity=5, n_corruptions=len(result),
                                    macro_accuracy=np.mean([r['accuracy'] for r in result]),
                                    total_examples=size, total_correct=hits, micro_accuracy=hits/size,
                                    total_runtime_seconds=sum(r['runtime_seconds'] for r in result), status='partial'))
    return {'summary.csv':g.csv_bytes(summary), 'per_corruption.csv':g.csv_bytes(per)}


def effects(read):
    """Within-object contrasts. Degrees refer to applied rotations (identity for rejections)."""
    cfg, y, scores, target, angles, stages, _ = read_panel(read)
    draws = np.random.default_rng(20261219).integers(120, size=(10000,120))
    paired, geometry, transitions = [], [], []

    def estimate(x):
        a = np.asarray(x).reshape(-1,120).mean(0)
        lo,hi = np.quantile(a[draws].mean(1), [.025,.975])
        return float(a.mean()),float(lo),float(hi)

    for start in p.STARTS:
        seeds = v.SEEDS if start == 'random' else (0,)
        pose = np.stack([angles[s,'rotation',start] for s in seeds])
        residual = p.degrees(target[None,:,None].swapaxes(-1,-2) @ pose)
        error = {arm:residual[:,:,i] for i,arm in enumerate(p.ARMS[:-1])}
        error['off'] = p.degrees(target)[None,:]
        for kind in p.KINDS:
            trace = np.stack([stages[s,kind,start] for s in seeds])
            applied = np.stack([p.degrees(angles[s,kind,start]) for s in seeds])
            for i,stage in enumerate(p.STAGES):
                arm = {0:'f',2:'q80',3:'scd80',4:'d'}.get(i)
                gap,disagreement,basis,rms = trace[:,:,i].mean((0,1))
                data = dict(start=start,condition=kind,stage=stage,arm=arm,relative_gap=gap,
                            half_degrees=disagreement,proposed_degrees=basis,rms_from_input=rms,
                            accepted='',applied_degrees='',residual_degrees='',seed_sd_degrees='')
                if arm:
                    a = applied[:,:,p.ARMS.index(arm)]
                    data.update(accepted=int((a>0).sum()),applied_degrees=a.mean())
                    if kind=='rotation':
                        data['residual_degrees'] = error[arm].mean()
                        if len(seeds)>1:
                            data['seed_sd_degrees'] = error[arm].std(0,ddof=1).mean()
                geometry.append(data)
        contrasts = [('q80','f'),('scd80','q80'),('d','q80'),('d','off'),('q80','off')]
        for a,b in contrasts:
            for h in v.HEADS:
                for group,kinds in [('rotation',['rotation']),('original',['original']),('noise',v.NOISE)]:
                    def correct(arm):
                        key = 'source' if arm=='source' else start+'_'+arm
                        return np.stack([[scores[s,k,h,key]==y for k in kinds] for s in seeds])
                    source,left,right = correct('source'),correct(a),correct(b)
                    gain = estimate(100.*(left.astype(float)-right))
                    saved = estimate(100.*source*(left.astype(float)-right))
                    angle = estimate(error[a]-error[b]) if group=='rotation' else ('','','')
                    paired.append(dict(start=start,head=h,group=group,arm=a,reference=b,objects=len(y),
                        decisions=source.size,source_hits=source.sum(),arm_hits=left.sum(),ref_hits=right.sum(),
                        fixes=(~source & left).sum(),losses=(source & ~left).sum(),ref_losses=(source & ~right).sum(),
                        pp=gain[0],lo=gain[1],hi=gain[2],retained_pp=saved[0],retained_lo=saved[1],
                        retained_hi=saved[2],angle_deg=angle[0],angle_lo=angle[1],angle_hi=angle[2]))
        for seed in seeds:
            for h in v.HEADS:
                source = scores[seed,'rotation',h,'source']
                for j,ident in enumerate(p.IDS):
                    row = dict(start=start,seed=seed,head=h,id=ident,label=y[j],source=source[j])
                    for a in (*p.STAGES[1:],'d_20','d_10','d_0',*p.ARMS):
                        row[a] = scores[seed,'rotation',h,start+'_'+a][j]
                    transitions.append(row)
    return {k+'.csv':g.csv_bytes(rows).replace(b'\r\n',b'\n') for k,rows in
            [('contrasts',paired), ('geometry',geometry), ('rotation_transitions',transitions)]}
