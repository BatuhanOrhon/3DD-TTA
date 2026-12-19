"""Secondary paired contrasts, matched L4 drift, and first errors on the training panel."""
import io

import numpy as np

from knowledge.evidence.scan_pca_20261219 import panel as p, report


def interval(delta, draws):
    if delta.shape != (120,):
        raise ValueError('Expected one difference per training object')
    a,b = np.quantile(delta[draws].mean(1),[.025,.975])
    return dict(effect=delta.mean(),lo=a,hi=b)


def independent_checks(read, old):
    _, y, scores, target, angles, _, blocks = report.read_panel(read)
    draws = np.random.default_rng(20261219).integers(120, size=(10000,120))
    drift, pairs, changes, failures = [], [], [], []
    for seed,kind,take,name in p.schedule():
        with np.load(io.BytesIO(p.g.checked(read,name)), allow_pickle=False) as row:
            before = old[name]
            diff, flips = p.compare_reference(row,before)
            rec = blocks[name]
            if diff.tolist()!=rec['changed_predictions'] or flips.tolist()!=rec['changed_acceptance']:
                raise ValueError('Invalid cross-device comparison')
            current, _ = p.controls(row)
            for h,arm,j in diff:
                a,b = int(before['pred'][h,arm,j]), int(current[h,arm,j])
                label = int(y[take][j])
                drift.append(dict(block=name,seed=seed,kind=kind,head=p.v.HEADS[h],id=p.IDS[take][j],
                    method=('source','d','off','zero_d','zero_off')[arm],label=label,l4=a,a100=b,
                    correct_delta=int(b==label)-int(a==label)))

    for h in p.v.HEADS:
        for group,kinds in [('rotation',['rotation']),('original',['original']),('noise',p.v.NOISE)]:
            effects = {}
            for start in p.STARTS:
                seeds = (0,) if start=='zero' else p.v.SEEDS
                def hits(arm):
                    key = 'source' if arm=='source' else start+'_'+arm
                    return np.stack([[scores[s,k,h,key] == y for k in kinds] for s in seeds]).astype(float)
                source = hits('source')
                for arm in ('f','q80','scd80','d','off','d_0'):
                    pred = hits(arm)
                    pairs.append(dict(head=h,group=group,start=start,arm=arm,n=source.size,
                        source_hits=int(source.sum()),hits=int(pred.sum()),fixes=int((pred*(1-source)).sum()),
                        losses=int((source*(1-pred)).sum()),**interval(100*(pred-source).mean((0,1)),draws)))
                effects[start] = 100*(hits('q80')-hits('f')).mean((0,1))
            changes.append(dict(group=group,metric=h+'_pp',**interval(effects['zero']-effects['random'],draws)))

        def get(arm):
            return scores[0,'rotation',h,'zero_'+arm]
        original = scores[0,'rotation',h,'source']
        wrong = (original==y) & (get('d')!=y)
        steps = ('state80','pre80','post80','pre50','post50','d_20','d_10','d_0','d')
        for j in np.flatnonzero(wrong):
            names = [a for a in steps if get(a)[j]!=y[j]]
            pillow = [a for a in steps if get(a)[j]==11]
            last_correct = max((i for i,a in enumerate(steps) if get(a)[j]==y[j]), default=-1)
            failures.append(dict(head=h,id=p.IDS[j],label=y[j],first_error=names[0],
                                 wrong_since=steps[last_correct+1],last_class=get('d')[j],
                                 first_pred11=pillow[0] if pillow else '',off_correct=int(get('off')[j]==y[j]),
                                 **{a:int(get(a)[j]) for a in steps}))

    angle = {}
    for start in p.STARTS:
        rot = np.stack([angles[s,'rotation',start] for s in ((0,) if start=='zero' else p.v.SEEDS)])
        error = p.degrees(target[None,:,None].swapaxes(-1,-2) @ rot)
        angle[start] = (error[:,:,1]-error[:,:,0]).mean(0)
    changes.append(dict(group='rotation',metric='degrees',**interval(angle['zero']-angle['random'],draws)))
    tables={'device_drift':drift,'source_deltas':pairs,'interaction':changes,'first_error':failures}
    return {k+'.csv':p.g.csv_bytes(v).replace(b'\r\n',b'\n') for k,v in tables.items() if v}
