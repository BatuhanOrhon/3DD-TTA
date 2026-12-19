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
    totals = {}
    methods = ('source','d','off','zero_d','zero_off')
    for seed,kind,take,name in p.schedule():
        with np.load(io.BytesIO(p.g.checked(read,name)), allow_pickle=False) as row:
            before = old[name]
            diff, flips = p.compare_reference(row,before)
            rec = blocks[name]
            if diff.tolist()!=rec['changed_predictions'] or flips.tolist()!=rec['changed_acceptance']:
                raise ValueError('Invalid cross-device comparison')
            current, _ = p.controls(row)
            for h,head in enumerate(p.v.HEADS):
                for j,method in enumerate(methods[:current.shape[1]]):
                    a,b = before['pred'][h,j],current[h,j]
                    left,right = a==y[take],b==y[take]
                    t = totals.setdefault((head,method,kind,seed),np.zeros(6,dtype=int))
                    t += [len(a),left.sum(),right.sum(),(a!=b).sum(),(~left & right).sum(),(left & ~right).sum()]
            for h,arm,j in diff:
                a,b = int(before['pred'][h,arm,j]), int(current[h,arm,j])
                label = int(y[take][j])
                drift.append(dict(block=name,seed=seed,kind=kind,head=p.v.HEADS[h],id=p.IDS[take][j],
                    method=methods[arm],label=label,l4=a,a100=b,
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
    devices = []
    for (h,method,kind,seed),(n,l4,a100,changed,gain,loss) in sorted(totals.items()):
        if n!=120 or a100-l4!=gain-loss:
            raise ValueError('Invalid device totals')
        devices.append(dict(head=h,method=method,kind=kind,seed=seed,n=n,l4=l4,a100=a100,
                            changed=changed,gains=gain,losses=loss,pp=100*(a100-l4)/n))
    tables={'device_accuracy':devices,'device_drift':drift,'source_deltas':pairs,'interaction':changes,'first_error':failures}
    return {k+'.csv':p.g.csv_bytes(v).replace(b'\r\n',b'\n') for k,v in tables.items() if v}


def stability(current, previous):
    """Compare top-two PM gaps in the L4 and A100 archives, keeping source scores separate."""
    from .verify_matched import common_views
    rows, samples = [], []
    for seed,kind,take,name in p.schedule():
        with np.load(io.BytesIO(p.g.checked(previous,name)), allow_pickle=False) as a, \
                np.load(io.BytesIO(p.g.checked(current,name)), allow_pickle=False) as b:
            for k in ('ids','seed','condition','raw_sha','labels'):
                np.testing.assert_array_equal(a[k],b[k])
            select = [0]+[p.views(seed).index(s+'_'+arm+'_'+str(t))
                          for s in p.starts(seed) for arm in ('d','off') for t in p.LATE]
            x = a['logits'][:,common_views(p.v,seed)]
            y = b['logits'][:,select]
        for i in range(0,x.shape[1],3):
            group = slice(max(i-2,0),i+1)
            left,right = x[:,group],y[:,group]
            u,v = [p.g.probabilities(z).mean(1) for z in (left,right)]
            def gap(prob):
                return np.diff(np.sort(prob,axis=-1)[:,:,-2:],axis=-1).squeeze(-1)
            samples.append(np.stack([np.full(u.shape[:-1],i==0),u.argmax(-1)!=v.argmax(-1),
                gap(u),gap(v),np.abs(u-v).sum(-1)/2,np.max(np.abs(left-right),axis=(1,3))],axis=-1))
    values = np.concatenate(samples,axis=1)
    for name,a in [*zip(p.v.HEADS,values),('all',values.reshape(-1,6))]:
        for kind,index in [('source',a[:,0]==1),('adapted',a[:,0]==0),('changed',a[:,1]==1)]:
            subset = a[index]
            if len(subset):
                rows.append(dict(head=name,group=kind,n=len(subset),changed=int(subset[:,1].sum()),
                    median_gap_l4=np.median(subset[:,2]),median_gap_a100=np.median(subset[:,3]),
                    max_gap_l4=subset[:,2].max(),median_tv=np.median(subset[:,4]),
                    max_tv=subset[:,4].max(),max_abs_logit=subset[:,5].max()))
    return p.g.csv_bytes(rows).replace(b'\r\n',b'\n')


def stage_drift(current, previous, audit, selected):
    """Keep intermediate argmax changes separate from the final PM comparisons."""
    stages = ('source', 'pre80', 'post80', 'd_20', 'd_10', 'd_0')
    pairs, repeated = [], []
    for seed,kind,take,name in p.schedule():
        ix = [p.v.views(seed).index(k) for k in stages]
        iy = [p.views(seed).index(k if k=='source' else 'random_'+k) for k in stages]
        with np.load(io.BytesIO(p.g.checked(previous,name)),allow_pickle=False) as a, \
                np.load(io.BytesIO(p.g.checked(current,name)),allow_pickle=False) as b:
            np.testing.assert_array_equal(a['ids'],b['ids'])
            x, y = a['logits'][:,ix], b['logits'][:,iy]
            pairs.append((x,y))
        if name in selected:
            with np.load(io.BytesIO(p.g.checked(audit,'ref_'+name)),allow_pickle=False) as ref:
                np.testing.assert_array_equal(ref['ids'],p.IDS[take])
                repeated.append((ref['pilot_logits'][:,ix],y))
    rows = []
    for label,blocks in [('l4_to_a100',pairs),('a100_to_a100',repeated)]:
        x,y = [np.concatenate(items,axis=2) for items in zip(*blocks)]
        for j,step in enumerate(stages):
            a,b = x[:,j],y[:,j]
            rows.append(dict(pair=label,stage=step,n=a.size//15,
                different_vectors=(a!=b).any(-1).sum(),different_classes=(a.argmax(-1)!=b.argmax(-1)).sum(),
                max_abs_logit=np.abs(a-b).max()))
    return p.g.csv_bytes(rows).replace(b'\r\n',b'\n')
