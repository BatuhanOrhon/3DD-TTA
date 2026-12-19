"""Paired measures on fixed training rows. Report the earlier L4 runs separately."""
import numpy as np

from knowledge.evidence.scan_development_20261219 import compare
from knowledge.evidence.scan_guard_20261220 import guard as a


def groups(cohort):
    kinds = a.KINDS[cohort]
    out = {k:(k,) for k in kinds}
    out['noise4'] = a.v.NOISE
    if cohort=='pilot':
        out['other11'] = tuple(k for k in kinds if k!='original' and k not in a.v.NOISE)
    out['all15' if cohort=='pilot' else 'all5'] = tuple(k for k in kinds if k!='original')
    return out


def effects(source,zero,limit,draws):
    if not (source.shape==zero.shape==limit.shape and source.ndim==2 and source.shape[1]==draws.shape[1]):
        raise ValueError('Mismatched training rows')
    delta = limit.astype(float)-zero
    lo,hi = np.quantile(100*delta.mean(0)[draws].mean(1),[.025,.975])
    return dict(n=zero.size,source=source.sum(),zero=zero.sum(),limit=limit.sum(),
                zero_fixes=(~source & zero).sum(),zero_losses=(source & ~zero).sum(),
                limit_fixes=(~source & limit).sum(),limit_losses=(source & ~limit).sum(),
                restored=(source & ~zero & limit).sum(),new_losses=(source & zero & ~limit).sum(),
                extra_fixes=(~source & ~zero & limit).sum(),forgone_fixes=(~source & zero & ~limit).sum(),
                pp=100*delta.mean(),lo=lo,hi=hi)


def paired(result,data):
    _,scores,metrics,poses,_ = result
    tables = {'paired':[],'geometry':[],'rotation':[]}
    for cohort,kinds in a.KINDS.items():
        y = data[cohort][0]
        draws = np.random.default_rng(20261220).integers(len(y),size=(10000,len(y)))
        for k in kinds:
            valid,clipped,n,r,before,after = metrics[cohort,k].T
            z,l = poses[cohort,k].T
            tables['geometry'].append(dict(cohort=cohort,kind=k,n=len(y),valid_points_mean=valid.mean(),
                clipped_fraction=(clipped/n).mean(),mean_radius=r.mean(),before_rms=before.mean(),
                limited_rms=after.mean(),zero_pose=z.sum(),limit_pose=l.sum(),pose_flips=(z!=l).sum()))
        for head in a.v.HEADS:
            for group,names in groups(cohort).items():
                def correct(arm):
                    return np.stack([scores[cohort,k,head,arm]==y for k in names])
                source,zero,limit = map(correct,('source','zero','limit'))
                row = effects(source,zero,limit,draws)
                for stage in ('pre80','post80','limited80'):
                    early = correct(stage)
                    final = limit if stage=='limited80' else zero
                    row[stage+'_losses'] = (source & ~early).sum()
                    row[stage+'_fixes'] = (~source & early).sum()
                    row[stage+'_still_lost'] = (source & ~early & ~final).sum()
                tables['paired'].append(dict(cohort=cohort,head=head,group=group,**row))
            for j,idx in enumerate(a.IDS[cohort]):
                tables['rotation'].append(dict(cohort=cohort,head=head,id=idx,label=y[j],
                    **{arm:scores[cohort,'rotation',head,arm][j] for arm in (*a.VIEWS,'zero','limit')}))
    return {key+'.csv':a.g.csv_bytes(rows).replace(b'\r\n',b'\n') for key,rows in tables.items()}


def historical(root):
    """Same input rows, archived L4 only. Never pool with the A100 intervention."""
    prior = compare.load(root,'pilot')
    compare.extend(prior,compare.load(root,'completion'),'completion')
    cfg,old = prior
    if (cfg['ids']!=a.IDS['pilot'].tolist() or cfg['states']!=a.p.REF['state_sha256']
            or cfg['policy']!=a.v.POLICY or cfg['seeds']!=list(a.v.SEEDS)
            or cfg['labels_sha']!=a.v.metadata('pilot')['payloads']['labels.npy']):
        raise ValueError('Different L4 panel')
    rows = []
    for h in a.v.HEADS:
        for group,names in groups('pilot').items():
            for method in ('source','d','half','zero','cf30'):
                seeds = (0,) if method in ('zero','source') else a.v.SEEDS
                hits = np.array([[old[k,h,method,s] for k in names] for s in seeds])
                by_seed = hits.mean((1,2))
                rows.append(dict(device='L4',head=h,group=group,arm=method,objects=len(a.IDS['pilot']),
                                 n=hits.size,hits=hits.sum(),accuracy=hits.mean(),
                                 seed_sd=by_seed.std(ddof=1) if len(seeds)>1 else '',
                                 **{'acc'+str(j):v for j,v in enumerate([*by_seed]+['']*(3-len(seeds)))}))
    return a.g.csv_bytes(rows).replace(b'\r\n',b'\n')
