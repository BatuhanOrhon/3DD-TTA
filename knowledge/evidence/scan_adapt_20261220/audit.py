"""Recount both A100 training panels and pair comparisons by object, never by seed."""
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from knowledge.evidence.scan_guard_20261220 import analysis as old
from knowledge.evidence.scan_pca_20261219.replay import archive
from knowledge.evidence.scan_priors_20261220 import priors
from knowledge.evidence.scan_shared_20261220 import shared
from . import experiment as e, local


def comparisons(exp):
    if exp is local:
        return [('local','uniform'),('local','zero'),('local','limit'),('uniform','zero'),
                ('limit','zero'),('local80','uniform80')]
    if exp is priors:
        return [('lion','xyz'),('lion','vae'),('vae','interp'),('interp','aligned'),
                ('lion','aligned'),('xyz','aligned'),('aligned','source'),('xyz','native')]
    raise ValueError('Unexpected protocol')


def hits(scores,labels,c,names,h,arm):
    draws = [arm+str(s) for s in priors.SEEDS] if arm in ('lion','vae','interp') else [arm]
    return np.array([[scores[c,k,h,name]==labels for k in names] for name in draws])


def effects(src,ref,candidate,resamples):
    src,ref,candidate = np.broadcast_arrays(src,ref,candidate)
    if src.ndim!=3 or src.shape[2]!=resamples.shape[1] or src.dtype!=bool:
        raise ValueError('Expected draws by conditions by fixed training rows')
    delta = candidate.astype(float)-ref
    per_seed = delta.mean((1,2))*100
    per_object = delta.mean((0,1))*100
    lo,hi = np.quantile(per_object[resamples].mean(1),[.025,.975])
    def count(mask):
        return mask.sum((1,2)).mean()
    return dict(draws=len(src),n=src[0].size,source=count(src),reference=count(ref),candidate=count(candidate),
                ref_losses=count(src&~ref),ref_fixes=count(~src&ref),
                losses=count(src&~candidate),fixes=count(~src&candidate),
                restored=count(src&~ref&candidate),new_losses=count(src&ref&~candidate),
                extra_fixes=count(~src&~ref&candidate),forgone_fixes=count(~src&ref&~candidate),
                reference_pct=100*ref.mean(),candidate_pct=100*candidate.mean(),pp=delta.mean()*100,lo=lo,hi=hi,
                **{f'draw{i}_pp':val for i,val in enumerate([*per_seed]+['']*(3-len(per_seed)))})


def tables(result,data,exp,common=False):
    cfg,scores,metrics,flags,_ = result
    rows,geometry,rotation = [],[],[]
    for c,kinds in e.a.KINDS.items():
        y = data[c][0]
        resamples = np.random.default_rng(20261220).integers(len(y),size=(10000,len(y)))
        groups = shared.groups() if common else old.groups(c)
        if c=='pilot' and not common:
            groups['other14'] = tuple(k for k in groups['all15'] if k!='rotation')
        if common:
            kinds = shared.EXTRA if c=='repeat' else ()
        for k in kinds:
            points = metrics[c,k]
            f = flags[c,k]
            info = dict(zip(exp.METRICS,points.mean(0)))
            if exp is local:
                info['max_total_gap'] = np.abs(points[:,9]-points[:,10]).max()
                info['local_vs_uniform_pose_flips'] = (f[:,2]!=f[:,3]).sum()
                # Equal sums imply that half the L1 difference is the movement redistributed.
                moved = .5*points[:,2]*points[:,11]
                info['reallocated_fraction'] = np.divide(moved,points[:,9],
                    out=np.zeros_like(moved),where=points[:,9]>0).mean()
            else:
                info['mean_points'] = info.pop('n')
            geometry.append(dict(cohort=c,kind=k,n=len(y),**info,
                                 **{name+'_accepted':f[:,i].sum() for i,name in enumerate(cfg['acceptance'])}))
        for h in e.a.v.HEADS:
            for group,names in groups.items():
                def correct(arm):
                    return hits(scores,y,c,names,h,arm)
                for method,base in comparisons(exp):
                    src = 'source' if exp is local or method=='aligned' or base=='native' else 'aligned'
                    diff = effects(correct(src),correct(base),correct(method),resamples)
                    rows.append(dict(cohort=c,head=h,group=group,method=method,versus=base,anchor=src,**diff))
            if common:
                continue
            for j,ident in enumerate(e.a.IDS[c]):
                rotation.append(dict(cohort=c,head=h,id=ident,label=y[j],
                         **{k:scores[c,'rotation',h,k][j] for k in (*exp.VIEWS,*exp.ARMS)}))
    return {k+'.csv':e.g.csv_bytes(v) for k,v in [('paired',rows),('geometry',geometry),('rotation',rotation)] if v}


def joint_tables(z,parent,result,data,root):
    source = json.loads(Path(priors.__file__).with_name('receipt.json').read_bytes())
    with archive(root,source) as base:
        original,previous = recount(base,parent,priors)
        if {k:e.g.sha(v) for k,v in original.items()}!=source['outputs']:
            raise ValueError('Prior replay changed')
        if result[0]['boot']!=previous[0]['boot'] or result[0]['states']!=previous[0]['states']:
            raise ValueError('Different runtime or models')
        with np.load(io.BytesIO(e.g.checked(base.read,shared.CONTROL)),allow_pickle=False) as old_row, \
             np.load(io.BytesIO(e.g.checked(z.read,shared.CONTROL)),allow_pickle=False) as new_row:
            for key in ('ids','labels','keys','raw_sha','trace','logits','accepted','metrics'):
                np.testing.assert_array_equal(old_row[key],new_row[key])
    combined = [result[0]]
    for old_values,new_values in zip(previous[1:],result[1:]):
        if old_values.keys() & new_values.keys():
            raise ValueError('An observation was counted twice')
        combined.append({**old_values,**new_values})
    return tables(combined,data,priors,common=True)


def recount(z,parent,exp,root=Path('.')):
    with TemporaryDirectory() as tmp:
        for cohort,name in [('repeat','pilot'),('pilot','training_pilot'),('completion','training_completion')]:
            key = 'proof/'+name+'.zip'
            raw = z.read(key)
            if raw!=parent.read(key):
                raise ValueError('Training archive changed')
            (Path(tmp)/(cohort+'.zip')).write_bytes(raw)
        data = e.a.inputs(Path(tmp),shared.EXTRA if exp is shared else ())
    result = e.recount(z.read,data,parent.read,exp)
    files = e.reports(result,data,exp)
    for f,b in files.items():
        if e.g.checked(z.read,f)!=b:
            raise ValueError('Archive report differs from scores')
    files.update(joint_tables(z,parent,result,data,root) if exp is shared else tables(result,data,exp))
    return {k:b.replace(b'\r\n',b'\n') for k,b in files.items()},result


def replay(root,exp):
    e.a.p.require_repeat()
    folder = Path(exp.__file__).parent
    receipt = json.loads((folder/'receipt.json').read_bytes())
    with archive(root,e.REF) as parent, archive(root,receipt) as z:
        outputs,result = recount(z,parent,exp,root)
        cfg = result[0]
        if (cfg['run_id']!=receipt['run_id'] or cfg['boot']!=receipt['boot'] or
                cfg['package']!=receipt['sha'] or e.g.sha(z.read('proof/science.zip'))!=receipt['sha']
                or {k:e.g.sha(b) for k,b in outputs.items()}!=receipt['outputs']):
            raise ValueError('Invalid receipt')
        for k,b in outputs.items():
            if (folder/k).read_bytes()!=b:
                raise ValueError('Different output '+k)
            print('MATCH',k)
    print('TRAINING_REPLAY_VERIFIED',exp.DIR)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('.'))
    experiments = dict(adapt=local,priors=priors,shared=shared)
    cli.add_argument('experiment',choices=experiments)
    args = cli.parse_args()
    replay(args.root,experiments[args.experiment])
