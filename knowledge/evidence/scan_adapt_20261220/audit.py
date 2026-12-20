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
from knowledge.evidence.scan_voxel_20261220 import voxel
from knowledge.evidence.scan_scd_20261220 import scd
from . import experiment as e, local


def comparisons(exp):
    if exp is local:
        return [('local','uniform'),('local','zero'),('local','limit'),('uniform','zero'),
                ('limit','zero'),('local80','uniform80')]
    if exp in (priors,shared):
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
        if exp is shared and c!='repeat':
            continue
        y = data[c][0]
        resamples = np.random.default_rng(20261220).integers(len(y),size=(10000,len(y)))
        groups = shared.groups() if common else old.groups(c)
        if c=='pilot' and not common:
            groups['other14'] = tuple(k for k in groups['all15'] if k!='rotation')
        if common:
            kinds = shared.EXTRA if c=='repeat' else ()
        if exp is shared:
            kinds = shared.EXTRA
            groups = {k:v for k,v in shared.groups().items() if k in (*kinds,'extra5')}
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
            if common or exp is shared:
                continue
            for j,ident in enumerate(e.a.IDS[c]):
                rotation.append(dict(cohort=c,head=h,id=ident,label=y[j],
                         **{k:scores[c,'rotation',h,k][j] for k in (*exp.VIEWS,*exp.ARMS)}))
    return {k+'.csv':e.g.csv_bytes(v) for k,v in [('paired',rows),('geometry',geometry),('rotation',rotation)] if v}


def repeated(left,right):
    for k in ('ids','labels','keys','raw_sha'):
        np.testing.assert_array_equal(left[k],right[k])
    np.testing.assert_array_equal(left['trace'][:,:,:2],right['trace'][:,:,:2])
    keep = [j for j,v in enumerate(priors.VIEWS) if not v.startswith(('vae','lion'))]
    np.testing.assert_array_equal(left['logits'][:,keep],right['logits'][:,keep])
    info = dict(trace_differences=(left['trace']!=right['trace']).sum((0,1)).tolist(),
                accept_differences=int(np.sum(left['accepted']!=right['accepted'])),
                max_metric_changes=np.max(abs(left['metrics']-right['metrics']),axis=0).tolist(),
                exact_logits=bool(np.array_equal(left['logits'],right['logits'])))
    rows = []
    for h,a,b in zip(e.a.v.HEADS,left['logits'],right['logits']):
        x,y = e.decisions(a,priors),e.decisions(b,priors)
        for arm in (*priors.VIEWS,*priors.ARMS):
            delta = abs(a[priors.VIEWS.index(arm)]-b[priors.VIEWS.index(arm)]) if arm in priors.VIEWS else None
            rows.append(dict(head=h,arm=arm,n=len(x[arm]),changed=int(np.sum(x[arm]!=y[arm])),
                             before=int(np.sum(x[arm]==left['labels'])),after=int(np.sum(y[arm]==left['labels'])),
                             max_logit_delta=float(delta.max()) if delta is not None else ''))
    return info,rows


def diagnostics(z):
    with np.load(io.BytesIO(e.g.checked(z.read,shared.CONTROL)),allow_pickle=False) as block:
        row = dict(block)
    metrics = row['metrics'].reshape(32,4,-1)[:,:,-len(voxel.PROBES):]
    meta = {name:dict(nonzero=int(np.count_nonzero(m)),minimum=float(m.min()),maximum=float(m.max()))
            for name,m in zip(voxel.PROBES,metrics.transpose(2,0,1))}
    meta['rng_identical'] = bool((row['trace'][:,:,:,6:]==row['trace'][:,:1,:,6:]).all())
    rows = []
    for a,b in [(0,1),(2,3),(0,2)]:
        info,changes = repeated(voxel.part(row,a),voxel.part(row,b))
        tag = voxel.PASSES[a]+'_'+voxel.PASSES[b]
        meta[tag] = info
        rows.extend(dict(comparison=tag,**r) for r in changes)
    return {'diagnostics.json':(json.dumps(meta,indent=2)+'\n').encode(),'changes.csv':e.g.csv_bytes(rows)}


def joint_tables(z,parent,result,data,root,descriptive):
    source = json.loads(Path(priors.__file__).with_name('receipt.json').read_bytes())
    with archive(root,source) as base:
        original,previous = recount(base,parent,priors)
        if {k:e.g.sha(v) for k,v in original.items()}!=source['outputs']:
            raise ValueError('Prior replay changed')
        if result[0]['boot']!=previous[0]['boot'] or result[0]['states']!=previous[0]['states']:
            raise ValueError('Different runtime or models')
        with np.load(io.BytesIO(e.g.checked(base.read,shared.CONTROL)),allow_pickle=False) as old_row, \
             np.load(io.BytesIO(e.g.checked(z.read,shared.CONTROL)),allow_pickle=False) as new_row:
            if descriptive:
                info,changes = repeated(dict(old_row),dict(new_row))
                if info['exact_logits']:
                    raise ValueError('Expected the documented LION mismatch')
            else:
                for key in ('ids','labels','keys','raw_sha','trace','logits','accepted','metrics'):
                    np.testing.assert_array_equal(old_row[key],new_row[key])
    combined = [result[0]]
    for old_values,new_values in zip(previous[1:],result[1:]):
        if old_values.keys() & new_values.keys():
            raise ValueError('An observation was counted twice')
        combined.append({**old_values,**new_values})
    common = tables(combined,data,priors,common=True)
    if not descriptive:
        return common
    # The primary five-condition estimate uses only the new run. The joint table failed parity.
    return dict(tables(result,data,shared),**{
        'sensitivity.csv':common['paired.csv'],'control.csv':e.g.csv_bytes(changes),
        'control.json':(json.dumps(info,indent=2)+'\n').encode()})


def recount(z,parent,exp,root=Path('.'),descriptive=False):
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
    if exp is shared:
        files.update(joint_tables(z,parent,result,data,root,descriptive))
    elif exp in (voxel,scd):
        files.update(diagnostics(z))
    else:
        files.update(tables(result,data,exp))
    return {k:b.replace(b'\r\n',b'\n') for k,b in files.items()},result


def replay(root,exp,descriptive=False,*,folder=None):
    e.a.p.require_repeat()
    if folder is None:
        folder = Path(exp.__file__).parent
    receipt = json.loads((folder/'receipt.json').read_bytes())
    with archive(root,e.REF) as parent, archive(root,receipt) as z:
        if descriptive:
            if exp is not shared:
                raise ValueError('Only for the documented cross-run discrepancy')
            print('LION_CONTROL_MISMATCH: combined results are descriptive only')
        outputs,result = recount(z,parent,exp,root,descriptive)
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
    cli.add_argument('--descriptive',action='store_true')
    experiments = dict(adapt=local,priors=priors,shared=shared,voxel=voxel,scd=scd)
    cli.add_argument('experiment',choices=experiments)
    args = cli.parse_args()
    replay(args.root,experiments[args.experiment],args.descriptive)
