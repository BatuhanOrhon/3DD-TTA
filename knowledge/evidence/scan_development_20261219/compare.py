"""Offline paired Scan comparisons, with the primary, resampled and deformation rows kept separate."""
from pathlib import Path
import argparse
import io
import json
import os
import runpy
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.scan_development_20261219 import pilot as v


ROOT = Path(__file__).parent
FIXED = {'source','zero','both'}
EXTRA = ('distortion','distortion_rbf','distortion_rbf_inv','occlusion','lidar')


def load(root, name):
    folder = ROOT if name=='pilot' else ROOT/name
    receipt = json.loads((folder/'receipt.json').read_bytes())
    path = root/receipt['local']
    if path.stat().st_size!=receipt['bytes'] or v.g.report.file_sha(path)!=receipt['sha256']:
        raise ValueError('Wrong archive for '+name)
    # Run the existing reader in an isolated namespace with its own manifest and seed list.
    previous = os.environ.get('SCAN_DEV_PANEL')
    os.environ['SCAN_DEV_PANEL'] = 'pilot' if name=='interaction' else name
    try:
        module = runpy.run_path(str(ROOT/'pilot.py'))
    finally:
        if previous is None:
            del os.environ['SCAN_DEV_PANEL']
        else:
            os.environ['SCAN_DEV_PANEL'] = previous
    with ZipFile(path) as z:
        if z.testzip() is not None or len(z.namelist())!=receipt['entries']:
            raise ValueError('Archive CRC or length')
        cfg, panel = module['read_panel'](z.read,joint_reference=receipt.get('reference'))
        if (cfg['run_id']!=receipt['run_id'] or cfg['package']!=receipt['package']
                or cfg['states']!=receipt['state_sha256'] or cfg['data']!=receipt['data']):
            raise ValueError('Receipt mismatch')
        with ZipFile(io.BytesIO(z.read('proof/pilot.zip'))) as inputs:
            labels = inputs.read('labels.npy')
            if v.g.sha(labels)!=module['META']['payloads']['labels.npy']:
                raise ValueError('Label mismatch')
        cfg['labels_sha'] = v.g.sha(labels)
    return cfg,panel


def extend(base, addition, name):
    cfg, scores = base
    other, extra = addition
    same = ['states','policy','ids','heads','batch','geometry_batch','labels_sha','retained_displacement']
    if name!='completion':
        same.append('data')
    if any(cfg[key]!=other[key] for key in same):
        raise ValueError('Unmatched '+name)
    if name!='interaction' and cfg['cf']!=other['cf']:
        raise ValueError('Changed reference')
    for (kind,head,arm,seed),correct in extra.items():
        if name=='interaction':
            arm = 'both' if arm=='joint' else arm
            if arm=='source':
                if not np.array_equal(scores[kind,head,arm,seed],correct):
                    raise ValueError('Changed original predictions')
                continue
        if name=='completion' and kind not in EXTRA:
            kind += '_alt'
        key = (kind,head,arm,seed)
        if key in scores:
            raise ValueError('Duplicate score '+str(key))
        scores[key] = correct


def contrasts(scores, kinds, head, draws, joint, keep=None):
    def values(arm):
        seeds = (0,) if arm in FIXED else (0,1,2)
        a = np.stack([[scores[k,head,arm,s] for k in kinds] for s in seeds])
        if arm=='source' and any(not np.array_equal(a[0,j],scores[k,head,arm,s])
                                 for s in (1,2) for j,k in enumerate(kinds)):
            raise ValueError('Source decisions vary across seeds')
        return a if keep is None else a[:,:,keep]

    methods = ['source','d','half','zero','cf30'] + (['both'] if joint else [])
    data = {arm:values(arm) for arm in methods}
    for arm in methods:
        refs = ['source']
        if arm in ('zero','half','both'):
            refs += ['d','cf30']
        if arm=='both':
            refs.append('zero')
        for ref in refs:
            a,b = np.broadcast_arrays(data[arm],data[ref])
            diff = a.astype(float)-b
            pp = diff.mean((0,1))*100
            lo,hi = np.quantile(pp[draws].mean(1),[.025,.975])
            delta = diff.mean((1,2))*100
            yield dict(arm=arm,reference=ref,objects=a.shape[2],paired=a.size,accuracy=a.mean(),
                       reference_accuracy=b.mean(),fixes=int((diff>0).sum()),losses=int((diff<0).sum()),
                       pp=pp.mean(),lo=lo,hi=hi,seed_sd=delta.std(ddof=1) if len(delta)>1 else '',
                       **{'pp'+str(s):delta[s] if len(delta)>1 else '' for s in range(3)})


def clean_pool(panels):
    ids = [i for cfg,_ in panels for i in cfg['ids']]
    if len(ids)!=240 or len(set(ids))!=240:
        raise ValueError('Expected 240 distinct clean training rows')
    cfg = panels[0][0]
    for other,_ in panels[1:]:
        if any(cfg[k]!=other[k] for k in ('states','policy','batch','heads','cf','retained_displacement')):
            raise ValueError('Clean configurations differ')
    return {key:np.concatenate([scores[key] for _,scores in panels])
            for key in panels[0][1] if key[0]=='original'}


def clean_stages(scores):
    """Count distinct source hits lost at least once and isolate changes when adding pose."""
    rows = []
    for h in v.HEADS:
        for arm in ('pre80','post80','half80','off','d','half','cf30','zero_off','zero'):
            seeds = (0,) if arm.startswith('zero') else (0,1,2)
            def losses(name):
                return np.stack([scores['original',h,'source',s] & ~scores['original',h,name,s] for s in seeds])
            lost = losses(arm)
            row = dict(head=h,arm=arm,decisions=lost.size,losses=lost.sum(),
                       ever_lost=lost.any(0).sum(),always_lost=lost.all(0).sum(),pose_fixes='',pose_losses='')
            if arm in ('d','zero'):
                off = losses('off' if arm=='d' else 'zero_off')
                row.update(pose_fixes=(off & ~lost).sum(),pose_losses=(lost & ~off).sum())
            rows.append(row)
    return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')


def orientation(root):
    """Check actual class decisions against the archived pilot, then count pose changes."""
    cfg,_ = load(root,'pilot')
    other,_ = load(root,'orientation')
    if any(cfg[k]!=other[k] for k in ('ids','data','states','policy','heads','batch','geometry_batch','seeds')):
        raise ValueError('Unmatched pose rerun')
    paths = [root/json.loads((p/'receipt.json').read_bytes())['local'] for p in (ROOT,ROOT/'orientation')]
    rows = []
    with ZipFile(paths[0]) as old, ZipFile(paths[1]) as new:
        for seed,kind,_,name in v.schedule():
            if kind not in other['conditions']:
                continue
            with (np.load(io.BytesIO(old.read(name)),allow_pickle=False) as a,
                  np.load(io.BytesIO(new.read(name)),allow_pickle=False) as b):
                for k in ('ids','labels','raw_sha','seed','condition'):
                    np.testing.assert_array_equal(a[k],b[k])
                angles = b['angles']
                names = other['views'][seed]
                scores = b['logits']
                def classify(arm):
                    if arm=='source':
                        return scores[:,0].argmax(-1)
                    i = names.index(arm+'_20')
                    return np.stack([v.g.probabilities(x[i:i+3]).mean(0).argmax(-1) for x in scores])
                prev = [v.decision(x,seed) for x in a['logits']]
                np.testing.assert_array_equal(classify('source'),[p['source'] for p in prev])
                for j,base in enumerate(['d'] if seed else ['d','zero']):
                    decision = classify(base)
                    np.testing.assert_array_equal(decision,[p[base] for p in prev])
                    d,f,wide = angles[:,3*j:3*j+3].T
                    np.testing.assert_array_equal(d>0,a['accepted'][:,2*j])
                    np.testing.assert_array_equal(wide[d>0],d[d>0])
                    more = (wide>0)&(d==0)
                    np.testing.assert_allclose(wide[more],30.,atol=.001)
                    arms = ['f','gate60'] if j==0 else ['zero_f','zero_gate60']
                    for arm,theta in zip([base,*arms],[d,f,wide]):
                        stay = ~more if arm==arms[1] else (d==0)&(theta==0)
                        np.testing.assert_array_equal(decision[:,stay],classify(arm)[:,stay])
                        rows.append(dict(group=kind,seed=seed,arm=arm,objects=len(theta),
                            accepted=int((theta>0).sum()),added=int(((theta>0)&(d==0)).sum()),
                            dropped=int(((theta==0)&(d>0)).sum()),degrees_sum=theta.sum(),
                            degrees_max=theta.max()))
    if len(rows)!=72:
        raise ValueError('Missing pose blocks')
    return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')


def report(root, cohort):
    if cohort=='orientation':
        return orientation(root)
    if cohort in ('deformation','clean','clean_stages'):
        base = load(root,'deformation')
        extend(base,load(root,'deformation_more'),'deformation_more')
        if cohort in ('clean','clean_stages'):
            scores = clean_pool([load(root,'pilot'),load(root,'repeat'),base])
            if cohort=='clean_stages':
                return clean_stages(scores)
            draws = np.random.default_rng(20261219).integers(240,size=(10000,240))
            rows = [dict(cohort=cohort,head=h,group='original',**row)
                    for h in v.HEADS for row in contrasts(scores,['original'],h,draws,False)]
            return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')
        kinds = list(EXTRA[:3])
    elif cohort=='matched':
        base = load(root,'pilot')
        extend(base,load(root,'interaction'),'interaction')
        extend(base,load(root,'completion'),'completion')
        kinds = base[0]['conditions'][1:]+list(EXTRA)
        if len(set(kinds))!=15:
            raise ValueError('Need fifteen distinct corruptions')
    else:
        raise ValueError('Unknown comparison')
    cfg,scores = base
    groups = {k:[k] for k in ['original',*kinds]}
    groups['deformations'] = EXTRA[:3]
    if cohort=='matched':
        groups.update(all15=kinds,noise=v.NOISE,other11=[k for k in kinds if k not in v.NOISE],
                      **{k+'_alt':[k+'_alt'] for k in ('original','cutout','density')})
        groups.update(occlusion_excl1606=['occlusion'],lidar_excl1606=['lidar'])
    rows = []
    for head in v.HEADS:
        for group,conditions in groups.items():
            ids = np.asarray(cfg['ids'])
            keep = ids!=1606 if group.endswith('_excl1606') else np.ones(len(ids),bool)
            n = int(keep.sum())
            if n!=(59 if group.endswith('_excl1606') else 60):
                raise ValueError('Unexpected sensitivity row')
            draws = np.random.default_rng(20261219).integers(n,size=(10000,n))
            for row in contrasts(scores,conditions,head,draws,cohort=='matched',keep):
                rows.append(dict(cohort=cohort,head=head,group=group,**row))
    return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=['matched','deformation','clean','clean_stages','orientation'])
    parser.add_argument('output',type=Path)
    parser.add_argument('--root',type=Path,default=Path('.'))
    args = parser.parse_args()
    result = report(args.root,args.cohort)
    with args.output.open('xb') as f:
        f.write(result)
