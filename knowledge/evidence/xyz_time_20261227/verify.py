"""Offline recount from raw B1 logits, paired IDs and the sealed CPU decisions."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.worker import inputs
from knowledge.evidence.xyz_pairs_20261227.verify import digest, read, score_check
from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text
from .pilot import KINDS, x
from . import worker as w


def check_pilot(root, old, dest, spec):
    receipt = read(root.with_suffix('.receipt.json'))
    plan = read(root/'plan.json')
    assert receipt['rid']==root.name==plan['rid'] and receipt['study']==plan['study']==Path(spec.__file__).parent.name
    assert digest(root.with_name(receipt['archive']))==receipt['sha256']
    assert plan['inputs']==receipt['inputs']==x.INPUT and plan['source']==receipt['source']==digest(root/'source.zip')
    assert plan['setup']==digest(root/'setup.json') and read(root/'setup.json')['status']=='passed'
    assert read(root/'exit.json')['code']==0 and read(root/'remote.json')['patch']==digest(root/'remote.patch')
    assert (root/'stdout.log').read_text().splitlines()[-1].endswith(' WORKER_COMPLETE '+root.name)
    receipt.update(coverage='training development',methods=spec.METHODS,domains={})
    data = {}
    for ds in ('modelnet','scan'):
        d = root/ds
        cfg,device = read(d/'config.json'),read(d/'environment.txt')
        assert cfg['dataset']==ds and cfg['stage']=='pilot' and cfg['run_id']==root.name
        assert cfg['source']==receipt['source'] and cfg['inputs']==x.INPUT and cfg['cutoff']==plan['cutoff']
        assert cfg['states']==x.STATES and cfg['prior']==x.source.AUTHOR_STATES['prior']
        assert cfg['study']==spec.settings() and cfg['severity']==5 and cfg['readout']=='t0'
        assert cfg['batch']==1 and cfg['steps']==getattr(spec,'UPDATES',8) and cfg['retained']==.95 and cfg['guidance']=='gradient .1 / 1.2'
        assert cfg['bootstrap_seed']==20261227 and cfg['seed']==20261226
        assert device['gpu']=='Tesla T4' and device['cuda']=='12.1' and device['boot']==receipt['boot']
        assert device['head_calibration'][0]['ok'] and ' '.join(device['argv']) in (d/'command.txt').read_text()
        assert (d/'stdout.log').read_bytes()==(root/'stdout.log').read_bytes()
        panel,_,stride = inputs(old/'unpacked',ds,False)
        with panel:
            take = spec.select(panel,stride,ds)
            ids,labels = panel['ids'][take],panel['labels'][take]
        assert cfg['ids']==ids.tolist() and cfg['stride']==stride and tuple(cfg['methods'])==spec.METHODS
        assert tuple(cfg['kinds'])==KINDS and {f.stem for f in d.glob('*.npz')}==set(KINDS)
        parts = data[ds] = {}
        log = (d/'stdout.log').read_text().splitlines()
        for k in KINDS:
            f = d/(k+'.npz')
            stamp = ' BLOCK_READY '+ds+' '+k+' '+digest(f)
            assert sum(l.endswith(stamp) for l in log)==1
            with np.load(f,allow_pickle=False) as a:
                b = parts[k] = dict(a)
            spec.validate(b,ds,k,ids,labels)
        results = spec.tables(root.name,ds,parts)
        score_check(d,results)
        for k,v in results.items():
            path = dest/(ds+'_'+k)
            if path.exists():
                assert path.read_text()==v
            else:
                with path.open('x') as f:
                    f.write(v)
        seconds,peaks,calls = [np.stack([b[key] for b in parts.values()]) for key in ('seconds','peak_mib','calls')]
        receipt['domains'][ds] = dict(blocks=len(parts),decisions=calls.size,calls=int(calls.sum()),ids=cfg['ids'],
            seed=cfg['seed'],geometry_batch=1,head_batch=1,prior=cfg['prior'],head=cfg['states'][ds],
            study=cfg['study'],calibration=device['head_calibration'],free_total_bytes=device['loaded_memory'],
            B1_mean_ms=(seconds.mean((0,1))*1000).tolist(),B1_median_ms=(np.median(seconds,axis=(0,1))*1000).tolist(),
            peak_allocated_mib=peaks.max((0,1)).tolist(),csv={k:digest(dest/(ds+'_'+k)) for k in results})
        print(ds,calls.size,'predictions',calls.sum(),'calls',np.round(seconds.mean((0,1))*1000,1),'ms')
    return data,receipt


def null_test(ds,parts,fit):
    ids = parts['original']['ids']
    n = len(ids)
    take,missing,order = w.policy(ds,ids)
    with np.load(fit/(ds+'_policy.npz'),allow_pickle=False) as f:
        for k,v in dict(ids=ids,chosen=take,missing=missing,order=order).items():
            np.testing.assert_array_equal(f[k],v)
        p = f['probabilities']
        for index in np.ndindex(p.shape[:-1]):
            t = next((j for j,v in enumerate(p[index]) if v<=.5),None)
            assert (t is None)==missing[index] and (2 if t is None else t)==take[index]
        query = f['seconds'].mean()*1e3
    logits = np.stack([b['logits'] for b in parts.values()])
    hit = (logits.argmax(-1)==parts['original']['labels'][None,:,None]).reshape(16,n,3,5)
    # Shuffle each object's complete time profile, keeping all 15 conditions together.
    perm = np.random.default_rng([20261228,n,5]).random((10000,n)).argsort(axis=1)
    rows = []
    for m,mode in enumerate(w.MODES):
        a = hit[1:,:,m]
        for i,name in enumerate(w.NAMES):
            v = take[1:,:,i]
            actual = np.take_along_axis(a,v[...,None],axis=2).sum()
            # Entry (i,j) counts the correct decisions on i using decisions from j.
            matrix = (a[:,:,None,:] & (v[:,None,:,None]==np.arange(5))).sum((0,3))
            assert matrix.trace()==actual
            draws = matrix[np.arange(n),perm].sum(1)
            low,high = np.percentile(draws*100/v.size,[2.5,97.5])
            rows.append(dict(dataset=ds,mode=mode,selector=name,n_objects=n,n_rows=v.size,correct=actual,
                accuracy_pct=actual*100/v.size,exact_null_pct=matrix.mean()*100/15,
                delta_pp=(actual-matrix.mean()*n)*100/v.size,perm_lo_pct=low,perm_hi_pct=high,
                p_one_sided=(1+(draws>=actual).sum())/(1+len(draws))))
    return rows,query


def verify(root,old,dest,prior):
    policy = read(w.POLICY)
    fit = Path(policy['file'])
    assert digest(fit)==policy['fit']
    with ZipFile(root/'source.zip') as z:
        assert z.read(str(fit))==fit.read_bytes()
    with ZipFile(fit) as z:
        assert z.testzip() is None
        for name in ('config.json','histogram.csv','audit.csv','modelnet_policy.npz','scan_policy.npz'):
            assert z.read(name)==(fit.with_suffix('')/name).read_bytes()
    assert digest(prior.with_name(prior.name+'_complete.zip'))=='a8ecc194763c115c344f4f71aed7e4893c530f3d55e9608a65cde1e787f06e5a'
    data,receipt = check_pilot(root,old,dest,w)
    null = []
    for ds,parts in data.items():
        rows,query = null_test(ds,parts,fit.with_suffix(''))
        null.extend(rows)
        current = receipt['domains'][ds]
        current['query_CPU_B1_mean_ms'] = query
        n = len(current['ids'])
        mismatches = []
        for k,b in parts.items():
            with np.load(prior/ds/(k+'.npz'),allow_pickle=False) as a:
                take = np.searchsorted(a['ids'],b['ids'])
                cols = [list(a['methods']).index(mode) for mode in w.MODES]
                for tag in ('ids','labels','keys'):
                    np.testing.assert_array_equal(a[tag][take],b[tag])
                mismatches.append(a['logits'][take][:,cols].argmax(-1)!=b['logits'][:,2::5].argmax(-1))
        current['t80_disagreements_batched_full_zero_pair'] = np.stack(mismatches).sum((0,1)).tolist()
        print(ds,'t80 agreement audit',current['t80_disagreements_batched_full_zero_pair'])
        view,_ = w.gather(ds,parts)
        names = view['original']['methods']
        hit = np.stack([b['logits'].argmax(-1)==b['labels'][:,None] for b in view.values()])[1:]
        for row in csv.DictReader((dest/(ds+'_paired.csv')).read_text().splitlines()):
            if row['group']=='all15':
                a,b = (hit[:,:,names.index(row[k])] for k in ('method','control'))
                assert int(row['gain'])==(a&~b).sum() and int(row['loss'])==(b&~a).sum()
                assert abs(float(row['diff_pp'])-(a.sum()-b.sum())*100/(15*n))<1e-8
    with (dest/'null.csv').open('x') as f:
        f.write(csv_text(null))
    receipt['null'] = digest(dest/'null.csv')
    with (dest/'receipt.json').open('x') as f:
        json.dump(receipt,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    for name in ('root','old','dest','prior'):
        ap.add_argument(name,type=Path)
    a = ap.parse_args()
    verify(a.root,a.old,a.dest,a.prior)
