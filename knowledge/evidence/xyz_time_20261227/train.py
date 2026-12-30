"""Fit and freeze six binary probes on CPU, then score the fixed development rows."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import torch

from knowledge.evidence.xyz_joint_classify_20261226.report import KINDS, csv_text
from .prepare import TRAIN, AUDIT, TRAIN_KINDS, HELD_KINDS, ROOT
from .source import source, digest, x
from .selector import SEED, TIMES, NAMES, PAIRS, design, fit, scores, features, choose, model

HERE = Path(__file__).resolve().parent


def coefficients(folder):
    assert digest(folder.parent/'inputs.zip') == x.INPUT
    archive, spec = x.scan_archive(folder.parent/'inputs.zip')
    with archive:
        prior = x.author_prior(folder/'official',archive,spec,'cpu')
    assert x.source.model_hash(prior)==x.source.AUTHOR_STATES['prior']
    t = torch.tensor(TIMES)[:,None]/500
    g = prior.gamma(t)
    sched = torch.cat([prior.alpha(g,t),prior.sigma(g,t)],dim=1).numpy()
    np.testing.assert_allclose((sched**2).sum(1),1,atol=1e-6)
    return sched


def save(path, **arrays):
    with path.open('xb') as f:
        np.savez_compressed(f,**arrays)
    with np.load(path,allow_pickle=False) as f:
        assert set(f.files)==set(arrays)
        for k,v in arrays.items():
            np.testing.assert_array_equal(f[k],v)


def dev(folder, ds):
    rec = json.loads((folder/(ds+'_receipt.json')).read_bytes())
    assert digest(folder/rec['archive'])==rec['archive_sha256']
    ids = np.array(json.loads((ROOT/'xyz_direction_20261227/ids.json').read_bytes())[ds])
    with np.load(folder/rec['archive'],allow_pickle=False) as p:
        take = np.searchsorted(p['ids'],ids)
        np.testing.assert_array_equal(p['ids'][take],ids)
        raw = {k:p[k][take] for k in KINDS}
    return ids,raw


def train_domain(dest, ds, generated, target, schedule, stride):
    start = time.monotonic()
    data = design(generated,target,range(TRAIN),TRAIN_KINDS,schedule,stride,0)
    assert data.shape==(64,6,3,5,24)
    elapsed = {'train_features':time.monotonic()-start}
    fitted = []
    for name,pair in zip(NAMES,PAIRS):
        start = time.monotonic()
        result = fit(data,pair)
        elapsed['fit_'+name] = time.monotonic()-start
        net, mean, scale, loss = result
        destfile = dest/(ds+'_'+name+'.npz')
        save(destfile,mean=mean.numpy(),scale=scale.numpy(),loss=loss,pair=pair,
             **{k:v.numpy() for k,v in net.state_dict().items()})
        with np.load(destfile,allow_pickle=False) as a:
            restored = model()
            restored.load_state_dict({k:torch.from_numpy(a[k]) for k in net.state_dict()},strict=True)
            check = restored.eval().requires_grad_(False),torch.from_numpy(a['mean']),torch.from_numpy(a['scale']),None
            np.testing.assert_array_equal(scores(check,data),scores(result,data))
        fitted.append(check)
        print(ds,name,'loss',loss[0],loss[-1],flush=True)
    # The two audit partitions use new shape IDs and never enter the optimizer.
    rows = []
    start = time.monotonic()
    for split,(group,kinds) in enumerate([('seen',TRAIN_KINDS),('unseen',HELD_KINDS)],1):
        test = design(generated,target,range(TRAIN,TRAIN+AUDIT),kinds,schedule,stride,split)
        p = np.stack([scores(m,test) for m in fitted])
        assert p.shape == (3,AUDIT,len(kinds),3,5)
        save(dest/(ds+'_'+group+'.npz'),probabilities=p,kinds=kinds,ids=target['ids'][TRAIN:])
        for i,(negative,positive) in enumerate(PAIRS):
            for kind in ('all',*kinds):
                a = p[i] if kind=='all' else p[i,:,kinds.index(kind)]
                for t in ('all',*TIMES):
                    b = a if t=='all' else a[...,TIMES.index(t):TIMES.index(t)+1]
                    spec = (b[...,negative,:]<=.5).mean()
                    sens = (b[...,positive,:]>.5).mean()
                    rows.append(dict(dataset=ds,contrast=NAMES[i],group=group,kind=kind,t=t,n_objects=AUDIT,
                                     specificity=spec,sensitivity=sens,balanced_accuracy_pct=50*(spec+sens)))
    elapsed['audit'] = time.monotonic()-start
    return fitted,rows,elapsed


def evaluate(dest, folder, ds, fitted, schedule, stride):
    ids, raw = dev(folder,ds)
    pred, seconds = [], []
    for j,k in enumerate(KINDS):
        for identity,points in zip(ids,raw[k]):
            start = time.monotonic()
            f = features(points,schedule,[SEED,stride,3,int(identity)+stride*j])
            main = scores(fitted[0],f)
            choose(main)
            seconds.append(time.monotonic()-start)
            pred.append([main,*[scores(m,f) for m in fitted[1:]]])
    p = np.array(pred).reshape(len(KINDS),len(ids),len(fitted),len(TIMES))
    chosen, missing = choose(p)
    seconds = np.array(seconds).reshape(len(KINDS),len(ids))
    assert (seconds>0).all()
    # Only controls see condition groups. The selector never receives their names.
    rng = np.random.default_rng([SEED,stride,4])
    order = np.stack([rng.permutation(len(ids)) for k in KINDS])
    shuffled = chosen[np.arange(len(KINDS))[:,None],order]
    np.testing.assert_array_equal(np.sort(shuffled,axis=1),np.sort(chosen,axis=1))
    save(dest/(ds+'_policy.npz'),ids=ids,kinds=KINDS,times=TIMES,names=NAMES,probabilities=p,
         chosen=chosen,missing=missing,order=order,shuffled=shuffled,seconds=seconds)
    hist=[]
    for i,name in enumerate(NAMES):
        for group in ('all15','seen','unseen',*KINDS):
            keys = {'all15':KINDS[1:],'seen':TRAIN_KINDS,'unseen':HELD_KINDS}.get(group,[group])
            take = [KINDS.index(k) for k in keys]
            idx = chosen[take,:,i]
            counts = np.bincount(idx.ravel(),minlength=5)
            hist.append(dict(dataset=ds,selector=name,group=group,n=idx.size,
                fallback=int(missing[take,:,i].sum()),**{'t'+str(t):n for t,n in zip(TIMES,counts)}))
    print(ds,'frozen',len(ids),'query B1 ms',seconds.mean()*1e3,flush=True)
    return hist


def run(a):
    assert __debug__ and digest(a.target/'target.json')==digest(HERE/'target.json')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = datetime.now(timezone.utc)
    generated,receipt = source(a.source)
    assert receipt==json.loads((HERE/'source_receipt.json').read_bytes())
    record = json.loads((HERE/'target.json').read_bytes())
    schedule = coefficients(a.folder)
    cfg = dict(started_utc=started.isoformat(),source=receipt['sha256'],target=digest(HERE/'target.json'),
               input=x.INPUT,prior=x.source.AUTHOR_STATES['prior'],times=TIMES,alpha_sigma=schedule.tolist(),
               seed=SEED,pairs=PAIRS,names=NAMES,epochs=10,lr=.003,optimizer='Adam',batch=64,
               loss='balanced BCE',model='24-32-32-1 SiLU',threshold=.5,none=80,seconds={},
               numpy=np.__version__,torch=str(torch.__version__),scipy=scipy.__version__,
               python=sys.version,system=platform.platform(),threads=1,argv=sys.argv,
               files={p.name:digest(p) for p in HERE.glob('*.py')})
    assert record['seed']==SEED and tuple(record['train_kinds'])==TRAIN_KINDS and tuple(record['held_kinds'])==HELD_KINDS
    a.dest.mkdir()
    audit, hist = [], []
    for ds,stride in [('modelnet',9840),('scan',2309)]:
        path = a.target/(ds+'_target.npz')
        assert digest(path)==record[ds]['sha256']
        with np.load(path,allow_pickle=False) as f:
            assert f['ids'].tolist()==record[ds]['train']+record[ds]['audit']
            assert 'labels' not in f
            fitted,rows,elapsed = train_domain(a.dest,ds,generated,dict(f),schedule,stride)
        audit.extend(rows)
        cfg['seconds'][ds]=elapsed
        hist.extend(evaluate(a.dest,a.folder,ds,fitted,schedule,stride))
    (a.dest/'audit.csv').write_text(csv_text(audit))
    (a.dest/'histogram.csv').write_text(csv_text(hist))
    cfg['outputs']={p.name:digest(p) for p in sorted(a.dest.iterdir())}
    cfg['finished_utc']=datetime.now(timezone.utc).isoformat()
    (a.dest/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print('FIT_COMPLETE',a.dest,digest(a.dest/'config.json'),flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    for key in ('source','target','folder','dest'):
        ap.add_argument(key,type=Path)
    run(ap.parse_args())
