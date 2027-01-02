"""Rank row-level injected corruption with a frozen prior. TRAIN only, no classifier calls."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from cloudfixer_diffusion import _trimmed_matches
from knowledge.evidence.cf9_components_20261223.geometry import gradient
from knowledge.evidence.xyz_joint_classify_20261226.worker import inputs, x, digest
from scripts import prepare_scan_development as dev
from scripts.drn_kaggle_20270101.reader import blind

ROOT = Path(__file__).resolve().parents[3]
IDS = {k:v[:8] for k,v in json.loads((ROOT/'knowledge/evidence/xyz_direction_20261227/ids.json').read_text()).items()}
IDS['shapenet'] = [10925,16318,3250,29690,6460,14739,30446,40770]
SHAPE = '2b09d093e59042a7dc513df094cf368d9a762a6fcb29a4700c1b90530c95a734'
KINDS = ('impulse','background','uniform','gaussian')


def panels(folder, shape):
    assert digest(shape) == SHAPE
    for ds, uids in IDS.items():
        archive = np.load(shape,allow_pickle=False) if ds=='shapenet' else inputs(folder,ds,False)[0]
        with archive as data:
            take = [list(data['ids']).index(i) for i in uids]
            assert len(set(take)) == 8
            yield ds, uids, {k:data[k][take] for k in ('original', *KINDS)}


def target(uid, kind, clean, raw):
    """Only for evaluation. Redraw from the pinned generator and verify the entire input."""
    n = len(clean)
    fn = dev.functions()[kind]
    fn.__globals__['ORIG_NUM'] = n
    seed = [dev.SEED, uid, dev.KINDS.index(kind)]
    np.random.seed(seed)
    np.testing.assert_array_equal(fn(clean.copy(),5), raw)
    rng = np.random.RandomState(seed)
    positive = np.zeros(len(raw),dtype=bool)
    if kind == 'background':
        positive[n:] = True
        assert positive.sum() == n//20
    elif kind == 'impulse':
        positive[rng.choice(n,n//10,replace=False)] = True
    else:
        assert kind in ('uniform','gaussian')
        e = (rng.uniform(-.05,.05,clean.shape) if kind=='uniform' else rng.normal(size=clean.shape)*.03)
        positive[np.argsort(np.linalg.norm(e,axis=1))[int(.95*n):]] = True
    return positive


def score(d, hit):
    assert d.shape == hit.shape and np.isfinite(d).all()
    n,p = len(d), int(hit.sum())
    assert 0 < p < n and hit.dtype == bool
    auc = (rankdata(d)[hit].sum()-p*(p+1)/2)/(p*(n-p))
    k = n-int(.95*n)
    edge = np.partition(d,n-k)[n-k]
    higher, tied = d>edge, d==edge
    prec = (hit[higher].sum()+(k-higher.sum())*hit[tied].mean())/k
    assert 0 <= auc <= 1 and 0 <= prec <= 1
    return auc,prec


@torch.no_grad()
def signals(raw, prior, ops):
    y, _, _ = blind(raw,ops,'cpu',unique=False)
    assert y.shape == (1,len(raw),3)
    mask = torch.ones_like(y[:,:,0],dtype=torch.bool)
    node = torch.ones_like(y[:,:,:1])
    result = {}
    result['L'] = cKDTree(y[0].numpy()).query(y[0].numpy(),2)[0][:,1]**2
    for t in (60,52):
        time = y.new_full((1,1),t/500.)
        gamma = prior.gamma(time)
        a = prior.alpha(gamma,target_tensor=y)
        s = prior.sigma(gamma,target_tensor=y)
        z = a*y if t==60 else a*corrected + s*eps
        eps = prior.phi(z,time,node)
        q = (z-s*eps)/a
        f,r,kf,kr,d,e = _trimmed_matches(q, y, mask, .95)
        assert kf.sum() == kr.sum() == int(.95*len(raw))
        result[f'F{t}'] = d[0].numpy()
        result[f'R{t}'] = e[0].numpy()
        result[f'D{t}'] = (q-y).square().sum(-1)[0].numpy()
        if t==60:
            corrected = gradient(q,y,f,r,kf,kr,.1)
    return result


def main(folder,shape,out):
    assert __debug__ and torch.get_num_threads()==1
    for d,expected in (([1,1,1,1],(.5,.5)),([1,2,3,4],(1,1)),([4,3,2,1],(0,0))):
        assert score(np.array(d),np.array([False,False,True,True])) == expected
    prior, reader = x.load(folder,'cpu')[:2]
    with out.open('x') as sink:
        w = csv.writer(sink,lineterminator='\n')
        w.writerow(['domain','uid','kind','n','positive','signal','auc','precision'])
        count = 0
        for ds,uids,data in panels(folder,shape):
            for kind in KINDS:
                for uid,raw,clean in zip(uids,data[kind],data['original']):
                    values = signals(raw,prior,reader.__globals__)
                    hit = target(uid,kind,clean,raw)
                    for key,d in values.items():
                        w.writerow([ds,uid,kind,len(raw),hit.sum(),key,*score(d,hit)])
                    count += 1
                    sink.flush()
                print(ds,kind,count,flush=True)
        assert count == 96


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
