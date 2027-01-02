"""Reproduce point-level diagnosis and object-paired TRAIN contrasts. No new inference."""
import csv
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from .probe import IDS, KINDS

PRED = 'ea3454f008eebee5b6ed5a3485dfeffe8f1ee997b206c10200093d1f80834f1e'
PER = 'd8bf8aaac77ada5ed70e47fb6043541802cc76c3221ed51b77473105a9a24b28'
ALL = ('original','uniform','gaussian','impulse','upsampling','background','rotation','shear',
       'cutout','density','density_inc','distortion','distortion_rbf','distortion_rbf_inv','occlusion','lidar')
GROUPS = {'all15':range(1,16), 'nondeleting10':[1,2,3,4,5,6,7,11,12,13],
          'constant8':[1,2,3,6,7,11,12,13], 'clean':[0]}
IDX = np.random.default_rng(20270102).integers(0,8,(10000,8))


def read(path, expected=None):
    if expected:
        assert sha256(path.read_bytes()).hexdigest() == expected
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, header, rows):
    with path.open('x') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        for row in rows:
            w.writerow([round(float(v),6) if isinstance(v,(float,np.floating)) else v for v in row])


def stats(x):
    assert x.shape == (8,) and np.isfinite(x).all()
    return [x.mean(),*np.percentile(x[IDX].mean(1),[2.5,97.5])]


def archive(folder,out):
    votes, truth = {},{}
    for r in read(folder/'predictions.csv',PRED):
        if r['pre']!='raw' or r['method'] not in ('zero','n1','n1_tail'):
            continue
        ds,key = r['dataset'],r['method']
        uid,j,draw = int(r['uid']),ALL.index(r['condition']),int(r['draw'])
        d = list(IDS).index(ds)
        assert int(r['seed'])==uid+j*[9840,2309,100000][d]+2000000*d+10000000*max(draw,0)
        assert int(r['nominal'])==9 and int(r['label'])==truth.setdefault((ds,uid),int(r['label']))
        assert draw in ((-1,) if key=='zero' else (0,1,2))
        table = votes.setdefault((ds,key),np.full((8,16,1 if key=='zero' else 3),np.nan))
        index = (IDS[ds].index(uid),j,draw)
        assert np.isnan(table[index])
        table[index] = int(r['pred'])==int(r['label'])
    assert len(votes)==9 and all(np.isfinite(v).all() for v in votes.values())
    checked=0
    for row in read(folder/'per_corruption.csv',PER):
        k = row['dataset'],row['method']
        if row['pre']=='raw' and k in votes:
            assert abs(votes[k][:,ALL.index(row['condition'])].mean()-float(row['accuracy']))<1.e-9
            checked += 1
    assert checked==144
    contrasts, objects = [],[]
    for ds in IDS:
        base = votes[ds,'zero'].squeeze(2)
        for m in ('n1_tail','n1'):
            a = votes[ds,m]
            for g,k in GROUPS.items():
                u,v = a[:,k,:],base[:,k,None]
                delta = (u-v).mean((1,2))*100
                contrasts.append([ds,m,g,100*v.mean(),100*u.mean(),*stats(delta),int((u>v).sum()),int((u<v).sum())])
                objects.extend([ds,m,g,uid,float(z)] for uid,z in zip(IDS[ds],delta))
            for j,t in enumerate(ALL):
                u,v = a[:,j,:],base[:,j,None]
                contrasts.append([ds,m,t,100*v.mean(),100*u.mean(),*stats((u-v).mean(1)*100),int((u>v).sum()),int((u<v).sum())])
    write(out/'archive.csv','domain arm group zero_pct arm_pct delta_pp lo hi fixed broken',contrasts)
    write(out/'objects.csv','domain arm group uid delta_pp',objects)


def diagnostic(src,out):
    signals=['L','F60','R60','D60','F52','R52','D52']
    rows = read(src/'points.csv')
    data = {(a['domain'],a['kind'],int(a['uid']),a['signal']):a for a in rows}
    assert len(rows)==len(data)==672
    summary=[]
    for ds,uids in IDS.items():
        for kind in KINDS:
            d={}
            for signal in signals:
                z=[data[ds,kind,i,signal] for i in uids]
                values=np.array([[float(a['auc']),float(a['precision']),int(a['positive'])/int(a['n'])] for a in z])
                assert ((values>=0)&(values<=1)).all()
                d[signal]=values
                summary.append([ds,kind,signal,*stats(values[:,0]),*stats(values[:,1]),values[:,2].mean()])
            for step in ('60','52'):
                for contrast in ('F'+step,'D'+step,'L'):
                    delta=d['R'+step]-d[contrast]
                    summary.append([ds,kind,'R'+step+'-'+contrast,*stats(delta[:,0]),*stats(delta[:,1]),''])
    write(out/'ranking.csv','domain kind score auc lo_auc hi_auc precision lo_p hi_p prevalence',summary)


def intervention(src,out,initial=False):
    rows=read(src/'intervention.csv')
    arms=['R','F','D','random']
    if initial:
        baseline={(r['domain'],r['uid']):(r['zero'],r['label'],r['rot']) for r in rows}
        rows=read(src/'start_modelnet.csv')+read(src/'start_scan.csv')
        arms.append('L')
        assert all((r['zero'],r['label'],r['rot'])==baseline[r['domain'],r['uid']] for r in rows)
    keys={(r['domain'],int(r['uid']),int(r['draw']),r['arm']):r for r in rows}
    assert len(keys)==len(rows)==48*len(arms)
    table=[]
    for d,ds in enumerate(('modelnet','scan')):
        scores, votes, jumps, overlap = {},{}, {}, {}
        for arm in arms:
            arr=[keys[ds,i,j,arm] for i in IDS[ds] for j in range(3)]
            for r in arr:
                ref=keys[ds,int(r['uid']),int(r['draw']),'R']
                assert all(r[k]==ref[k] for k in ['seed','label','zero','rot','variance','innovation'])
                assert int(r['seed'])==20270102+1000000*d+int(r['uid'])
            def column(k):
                return np.array([float(a[k]) for a in arr]).reshape(8,3)
            assert np.isfinite(column('change')).all() and np.all(column('change')>0)
            votes[arm],votes['zero'] = column('vote'),column('zero')
            for a in (arm,'zero'):
                scores[a] = (votes[a]==column('label')).astype(float)
            jumps[arm]=column('change').mean()
            overlap[arm]=column('shared_R').mean()/52
        assert not np.ptp(votes['zero'],axis=1).any()
        for a,b in [(m,'zero') for m in arms]+[('R',m) for m in reversed(arms[1:])]:
            u,v=scores[a],scores[b]
            table.append([ds,a,b,100*u.mean(),100*v.mean(),*stats(100*(u-v).mean(1)),int((u>v).sum()),
                          int((u<v).sum()),int((votes[a]!=votes[b]).sum()),overlap[a],jumps[a]])
    write(out/('start_effect.csv' if initial else 'effect.csv'),'domain arm ref acc_pct ref_pct delta_pp lo hi fixed broken changes overlap_R energy',table)


if __name__=='__main__':
    assert __debug__
    src,out = map(Path,sys.argv[1:3])
    diagnostic(src,out)
    if len(sys.argv)>3:
        archive(Path(sys.argv[3]),out)
    if (src/'intervention.csv').exists():
        intervention(src,out)
    if (src/'start_modelnet.csv').exists():
        intervention(src,out,True)
