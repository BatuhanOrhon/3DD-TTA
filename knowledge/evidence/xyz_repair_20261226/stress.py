"""Training only. The same fixed inputs serve every filter and camera comparison."""
from pathlib import Path
import csv
import sys
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .rules import spatial,RULE
from .tables import r
from knowledge.evidence.xyz_transfer_20261226.camera import ROT

FILTERS=('plain','gate8','radius8','sor1','sor2','sor1_gate','gate6')
TYPES=('original','s1','s2','s3','s4','s5','clusters','surface')
VIEWS=('direct','aligned','random','fixed','other')
CAM=('occlusion','lidar')
SEED=20261219


def background(x,uid,case,repeat=0):
    if case=='original':return x.copy()
    assert case in TYPES and repeat in range(3)
    severity=int(case[-1]) if case[0]=='s' and case!='surface' else 5
    n=len(x)//(45,40,35,30,20)[severity-1]
    rng=np.random.RandomState([SEED+repeat,int(uid),5])
    scale=.01*np.ptp(x,axis=0).max()
    if case=='clusters':
        centers=rng.uniform(-1,1,(3,3))
        points=centers[np.arange(n)%3]+rng.normal(0,scale,(n,3))
    elif case=='surface':
        points=x[rng.randint(0,len(x),size=n)]+rng.normal(0,scale,(n,3))
    else:points=rng.uniform(-1,1,(n,3))
    z=np.concatenate((x,points)).astype('float32')
    z-=(z.max(0)+z.min(0))/2
    z*=np.float32(2.)/(np.ptp(z,axis=0).max()+np.float32(1e-10))
    return z


def masks(x):
    keep=spatial(x)[0]
    with patch.dict(RULE,k=6):small=spatial(x)[0]
    pts,inv=np.unique(x,axis=0,return_inverse=True)
    dist=cKDTree(pts).query(pts,9)[0][:,-1]
    radius=(dist<=2*np.median(dist))[inv.reshape(-1)]
    if not keep.all():np.testing.assert_array_equal(keep,radius)
    d=cKDTree(x).query(x,9)[0][:,1:].mean(1)
    a=d.mean()
    s=d.std(ddof=1)
    one=d<=a+s
    return np.stack((np.ones(len(x),bool),keep,radius,one,d<=a+2*s,
                     keep if keep.all() else one,small))


def cameras(x,uid,k):
    assert k in CAM
    aligned=x@ROT.T.astype('float32')
    rng=np.random.default_rng([20261231,int(uid),r.KINDS.index(k)])
    rot=Rotation.random(2,random_state=rng).as_matrix().astype('float32')
    rnd=aligned@rot[0].T
    views=(x,aligned,rnd,rnd@ROT.T.astype('float32'),aligned@rot[1].T)
    mask=np.array([spatial(v)[1] for v in views],bool)
    return views,mask


def audit(dg,shape):
    from scripts import prepare_scan_development as dev
    from .geometry_check import pilot
    op=dev.functions()['background']
    stats=[]
    for ds in ('modelnet','scan','shapenet'):
        path=shape if ds=='shapenet' else dg/(ds+'_dev.zip')
        with np.load(path) as b:
            pos=pilot(b['labels'],ds)
            for case in TYPES:
                for rep in range(1 if case=='original' else 3):
                    counts=[]
                    for i in pos:
                        x=b['original'][i]
                        uid=int(b['ids'][i])
                        z=background(x,uid,case,rep)
                        if case=='s5' and rep==0:np.testing.assert_array_equal(z,b['background'][i])
                        if case in TYPES[1:6]:
                            np.random.seed([dev.SEED+rep,uid,dev.KINDS.index('background')])
                            np.testing.assert_array_equal(z,op(x,int(case[1])))
                        m=~masks(z)
                        counts.append(np.stack([m.any(1),m[:,:len(x)].sum(1),m[:,len(x):].sum(1)],axis=1))
                    for method,(active,real,noise) in zip(FILTERS,np.sum(counts,0)):
                        stats.append(dict(dataset=ds,condition=case,repeat=rep,method=method,n=len(pos),
                            active=int(active),real=len(pos)*len(x),lost=int(real),
                            injected=len(pos)*(len(z)-len(x)),removed=int(noise)))
            print('VERIFIED',ds,len(pos),file=sys.stderr)
    return r.csv_text(stats)


if __name__=='__main__':print(audit(*map(Path,sys.argv[1:])),end='')
