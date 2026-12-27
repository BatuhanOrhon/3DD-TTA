"""Development-only frame check against the paired input. Never select using a label."""
import sys
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.spatial import cKDTree
from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text

# create_corrupted_dataset.{occlusion,lidar}, row vectors: Rx(-pi/2) @ Rz(pi).
ROT=np.array([[-1.,0,0],[0,0,1],[0,1,0]])
def unit(x):
    a=x-x.mean(axis=0)
    return a/np.linalg.norm(a,axis=1).max()


def measure(root,ds):
    ref=json.loads((Path(__file__).resolve().parents[1]/'xyz_joint_20261226'/f'{ds}_receipt.json').read_text())
    archive=root/ref['archive']
    assert sha256(archive.read_bytes()).hexdigest()==ref['archive_sha256']
    with np.load(archive) as z:
        clean=z['original']
        for kind in ('original','uniform','occlusion','lidar'):
            q=z[kind]
            assert np.isfinite(q).all() and len(q)==len(clean)==120
            values=[]
            for i,points in enumerate(q):
                other=cKDTree(unit(clean[(i+1)%len(q)]))
                own=cKDTree(unit(clean[i]))
                a=unit(points)
                b=a@ROT.T
                values.append((len(np.unique(points,axis=0)),own.query(a)[0].mean(),
                               own.query(b)[0].mean(),other.query(a)[0].mean(),other.query(b)[0].mean()))
            u,d,r,wrong,wrong_r=np.array(values).T
            yield dict(dataset=ds,kind=kind,n=len(q),length=q.shape[1],min_unique=int(u.min()),
                       median_unique=np.median(u),raw_nn=round(np.median(d),6),inverse_nn=round(np.median(r),6),
                       closer_after_inverse=int((d>r).sum()),closer_than_next_raw=int((d<wrong).sum()),
                       closer_than_next_inverse=int((r<wrong_r).sum()))


if __name__=='__main__':
    assert np.allclose(ROT.T@ROT,np.eye(3)) and np.linalg.det(ROT)==1
    print(csv_text([v for ds in ('modelnet','scan') for v in measure(Path(sys.argv[1]),ds)]),end='')
