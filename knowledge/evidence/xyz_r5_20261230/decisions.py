"""Compute decisions without opening class labels or classifier outputs."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from knowledge.evidence.xyz_next_20261228 import adaptive as policy
from knowledge.evidence.xyz_next_20261228.audit import KINDS, CHECK, ROOT as OLD, STRIDE, csv_text, panel, sha, spatial
from knowledge.evidence.xyz_next_20261228.masks import readers, x
from knowledge.evidence.xyz_next_20261228.verify import PREP
from knowledge.evidence.cloudfixer_rotation_refocus_20261122.frame_check import normal_patches, select

ROOT=Path(__file__).resolve().parent
POSE='20261229T050838Z_xyz_pose5'
NOISE='20261229T070722Z_xyz_adaptive5'


def save(name,body):
    dest=ROOT/name
    if dest.exists():
        assert dest.read_bytes()==body.encode()
    else:
        with dest.open('x') as f:
            f.write(body)


def block(run,ds,kind):
    receipt=json.loads((OLD/(run+'.json')).read_bytes())
    assert receipt['status']=='complete' and receipt['panel']=='pilot' and receipt['rid']==run
    path=PREP/run/ds/(kind+'.npz')
    assert sha(path)==receipt['domains'][ds]['blocks'][kind]
    return np.load(path,allow_pickle=False)


def roughness(p):
    p=np.unique(np.asarray(p,dtype=np.float64),axis=0)
    assert len(p)>=17 and np.isfinite(p).all()
    near=p[cKDTree(p).query(p,17)[1][:,1:]]
    mean=near.mean(1)
    diff=near-mean[:,None]
    normal=np.linalg.eigh(diff.transpose(0,2,1)@diff)[1][:,:,0]
    return float(np.median(np.abs(((p-mean)*normal).sum(1)))/.67448975)


def support(y,seq):
    if len(np.unique(y,axis=0))<17:
        return 0,0,0
    normal,w=normal_patches(y)
    def test(before,after):
        return int(select(normal,w,np.stack((before,after))))
    eye=np.eye(3)
    previous=np.concatenate((eye[None],seq[:-1]))
    return (sum(test(l,r)<<i for i,(l,r) in enumerate(zip(previous,seq))),
            sum(test(eye,r)<<i for i,r in enumerate(seq)),test(eye,np.linalg.matrix_power(seq[0],8)))


def run():
    reader=readers()[0]
    rows,samples,checks=[],[],[]
    for ds in ('modelnet','scan'):
        cfg=json.loads((PREP/NOISE/ds/'config.json').read_bytes())
        assert cfg['run_id']==NOISE and cfg['extra']['seeds']==list(policy.DRAWS)
        rho=cfg['extra']['rho']
        calibration=[]
        with panel(ds) as data:
            take=np.flatnonzero(np.isin(data['ids'],CHECK[ds]['half_missing']))
            for j,kind in enumerate(KINDS):
                raw=data[kind]
                with block(POSE,ds,kind) as b:
                    np.testing.assert_array_equal(b['ids'],data['ids'][take])
                    paths=b['incremental'].astype('d')
                    assert paths.shape==(len(take),8,3,3)
                    np.testing.assert_allclose(paths[:,-1],b['matrices'][:,list(b['methods']).index('incremental')])
                    for ix,i in enumerate(take):
                        uid=int(data['ids'][i])
                        key=uid+j*STRIDE[ds]
                        keep=spatial(raw[i])[0]
                        assert b['keys'][ix]==key and np.array_equal(b[str(i)+'_keep'],keep)
                        y,m,_=x.read_input(raw[i][keep],0,kind,key,reader,'cpu')
                        adjacent,total,projection=support(y[0].numpy(),paths[ix])
                        score=roughness(y[m])
                        rows.append(dict(dataset=ds,kind=kind,id=uid,key=key,adjacent_bits=adjacent,
                             cumulative_bits=total,projected=projection,roughness=score))
                        if not j:
                            draws=[]
                            for seed in policy.DRAWS:
                                noise=np.random.default_rng([seed,key]).standard_normal(tuple(y.shape)).astype('f')
                                draws.append([roughness((y+float(s)*torch.from_numpy(noise))[m]) for s in rho])
                            calibration.append(draws)
                            for name,cloud in zip(policy.STRESS,policy.stress(y[m][None],key)):
                                checks.append(dict(dataset=ds,id=uid,kind=name,score=roughness(cloud)))
        samples.append(np.array(calibration).transpose(1,0,2))
        print(ds,len(rows),'third',np.median(samples[-1][2],axis=0),flush=True)
    knots=policy.calibration(*samples)
    for row in rows:
        row['high']=int(row['roughness']>=knots[1:].mean())
        row['half']=int(policy.amplitude(row['roughness'],knots,rho)>.25)
    assert len(rows)==880 and len(checks)==385
    save('stress.csv',csv_text(checks))
    save('choices.csv',csv_text(rows))
    save('calibration.json',json.dumps(dict(knots=knots.tolist(),rho=rho,
         third=[np.median(x[2],axis=0).tolist() for x in samples],seeds=policy.DRAWS,
         script=sha(Path(__file__)),choices=sha(ROOT/'choices.csv')),indent=2)+'\n')
    print('knots',knots)


if __name__=='__main__':
    assert __debug__
    run()
