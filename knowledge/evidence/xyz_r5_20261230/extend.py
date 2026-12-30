"""Measure final rigid residuals. Matched original geometry enters only the evaluator."""
import csv
import numpy as np
from scipy.spatial.transform import Rotation
from knowledge.evidence.xyz_pose_20261227.rotation import degrees
from .decisions import ROOT, POSE, block, csv_text, normal_patches, panel, readers, save, select, spatial, x


def propose(y,base,hybrid):
    normal,w=normal_patches(y)
    r5=base['incremental']
    rotvec=Rotation.from_matrix(r5).as_rotvec()
    angle=np.linalg.norm(rotvec)
    base['hybrid']=r5 if hybrid else base['surface']
    choices={name:(r,name,False) for name,r in base.items()}
    for factor in (1.5,2):
        turn=min(angle*factor,np.pi/6)
        trial=Rotation.from_rotvec(rotvec*(turn/angle)).as_matrix() if angle else r5
        approve=bool(select(normal,w,np.stack((r5,trial))))
        choices['scale'+str(factor)]=(trial,'incremental',turn>angle)
        choices['gate'+str(factor)]=(trial if approve else r5,'incremental',approve)
        choices['hybrid_gate'+str(factor)]=(trial if hybrid and approve else base['hybrid'],'hybrid',hybrid and approve)
    return choices


def paired_rotation(original,rotated):
    u,_,vt=np.linalg.svd(original.T@rotated)
    r=u@vt
    residual=np.linalg.norm(original@r-rotated,axis=-1).max()
    assert np.linalg.det(r)>.999999 and residual<1.e-5
    return r,residual


def evaluate():
    reader=readers()[0]
    with (ROOT/'choices.csv').open() as f:
        projected={(r['dataset'],int(r['key'])):bool(int(r['projected'])) for r in csv.DictReader(f)}
    rows,summary=[],[]
    for ds in ('modelnet','scan'):
        with panel(ds) as data:
            clean=data['original']
            for kind in ('original','rotation'):
                raw=data[kind]
                with block(POSE,ds,kind) as b:
                    for j,(uid,key) in enumerate(zip(b['ids'],b['keys'],strict=True)):
                        i,=np.flatnonzero(data['ids']==uid)
                        keep=spatial(raw[i])[0]
                        np.testing.assert_array_equal(keep,b[f'{i}_keep'])
                        def prepare(a):
                            return x.read_input(a[i][keep],0,kind,key,reader,'cpu')[0][0].numpy().astype('d')
                        y=prepare(raw)
                        base={arm:b['matrices'][j,list(b['methods']).index(arm)].astype('d')
                              for arm in ('off','cf','surface','incremental')}
                        proposals=propose(y,base,projected[ds,key])
                        truth,fit=paired_rotation(prepare(clean),y)
                        for name,(r,ref,changed) in proposals.items():
                            err=degrees(truth@r)
                            rows.append(dict(dataset=ds,kind=kind,id=uid,method=name,fit_max=fit,initial=degrees(truth),
                                        applied=degrees(r),residual=err,control=ref,delta=err-degrees(truth@base[ref]),
                                        extended=int(changed)))
                for name in proposals:
                    group=[r for r in rows if (r['dataset'],r['kind'],r['method'])==(ds,kind,name)]
                    n=len(group)
                    assert n==len(set(r['id'] for r in group))==(40 if ds=='modelnet' else 15)
                    err,delta,move=[np.array([r[k] for r in group]) for k in ('residual','delta','applied')]
                    weights=np.random.default_rng(20261227).multinomial(n,np.full(n,1/n),size=10000)/n
                    lo,hi=np.percentile(weights@delta,[2.5,97.5])
                    summary.append(dict(dataset=ds,kind=kind,method=name,n=n,applied=move.mean(),mean=err.mean(),
                                        median=np.median(err),control=group[0]['control'],extended=sum(r['extended'] for r in group),
                                        improved=(delta< -1.e-5).sum(),worse=(delta>1.e-5).sum(),delta=delta.mean(),low=lo,high=hi))
    save('extensions.csv',csv_text(rows))
    save('residuals.csv',csv_text(summary))


if __name__=='__main__':
    assert __debug__
    evaluate()
