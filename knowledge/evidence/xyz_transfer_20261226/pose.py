"""Paired t50 PCA and three-probe controls. Never rerun a source or CloudFixer baseline."""
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
import torch
from scripts import shapenet_inference as sh
from knowledge.evidence.xyz_joint_classify_20261226 import inference as x, worker as old
from . import report


@torch.no_grad()
def predict(env,raw,k,key,enable,probes=False):
    from utils_mate.misc import fps
    np.random.seed(int(key))
    v,m,ix=sh.prepare(raw,k,env.ops)
    p,mask,index=[torch.as_tensor(a,device=env.device)[None] for a in (v,m,ix)]
    pose=x.OutputPose(p,mask,index,x.SURFACE_ARM)
    proposed=[]
    def observe(index_t,q,ref):
        if index_t==50:
            for arm in ('pose_pca_t50',x.SURFACE_ARM):
                proposed.append(x.OutputPose(p,mask,index,arm).update(index_t,q,ref))
    def read(candidates):
        rows=[]
        for v in candidates:
            q=env.ops.rotate_shape_tensor(unit(v[None]),'x',np.pi/2)
            aligned=unit(fps(unit(q).contiguous(),len(raw)))
            rows.append(env.head(fps(aligned.contiguous(),1024)))
        scores=torch.cat(rows)
        assert scores.shape==(len(candidates),55) and torch.isfinite(scores).all()
        return scores.cpu().numpy()
    unit=env.ops.scale_to_unit_cube_torch
    def run(callback):
        cloud,meta=sh.sample(env.prior,p,mask,torch.zeros_like(p),output_rotation=callback,**sh.POLICY)
        assert meta['denoiser_calls']==9 and meta['candidate_indices']==[20,10,0]
        return read(cloud[0] if probes else cloud[0,2:3])
    with sh.deterministic_proximal(),patch.object(x.diffusion,'proximal_chamfer',x.gradient):
        if probes:
            assert not enable
            off=run(observe)
            trial,verified=proposed
            if verified is not None:
                assert trial is not None and torch.equal(verified,trial)
            plain=off if trial is None else run(lambda t,q,ref: trial if t==50 else None)
            return np.stack([off,plain]),trial is not None,verified is not None
        scores=run(pose.update if enable else None)
    assert len(pose.updates)==int(enable)
    return scores[0],bool(enable and pose.updates[0]['reason']=='accepted')


def check_subset(moves):
    rows=moves.copy()
    rejected=np.flatnonzero(~moves)
    if len(rejected):rows[rejected[0]]=True
    return rows


def replay(parent,k,env,ids,y,raw,guard):
    rid=parent['rid']
    root=Path('/content')/('work_'+rid)/rid/'shapenet'
    src=root/(k+'.npz')
    assert old.digest(src)==parent['domains']['shapenet']['sha'][src.name]
    with np.load(src,allow_pickle=False) as saved:
        b=dict(saved)
    report.validate('shapenet',k,b,ids,y)
    t=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    on=b['logits'][:,-1]
    if parent.get('pca_check'):
        assert 'noPCA' in b and 'probes' not in b
        values=[]
        chosen=[]
        for i,key in enumerate(b['keys']):
            guard()
            pair,trial,accept=predict(env,raw[i],k,key,False,probes=True)
            assert accept==b['moved'][i]
            np.testing.assert_array_equal(pair[0,-1],b['noPCA'][i])
            np.testing.assert_array_equal(pair[int(accept),-1],on[i])
            values.append(pair)
            chosen.append(trial)
            if (i+1)%8==0 or i==0:old.show('PM',k,i+1,len(ids),sum(chosen),round(time.monotonic()-t,1))
        b.update(probes=np.stack(values),plain_move=np.asarray(chosen),seconds=time.monotonic()-t,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
        return b
    no=on.copy()
    repeat=check_subset(b['moved'])
    for j,i in enumerate(np.flatnonzero(repeat)):
        guard()
        z,move=predict(env,raw[i],k,b['keys'][i],True)
        assert move==b['moved'][i]
        np.testing.assert_array_equal(z,on[i])
        no[i],_=predict(env,raw[i],k,b['keys'][i],False)
        if not move:np.testing.assert_array_equal(no[i],z)
        if j%8==0:old.show('PCA audit',k,j+1,int(repeat.sum()))
    b.update(noPCA=no,checked=repeat,seconds=time.monotonic()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    return b
