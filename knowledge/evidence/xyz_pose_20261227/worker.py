"""Paired B1 t50 rigid-motion ablation with an independent rotation recovery check."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_time_20261227 import pilot
from knowledge.evidence.xyz_time_20261227.pilot import KINDS, x, digest
from .rotation import ANGLES, METHODS, STEPS, chamfer, degrees, known_rotation, propose

ID_FILE = Path(__file__).resolve().parents[1]/'xyz_direction_20261227/ids.json'
NOTES = 't50 target before SCD, output rotation after SCD. Three additional known-angle controls per clean input.'
POLICY = x.source.POLICIES['proximal_pm']
CONTRASTS = {'surface':('pca','off'),'pca':('off',),'r1':('off','surface','pca'),
             'r1_surface':('r1','surface','off'),'r8':('off','surface','pca','r1'),
             'r8_surface':('r8','surface','off','r1_surface')}


def settings():
    return dict(ids=digest(ID_FILE),policy=POLICY,noise=0,pose=50,rotation_steps=list(STEPS),
                lr=.02,optimizer='Adamax',warmup=0,angles=list(ANGLES),seed_rotation=20261229)


def select(panel,stride,ds):
    ids = json.loads(ID_FILE.read_bytes())[ds]
    take = np.searchsorted(panel['ids'],ids)
    assert panel['ids'][take].tolist()==ids and len(ids)==(40 if ds=='modelnet' else 15)
    return take


def sample(prior,y,mask,callback):
    with patch.object(prior,'phi',wraps=prior.phi) as phi:
        out,meta = x.diffusion.sample(prior,y,mask,torch.zeros_like(y),output_rotation=callback,**POLICY)
        assert meta['indices']==list(range(80,-1,-10)) and meta['candidate_indices']==[20,10,0]
        assert phi.call_count==meta['denoiser_calls']==9
    return out,phi.call_count


def recovery(prior,y,mask,idx,key):
    """The extra probes measure alignment only. The solver never sees the inverse."""
    rows = []
    for angle in ANGLES:
        truth = y.new_tensor(known_rotation(key,angle))
        rotated = y@truth
        values = []
        def capture(index,q,reference):
            if index==50:
                assert reference is rotated
                for method in METHODS:
                    proposal = propose(method,rotated,mask,idx,q)
                    if proposal is None:
                        proposal = torch.eye(3,device=y.device,dtype=y.dtype)
                    # A surface metric is also meaningful for symmetric objects.
                    cd = chamfer(rotated[0]@proposal,y[0])
                    distance = degrees((truth@proposal).double().cpu().numpy())
                    values.append([distance,cd.item()])
        _,calls = sample(prior,rotated,mask,capture)
        assert len(values)==len(METHODS) and calls==9
        rows.append(values)
    return np.array(rows)


@torch.no_grad()
def predict(env,ds,raw,kind,key,guard,device='cuda'):
    prior,reader = env[:2]
    y,mask,idx = x.read_input(raw,0,kind,key,reader,device)
    logits,calls,seconds,peak,moves,rotations,targets,spent = [],[],[],[],[],[],[],[]
    identity = torch.eye(3,device=y.device,dtype=y.dtype)
    with x.source.deterministic_proximal(), patch.object(x.diffusion,'proximal_chamfer',x.gradient):
        for method in METHODS:
            def rotate(index,q,ref):
                if index!=50:
                    return None
                assert ref is y
                targets.append(q.detach().clone())
                if device=='cuda':
                    torch.cuda.synchronize()
                before = time.monotonic()
                rot = propose(method,y,mask,idx,q)
                if device=='cuda':
                    torch.cuda.synchronize()
                spent.append(time.monotonic()-before)
                moves.append(rot is not None)
                rotations.append(identity if rot is None else rot)
                return rot
            guard()
            if device=='cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            out,count = sample(prior,y,mask,rotate)
            logits.append(pilot.classify(env,ds,out))
            if device=='cuda':
                torch.cuda.synchronize()
                peak.append(torch.cuda.max_memory_allocated()/2**20)
            seconds.append(time.monotonic()-start)
            calls.append(count)
            del out
        assert len(targets)==len(METHODS) and all(torch.equal(targets[0],v) for v in targets)
        fingerprint = sha256(targets[0].cpu().numpy().tobytes()).hexdigest()
        b = dict(logits=np.stack(logits),calls=calls,seconds=seconds,peak_mib=peak,pose_seconds=spent,
                 moved=moves,rotations=torch.stack(rotations).cpu().numpy(),target_sha256=fingerprint)
        if kind=='original':
            b['recovery'] = recovery(prior,y,mask,idx,key)
    return b


def validate(b,ds,k,ids,labels):
    pilot.check(b,ds,k,ids,labels,METHODS)
    n = len(ids)
    assert sorted(labels.tolist())==list(range(n))
    assert b['target_sha256'].shape==(n,) and all(len(v)==64 for v in b['target_sha256'])
    assert len(set(b['target_sha256']))==n
    moved,r = b['moved'],b['rotations']
    assert moved.shape==(n,len(METHODS)) and not moved[:,0].any() and r.shape==(*moved.shape,3,3)
    np.testing.assert_allclose(r@r.swapaxes(-1,-2),np.broadcast_to(np.eye(3),r.shape),atol=3e-5)
    np.testing.assert_allclose(np.linalg.det(r),1,atol=3e-5)
    np.testing.assert_array_equal(r[~moved],np.broadcast_to(np.eye(3),r[~moved].shape))
    s = b['pose_seconds']
    assert s.shape==moved.shape and np.isfinite(s).all() and (s>=0).all() and (s<=b['seconds']).all()
    for j in (2,4,6):
        keep = moved[:,j]
        assert moved[keep,j-1].all()
        np.testing.assert_array_equal(r[keep,j],r[keep,j-1])
        np.testing.assert_array_equal(b['logits'][:,j],b['logits'][np.arange(n),keep.astype(int)*(j-1)])
    if k=='original':
        a = b['recovery']
        assert a.shape==(n,len(ANGLES),len(METHODS),2) and np.isfinite(a).all() and (a>=0).all()
        np.testing.assert_allclose(a[:,:,0,0],np.broadcast_to(ANGLES,(n,len(ANGLES))),atol=1e-4)
    else:
        assert 'recovery' not in b


def tables(rid,ds,parts):
    return pilot.contrasts(rid,ds,parts,CONTRASTS)


if __name__=='__main__':
    pilot.main(sys.modules[__name__])
