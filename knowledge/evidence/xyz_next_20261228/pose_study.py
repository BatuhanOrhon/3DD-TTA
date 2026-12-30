"""R0–R5. One shared CF30 trace and one matched locked-shift trace. Standalone budgets include shared work."""
from hashlib import sha256
from time import monotonic
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w
from . import rotation as rot
from .cf_trace import capture

GROUPS = dict(rot.ARMS, R2=rot.ARMS['R2']+('locked_cf',))
GATES = {'surface':'pca','r1_surface':'r1','r8_surface':'r8','cf_surface':'cf'}
ANGLES = ((10,0.),(20,0.),(30,0.),(45,0.),(30,.02))


def methods(plan):
    return tuple(m for group in GROUPS.values() for m in group)


def angle_ref(x,q):
    u,_,v=np.linalg.svd(x.double().cpu().numpy().T @ q.double().cpu().numpy())
    u[:,-1]*=np.sign(np.linalg.det(u@v))
    return float(rot.rigid.degrees(u@v))


def measure_time(y,fn):
    if y.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=monotonic()
    result=fn()
    if y.is_cuda:
        torch.cuda.synchronize()
    return result,monotonic()-start,(torch.cuda.max_memory_allocated()/2**20 if y.is_cuda else 0.)


def trace_pair(cf,y,mask,idx,key,guard):
    def run(lock):
        guard()
        torch.manual_seed(key)
        fn,model=cf
        cfg=dict(w.repair.sh.CF_OPTIONS)
        if lock:
            cfg['input_lr']=0.
        with patch.object(model,'forward',wraps=model.forward) as count:
            _,trace=capture(fn,model,cfg,y,mask,idx)
        assert count.call_count==30
        return trace
    full=measure_time(y,lambda:run(False))
    locked=measure_time(y,lambda:run(True))
    parts=rot.decompose(y,full[0],locked[0])
    assert torch.equal(parts['both'].cpu(),full[0]['final'])
    assert torch.equal(parts['locked'].cpu(),locked[0]['final'])
    return full,locked,parts


@torch.no_grad()
def evaluate(prior,cf,y,mask,index,key,guard,read=None):
    full,locked,parts=trace_pair(cf,y,mask,index,key,guard)
    eye=torch.eye(3,device=y.device,dtype=y.dtype)
    logits,seconds,peak,calls,rotations,applied,cd=[],[],[],[],[],[],[]
    curves={}
    direct={}
    q=None
    for name in methods({}):
        guard()
        r3=name in parts
        base=locked if name in ('locked','locked_cf') else full
        def run():
            if r3:
                cloud=parts[name]
                matrix=eye if name in ('observation','shift') else base[0]['R'][0].to(y)
                seq=[] if matrix is eye else [matrix]
                meta=dict(rotations=seq,total_calls=0 if name=='observation' else 30)
            else:
                cloud,meta=rot.run(prior,y,mask,index,'cf' if name=='locked_cf' else name,cf_trace=base[0])
            return cloud,meta,read(cloud,r3) if read else None
        (cloud,meta,z),sec,mib=measure_time(y,run)
        if not r3:
            if q is None:
                q=meta['q52']
            if name!='incremental':
                assert torch.equal(q,meta['q52'])
            if name in ('off',*GATES.values()):
                direct[name]=cloud
            if name in GATES:
                ref=GATES[name] if meta['rotations'] else 'off'
                assert torch.equal(cloud,direct[ref])
            if name=='terminal_off':
                assert torch.equal(cloud,direct['off'])
        n=meta['total_calls']
        shared=n>=30
        seconds.append(sec+(base[1] if shared else 0.))
        peak.append(max(mib,base[2] if shared else 0.))
        calls.append(n)
        if read:
            logits.append(z)
        sequence=meta['rotations']
        if name in ('refresh','incremental'):
            curves[name]=torch.stack(sequence).cpu().numpy()
        matrix=sequence[-1] if sequence else eye
        rotations.append(matrix)
        applied.append(bool(sequence))
        cd.append(rot.rigid.chamfer(y[0]@matrix,q[0]).item())
    out=dict(seconds=seconds,peak_mib=peak,calls=calls,applied=applied,cd52=cd,
             matrices=torch.stack(rotations).cpu().numpy(),target_deg=angle_ref(y[0],q[0]),
             delta_rms=float(full[0]['delta'].square().sum(-1).mean().sqrt()),
             cf_seconds=[full[1],locked[1]],**curves)
    if read:
        draws=sha256()
        for step in range(30):
            for field in ('t','eps'):
                draws.update(full[0][f'{step:02d}/{field}'].numpy().tobytes())
        out.update(logits=np.stack(logits),draws=draws.hexdigest())
    return out,q


def recovery(prior,cf,y,mask,index,key,guard):
    values=[]
    for angle,scale in ANGLES:
        truth=rot.rigid.known_rotation(key,angle)
        original=y
        if scale:
            noise=torch.randn(y.shape,generator=torch.Generator().manual_seed(20261229+key))
            original=y+scale*noise.to(y)
        rotated=original@y.new_tensor(truth)
        report,q=evaluate(prior,cf,rotated,mask,index,key,guard)
        half=Rotation.from_rotvec(.5*Rotation.from_matrix(truth.T).as_rotvec()).as_matrix()
        losses=[float(rot.rigid.chamfer(rotated[0]@y.new_tensor(a),q[0])) for a in (np.eye(3),half,truth.T)]
        dist=rot.rigid.degrees(truth@report['matrices'].astype('d'))
        cd=[float(rot.rigid.chamfer(rotated[0]@y.new_tensor(m),y[0])) for m in report['matrices']]
        assert abs(dist[0]-angle)<1e-4
        values.append(np.column_stack([dist,cd,report['applied'],report['cd52'],
                                      np.tile(losses+[report['target_deg']],(len(dist),1))]))
    result=np.stack(values)
    assert np.isfinite(result).all()
    return result


def measure(env,cf,ds,kind,raw,key,guard,plan,context):
    keep=w.spatial(raw)[0]
    y,mask,index=w.x.read_input(raw[keep],0,kind,key,env[1],'cuda')
    def read(cloud,r3):
        if not r3:
            return w.pose.pilot.classify(env,ds,cloud)
        ops=env[2]
        frame=ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](cloud),'x',np.pi/2)
        return w.x.classify(env,ds,w.x.aligned(env,ds,frame))[0]
    result,q=evaluate(env[0],cf,y,mask,index,key,guard,read)
    result['extra']=dict(keep=keep,q52=sha256(q.cpu().numpy().tobytes()).hexdigest())
    if kind=='original':
        result['recovery']=recovery(env[0],cf,y,mask,index,key,guard)
    return result
