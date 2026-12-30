"""CloudFixer 30-update time distribution crossed with refreshed versus reused Gaussian noise."""
import hashlib
import inspect
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from knowledge.evidence.xyz_next_20261228.pose_study import w, measure_time

ARMS=('iid_new','constant_new','stratified_new','iid_same','constant_same','stratified_same','repeat_new')


def methods(plan):
    return ARMS


def prepare(plan,env,cf,folder,guard,device='cuda'):
    prior=env[0]
    t=torch.arange(10,60,device=device,dtype=torch.float32)[:,None]/500
    gamma=prior.gamma(t)
    ref=t[...,None]
    rho=(prior.sigma(gamma,target_tensor=ref)/prior.alpha(gamma,target_tensor=ref)).flatten().cpu().numpy()
    assert len(rho)==50 and np.all(np.diff(rho)>0)
    level=np.sqrt(np.square(rho).mean())
    fixed=10+int(np.argmin(np.abs(rho-level)))
    return dict(config=dict(fixed=fixed,rms=float(level),window=[10,59],rho=rho.tolist(),
                            noise='new draw per step or the first draw for all 30',
                            strata='permutation from 20261230 and object key, independent jitter'))


class Draws:
    """Override only the pinned function's two draw sites. Keep both RNG streams aligned."""
    def __init__(self,key,arm,fixed):
        self.mode,self.eps=arm.split('_')
        self.strata=np.random.default_rng([20261230,key]).permutation(30)
        self.fixed=fixed
        self.u,self.used,self.raw,self.noise=[],[],[],[]

    def __getattr__(self,name):
        return getattr(torch,name)

    def rand(self,*a,**kw):
        u=torch.rand(*a,**kw)
        assert u.shape==(1,1) and u.device.type=='cpu'
        if self.mode=='constant':
            v=torch.full_like(u,(self.fixed+.5-10)/50.)
        elif self.mode=='stratified':
            v=(u+int(self.strata[len(self.u)]))/30.
        else:
            assert self.mode in ('iid','repeat')
            v=u
        self.u.append(u)
        self.used.append(v)
        return v

    def randn_like(self,*a,**kw):
        g=torch.randn_like(*a,**kw)
        self.raw.append(g)
        z=self.raw[0] if self.eps=='same' else g
        self.noise.append(z)
        return z

    def summary(self):
        def digest(values):
            return hashlib.sha256(torch.stack(values).cpu().contiguous().numpy().tobytes()).hexdigest()
        assert len(self.u)==len(self.noise)==30
        idx=((.02+.1*torch.stack(self.used))*500).long().flatten().numpy()
        assert np.all((idx>=10)&(idx<=59))
        if self.mode=='constant':
            assert np.all(idx==self.fixed)
        return idx,digest(self.u),digest(self.raw),digest(self.noise)


def predict(cf,y,m,idx,key,draws):
    original=inspect.unwrap(cf[0])
    fn=FunctionType(original.__code__,dict(original.__globals__,torch=draws),
                    original.__name__,original.__defaults__,original.__closure__)
    opts=SimpleNamespace(**w.repair.sh.CF_OPTIONS)
    assert (opts.t_min,opts.t_len,opts.n_update,opts.vote,opts.diffusion_steps)==(.02,.1,30,1,500)
    torch.manual_seed(key)
    with torch.enable_grad(),patch.object(cf[1],'forward',wraps=cf[1].forward) as count:
        out=fn(opts,cf[1],y,m[...,None].float(),idx).detach()
    assert count.call_count==30 and torch.isfinite(out).all()
    return out


@torch.no_grad()
def measure(env,cf,ds,kind,raw,key,guard,plan,context):
    keep=w.spatial(raw)[0]
    y,m,idx=w.x.read_input(raw[keep],0,kind,key,env[1],'cuda')
    ops=env[2]
    stats={}
    def forward():
        out=predict(cf,y,m,idx,key,draws)
        frame=ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](out),'x',np.pi/2)
        return w.x.classify(env,ds,w.x.aligned(env,ds,frame))[0]
    for arm in ARMS:
        guard()
        draws=Draws(key,arm,context['config']['fixed'])
        logits,sec,peak=measure_time(y,forward)
        stats[arm]=(logits,sec,peak,*draws.summary())
    logits,seconds,peak,times,uniform,raw_eps,used_eps=map(np.asarray,zip(*stats.values()))
    assert len(set(uniform))==len(set(raw_eps))==1
    assert np.array_equal(times[:3],times[3:6]) and np.array_equal(times[0],times[6])
    assert len(set(used_eps[[0,1,2,6]]))==len(set(used_eps[3:6]))==1
    assert used_eps[0]==raw_eps[0]!=used_eps[3]
    return dict(logits=logits,seconds=seconds,peak_mib=peak,calls=[30]*len(ARMS),
                times=times,uniform=uniform[0],raw_eps=raw_eps[0],used_eps=used_eps,extra=dict(keep=keep))
