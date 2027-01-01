"""Use targets only for evaluation, after the pose-free or blind XYZ trajectory."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from .sampler import Arm, solve
from .reader import blind
from .worker import alias, live, record, timed, w, x


def gaussian(shape, seed, device):
    return torch.randn(shape,generator=torch.Generator().manual_seed(int(seed))).to(device)


@torch.no_grad()
def fixed_head(env, ds, cloud, repeat=False):
    unit = env[2]['scale_to_unit_cube_torch']
    frame = env[2]['rotate_shape_tensor'](unit(cloud),'x',np.pi/2)
    def fps(y,n):
        ids = x.fps_indices(y.contiguous(),n).long()
        return y.gather(1,ids[...,None].expand(-1,-1,3)).contiguous()
    if repeat:
        assert cloud.size(1)==512
        pts = unit(unit(frame)).repeat(1,2,1)
    else:
        pts = fps(unit(fps(unit(frame),cloud.size(1))),1024)
    assert pts.shape == (1,1024,3)
    if ds=='shapenet':
        return env[3][ds](pts).cpu().numpy()[0]
    return x.classify(env,ds,pts)[0]


@torch.no_grad()
def half(env, ds, clean, uid, device):
    from scripts.xyz_completion_20261231.geometry import indices, normalize, median_spacing, draw_seed, DOMAINS
    _, ids, _ = indices(clean,DOMAINS.index(ds),uid)
    raw = clean[ids]
    obs,undo = normalize(raw)
    y = torch.from_numpy(obs).to(device)[None]
    m = len(obs)
    prep = (y,torch.ones(1,m,device=device,dtype=torch.bool),torch.arange(m,device=device)[None])
    pair = torch.cat((y,y),1)
    target = cKDTree(clean)
    hidden = np.delete(clean,ids,axis=0)
    spacing = median_spacing(clean)
    draws = [torch.cat((torch.zeros_like(y),gaussian(y.shape,draw_seed(ds,uid,i),device)),1) for i in range(2)]
    rows = {}
    def trial(key, initial, noise, arm):
        def run():
            cloud,meta = solve(env[0],prep,initial,noise,arm)
            return cloud,meta,fixed_head(env,ds,cloud)
        (cloud,meta,z),secs,peak = timed(run,device)
        if arm.lock:
            assert torch.equal(cloud[:,:m],y)
        out = undo(cloud[0].cpu().numpy())
        metrics = dict(H=float(cKDTree(out).query(hidden)[0].mean()/spacing),
                       C=float(target.query(out)[0].mean()/spacing))
        if len(out)>m:
            metrics['F'] = float(target.query(out[m:])[0].mean()/spacing)
        rows[key] = record(z,secs,peak,9,**metrics,**meta)
        if len(out)==512:
            z,secs,peak = timed(lambda: fixed_head(env,ds,cloud,True),device)
            rows['repeat_head'] = record(z,secs,peak,0,**metrics)
    trial('single',y,torch.zeros_like(y),Arm())
    for lock in (True,False):
        for cap in (False,True):
            key = ('locked' if lock else 'free') + ('_cap' if cap else '_all')
            arm = Arm(lock=lock,cap=cap)
            trial(key+'_zero',pair,torch.zeros_like(pair),arm)
            for d,noise in enumerate(draws):
                trial(key+'_g'+str(d),pair,noise,arm)
    return rows


@torch.no_grad()
def execute(phase,env,ds,raw,uid,seed,device):
    if phase=='half':
        return half(env,ds,raw,uid,device)
    return pilot(phase,env,ds,raw,seed,device)


def expand(y, seed, count=1024):
    # The balanced order is defined on coordinates, so the extra draws survive input reordering.
    a = y[0].cpu().numpy()
    n = max(0,count-len(a))
    order = np.lexsort(a.T[::-1])
    ids = np.resize(np.random.default_rng(seed).permutation(order),n)
    extra = y[:,torch.as_tensor(ids,device=y.device)]
    pair = torch.cat((y,extra),1)
    noise = torch.zeros_like(pair)
    noise[:,len(a):] = gaussian(extra.shape,seed,y.device)
    return pair,noise,ids


def controls(phase, seeds):
    if phase=='geometry':
        yield 'prox', Arm(prox=True), seeds[0]
        yield 'cauchy', Arm(prox=True,robust=True), seeds[0]
        for key,power in (('balanced',0.),('robust_half',.5),('robust_one',1.)):
            yield key, Arm(prox=True,robust=True,beta=.5,power=power), seeds[0]
        yield 'robust_surface', Arm(prox=True,robust=True,beta=.5,power=.5,pose=True), seeds[0]
    elif phase=='transport':
        for zcode in (5,8,10):
            for p in (1,2):
                yield f'fresh_{zcode}_{p}', Arm(zeta=zcode/10,p=p), seeds[0]
        yield 'same', Arm(zeta=.8,blend='same'), seeds[0]
        yield 'shrink', Arm(zeta=.8,blend='shrink'), seeds[0]
        yield 'full', Arm(zeta=1.,p=0), seeds[0]
        yield 'stop', Arm(zeta=.8,stop=True), seeds[0]
        yield 'fresh_surface', Arm(zeta=.8,pose=True), seeds[0]
        yield 'fresh_8_2_b', Arm(zeta=.8), seeds[1]
        yield 'same_b', Arm(zeta=.8,blend='same'), seeds[1]
        yield 'fresh_surface_b', Arm(zeta=.8,pose=True), seeds[1]
    else:
        raise ValueError(phase)


@torch.no_grad()
def pilot(phase,env,ds,raw,seed,device):
    rows = {}
    ops = env[1].__globals__
    seeds = (seed,seed+1000000)
    raw,filt,_ = timed(lambda: raw[w.spatial(raw)[0]],device)
    prep,read,_ = timed(lambda: blind(raw,ops,device,unique=False),device)
    y,mask,idx = prep
    valid = y[0,mask[0]].cpu().numpy()
    h,spacing,_ = timed(lambda: float(np.median(cKDTree(valid).query(valid,2)[0][:,1])),device)

    def trial(key, obs, start, noise, arm, draw=seed, cost=read, init=0.):
        def run():
            q,meta = solve(env[0],obs,start,noise,arm,seed=draw,h=h)
            # Preserve the archived 40-row rotation kernel and terminal output index.
            z = live.classify(env,ds,q[:,None].expand(-1,3,-1,-1))
            return q,z,meta
        (q,z,meta),elapsed,peak = timed(run,device)
        pre = filt+cost+init+(spacing if arm.robust else 0.)
        rows[key] = record(z,elapsed+pre,peak,9,prep=pre,**meta)
        return q

    if phase=='impact':
        trial('measure',prep,y,torch.zeros_like(y),Arm(pose=True,safeguard='measure'))
        for mode in ('limit','prox'):
            key = 'high_'+mode
            if rows['measure']['over12']:
                trial(key,prep,y,torch.zeros_like(y),Arm(pose=True,safeguard=mode))
            else:
                rows[key] = alias(rows,'measure')
        return rows
    for key,pose in (('base',False),('surface',True)):
        q = trial(key,prep,y,torch.zeros_like(y),Arm(pose=pose))
        if not pose:
            base = q
        elif not rows[key]['moves']:
            assert torch.equal(q,base)
    for key,arm,draw in controls(phase,seeds):
        trial(key,prep,y,torch.zeros_like(y),arm,draw)
    if phase=='transport':
        return rows
    if mask.all():
        rows['cap_only'] = alias(rows,'base')
    else:
        trial('cap_only',prep,y,torch.zeros_like(y),Arm(cap=True))
    def compact():
        data,keep,_ = blind(raw,ops,device,tol=1.e-6)
        a = data[:,keep[0]].contiguous()
        m = a.shape[1]
        return a,torch.ones(1,m,dtype=torch.bool,device=device),torch.arange(m,device=device)[None]
    obs,cost,_ = timed(compact,device)
    a = obs[0]
    n = a.size(1)
    same = n==y.size(1) and mask.all() and torch.equal(a,y)
    if same:
        rows['compact'] = alias(rows,'base')
        compact_out = base
    else:
        compact_out = trial('compact',obs,a,torch.zeros_like(a),Arm(),cost=cost)
    if n>=1024:
        for key in ('head_only','zero_all','zero_cap','local_all','local_cap','energy','shell','local_cap_b'):
            rows[key] = alias(rows,'compact')
        if same:
            rows['local_surface'] = alias(rows,'surface')
        else:
            trial('local_surface',obs,a,torch.zeros_like(a),Arm(pose=True),cost=cost)
        rows['local_surface_b'] = alias(rows,'local_surface')
        return rows
    for draw, suffix in zip(seeds,('','_b')):
        (pair,eps,ids),init,_ = timed(lambda: expand(a,draw),device)
        trial('local_cap'+suffix,obs,pair,eps,Arm(cap=True),draw,cost,init)
        trial('local_surface'+suffix,obs,pair,eps,Arm(cap=True,pose=True),draw,cost,init)
        if suffix:
            continue
        for key,cap in (('zero_all',False),('zero_cap',True)):
            trial(key,obs,pair,torch.zeros_like(pair),Arm(cap=cap),cost=cost,init=init)
        trial('local_all',obs,pair,eps,Arm(),cost=cost,init=init)
        isotropic = gaussian(pair.shape,draw+2000000,device)
        isotropic *= eps.norm()/isotropic.norm()
        trial('energy',obs,pair,isotropic,Arm(cap=True),cost=cost,init=init)
        shell = gaussian(eps[:,n:].shape,draw+3000000,device)
        shell = torch.nn.functional.normalize(shell,dim=-1)*(3**.5)
        trial('shell',obs,torch.cat((a,shell),1),eps,Arm(cap=True),cost=cost,init=init)
        def head_only():
            new = torch.cat((compact_out,compact_out[:,torch.as_tensor(ids,device=a.device)]),1)
            return live.classify(env,ds,new[:,None].expand(-1,3,-1,-1))
        z,elapsed,peak = timed(head_only,device)
        rows['head_only'] = record(z,elapsed,peak,0,reused_curve='compact')
    return rows
