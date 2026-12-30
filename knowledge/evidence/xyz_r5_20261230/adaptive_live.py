"""Independent geometry-conditioned starts and a single online budget decision at t38, pose off."""
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
import torch

from knowledge.evidence.xyz_next_20261228.pose_study import w, measure_time
from knowledge.evidence.xyz_next_20261228 import sampling
from knowledge.evidence.xyz_time_20261227.pilot import classify

x=w.x
GRID=sampling.schedule(60,8)
SHORT=[60,52,45,38,22,15,0]
ARMS=('fixed60','fixed40','half60','half40','time','amount','joint','short','short_merged','adaptive','adaptive_merged')


def methods(plan):
    return ARMS


def dimensions(points):
    p=np.unique(np.asarray(points,dtype=np.float64),axis=0)
    if len(p)<17:
        return np.zeros(2)
    assert np.isfinite(p).all()
    distances,indices=cKDTree(p).query(p,17)
    values=[]
    for k in (8,16):
        patch=p[indices[:,1:k+1]]
        mean=patch.mean(1)
        centered=patch-mean[:,None]
        e,v=np.linalg.eigh(centered.transpose(0,2,1)@centered)
        weight=np.maximum(e[:,1]-e[:,0],0.)/np.maximum(e[:,2],1.e-12)
        ratio=np.abs(np.sum((p-mean)*v[:,:,0],axis=1))/distances[:,k]
        order=np.argsort(ratio)
        if weight.sum()<1.e-6:
            return np.zeros(2)
        values.append(ratio[order[np.searchsorted(weight[order].cumsum(),weight.sum()/2)]])
    return np.asarray(values)


def options(features,config):
    rho=np.asarray(config['rho'])
    if config.get('scale16'):
        assert config['calibrated']==[False,True]
        features=features[1:]
        config=dict(config,knots=config['knots'][1:],calibrated=[True])
    if not all(config['calibrated']) or min(features)<=0:
        return (60,0.,0.,False)
    est=[np.interp(v,knots,rho) for v,knots in zip(features,config['knots'])]
    if max(est)-min(est)>rho[1]/2:
        return (60,0.,0.,False)
    s=np.mean(est)
    t=40 if s<rho[1:].mean() else 60
    def amount(i):
        return .5 if .5*np.sqrt(max(0.,1-(s/rho[i])**2))>.25 else 0.
    return (t,amount(2),amount(1 if t==40 else 2),True)


def indicators(q,oldq,pairs,oldpairs,mask,gap):
    change=torch.linalg.vector_norm((q-oldq)[mask],dim=1).median()/gap
    rates=[]
    for j in (0,1):
        same=pairs[j]==oldpairs[j]
        a,b=pairs[j+2],oldpairs[j+2]
        rates.append((same&a&b).sum()/(a|b).sum().clamp(min=1))
    return torch.stack((change,torch.minimum(*rates)))


@torch.no_grad()
def online(prior,y,mask,mode,threshold=None):
    assert len(y)==1 and prior.T==500 and mode in ('probe','adaptive','adaptive_merged','short','short_merged','long')
    def coeff(i):
        t=y.new_full((1,1),i/500.)
        gamma=prior.gamma(t)
        a=prior.alpha(gamma,target_tensor=y)
        s=prior.sigma(gamma,target_tensor=y)
        return t,a,s
    node=torch.ones_like(y[...,:1])
    _,a,s=coeff(60)
    state=a*y+s*torch.zeros_like(y)
    grid=GRID
    history=[]
    tail=[]
    q0=old_rho=previous=stats=None
    i=0
    with x.source.deterministic_proximal():
        while i<len(grid):
            index=grid[i]
            t,a,s=coeff(index)
            eps=prior.phi(state,t,node)
            q=(state-s*eps)/a
            if not torch.isfinite(q).all():
                raise ValueError('Nonfinite estimate')
            if index in grid[-3:]:
                tail.append(q)
            if not index:
                break
            pairs=x.diffusion.trimmed_neighbors(q,y,mask,.95)
            if i<=3 and mode in ('adaptive','adaptive_merged','probe'):
                rho=(s/a).reshape(())
                if i>=2:
                    history.append(indicators(q,q0,pairs,previous,mask,old_rho-rho))
                q0,old_rho,previous=q,rho,pairs
                if i==3:
                    data=torch.stack(history)
                    stats=torch.stack((data[:,0].max(),data[:,1].min())).cpu().numpy()
                    assert np.isfinite(stats).all()
                    if mode=='probe':
                        return stats
                    if stats[0]<=threshold[0] and stats[1]>=threshold[1]:
                        grid=SHORT
            if i==3 and mode.startswith('short'):
                grid=SHORT
            if grid is SHORT and mode.endswith('merged') and index in (38,15):
                pairs=(*pairs[:2],2*pairs[2],2*pairs[3])
            fixed=x.gradient(q,y,*pairs,.1)
            _,a1,s1=coeff(grid[i+1])
            # The same epsilon prediction is reused, including at a skipped time.
            state=a1*fixed+s1*eps
            i+=1
    assert len(tail)==3 and grid[-1]==0
    return torch.stack(tail,1),len(grid),stats


def balanced(mn,scan):
    assert len(mn)==40 and len(scan)==15
    return np.concatenate((np.repeat(mn,3,axis=0),np.repeat(scan,8,axis=0)))


def calibrate(data,steps,rho):
    values=balanced(*data)
    knots=np.median(values[:,:2],axis=(0,1)).T
    third=np.array([np.median(d[:,2],axis=0).T for d in data])
    calibrated=(np.diff(knots,axis=1)>0).all(1)&(np.diff(third,axis=2)>0).all((0,2))
    stats=balanced(*steps)
    threshold=[float(np.percentile(stats[:,0],75)),float(np.percentile(stats[:,1],25))]
    return dict(knots=knots.tolist(),rho=rho,third=third.tolist(),calibrated=calibrated.tolist(),
                threshold=threshold,steps=[d.tolist() for d in steps],grid=GRID,short=SHORT,
                seeds=[20261228,20261229,20261230],pilot_calibration_calls=55*4)


def draws(pts,key,rho):
    out=[]
    for seed in (20261228,20261229,20261230):
        noise=np.random.default_rng([seed,key]).standard_normal(pts.shape).astype('f')
        out.append([dimensions(pts+float(s)*noise) for s in rho])
    return out


def prepare(plan,env,cf,folder,guard,device='cuda'):
    prior=env[0]
    samples,steps=[],[]
    rho=[0.]
    for index in (40,60):
        t=torch.tensor([[index/500.]],device=device)
        gamma=prior.gamma(t)
        a=prior.alpha(gamma,target_tensor=t[...,None])
        s=prior.sigma(gamma,target_tensor=t[...,None])
        rho.append(float((s/a).item()))
    assert 0<rho[1]<rho[2]
    for ds in plan['datasets']:
        pilot,_,_=w.inputs(folder,ds,False)
        raw=pilot['original']
        data,signals=[],[]
        for i in np.flatnonzero(np.isin(pilot['ids'],w.CHECK[ds]['half_missing'])):
            guard()
            key=int(pilot['ids'][i])
            y,m,_=x.read_input(raw[i][w.spatial(raw[i])[0]],0,'original',key,env[1],device)
            data.append(draws(y[m].cpu().numpy(),key,rho))
            signals.append(online(prior,y,m,'probe'))
        samples.append(np.asarray(data))
        steps.append(np.asarray(signals))
        pilot.close()
    cfg=calibrate(samples,steps,rho)
    w.show('PREFIX_CALIBRATION',cfg['threshold'],cfg['calibrated'],cfg['knots'])
    assert cfg['calibrated']==[False,True]
    return dict(config=dict(cfg,scale16=True))


def select_start(arm,points,cfg):
    if arm in ('time','amount','joint'):
        features=dimensions(points.cpu().numpy())
        start,amplitude,joint,ok=options(features,cfg)
        return (60 if arm=='amount' else start,{'amount':amplitude,'time':0.,'joint':joint}[arm],features,ok)
    return (40 if arm.endswith('40') else 60, .5 if arm.startswith('half') else 0., np.zeros(2),False)


@torch.no_grad()
def sample(prior,y,mask,key,arm,cfg):
    if arm.startswith(('short','adaptive')):
        out,calls,stats=online(prior,y,mask,arm,cfg['threshold'])
        return out,calls,(60,0.,False),np.zeros(2) if stats is None else stats
    t,amount,feat,ok=select_start(arm,y[mask],cfg)
    if amount:
        g=torch.randn(y.shape,generator=torch.Generator().manual_seed(key))
        noise=(amount*g).to(y.device)
    else:
        noise=torch.zeros_like(y)
    out,info=sampling.path(prior,y,mask,noise,t,8)
    return out,info['actual_calls'],(t,amount,ok),feat


@torch.no_grad()
def measure(env,cf,ds,kind,raw,key,guard,plan,context,device='cuda'):
    keep=w.spatial(raw)[0]
    y,m,_=x.read_input(raw[keep],0,kind,key,env[1],device)
    cfg=context['config']
    prior=env[0]
    def forward():
        with patch.object(prior,'phi',wraps=prior.phi) as count:
            out,calls,config,features=sample(prior,y,m,key,arm,cfg)
        assert count.call_count==calls
        return out,calls,config,features,classify(env,ds,out)
    rows=[]
    static={}
    for arm in ARMS:
        guard()
        (out,calls,config,features,logits),sec,peak=measure_time(y,forward)
        if arm in ('time','amount','joint'):
            ref=('half' if config[1] else 'fixed')+str(config[0])
        elif arm.startswith('adaptive'):
            ref=arm.replace('adaptive','short') if calls==7 else 'fixed60'
        else:
            ref=arm
            static[arm]=(out,logits)
        assert torch.equal(out,static[ref][0]) and np.array_equal(logits,static[ref][1]),(arm,ref)
        rows.append((logits,calls,sec,peak,config,features))
    logits,calls,seconds,peak,settings,features=map(np.asarray,zip(*rows))
    assert calls[-1]==calls[-2] and np.isfinite(features).all()
    return dict(logits=logits,seconds=seconds,peak_mib=peak,calls=calls,settings=settings,
                features=features,extra=dict(keep=keep))
