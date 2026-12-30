"""Replace only the XYZ noise of each four-channel LION local point."""
import numpy as np
import torch

from knowledge.evidence.xyz_pairs_20261227.pairs import coefficients, draw, geometry

METHODS = ('zero','half','full','pair','iso','shuffle','toward','away','random')
DIRECTION = METHODS[6:]
BUDGETS = tuple(8+int(name in DIRECTION) for name in METHODS)
TIMES = list(range(70,-1,-10))


def points(h):
    if h.shape!=(1,8192,1,1) or not torch.isfinite(h).all():
        raise ValueError('Expected one finite 2048 x 4 LION latent')
    return h.reshape(2048,4)


def geometry_of(h):
    xyz = points(h)[:,:3].detach().cpu().numpy()
    return geometry(xyz,np.ones(len(xyz),dtype=bool))


def variations(state,ref,ratio,key):
    n,p,e = geometry_of(state['local_latent'])
    assert n==2048 and len(p)>0
    raw,rho = coefficients(ref,e,ratio)
    noise = state['noise']
    g = points(noise)[:,:3].cpu().double().numpy()
    d = draw(g,p,rho,key)
    result = {k:noise.new_tensor(d[k]) for k in ('pair','iso','shuffle')}
    return result,np.array([n,len(p),*e,*raw,*rho])


def replace(noise,xyz):
    output = noise.clone()
    v = points(output)
    if xyz.shape!=v[:,:3].shape or xyz.dtype!=v.dtype or xyz.device!=v.device:
        raise ValueError('Incompatible XYZ noise')
    v[:,:3] = xyz
    assert torch.equal(v[:,3],points(noise)[:,3])
    return output


def initial_probe(lion,state,alpha):
    h,z,g = (state[k] for k in ('local_latent','shape_latent','noise'))
    xyz = points(g)[:,:3]
    zero = replace(g,torch.zeros_like(xyz))
    noisy = alpha.sqrt()*h+zero*(1-alpha).sqrt()
    style = lion.vae.global2style(z)
    eps = lion.priors[1](x=noisy,t=h.new_full((1,),TIMES[0]+1),condition_input=style,clip_feat=None)
    return .5*points(eps)[:,:3]


def variant(state,paired,away,method):
    noise = state['noise']
    g = points(noise)[:,:3]
    if method=='random':
        if g.norm()<=0:
            raise ValueError('Empty random direction')
        value = g*(away.norm()/g.norm())
    elif method=='away':
        value = away
    elif method=='toward':
        value = -away
    elif method in paired:
        value = paired[method]
    else:
        value = g*{'zero':0.,'half':.5,'full':1.}[method]
    return dict(state,noise=replace(noise,value))
