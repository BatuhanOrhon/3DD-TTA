"""Same observed training cloud, same final sampling and heads, two zero-noise paths."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from knowledge.evidence.scan_adapt_20261220 import experiment as e
from knowledge.evidence.scan_guard_20261220 import guard as a

DIR = 'scan_priors_20261220'
ROOT = a.run.ROOT
LATE = a.p.LATE
SEEDS = (0,1,2)
ARMS = ('native','xyz',*(f'lion{s}' for s in SEEDS))
VIEWS = ('source',*(f'native_{t}' for t in LATE),'aligned',*(f'xyz_{t}' for t in LATE),
         *(key for s in SEEDS for key in (f'interp{s}',f'vae{s}',*(f'lion{s}_{t}' for t in LATE))))
METRICS = ('n','source_kept','xyz_kept',*(f'{k}{s}' for s in SEEDS for k in
            ('interp_kept','vae_kept','lion_kept','angle','roundtrip_error')))
LION_STATES = json.loads((ROOT/'cfgs/submit_scan.json').read_bytes())['model_hashes'][:2]
WEIGHTS = {k:v for k,v in json.loads((ROOT/'cfgs/lion_scan_surface_assets.json').read_bytes())['files'].items()
           if k.startswith('lion_ckpts/')}


def config(rid,digest,boot):
    cfg = a.config(rid,digest,boot)
    seeds = {v:s for s in SEEDS for v in (*VIEWS,*ARMS) if v.startswith((f'interp{s}',f'vae{s}',f'lion{s}'))}
    cfg.update(rule='native XYZ, matched source and XYZ, interpolation, VAE, LION',views=VIEWS,
               view_seeds=seeds,metrics=METRICS,acceptance=['xyz','lion0','lion1','lion2'],
               states=cfg['states']+LION_STATES,weights=WEIGHTS,use_ema=False,
               starts='XYZ zero once, LION zero after each sampled posterior',
               rng='key + 100003 * draw',seeds=SEEDS,xyz_normalization_views=40,
               common='center/radius, PointNet++ FPS to observed N, center/radius',
               fingerprints=['observed','interpolated','global','local','reconstruction','late'],
               schedule='lion_surface_pm.native_grid, nearest sigma/alpha')
    return cfg


def states(assets,heads):
    xyz,lion,_ = assets
    return a.run.states(xyz,heads)+[a.g.scan.source.state_hash(m) for m in (lion.vae,lion.priors)]


def prepare(xyz):
    # The author XYZ loader adds its own utils directory. Resolve LION in its pinned package.
    official = str(a.v.OFFICIAL.resolve())
    if official in sys.path:
        sys.path.remove(official)
    sys.path.insert(0,str(ROOT))
    from default_config import cfg
    from models.lion import LION
    from scipy.spatial import KDTree
    from diffusers import DDIMScheduler
    from lion_surface_pm import CF_GAMMA, native_grid
    base = Path('/content/3DD-TTA')
    if len(WEIGHTS)!=2:
        raise ValueError('Missing LION assets')
    for k,expected in WEIGHTS.items():
        if (base/k).stat().st_size!=expected['bytes'] or a.g.report.file_sha(base/k)!=expected['sha256']:
            raise ValueError('LION asset mismatch')
    options = cfg.clone()
    options.merge_from_file(str(base/'lion_ckpts/unconditional_all55_cfg.yml'))
    lion = LION(options)
    lion.load_model(str(base/'lion_ckpts/epoch_10999_iters_2100999.pt'),use_ema=False)
    for module in (lion.vae,lion.priors):
        module.eval().requires_grad_(False)
    if [a.g.scan.source.state_hash(m) for m in (lion.vae,lion.priors)]!=LION_STATES:
        raise ValueError('LION parameters changed')
    ops = a.v.p.author_definitions(ROOT/'utilities_3dd_tta.py',
          ('normalize','interpolate_point_cloud','upsample','upsample_all','rotate_pointcloud',
           'rotateback_pointcloud','unnormalize_data'),dict(np=np,torch=torch,KDTree=KDTree))
    alphas = DDIMScheduler(beta_start=.0001,beta_end=.02,beta_schedule='linear',
                           num_train_timesteps=1000,clip_sample=False,prediction_type='epsilon').alphas_cumprod.cuda()
    grid = native_grid(alphas)
    a.run.ENVIRONMENT['lion_grid'] = dict(target=np.exp(.5*np.asarray(CF_GAMMA)).tolist(),
        indices=grid,native=((1-alphas[grid])/alphas[grid]).sqrt().tolist())
    print('LION_GRID',a.run.ENVIRONMENT['lion_grid'],flush=True)
    return xyz,lion,ops


def match(points,n,normalize,fps):
    if points.ndim!=3 or points.shape[-1]!=3 or not 0<n<=points.shape[1]:
        raise ValueError('Invalid common frame')
    result,kept = [],[]
    for cloud in points.split(1):
        unit = normalize(cloud).contiguous()
        ids = fps(unit,n).long()
        if ids.shape!=(1,n) or (ids<0).any() or (ids>=unit.shape[1]).any():
            raise ValueError('Unexpected FPS indices')
        aligned = normalize(unit[:,ids[0]]).contiguous()
        if not torch.isfinite(aligned).all():
            raise ValueError('Nonfinite matched geometry')
        result.append(aligned)
        kept.append(ids.unique().numel()/n)
    return torch.cat(result),float(np.mean(kept))


def xyz_path(assets,raw,y,k,j,key):
    prior,reader,ops = assets
    ds = a.v.SimpleNamespace(pc_list=raw,label_list=y,corruption=k,rotate=True,
                             jitter=False,random_rotation=False,subsample=2048)
    np.random.seed(int(key))
    points,label,mask,index = reader(ds,j)
    if label!=y[j]:
        raise ValueError('Misaligned observation')
    torch.manual_seed(int(key))
    x = torch.as_tensor(points,dtype=torch.float32,device='cuda')[None]
    mask = torch.as_tensor(mask,device='cuda').reshape(1,-1).bool()
    idx = torch.as_tensor(index,device='cuda').reshape(1,-1)
    pose = a.v.p.OutputPose(x,mask,idx,a.v.p.SURFACE_ARM)
    def turn(t,q,ref):
        return pose.update(t,q,ref) if t==50 else None
    def frame(cloud):
        return ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](cloud),'x',np.pi/2)
    src = ops['scale_to_unit_cube_torch'](torch.as_tensor(raw[j],device='cuda')[None])
    torch.testing.assert_close(frame(x),src,rtol=3e-5,atol=3e-5)
    with a.v.p.deterministic_proximal():
        views,meta = a.v.p.sample(prior,x,mask,torch.zeros_like(x),output_rotation=turn,**a.v.POLICY)
    if meta['candidate_indices']!=list(LATE) or len(pose.updates)!=1:
        raise ValueError('XYZ view order')
    normalized = frame(torch.cat([views[0],views[0,:1].expand(37,-1,-1)]))[:3]
    return normalized,pose.updates[0]['reason']=='accepted'


def lion_path(raw,seed,lion,ops):
    from legacy_trajectory import _rng_state, isolated_probe, tensor_hash
    from lion_surface_pm import sample_surface
    from scripts.run_lion_guidance_speed import pm_readout
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    norm,center,scale = ops['normalize'](raw)
    observed = ops['rotate_pointcloud'](norm.cuda()*3.3885)
    x = ops['rotate_pointcloud'](torch.from_numpy(ops['upsample_all'](norm.numpy(),2048)).float().cuda()*3.3885)
    torch.testing.assert_close(x[:,:raw.shape[1]],observed,rtol=0,atol=0)
    def geometry(q):
        return ops['unnormalize_data'](ops['rotateback_pointcloud'](q.clone())/3.3885,scale,center)
    torch.testing.assert_close(geometry(observed),raw.cuda(),atol=2e-6,rtol=2e-6)
    error = float((geometry(observed)-raw.cuda()).abs().max())
    enc = lion.vae.encode(x)
    z,h = [part[0][:,:,None,None] for part in enc[2]]
    state = dict(shape_latent=z,local_latent=h,noise=torch.zeros_like(h),rng_after_prepare=_rng_state())
    def decode(local,shape):
        return lion.vae.decoder(None,beta=None,context=local.flatten(1),style=shape.flatten(1))
    with isolated_probe([lion.vae]):
        vae = decode(h,z).detach()
    if vae.shape!=(1,2048,3):
        raise ValueError('Unexpected decoder output')
    # Store XYZ coordinates through the existing readout callback. Classifiers run in B32 later.
    def readout(local,shape,terminal):
        return pm_readout(local,shape,terminal,decode,lambda q:q.flatten(1),[lion.vae,lion.priors])
    late,angle = sample_surface(lion,state,observed,decode,readout,num_classes=vae[0].numel())
    late = late.reshape(3,2048,3)
    return (geometry(x),geometry(vae),geometry(late)),float(angle[0]),error,[
        tensor_hash(q) for q in (observed,x,z,h,vae,late)]


@torch.no_grad()
def item(assets,raw,y,k,j,key):
    from pointnet2_ops.pointnet2_utils import furthest_point_sample
    xyz,lion,ops = assets
    cloud = torch.from_numpy(raw[j:j+1]).float()
    n = cloud.shape[1]
    native,accepted = xyz_path(xyz,raw,y,k,j,key)
    def common(q):
        return match(q,n,xyz[2]['scale_to_unit_cube_torch'],furthest_point_sample)
    source,src_ratio = common(cloud.cuda())
    aligned,xyz_ratio = common(native)
    frames,flags,metrics,trace = [native,source,aligned],[accepted],[n,src_ratio,xyz_ratio],[]
    for s in SEEDS:
        decoded,angle,err,digests = lion_path(cloud,int(key)+100003*s,lion,ops)
        for q in decoded:
            values,ratio = common(q)
            frames.append(values)
            metrics.append(ratio)
        flags.append(angle>0)
        metrics.extend([angle,err])
        trace.append(digests)
    return torch.cat(frames).cpu().numpy(),flags,metrics,trace


def validate(row):
    n = len(row['ids'])
    logits,m,flags,trace = [row[k] for k in ('logits','metrics','accepted','trace')]
    if (n not in (24,28,32) or logits.shape!=(3,len(VIEWS),n,15) or logits.dtype!=np.float32 or
            not np.isfinite(logits).all() or m.shape!=(n,len(METRICS)) or not np.isfinite(m).all()
            or flags.shape!=(n,4) or flags.dtype!=np.bool_ or trace.shape!=(n,len(SEEDS),6)
            or not all(0<row[k]<np.inf for k in ('seconds','peak_mib'))
            or (m<0).any() or (m[:,0]<512).any() or (m[:,0]>2048).any()):
        raise ValueError('Invalid prior block')
    for j,k in enumerate(METRICS):
        if k.startswith('angle'):
            a0 = m[:,j]
            if (a0>30.001).any() or not np.array_equal(flags[:,1+int(k[-1])],a0>0):
                raise ValueError('Invalid LION rotation')
        if 'kept' in k and ((m[:,j]<=0).any() or (m[:,j]>1).any()):
            raise ValueError('Invalid FPS sample')
    if not all(len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in trace.flat):
        raise ValueError('Invalid state fingerprint')
    if (trace[:,:,0]!=trace[:,:1,0]).any() or any(len(set(r))!=3 for r in trace[:,:,3]):
        raise ValueError('Observations differ or latent draws repeated')


def compare(row,reference):
    np.testing.assert_array_equal(row['logits'][:,:4],reference['logits'][:,[0,4,5,6]])
    np.testing.assert_array_equal(row['accepted'][:,0],reference['accepted'][:,0])


if __name__=='__main__':
    dest,package,machine,limit,prior = sys.argv[1:]
    e.execute(Path(dest),package,machine,int(limit),Path(prior),sys.modules[__name__])
