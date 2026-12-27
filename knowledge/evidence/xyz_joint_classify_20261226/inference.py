"""Paired XYZ training panel. Cache only trajectories with the same t50 decision."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import cloudfixer_diffusion as diffusion
from cloudfixer_rotation import OutputPose, SURFACE_ARM
from knowledge.evidence.cf9_components_20261223.geometry import gradient
from knowledge.evidence.scan_steps_20261219 import probe as source
from knowledge.evidence.cloudfixer_rotation_refocus_20261122.frame_check import normal_patches, select
from scripts.run_publication_tests import propose
from scripts import eval_multibackbone_source as classifier
from paired_probe import HostSampler
from prior_probe import scan_archive, author_prior, author_definitions

ROOT = Path(__file__).resolve().parents[3]
match = author_definitions(ROOT/'knowledge/evidence/scan_priors_20261220/priors.py',
                           ('match',), dict(np=np, torch=torch))['match']
from knowledge.evidence.xyz_joint_classify_20261226.report import METHODS
STATES = {'scan':'322179e9d655b0b55b1b2897056d5643836d7f92dd7ef9b384b64a1199d2afd2',
          'modelnet':'8cbefb805cd7422d88f96c40d7fad45967810c2f2b2eeac9332dc0244314bfa1'}
INPUT = '60c5f4bd501a5be026a3d20e81eab8aaf4a32506cd88d3872c42d44a6221cb44'


def load(folder, device='cuda'):
    import importlib
    assert source.g.report.file_sha(folder.parent/'inputs.zip') == INPUT
    official = folder/'official'
    z, spec = scan_archive(folder.parent/'inputs.zip')
    with z:
        prior = author_prior(official, z, spec, 'cuda' if device=='cuda' else 'cpu')
    assert source.model_hash(prior) == source.AUTHOR_STATES['prior']
    ops = author_definitions(official/'utils/pc_utils.py',
                             ('rotate_shape_tensor','scale_to_unit_cube_torch'), dict(np=np,torch=torch))
    sys.path.insert(0,str(folder))
    mn = folder/'mn'
    man = json.loads((mn/'confirm_dgcnn.json').read_bytes())
    cfg = dict(man['config'],asset_root=str(mn))
    def heads():
        return {'modelnet':classifier.load_classifier(cfg,man),
                'scan':source.g.load_model('dgcnn','author',folder/'model')}
    if device=='cuda':
        models = heads()
    else:
        # Local portability check only. Preserve the CUDA source and its pinned file hashes.
        prior = HostSampler(prior.to(device),device)
        sys.path.insert(0,str(mn/'model_probe_sources'))
        for name in ('study_svwa.model','dgcnn.pytorch.model'):
            module = importlib.import_module(name)
            import inspect
            body = inspect.getsource(module.get_graph_feature)
            assert body.count("torch.device('cuda')")==1
            exec(body.replace("torch.device('cuda')","x.device"), vars(module))
        with patch.object(torch.nn.Module,'cuda',lambda self: self):
            models = heads()
    assert all(not m.training for m in models.values())
    assert {k:classifier.state_hash(v) for k,v in models.items()} == STATES
    return prior, source.official_item(official), ops, models, cfg


def read_input(raw, label, kind, key, reader, device):
    ds = SimpleNamespace(pc_list=raw[None],label_list=[label],corruption=kind,rotate=True,
                         jitter=False,random_rotation=False,subsample=2048)
    np.random.seed(key)
    pts,y,mask,index = reader(ds,0)
    assert y==label and len(pts)==len(raw)
    return (torch.as_tensor(pts,device=device,dtype=torch.float32)[None],
            torch.as_tensor(mask,device=device).reshape(1,-1).bool(),
            torch.as_tensor(index,device=device).reshape(1,-1))


def decisions(x,mask,idx,q,wide):
    outputs = [None]
    for arm in ('pose_pca_t50',SURFACE_ARM):
        pose = OutputPose(x,mask,idx,arm)
        outputs.append(pose.update(50,q,x))
    assert outputs[2] is None or (outputs[1] is not None and torch.equal(outputs[1],outputs[2]))
    if wide:
        trial,_ = propose('gate60',q,x,mask,idx)
        keep = trial
        if trial is not None:
            normals,weights = normal_patches(x[0].cpu().numpy())
            if not select(normals,weights,np.stack((np.eye(3),trial.double().cpu().numpy()))):
                keep = None
        outputs.extend([trial,keep])
    return outputs


@torch.no_grad()
def clouds(env,raw,label,kind,key,verify=False,half=False):
    prior,reader,ops = env[:3]
    unit = ops['scale_to_unit_cube_torch']
    device = 'cpu' if isinstance(prior,HostSampler) else 'cuda'
    x,mask,idx = read_input(raw,label,kind,key,reader,device)
    def frame(z):
        return ops['rotate_shape_tensor'](unit(z),'x',np.pi/2)
    original = torch.as_tensor(raw,device=device)[None]
    torch.testing.assert_close(frame(x),unit(original),atol=3e-5,rtol=3e-5)
    views,links,moves = [original],[0],[False]
    gaussian = torch.randn(x.shape,generator=torch.Generator().manual_seed(key)).to(x)
    with source.deterministic_proximal(),patch.object(diffusion,'proximal_chamfer',gradient):
        for zero,noise in enumerate((gaussian*.5,) if half else (gaussian,torch.zeros_like(x))):
            choices = []
            def run(which):
                def apply(t,q,ref):
                    if t==50:
                        if which is None:
                            choices.extend(decisions(x,mask,idx,q,zero))
                        else:
                            return which
                out,meta = diffusion.sample(prior,x,mask,noise,output_rotation=apply,**source.POLICIES['proximal_pm'])
                assert meta['candidate_indices']==[20,10,0] and meta['denoiser_calls']==9
                return frame(torch.cat((out[0],out[0,:1].expand(37,-1,-1))))[2:3]
            unrotated = run(None)
            assert len(choices)==(5 if zero else 3)
            cache = {}
            for rotation in choices:
                sign = None if rotation is None else rotation.cpu().numpy().tobytes()
                if sign not in cache:
                    cache[sign]=len(views)
                    views.append(unrotated if sign is None else run(rotation))
                elif verify and sign is not None:
                    torch.testing.assert_close(views[cache[sign]],run(rotation),atol=0,rtol=0)
                links.append(cache[sign])
                moves.append(sign is not None)
    assert len(links)==(4 if half else len(METHODS))
    return torch.cat(views),np.asarray(links),np.asarray(moves)


def fps_indices(x,n):
    if x.is_cuda:
        from pointnet2_ops.pointnet2_utils import furthest_point_sample
        return furthest_point_sample(x.contiguous(),n)
    # Local check only. Port the first-index / near-origin rule without CUDA tie ordering.
    assert len(x)==1
    a = x[0].numpy()
    ids = np.zeros(n,dtype=np.int64)
    d = np.full(len(a),1e10,dtype=np.float32)
    d[np.einsum('ij,ij->i',a,a)<=1e-3] = -1
    for j in range(1,n):
        delta = a-a[ids[j-1]]
        np.minimum(d,np.einsum('ij,ij->i',delta,delta),out=d)
        ids[j] = d.argmax()
    return torch.from_numpy(ids[None])


@torch.no_grad()
def aligned(env,ds,views):
    matched,_ = match(views,views.size(1),env[2]['scale_to_unit_cube_torch'],fps_indices)
    if ds=='scan':
        return matched
    assert ds=='modelnet'
    def fps(q,n):
        ids=torch.cat([fps_indices(row,n) for row in q.split(1)]).long()
        return q.gather(1,ids[...,None].expand(-1,-1,3)).contiguous()
    return classifier.preprocess(matched.contiguous(),env[4],fps)[0]


@torch.no_grad()
def classify(env,ds,points):
    model = env[3][ds]
    result = model(points.transpose(1,2).contiguous()) if ds=='scan' else model(points,features=None)
    assert result.shape==(len(points),15 if ds=='scan' else 40) and torch.isfinite(result).all()
    return result.cpu().numpy()
