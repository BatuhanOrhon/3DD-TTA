"""LION N8 local-XYZ initialization. Share one VAE draw, fourth channel and decoder style."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial import KDTree
import torch

from legacy_trajectory import tensor_hash, _restore_rng
from lion_guidance_pilot import sample
from scripts.eval_multibackbone_guidance import decoded_to_geometry, seed_inference
from scripts.run_terminal_logit_pilot import prepare, encode
from trajectory_sampling import native_fps
from knowledge.evidence.xyz_joint_classify_20261226 import inference as x
from knowledge.evidence.xyz_joint_classify_20261226.worker import inputs, digest, show
from knowledge.evidence.xyz_pairs_20261227.worker import REF, REFERENCE
from .latent import METHODS, DIRECTION, BUDGETS, TIMES, points, geometry_of, variations, initial_probe, variant
from .report import KINDS, validate, tables

CLEAN = Path('result/preparation/xyz_lion_20261227/clean.npz')
CAL = 'e375c65ad423d97d5ba9d24160f5ca017273ecd3937438d0f2a9f8dfdc5b769a'
BASE = Path(__file__).resolve().parents[1]
DISCOVERY = BASE/'xyz_direction_20261227/ids.json'
REPO = Path('/content/3DD-TTA')
CHECKPOINT = REPO/'lion_ckpts/epoch_10999_iters_2100999.pt'
CONFIG = REPO/'lion_ckpts/unconditional_all55_cfg.yml'
WEIGHTS = '807f6732ad087a1ffdaeeaa456e32b4130c9a8a1708446cabc0059654a0a86c2'
YAML = '9d4a826f35fe9b3053210105eb4857811c8bfd53cd8c6a998f8ea7953e975816'
STATES = ['d74f3c242e5130d5419335d8181ef81d25ee7c657830946092f69b44281a55c7',
          'f1c654fdc907e9a7c47ea9fe755ed1c4a0b3e7b92cfdd88954eae7ac9a29229e']


def validate_models(lion,heads):
    assert [x.classifier.state_hash(m) for m in (lion.vae,lion.priors)]==STATES
    assert {ds:x.classifier.state_hash(m) for ds,m in heads.items()}==x.STATES


def load(folder):
    from default_config import cfg
    from models.lion import LION
    from diffusers import DDIMScheduler
    assert digest(CHECKPOINT)==WEIGHTS and digest(CONFIG)==YAML
    options=cfg.clone()
    options.merge_from_file(str(CONFIG))
    lion=LION(options)
    # The pinned VM's load_model loads raw, non-EMA 'dae_state_dict' directly.
    lion.load_model(str(CHECKPOINT))
    lion.vae.eval().requires_grad_(False)
    lion.priors.eval().requires_grad_(False)
    show('LION_WEIGHTS',WEIGHTS)
    sys.path.insert(0,str(folder))
    mn=folder/'mn'
    manifest=json.loads((mn/'confirm_dgcnn.json').read_bytes())
    settings=dict(manifest['config'],asset_root=str(mn))
    heads=dict(modelnet=x.classifier.load_classifier(settings,manifest),
               scan=x.source.g.load_model('dgcnn','author',folder/'model'))
    validate_models(lion,heads)
    fns=('normalize','unnormalize_data','interpolate_point_cloud','upsample','upsample_all',
         'rotate_pointcloud','rotateback_pointcloud')
    ops=SimpleNamespace(**x.author_definitions(Path('utilities_3dd_tta.py'),fns,dict(torch=torch,np=np,KDTree=KDTree)))
    sched=DDIMScheduler(beta_end=.02,beta_schedule='linear',beta_start=.0001,
                       clip_sample=False,num_train_timesteps=1000,prediction_type='epsilon')
    sched.set_timesteps(100,device='cuda')
    assert sched.timesteps[-8:].tolist()==TIMES and float(sched.final_alpha_cumprod)==1
    alpha=sched.alphas_cumprod[TIMES[0]]
    assert 0<float(alpha)<1
    return lion,ops,alpha,heads


def stamp():
    torch.cuda.synchronize()
    return time.monotonic()


def state_for(raw,key,lion,ops):
    seed_inference(key)
    y,center,scale=prepare(raw[None],lion,ops)
    return encode(y,lion),center,scale


def calibrate(ds,env,guard):
    start=stamp()
    ref=json.loads(REF.read_bytes())[ds]
    stats=[]
    with np.load(CLEAN,allow_pickle=False) as a:
        assert a[ds+'_ids'].tolist()==ref['ids'] and a[ds].shape==(120,1024,3)
        for j,(identity,y) in enumerate(zip(ref['ids'],a[ds]),1):
            guard()
            state,_,_=state_for(y,27030000+identity,*env[:2])
            n,p,e=geometry_of(state['local_latent'])
            assert n==2048 and len(p)>0
            stats.append([len(p),*e])
            if j%20==0:show('CALIBRATION',ds,j,round(stamp()-start,2))
    values=np.array(stats)
    assert values.shape==(120,4) and np.isfinite(values).all()
    return dict(ids=ref['ids'],moments=values[:,1:].mean(0).tolist(),rows=stats,seconds=stamp()-start)


def decode(env,ds,state,center,scale):
    lion,ops,alpha,heads=env
    def check(sched):
        assert torch.equal(sched.alphas_cumprod[70],alpha)
        assert sched.timesteps[-8:].tolist()==TIMES and not sched.config.clip_sample
    snapshots,steps=sample(lion,state,8,'cheap',tau=.1,terminal_only=True,scheduler_observer=check)
    assert len(snapshots)==1 and [v['timestep'] for v in steps]==TIMES and not any(v['full_backward'] for v in steps)
    decoded=lion.vae.decoder(None,beta=None,context=snapshots[0].flatten(1),style=state['shape_latent'].flatten(1))
    dataset='scanobjectnn_c' if ds=='scan' else 'modelnet40_c'
    geometry=decoded_to_geometry(decoded,dataset,scale,center,ops)
    cloud,_=native_fps(geometry.contiguous())
    return x.classify(env,ds,cloud)[0]


def predict(env,ds,raw,key,reference,guard):
    lion,ops,alpha,heads=env
    counts=[0,0,0]
    def hook(i):
        def count(*args):
            counts[i]+=1
        return count
    handles=[m.register_forward_hook(hook(i)) for i,m in enumerate((lion.priors[1],lion.vae.decoder,heads[ds]))]
    try:
        torch.cuda.reset_peak_memory_stats()
        start=stamp()
        state,center,scale=state_for(raw,key,lion,ops)
        encoded=stamp()-start
        assert counts==[0,0,0]
        h,z,g=(state[k] for k in ('local_latent','shape_latent','noise'))
        style=lion.vae.global2style(z)
        hashes=[tensor_hash(t) for t in (z,h,g,style,points(h)[:,3],points(g)[:,3])]
        start=stamp()
        paired,diag=variations(state,reference,float(alpha/(1-alpha)),key)
        pair_time=stamp()-start
        start=stamp()
        away=initial_probe(lion,state,alpha)
        probe_time=stamp()-start
        assert counts==[1,0,0]
        shared_peak=torch.cuda.max_memory_allocated()/2**20
        hashes.append(tensor_hash(away))
        logits,seconds,peak,norms=[],[],[],[]
        for method in METHODS:
            guard()
            _restore_rng(state['rng_after_prepare'])
            torch.cuda.reset_peak_memory_stats()
            start=stamp()
            arm=variant(state,paired,away,method)
            pre=counts.copy()
            logits.append(decode(env,ds,arm,center,scale))
            dt=stamp()-start
            assert [a-b for a,b in zip(counts,pre)]==[8,1,1]
            seconds.append(dt+encoded+(probe_time if method in DIRECTION else pair_time if method in paired else 0))
            peak.append(max(shared_peak,torch.cuda.max_memory_allocated()/2**20))
            norms.append(float(points(arm['noise'])[:,:3].norm()))
            assert arm['local_latent'] is h and arm['shape_latent'] is z
        assert counts==[73,9,9]
        assert hashes[:3]==[tensor_hash(t) for t in (z,h,g)] and torch.equal(style,lion.vae.global2style(z))
        return dict(logits=logits,calls=BUDGETS,executed=counts,common_seconds=[encoded,pair_time,probe_time],
                    seconds=seconds,peak_mib=peak,norms=norms,diagnostics=diag,shared_sha256=hashes)
    finally:
        for handle in handles:handle.remove()


@torch.no_grad()
def run(a):
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    def guard():
        if time.time()>=a.cutoff:
            raise TimeoutError('LION cutoff')
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==a.boot
        assert Path('/content/drive').is_mount()
    guard()
    assert __debug__ and torch.cuda.device_count()==1 and a.datasets==['modelnet','scan']
    assert digest(CLEAN)==CAL and digest(REF)==REFERENCE and digest(a.folder.parent/'inputs.zip')==x.INPUT
    info=dict(boot=a.boot,device='cuda',gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
              backend=apply_backend_policy('controlled'),python=sys.version,torch=str(torch.__version__),
              numpy=np.__version__,argv=sys.argv)
    assert info['gpu']=='Tesla T4' and info['cuda']=='12.1'
    seed_inference(20261227)
    show('LOADING_LION')
    env=load(a.folder)
    info['loaded_memory']=torch.cuda.mem_get_info()
    show('LION_READY',STATES,info['loaded_memory'])
    panels={}
    for ds in a.datasets:
        panel,_,stride=inputs(a.folder,ds,False)
        ids=np.array(json.loads(DISCOVERY.read_bytes())[ds])
        take=np.searchsorted(panel['ids'],ids)
        np.testing.assert_array_equal(panel['ids'][take],ids)
        labels=panel['labels'][take]
        out=a.output/ds
        out.mkdir()
        ref=calibrate(ds,env,guard)
        assert not set(ref['ids']).intersection(panel['ids'])
        # Warm one fully paired B1 row, separate from the recorded decisions.
        show('WARMUP',ds)
        warm=predict(env,ds,panel['upsampling'][take[0]],int(ids[0])+4*stride,ref['moments'],guard)
        free,total=torch.cuda.mem_get_info()
        assert free>.2*total and np.isfinite(warm['logits']).all()
        info['warmup']=dict(free=free,total=total,peak=max(warm['peak_mib']),executed=warm['executed'],
                            seconds=warm['seconds'],id=int(ids[0]),kind='upsampling')
        show('WARMUP_READY',ds,info['warmup'])
        (out/'environment.txt').write_text(json.dumps(info,indent=2))
        cfg=dict(run_id=a.output.name,dataset=ds,device='cuda',inputs=x.INPUT,source=a.source,cutoff=a.cutoff,
                 pilot=True,states=STATES,heads=x.STATES,checkpoint=WEIGHTS,config=YAML,ema=False,methods=METHODS,
                 kinds=KINDS,ids=ids.tolist(),stride=stride,seed='identity + stride * condition ordinal',
                 severity=5,calibration=ref,calibration_seed=27030000,calibration_input=CAL,
                 steps=8,times=TIMES,alpha_bar=float(env[2]),readout='terminal',pm=False,style='fixed',
                 scd='cheap',tau=.1,retained=.95,batch=1,bootstrap_seed=20261227)
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
        (out/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (out/'notes.md').write_text('Shared VAE draw and full fourth-channel noise. N8 terminal only. '
            'Cost per arm adds encode and applicable shared probe or geometry to synchronized B1 seconds. '
            'Shared peak is an upper bound. executed = local prior, decoder, DGCNN, excluding warm-ups. '
            'Calibration rows store mutual pair counts followed by common, relative and overall moments.')
        panels[ds]=panel,take,stride,ids,labels,out,ref['moments'],{}
    for j,k in enumerate(KINDS):
        for ds,(panel,take,stride,ids,labels,out,ref,parts) in panels.items():
            keys=ids+stride*j
            start=stamp()
            rows=[]
            for i,(raw,key) in enumerate(zip(panel[k][take],keys),1):
                guard()
                rows.append(predict(env,ds,raw,int(key),ref,guard))
                if i==1 or i%4==0 or i==len(ids):
                    show(ds,k,i,len(ids),round(stamp()-start,1))
            arrays={f:np.stack([row[f] for row in rows]) for f in rows[0]}
            b=dict(dataset=ds,condition=k,ids=ids,labels=labels,keys=keys,methods=METHODS,
                   elapsed=stamp()-start,**arrays)
            validate(b,ds,k,ids,labels)
            path=out/(k+'.npz')
            with path.open('xb') as f:
                np.savez_compressed(f,**b)
            parts[k]=b
            show('BLOCK_READY',ds,k,digest(path))
    validate_models(env[0],env[3])
    for ds,(panel,_,_,_,_,out,_,parts) in panels.items():
        for name,text in tables(a.output.name,ds,parts).items():
            (out/name).write_text(text)
        panel.close()
        show('DOMAIN_READY',ds)
    show('WORKER_COMPLETE',a.output.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',required=True)
    parser.add_argument('--cutoff',type=int,required=True)
    parser.add_argument('--datasets',nargs='+',required=True)
    parser.add_argument('--boot',required=True)
    run(parser.parse_args())
