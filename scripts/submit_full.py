"""Full s5 controls. One sealed block contains all four arms and all three heads."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import sha
from scripts import run_submit_axis as axis
from scripts.cloudfixer_surface_four_runtime import load_pointmae

run, store = axis.run, axis.store
PLAN = json.loads((ROOT/'cfgs/submit_full.json').read_bytes())
ARMS, HEADS = PLAN['arms'], PLAN['heads']


def schedule(seed, batch):
    if seed not in PLAN['seeds'] or batch not in PLAN['calibrate']:
        raise ValueError('Unregistered schedule')
    index = 0
    for cond in PLAN['conditions']:
        for left in range(0, PLAN['n'], batch):
            ids = list(range(left, min(PLAN['n'], left+batch)))
            yield cond, ids, (seed+index) % len(ARMS), f'{cond}_s{seed}_b{left:04d}.npz'
            index += 1


def readout(head, views, seeds):
    return torch.stack([run.read_batch(head, cloud, s)
                        for cloud, s in zip(views.unbind(1), seeds)], dim=1)


def evaluate(env, heads, records, order):
    first = records[0][0]
    shared = (first, *(torch.cat(t) for t in zip(*(row[1:] for row in records))))
    draws = torch.randint(2**31, (501,), generator=torch.Generator().manual_seed(first))
    seeds = [draws[i].item() for i in PLAN['probes']]
    scores, times, peaks, poses = {}, {}, {}, {}
    for arm in ARMS[order:] + ARMS[:order]:
        if arm in ('D','F'):
            (clouds, actual, updates), sec, mem = run.timed(lambda: axis.trajectory(env.prior, records, arm))
            if [actual[0][i] for i in PLAN['probes']] != seeds:
                raise ValueError('Mismatched readout draws')
            poses[arm] = np.stack([u['pose'] for u in updates])
        else:
            fixed, sec, mem = run.timed(lambda: run.plain_repair(env, shared, 'CF', int(arm[2:])))
            clouds = fixed[:,None]
        scores[arm], times[arm], peaks[arm] = {}, dict(geometry=sec), dict(geometry=mem)
        rotation = (order+ARMS.index(arm)) % len(HEADS)
        for key in HEADS[rotation:] + HEADS[:rotation]:
            logits, times[arm][key], peaks[arm][key] = run.timed(
                lambda: readout(heads[key], clouds, seeds[-clouds.shape[1]:]))
            scores[arm][key] = logits.cpu().numpy()
    keys = ['geometry', *HEADS]
    return dict(logits=np.stack([np.concatenate([scores[a][k] for a in ARMS], axis=1)
                                 for k in HEADS], axis=1),
                pose=np.stack([poses['D'], poses['F']], axis=1), probe_seeds=seeds,
                input_sha=run.tensor_hash(*shared[1:]), rng=first,
                ms=np.array([[1000*times[a][k] for k in keys] for a in ARMS]),
                peak_mib=np.array([[peaks[a][k] for k in keys] for a in ARMS]))


def validate(row):
    n = len(row['ids'])
    for name, shape in dict(logits=(n,3,8,40),pose=(n,2,3,3),ms=(4,4),
                            peak_mib=(4,4),probe_seeds=(3,),labels=(n,)).items():
        a=np.asarray(row[name])
        if a.shape!=shape or not np.isfinite(a).all() or (name in ('ms','peak_mib') and (a<=0).any()):
            raise ValueError('Invalid '+name)
    if row['rng']!=int(row['seed'])*100003+row['ids'][0] or len(str(row['input_sha']))!=64:
        raise ValueError('Unmatched batch')
    poses=np.asarray(row['pose'])
    if (not np.allclose(poses @ poses.swapaxes(-2,-1),np.eye(3),atol=2e-5) or
            not np.allclose(np.linalg.det(poses),1,atol=2e-5) or (axis.p.degrees(poses)>30.001).any()):
        raise ValueError('Invalid pose')


def choose(trials):
    usable=[r for r in trials if r['ok']]
    if not usable:
        raise RuntimeError('No stable common batch size')
    return max(usable,key=lambda r:r['samples_per_second'])['batch']


def calibrate(args, env, heads, fixed=None):
    trials=[]
    # Warm up both input sizes before comparing timed batches.
    for cond in PLAN['calibration_conditions']:
        store.deadline(args)
        data=run.dataset(env,cond)
        evaluate(env,heads,[run.item(env,data,cond,args.seed,0)[0]],0)
    for batch in ([fixed] if fixed else PLAN['calibrate']):
        store.deadline(args)
        gc.collect()
        torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info()
        baseline=torch.cuda.memory_allocated()
        rows=[]
        try:
            for cond in PLAN['calibration_conditions']:
                data=run.dataset(env,cond)
                records=[run.item(env,data,cond,args.seed,i)[0] for i in range(batch)]
                start=time.perf_counter()
                trial=evaluate(env,heads,records,0)
                dt=time.perf_counter()-start
                validate(dict(trial,ids=list(range(batch)),seed=args.seed,labels=env.labels[:batch]))
                rows.append(dict(condition=cond,ms=trial['ms'].tolist(),
                                 peak_mib=float(trial['peak_mib'].max()),seconds=dt))
                del records,trial
        except torch.cuda.OutOfMemoryError:
            rows=[]
        if not rows:
            records=trial=None
            trials.append(dict(batch=batch,ok=False,oom=True))
            gc.collect()
            torch.cuda.empty_cache()
            print('CALIBRATION_OOM',batch,flush=True)
            break
        peak=max(r['peak_mib'] for r in rows)*2**20
        ok=free+baseline-peak>=total*PLAN['headroom_fraction']
        speed=2*batch/sum(r['seconds'] for r in rows)
        trials.append(dict(batch=batch,ok=ok,rows=rows,free=free,total=total,samples_per_second=speed))
        print('CALIBRATION',batch,ok,round(speed,3),'per second',round(peak/2**20),'MiB',flush=True)
        if not ok:
            break
    return choose(trials),trials


def frozen(env):
    weights=store.verify_frozen(env.models)
    if ({k:weights[k] for k in PLAN['weights']}!=PLAN['weights'] or
            run.model_hash(env.models['pointmae'])!=PLAN['author_pointmae']):
        raise ValueError('Unexpected model states')
    return weights


def main(args):
    if not Path('/content/drive').is_mount() or args.out.resolve().parent!=axis.PATH:
        raise ValueError('Unexpected Drive path')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    args.task,args.prior='pose','modelnet40'
    env=run.setup(args)
    env.parallel=torch.nn.DataParallel(env.prior).eval()
    point2vec=env.head
    run.use_dgcnn(env,args.assets/'dgcnn')
    if run.file_sha(args.classifier)!=PLAN['checkpoint']:
        raise ValueError('Wrong Point-MAE checkpoint')
    sys.path.insert(1,str(args.native))
    mae=load_pointmae(SimpleNamespace(official_root=args.official,classifier=args.classifier))
    # Same missing import as setup_cloudfixer_multibackbone_colab, without changing the author tree.
    from utils import misc
    from pointnet2_ops import pointnet2_utils
    run.assert_origin(misc,args.official/'utils/misc.py')
    if run.file_sha(Path(misc.__file__))!='96cf425d6f147d7cf9c6462faddf8b72ce19a804c6544902e9014f992db83409':
        raise ValueError('Unrecognized FPS source')
    misc.pointnet2_utils=pointnet2_utils
    probe=torch.arange(384,dtype=torch.float32,device='cuda').view(1,128,3)
    ix=pointnet2_utils.furthest_point_sample(probe,32)
    if not torch.equal(misc.fps(probe,32),probe[0,ix.long()]):
        raise ValueError('Point-MAE FPS binding mismatch')
    print('MAE_FPS_VERIFIED',flush=True)
    heads=dict(pointmae=mae,point2vec=point2vec,dgcnn=env.head)
    env.models.update(point2vec=point2vec,pointmae=mae)
    initial=frozen(env)
    fixed=None
    if (args.out/'config.json').exists():
        fixed=json.loads(store.contents(args.out,'config.json'))['batch']
    batch,trials=calibrate(args,env,heads,fixed)
    cfg=dict(plan=PLAN,seed=args.seed,batch=batch,run_id=args.out.name,weights=initial,
             manifest=run.file_sha(args.assets/'manifest.json'),package_sha=args.package_sha,
             cf=run.CF_OPTIONS,schedule=run.POLICIES['proximal_pm'])
    digest=store.seal_json(args.out,'config.json',cfg)
    store.seal_json(args.out,'environment_'+str(time.time_ns())+'.json',
                    dict(boot=boot,device=env.device_info,argv=sys.argv,calibration=trials,
                         native=json.loads((args.native.parent/'native.json').read_bytes()),config=digest))
    print('BATCH_LOCKED',batch,digest,flush=True)
    if args.calibrate_only:
        return
    blocks={}
    start=time.monotonic()
    current=None
    for cond,ids,order,name in schedule(args.seed,batch):
        store.deadline(args)
        if not Path('/content/drive').is_mount():
            raise RuntimeError('Drive unmounted')
        if current!=cond:
            data=run.dataset(env,cond)
            current=cond
        expected=dict(ids=ids,labels=env.labels[ids],seed=args.seed,condition=cond,order=order,config=digest)
        def compute():
            return evaluate(env,heads,[run.item(env,data,cond,args.seed,i)[0] for i in ids],order)
        _,h=store.publish_block(args.out,name,expected,compute,validate,producer_boot=boot)
        if sha(store.contents(args.out,name))!=h:
            raise ValueError('Drive block mismatch')
        blocks[name]=h
        print('SEALED',len(blocks),name,h,'elapsed',round(time.monotonic()-start,2),flush=True)
    if frozen(env)!=initial:
        raise ValueError('Models changed')
    store.seal_json(args.out,'complete.json',dict(blocks=blocks,config=digest))
    print('FULL_RUN_COMPLETE',args.out.name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('out','assets','official','native','classifier'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--deadline-epoch',type=float,required=True)
    p.add_argument('--package-sha',required=True)
    p.add_argument('--seed',type=int,choices=PLAN['seeds'],required=True)
    p.add_argument('--calibrate-only',action='store_true')
    main(p.parse_args())
