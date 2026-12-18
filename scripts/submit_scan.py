"""Matched ScanObjectNN-C main_split. Two verified environments share sealed XYZ blocks."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import sha
from scripts import eval_multibackbone_source as source
from scripts import run_scan_t50 as store

PLAN = json.loads((ROOT/'cfgs/submit_scan.json').read_bytes())
ASSETS = json.loads((ROOT/'cfgs/lion_scan_surface_assets.json').read_bytes())
DRIVE = Path('/content/drive')
DEST = DRIVE/'MyDrive/thesis/result/submit_controls_20261217'


def frame(x):
    centered = x-x.mean(1,keepdim=True)
    radius = centered.square().sum(-1,keepdim=True).sqrt().max(1,keepdim=True).values
    if not (radius > 0).all():
        raise ValueError('Degenerate point cloud')
    return (centered/radius).contiguous()


def schedule():
    for condition in PLAN['conditions']:
        for seed in PLAN['seeds']:
            for start in range(0,len(PLAN['ids']),PLAN['block']):
                ids = PLAN['ids'][start:start+PLAN['block']]
                yield condition, seed, ids, f'{condition}_s{seed}_b{start:03d}.npz'


def points(args, cond):
    return store.scan.load_points(args.asset_root/'data/scanobjectnn_c',cond)


def validate(row):
    n = len(row['ids'])
    keys = dict(ms=(n,2), peak_mib=(n,2))
    if str(row['phase'])=='xyz':
        keys.update(views=(n,4,row['views'].shape[2],3))
    elif str(row['phase'])=='score':
        if not all(len(h)==64 and all(c in '0123456789abcdef' for c in h)
                   for h in np.asarray(row['state_sha']).flat):
            raise ValueError('Invalid LION fingerprints')
        keys.update(logits=(n,sum(PLAN['views']),15),angle=(n,),state_sha=(n,5),source_ms=(n,5))
    else:
        raise ValueError('Unknown phase')
    if np.shape(row['labels'])!=(n,):
        raise ValueError('Missing labels')
    for k,shape in keys.items():
        a=np.asarray(row[k])
        if (a.shape!=shape or (k!='state_sha' and not np.isfinite(a).all())
                or (k in ('ms','peak_mib','source_ms') and (a<=0).any())):
            raise ValueError('Invalid '+k)
    if not np.array_equal(row['rng'],int(row['seed'])*100003+np.asarray(row['ids'])):
        raise ValueError('Unexpected seed stream')
    if not np.all((np.asarray(row['labels'])>=0)&(np.asarray(row['labels'])<15)):
        raise ValueError('Invalid labels')


def read_xyz(out, name, identity):
    raw = store.contents(out,'xyz_'+name)
    with np.load(io.BytesIO(raw),allow_pickle=False) as saved:
        row = dict(saved)
    if str(row['phase'])!='xyz' or any(not np.array_equal(row[k],v) for k,v in identity.items()):
        raise ValueError('XYZ/LION identity mismatch')
    validate(row)
    return row['views'],sha(raw)


def run_blocks(args, labels, worker, device):
    import torch
    phase = args.phase
    out = args.store
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    config=store.seal_json(out,'config.json',dict(run_id=out.name,plan=PLAN,package_sha=args.package_sha))
    free = torch.cuda.mem_get_info()
    print('B1_MEMORY',phase,free,flush=True)
    warm = []
    for c in ('background','upsampling'):
        data = points(args,c)
        check = worker(c,data,[0],0,None)
        warm.append([c,check['ms'].tolist(),check['peak_mib'].tolist()])
        print('SMOKE',phase,c,warm[-1][1],flush=True)
    store.seal_json(out,'environment_'+phase+'_'+str(time.time_ns())+'.json',
                    dict(boot=boot,config=config,device=device,free_total=free,
                         warm=warm,argv=sys.argv,torch=str(torch.__version__),python=sys.version))
    blocks = {}
    start = time.monotonic()
    for cond,seed,ids,name in schedule():
        store.deadline(args)
        if not DRIVE.is_mount():
            raise RuntimeError('Drive lost')
        raw=points(args,cond)
        expected=dict(ids=ids,labels=labels[ids],condition=cond,seed=seed,config=config,
                      raw_sha=sha(raw[ids].tobytes()),rng=100003*seed+np.asarray(ids))
        views=None
        if phase=='score':
            views,expected['xyz_sha']=read_xyz(out,name,expected)
        expected['phase']=phase
        key=phase+'_'+name
        row,h=store.publish_block(out,key,expected,lambda:worker(cond,raw,ids,seed,views),validate,
                                  producer_boot=boot)
        if sha(store.contents(out,key))!=h:
            raise ValueError('Readback mismatch')
        blocks[key]=h
        print('SEALED',phase,len(blocks),key,h,round(time.monotonic()-start,2),flush=True)
    return dict(blocks=blocks,config=config)


def xyz(args):
    import torch
    from scripts import run_publication_tests as run
    args.task,args.prior='pose','modelnet40'
    env=run.setup(args)
    env.parallel=torch.nn.DataParallel(env.prior).eval()
    env.labels=np.load(args.asset_root/'data/scanobjectnn_c/label.npy',allow_pickle=False).reshape(-1)
    if len(env.labels)!=581 or set(env.labels.tolist())!=set(range(15)):
        raise ValueError('Invalid Scan labels')
    initial=store.verify_frozen(env.models)
    if initial['prior']!=PLAN['prior_hash']:
        raise ValueError('Prior mismatch')

    def worker(cond,raw,ids,seed,unused):
        data=run.xyz_dataset(env.adapt,raw,env.labels,cond)
        views,times,peaks=[],[],[]
        for ident in ids:
            store.deadline(args)
            record,_,_=run.item(env,data,cond,seed,ident)
            (clouds,_,_),t1,p1=run.timed(lambda:run.shared_trajectory(env.prior,[record]))
            fixed,t2,p2=run.timed(lambda:run.plain_repair(env,record,'CF',30))
            src=torch.tensor(raw[ident],device='cuda',dtype=torch.float32)[None]
            undo=lambda x:env.pc.rotate_shape_tensor(x,'x',np.pi/2)
            torch.testing.assert_close(frame(undo(record[1])),frame(src),atol=3e-5,rtol=3e-5)
            views.append(undo(torch.cat([fixed,clouds[0]])).cpu().numpy())
            times.append([1000*t1,1000*t2])
            peaks.append([p1,p2])
        return dict(views=np.stack(views),ms=np.array(times),peak_mib=np.array(peaks))
    proof=run_blocks(args,env.labels,worker,env.device_info)
    if store.verify_frozen(env.models)!=initial:
        raise ValueError('XYZ models changed')
    store.seal_json(args.store,'xyz_complete.json',proof)


def score(args,batches,labels,models,initial,base,fps,backend):
    import torch
    from scripts.run_cloudfixer_point2vec import timed
    if initial!=PLAN['model_hashes']:
        raise ValueError('Frozen LION or classifier state mismatch')
    store.contents(args.store,'xyz_complete.json')

    @torch.no_grad()
    def classify(points):
        pos,features=source.preprocess(frame(points),base,fps)
        return models[-1](pos,features=features)[0].cpu().numpy()

    def worker(cond,raw,ids,seed,views):
        rows=[]
        for j,ident in enumerate(ids):
            store.deadline(args)
            draw=seed*100003+ident
            src=torch.tensor(raw[ident],device='cuda',dtype=torch.float32)[None]
            inputs = [src]*5 if views is None else [src,*torch.tensor(views[j],device='cuda').split(1)]
            reads=[timed(lambda:classify(x)) for x in inputs]
            pair=batches(raw[[ident]],draw,reverse=bool((ident+seed)%2))
            logits=np.concatenate([np.stack([s[0] for s in reads]),pair['new'][0],pair['old'][0]])
            # LION uses its registered four legacy probes and three late probes.
            rows.append(dict(logits=logits,angle=pair['angle'][0],state_sha=pair['state_sha256'],
                             source_ms=[t*1000 for _,t,_ in reads],
                             ms=1000*(pair['seconds'][0]+pair['seconds'][1:]),peak_mib=pair['peak_mb']))
        return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    proof=run_blocks(args,labels,worker,dict(backend=backend,states=initial,gpu=torch.cuda.get_device_name()))
    if [source.state_hash(m) for m in models]!=initial:
        raise ValueError('Frozen Scan models changed')
    store.seal_json(args.store,'score_complete.json',proof)


def main(args):
    if not DRIVE.is_mount() or args.store.resolve().parent!=DEST:
        raise ValueError('Unexpected output path')
    if ASSETS['input_sha256']!=PLAN['input_receipt'] or ASSETS['split']!=PLAN['split']:
        raise ValueError('Wrong Scan input receipt')
    for k,v in ASSETS['files'].items():
        item=source.file_identity(args.asset_root/k)
        if any(v[name]!=item[name] for name in ('bytes','sha256')):
            raise ValueError('Scan asset mismatch '+k)
    if args.phase=='xyz':
        xyz(args)
    else:
        from scripts import run_lion_surface_pm
        args.dataset,args.deadline='scanobjectnn_c',args.deadline_epoch
        run_lion_surface_pm.run(args,matched=sys.modules[__name__])
    print('SCAN_PHASE_VERIFIED',args.phase,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('xyz','score'))
    for key in ('asset-root','assets','official','store'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--package-sha',required=True)
    parser.add_argument('--deadline-epoch',type=float,required=True)
    main(parser.parse_args())
