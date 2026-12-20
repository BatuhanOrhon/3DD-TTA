"""Frozen panel, exact coverage checks and raw unweighted reporting for CPU and A100."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.scan_mean_20261220 import paths
from knowledge.evidence.scan_adapt_20261220 import experiment as e

HERE = Path(__file__).parent
N = 384
BLOCK = 32
KINDS = ('original','uniform','gaussian','impulse','upsampling','background','rotation',
         'shear','cutout','density','density_inc','distortion','distortion_rbf','distortion_rbf_inv',
         'occlusion','lidar')
HEADS = ('curvenet','dgcnn','pointnext')
BATCHES = (1,4,8,16,32)
DIR = 'scan_mean_20261220'
g = e.g


def inputs(path):
    meta = json.loads((HERE/'sample.json').read_bytes())
    if (g.report.file_sha(path)!=meta['archive'] or meta['conditions']!=list(KINDS)
            or meta['train']!=e.a.v.META['train'] or meta['severity']!=5):
        raise ValueError('Training receipt or split changed')
    data = {}
    with ZipFile(path) as z:
        if len(z.namelist())!=19 or set(z.namelist())!=set(meta['payloads']):
            raise ValueError('Incomplete archive')
        for k,v in meta['payloads'].items():
            b = z.read(k)
            if g.sha(b)!=v:
                raise ValueError('Changed sample array')
            data[k[:-4]] = np.load(io.BytesIO(b),allow_pickle=False)
    ids,y,t = (data[k] for k in ('ids','labels','strata'))
    if (ids.tolist()!=meta['ids'] or len(set(ids))!=N or len(ids)!=N or
            (ids<0).any() or (ids>=2309).any() or not np.array_equal(t//4,y)
            or np.bincount(y).tolist()!=meta['balance']['panel']):
        raise ValueError('Unexpected sample')
    for j,r in enumerate(meta['strata']):
        if sorted(r['rows'])!=ids[t==j].tolist() or (r['cls'],r['quartile'])!=divmod(j,4):
            raise ValueError('Unexpected stratum')
    if len(meta['strata'])!=60 or sum(r['population'] for r in meta['strata'])!=2309:
        raise ValueError('Incomplete target population')
    for kind in KINDS:
        v = data[kind]
        m = dict(upsampling=2048,background=1075,cutout=724,density=649,lidar=768).get(kind,1024)
        if v.shape!=(N,m,3) or v.dtype!=np.float32 or not np.isfinite(v).all():
            raise ValueError('Bad geometry '+kind)
    return meta,data


def config(run_id,digest,boot,meta,batch):
    if batch not in BATCHES:
        raise ValueError('Unexpected geometry batch')
    return dict(run_id=run_id,package=digest,boot=boot,dataset='ScanObjectNN_OBJ_BG_train',
                severity=5,clean_severity=0,ids=meta['ids'],train=meta['train'],data=meta['archive'],
                conditions=KINDS,heads=HEADS,states=e.REF['states']+paths.p.LION_STATES,
                views=paths.VIEWS,arms=paths.ARMS,poses=paths.POSES,policy=e.a.v.POLICY,
                geometry_batch=batch,batch=BLOCK,pose_at=50,angle_limits=[5,30],use_ema=False,
                input='center/radius, PointNet++ FPS to observed N, center/radius',
                seeds=paths.SEEDS,selection=meta['selection_seed'],corruptions=meta['generation_seed'],
                posterior='A,D use z and h sampled by object. B,C,E,F,G use mu_z then mu_h conditioned on mu_z',
                rng='interpolation key = kind index * 2309 + row. Gaussian pairs via CPU generator(key+100003*draw)',
                noise='zero added diffusion noise',pm='mean probabilities at matched t20,10,0',
                stable=['ordered voxel','deterministic proximal'],schedule='nearest sigma/alpha')


def jobs():
    for kind in KINDS:
        for i in range(0,N,BLOCK):
            yield kind,slice(i,i+BLOCK),f'{kind}_{i:03d}.npz'


def identity(data,k,take,digest,boot):
    ids = data['ids'][take]
    return dict(ids=ids,labels=data['labels'][take],keys=ids+KINDS.index(k)*2309,
                raw_sha=g.sha(data[k][take].tobytes()),condition=k,config=digest,producer_boot=boot)


def validate(row):
    x = row['logits']
    a = row['angles']
    if (x.shape!=(3,len(paths.VIEWS),BLOCK,15) or x.dtype!=np.float32 or not np.isfinite(x).all()
            or a.shape!=(len(paths.POSES)-1,BLOCK) or not np.isfinite(a).all()
            or (a<0).any() or (a>30.001).any() or ((a>0)&(a<4.999)).any()
            or row['xyz_accepted'].shape!=(BLOCK,) or row['xyz_accepted'].dtype!=np.bool_
            or not all(0<float(row[k])<np.inf for k in ('seconds','peak_mib'))):
        raise ValueError('Malformed block')


def recount(read,meta,data):
    raw = g.checked(read,'config.json')
    cfg = json.loads(raw)
    if cfg!=json.loads(json.dumps(config(cfg['run_id'],cfg['package'],cfg['boot'],meta,cfg['geometry_batch']))):
        raise ValueError('Unrecognized experiment')
    done = json.loads(g.checked(read,'complete.json'))
    if done['config']!=g.sha(raw) or set(done['blocks'])!={job[-1] for job in jobs()}:
        raise ValueError('Partial coverage')
    scores, timings, poses = {}, {}, {}
    for k,take,name in jobs():
        b = g.checked(read,name)
        if g.sha(b)!=done['blocks'][name]:
            raise ValueError('Block digest changed')
        with np.load(io.BytesIO(b),allow_pickle=False) as f:
            row = dict(f)
        validate(row)
        for key,v in identity(data,k,take,g.sha(raw),cfg['boot']).items():
            np.testing.assert_array_equal(row[key],v)
        timings.setdefault(k,[]).append((float(row['seconds']),float(row['peak_mib'])))
        poses.setdefault(k,np.empty((len(paths.POSES),N),bool))[:,take] = np.vstack(
            [row['xyz_accepted'],row['angles']>0])
        for head,logits in zip(HEADS,row['logits']):
            for method,pred in e.decisions(logits,paths).items():
                scores.setdefault((head,method),np.full((len(KINDS),N),-1,int))[KINDS.index(k),take]=pred
    if any((s<0).any() for s in scores.values()):
        raise ValueError('Missing predictions')
    return cfg,scores,timings,poses


def reports(result,labels):
    cfg,scores,timings,_ = result
    rows,summary = [],[]
    for (h,m),pred in scores.items():
        seed = next((s for s in paths.SEEDS if m.startswith((f'A{s}',f'draw{s}'))),0)
        group = dict(run_id=cfg['run_id'],dataset=cfg['dataset'],method=h+'_'+m,seed=seed)
        counts = (pred==labels).sum(1)
        elapsed = 0.
        for k,count in zip(KINDS,counts):
            sec,mem = zip(*timings[k])
            rows.append(dict(group,severity=0 if k=='original' else 5,corruption=k,n_examples=N,
                             n_correct=count,accuracy=count/N,runtime_seconds=sum(sec),peak_gpu_memory_mb=max(mem),
                             status='partial'))
            if k!='original':
                elapsed+=sum(sec)
        hits=int(counts[1:].sum())
        summary.append(dict(group,severity=5,n_corruptions=15,macro_accuracy=hits/(N*15),
                            total_examples=N*15,total_correct=hits,micro_accuracy=hits/(N*15),
                            total_runtime_seconds=elapsed,status='partial'))
    return {'summary.csv':g.csv_bytes(summary),'per_corruption.csv':g.csv_bytes(rows)}
