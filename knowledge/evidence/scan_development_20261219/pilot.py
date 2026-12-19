"""Paired, training-only ScanObjectNN pilot. No label enters an adaptation rule."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import io
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from knowledge.evidence.scan_steps_20261219 import probe as p
from scripts.run_cloudfixer_point2vec import CF_OPTIONS

g = p.g


def metadata(panel):
    folder = Path(__file__).parent
    pilot = json.loads((folder/'development.json').read_bytes())
    if panel=='orientation':
        return dict(pilot,conditions=['original','rotation','background'])
    if panel=='pilot':
        return pilot
    if panel in ('deformation','deformation_more'):
        deform = json.loads((folder/'deformation/development.json').read_bytes())
        if (deform['reserve']!=sorted(pilot['ids']+pilot['reserve'])
                or len(set(deform['ids']))!=60 or set(deform['ids']).intersection(deform['reserve'])
                or deform['conditions']!=['original','distortion','distortion_rbf','distortion_rbf_inv']
                or any(deform[k]!=pilot[k] for k in ('train','test','seed','severity','generator'))):
            raise ValueError('Invalid deformation panel')
        return deform
    if panel=='completion':
        extra = json.loads((folder/'completion/development.json').read_bytes())
        if (any(extra[k]!=pilot[k] for k in ('train','test','seed','severity','generator','ids','reserve'))
                or extra['conditions']!=['original','distortion','distortion_rbf','distortion_rbf_inv',
                                        'occlusion','lidar','cutout','density']
                or extra['alternate']!=['original','cutout','density']):
            raise ValueError('Wrong companion rows or alternate sampling')
        return extra
    if panel!='repeat':
        raise ValueError('Unknown panel')
    repeat = json.loads((folder/'repeat/development.json').read_bytes())
    if (repeat['ids']!=pilot['reserve'] or repeat['reserve']!=pilot['ids']
            or any(repeat[k]!=pilot[k] for k in ('train','test','seed','severity','conditions','generator'))):
        raise ValueError('Repeat panel differs from the preregistered split')
    return repeat


PANEL = os.environ.get('SCAN_DEV_PANEL','pilot')
POSE = PANEL=='orientation'
META = metadata(PANEL)
IDS = np.asarray(META['ids'])
KINDS = tuple(META['conditions'])
HEADS = ('curvenet', 'dgcnn', 'pointnext')
SEEDS = {'deformation': (0,), 'deformation_more': (1,2)}.get(PANEL, (0,1,2))
LATE = ('d','off','half')
NOISE = ('uniform','gaussian','impulse','upsampling')
POLICY = p.POLICIES['proximal_pm']
OFFICIAL = ROOT/'official'


def arms(seed):
    # The deterministic zero start is evaluated only once, shared across paired seeds.
    if POSE:
        return ('d','f','gate60') + (() if seed else ('zero','zero_f','zero_gate60'))
    fixed = ('zero','zero_off','both') if PANEL=='completion' else ('zero','zero_off')
    return LATE if seed else LATE+fixed


def views(seed, joint=False):
    if joint:
        return ('source','joint_20','joint_10','joint_0')
    early = ('source',) if POSE else ('source','cf30','pre80','post80','half80')
    return early + tuple(f'{arm}_{t}' for arm in arms(seed) for t in (20,10,0))


def schedule(seeds=SEEDS):
    for seed in seeds:
        for kind in KINDS:
            for i in range(0,len(IDS),32):
                take = slice(i,min(i+32,len(IDS)))
                yield seed, kind, take, f'{kind}_{seed}_{i:02}.npz'


def half_first(x):
    """After the first SCD update retain half of each displacement from its input point."""
    calls = 0
    def measure(op, fn, *args, **kwargs):
        nonlocal calls
        result = fn(*args, **kwargs)
        if op=='proximal':
            calls += 1
            if calls==1:
                return torch.lerp(x, result, .5)
        return result
    return measure


def trajectory(prior, x, mask, idx, eps, half=False):
    trace = []
    pose = p.OutputPose(x, mask, idx, p.SURFACE_ARM)

    def observe(t, state, pre, post, alpha, sigma):
        if t==80:
            trace.extend((pre,post))

    def rotate(t, pre, ref):
        return pose.update(t,pre,ref) if t==50 else None

    on, meta = p.sample(prior, x, mask, eps, output_rotation=rotate, observe=observe,
                        measure=half_first(x) if half else None, **POLICY)
    if meta['candidate_indices'] != [20,10,0] or len(pose.updates)!=1 or len(trace)!=2:
        raise ValueError('Unexpected trajectory')
    accepted = pose.updates[0]['reason']=='accepted'
    if accepted and not half:
        off, _ = p.sample(prior,x,mask,eps,**POLICY)
    else:
        off = on
    return trace,on[0],off[0],accepted


def cloudfixer():
    from extensions.chamfer_dist import ChamferFunction
    def distances(a,b):
        left,right = ChamferFunction.apply(a.contiguous(), b.contiguous())
        return left,right,None,None
    if g.sha((OFFICIAL/'adapt.py').read_bytes())!='a56ef16f14603d49abecd8121b5df7913a6c47b2e0effad8d3d99ad37ff333b7':
        raise ValueError('Wrong CloudFixer source')
    helpers = p.author_definitions(OFFICIAL/'utils/pc_utils.py',
        ('knn','normalize_vector','cross_product','compute_rotation_matrix_from_ortho6d'),
        dict(torch=torch,np=np,chamfer_dist_fn=distances))
    return p.author_definitions(OFFICIAL/'adapt.py',('cloudfixer',),helpers)['cloudfixer']


def orientation_views(prior, x, mask, idx, eps):
    from scripts.run_publication_tests import propose, rotation_angle
    proposals = []

    def rotate(t, q, ref):
        if t==50:
            proposals.extend(propose(name,q,x,mask,idx)[0] for name in ('D','F','gate60'))
            original = p.OutputPose(x,mask,idx,p.SURFACE_ARM).update(t,q,ref)
            torch.testing.assert_close(proposals[0],original,rtol=0,atol=0)
            if original is not None:
                torch.testing.assert_close(proposals[2],original,rtol=0,atol=0)
            return original

    def sample(callback):
        out, meta = p.sample(prior,x,mask,eps,output_rotation=callback,**POLICY)
        if meta['candidate_indices']!=[20,10,0] or len(proposals)!=3:
            raise ValueError('Unexpected pose trajectory')
        return out[0]

    frames = [sample(rotate)]
    for j,delta in enumerate(proposals[1:],1):
        for i,prev in enumerate(proposals[:j]):
            if prev is delta or (prev is not None and delta is not None and torch.equal(prev,delta)):
                frames.append(frames[i])
                break
        else:
            frames.append(sample(lambda t,q,ref:delta if t==50 else None))
    return frames, [0. if d is None else np.degrees(rotation_angle(d)) for d in proposals]


def draw_slot(seed, kind):
    if POSE:
        return seed*11+{'original':0,'rotation':6,'background':5}[kind]
    if PANEL!='completion':
        return seed*len(KINDS)+KINDS.index(kind)
    if kind in META['alternate']:
        # Match the pilot's initial noise exactly for the independently sampled cloud.
        return seed*11+{'original':0, 'cutout':8, 'density':9}[kind]
    return 33 + seed*5 + KINDS.index(kind)-1


def materialize(assets, raw, labels, j, kind, seed, joint=False):
    prior, item, ops, cf, wrapped = assets
    ds = SimpleNamespace(pc_list=raw,label_list=labels,corruption=kind,rotate=True,
                         jitter=False,random_rotation=False,subsample=2048)
    key = draw_slot(seed,kind)*2309 + int(IDS[j])
    np.random.seed(key)
    points,label,mask,idx = item(ds,j)
    if label != labels[j]:
        raise ValueError('Row alignment')
    x = torch.as_tensor(points,dtype=torch.float32,device='cuda')[None]
    mask = torch.as_tensor(mask,device='cuda').reshape(1,-1,1)
    idx = torch.as_tensor(idx,device='cuda').reshape(1,-1)
    def frame(v):
        return ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](v), 'x', np.pi/2)
    src = ops['scale_to_unit_cube_torch'](torch.as_tensor(raw[j],device='cuda')[None])
    torch.testing.assert_close(frame(x),src,atol=3e-5,rtol=3e-5)
    torch.manual_seed(key)
    if POSE:
        with p.deterministic_proximal():
            valid = mask.squeeze(-1).bool()
            frames, angles = orientation_views(prior,x,valid,idx,torch.randn_like(x))
            if seed==0:
                fixed, degrees = orientation_views(prior,x,valid,idx,torch.zeros_like(x))
                frames.extend(fixed)
                angles.extend(degrees)
        return frame(torch.cat(frames)).detach().cpu().numpy(), angles
    if joint:
        with p.deterministic_proximal():
            _, both, _, accepted = trajectory(prior,x,mask.squeeze(-1).bool(),idx,torch.zeros_like(x),True)
        values = frame(both).detach().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite joint repair')
        return values, [accepted]
    repaired = cf(SimpleNamespace(**CF_OPTIONS), wrapped, x, mask, idx).detach()
    torch.manual_seed(key)
    eps = torch.randn_like(x)
    valid = mask.squeeze(-1).bool()
    with p.deterministic_proximal():
        trace,on,off,accepted = trajectory(prior,x,valid,idx,eps)
        changed,half,_,half_accept = trajectory(prior,x,valid,idx,eps,True)
        torch.testing.assert_close(changed[0],trace[0],atol=0,rtol=0)
        torch.testing.assert_close(changed[1],torch.lerp(x,trace[1],.5),atol=1e-6,rtol=1e-6)
        frames = [repaired,*trace,changed[1],on,off,half]
        flags = [accepted, half_accept]
        if seed==0:
            _,zero,zero_off,zero_accept = trajectory(prior,x,valid,idx,torch.zeros_like(eps))
            frames.extend((zero,zero_off))
            flags.append(zero_accept)
            if PANEL=='completion':
                _,both,_,both_accept = trajectory(prior,x,valid,idx,torch.zeros_like(eps),True)
                frames.append(both)
                flags.append(both_accept)
    values = frame(torch.cat(frames)).detach().cpu().numpy()
    if len(values)!=len(views(seed))-1 or not np.isfinite(values).all():
        raise ValueError('Nonfinite or missing view')
    return values, flags


def validate(row, joint=False):
    seed = int(row['seed'])
    logits = row['logits']
    n = len(row['ids'])
    columns = 1 if joint else 2+int(seed==0)*(1+int(PANEL=='completion'))
    if POSE:
        columns = len(arms(seed))
        angles = row['angles']
        if (angles.shape!=(n,columns) or not np.isfinite(angles).all()
                or np.any((angles!=0)&((angles<4.999)|(angles>30.001)))
                or not np.array_equal(row['accepted'],angles>0)):
            raise ValueError('Invalid pose angles')
    if (seed not in SEEDS or (joint and seed!=0) or logits.shape!=(len(HEADS),len(views(seed,joint)),n,15)
            or logits.dtype!=np.float32 or not np.isfinite(logits).all()
            or row['accepted'].shape!=(n,columns) or row['accepted'].dtype!=np.bool_
            or np.shape(row['labels'])!=(n,) or not np.isin(row['labels'],np.arange(15)).all()
            or not all(0 < row[k] < np.inf for k in ('seconds','peak_mib'))):
        raise ValueError('Invalid pilot block')


def decision(logits,seed,joint=False):
    names = views(seed,joint)
    preds = dict(zip(names,logits.argmax(-1)))
    for arm in (('joint',) if joint else arms(seed)):
        first = names.index(arm+'_20')
        late = logits[first:first+3]
        preds[arm] = g.probabilities(late).mean(0).argmax(-1)
    return preds

def read_inputs(path):
    if g.report.file_sha(path)!=META['archive']:
        raise ValueError('Wrong development ZIP')
    with ZipFile(path) as z:
        def array(key):
            data = z.read(key+'.npy')
            if g.sha(data) != META['payloads'][key+'.npy']:
                raise ValueError('Changed input')
            return np.load(io.BytesIO(data),allow_pickle=False)
        labels = array('labels')
        if (not np.array_equal(IDS,array('ids')) or np.intersect1d(IDS,META['reserve']).size
                or not np.array_equal(np.bincount(labels),[len(IDS)//15]*15)):
            raise ValueError('Unexpected split')
        return labels, {k:array(k) for k in KINDS}


def run(out, digest, cutoff, *, joint_reference=None):
    joint = joint_reference is not None
    seeds = (0,) if joint else SEEDS
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    drive = Path('/content/drive')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    gpu = torch.cuda.get_device_name()
    if (not drive.is_mount() or 'L4' not in gpu or torch.cuda.device_count()!=1
            or out.resolve().parent != drive/'MyDrive/thesis/result/scan_development_20261219'):
        raise ValueError('Unexpected execution environment')
    backend = apply_backend_policy('controlled')
    labels,raw = read_inputs(ROOT/'pilot.zip')
    inputs = Path('/content/lion_scan_inputs.zip')
    if g.report.file_sha(inputs)!=g.scan.ASSETS['input_sha256']:
        raise ValueError('Invalid weight archive')
    prior,item,ops = p.read_assets(OFFICIAL,inputs,'cuda')
    assets = (prior,item,ops,None,None) if joint or POSE else (prior,item,ops,cloudfixer(),torch.nn.DataParallel(prior))
    heads = [g.load_model(h,'author',ROOT/'model') for h in HEADS]
    def states():
        return [p.model_hash(prior)]+[g.scan.source.state_hash(m) for m in heads]
    frozen = states()
    if frozen[0]!=p.AUTHOR_STATES['prior']:
        raise ValueError('Prior mismatch')
    cfg = dict(run_id=out.name, package=digest, data=META['archive'], seeds=seeds, ids=IDS.tolist(),
               heads=HEADS, conditions=KINDS, policy=POLICY, cf=None if joint or POSE else CF_OPTIONS,
               retained_displacement=None if POSE else .5,
               states=frozen, batch=32, geometry_batch=1, views=[views(s,joint) for s in seeds])
    if joint:
        cfg['joint_reference'] = joint_reference
    key = g.store.seal_json(out,'config.json',cfg)
    memory = torch.cuda.mem_get_info()
    print('MEMORY',memory,flush=True)
    warm_kind = max(raw,key=lambda k:raw[k].shape[1])
    warm = raw[warm_kind]
    materialize(assets,warm,labels,0,warm_kind,seeds[0],joint)
    profile = {}
    for h,m in zip(HEADS,heads):
        w = g.measure(h,[m],warm[:32],[])
        profile[h] = [w['peak_mib'],w['seconds']]
        print('WARM',h,*profile[h],flush=True)
    g.store.seal_json(out, f'env_{time.time_ns()}.json', dict(boot=boot,gpu=gpu,torch=str(torch.__version__),
        cuda=torch.version.cuda, memory=memory, python=sys.version,command=sys.argv,backend=backend,warm=profile))
    complete = {}
    for seed,kind,take,name in schedule(seeds):
        x = raw[kind]
        meta = dict(config=key, seed=seed, condition=kind, ids=IDS[take], labels=labels[take],
                    raw_sha=g.sha(x[take].tobytes()))
        def compute():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            series, flags = [], []
            for j in range(take.start,take.stop):
                if time.time()>=cutoff or not drive.is_mount():
                    raise RuntimeError('Deadline or Drive')
                frames, accept = materialize(assets,x,labels,j,kind,seed,joint)
                series.append(frames)
                flags.append(accept)
            peak = torch.cuda.max_memory_allocated()/2**20
            repaired = list(np.stack(series,axis=1))
            logits = []
            for h,m in zip(HEADS,heads):
                measurement = g.measure(h,[m],x[take],repaired)
                score = measurement['logits'][0]
                logits.append(score[[0,*range(len(g.fields(h,'original')),len(score))]])
                peak = max(peak,measurement['peak_mib'])
            result = dict(logits=np.stack(logits),accepted=np.array(flags,dtype=bool),peak_mib=peak,
                          seconds=time.monotonic()-start)
            if POSE:
                result['angles'] = np.array(flags)
            return result
        row,h = g.store.publish_block(out,name,meta,compute,lambda r:validate(r,joint),producer_boot=boot)
        if g.sha(g.store.contents(out,name))!=h:
            raise ValueError('Drive verification failed')
        complete[name] = h
        print('SEALED',time.strftime('%FT%TZ',time.gmtime()),name,row['seconds'],row['peak_mib'],flush=True)
    if states()!=frozen:
        raise ValueError('Classifier changed')
    g.store.seal_json(out,'complete.json',dict(config=key,blocks=complete))


def read_panel(read, *, joint_reference=None):
    joint = joint_reference is not None
    seeds = (0,) if joint else SEEDS
    config = g.checked(read,'config.json')
    cfg = json.loads(config)
    if (cfg['ids']!=IDS.tolist() or cfg['data']!=META['archive'] or cfg['heads']!=list(HEADS)
            or cfg['conditions']!=list(KINDS) or cfg['seeds']!=list(seeds) or cfg['policy']!=POLICY
            or cfg.get('joint_reference')!=joint_reference or cfg['cf']!=(None if joint or POSE else CF_OPTIONS)
            or cfg['retained_displacement']!=(None if POSE else .5) or cfg['states'][0]!=p.AUTHOR_STATES['prior']
            or cfg['views']!=[list(views(s,joint)) for s in seeds]):
        raise ValueError('Wrong pilot configuration')
    complete, panel = {}, {}
    labels = np.full(len(IDS),-1)
    for seed,kind,take,name in schedule(seeds):
        payload = g.checked(read,name)
        complete[name] = g.sha(payload)
        with np.load(io.BytesIO(payload),allow_pickle=False) as z:
            row = dict(z)
        validate(row,joint)
        if kind==KINDS[0] and seed==seeds[0]:
            labels[take] = row['labels']
        if (row['seed']!=seed or row['condition']!=kind or row['config']!=g.sha(config)
                or not np.array_equal(row['ids'],IDS[take]) or not np.array_equal(row['labels'],labels[take])):
            raise ValueError('Bad object identity')
        for h,scores in zip(HEADS,row['logits']):
            for arm,classes in decision(scores,seed,joint).items():
                panel.setdefault((kind,h,arm,seed),np.empty(len(IDS),dtype=bool))[take] = classes==labels[take]
    if (not np.array_equal(np.bincount(labels),[len(IDS)//15]*15)
            or json.loads(g.checked(read,'complete.json'))!=dict(config=g.sha(config),blocks=complete)):
        raise ValueError('Incomplete pilot')
    return cfg, panel


def recount(read):
    cfg, panel = read_panel(read)
    other = [c for c in KINDS[1:] if c not in NOISE]
    groups = {k:[k] for k in KINDS}
    if POSE:
        groups.update(shifted=KINDS[1:])
    elif PANEL=='completion':
        groups.update(added5=KINDS[1:6],alternate2=KINDS[6:])
    elif PANEL in ('deformation','deformation_more'):
        groups.update(deformations=KINDS[1:])
    else:
        groups.update(all10=KINDS[1:],noise=NOISE,other=other)
    rows = []
    # Match all seeds and conditions for an object, resampling objects only.
    draws = np.random.default_rng(20261219).integers(len(IDS),size=(10000,len(IDS)))
    for h in HEADS:
        for group,kinds in groups.items():
            def cube(arm):
                return np.stack([[panel[c,h,arm,0 if arm.startswith('zero') or arm=='both' else seed] for c in kinds]
                                 for seed in SEEDS])
            report = ('source',*arms(0)) if POSE else (
                'source','cf30','pre80','post80','half80','d','d_0','half','half_0','off','zero','zero_off','both')
            for arm in report:
                if arm=='both' and PANEL!='completion':
                    continue
                if arm.startswith('zero') and 0 not in SEEDS:
                    continue
                a = cube(arm)
                extra = dict(half=('d','cf30'),half80=('post80',),d=() if POSE else ('cf30',),off=('d',),
                             f=('d',),gate60=('d',),zero_f=('zero',),zero_gate60=('zero',),
                             zero=('d',),zero_off=('off',),both=('zero','d','cf30')).get(arm,())
                for ref in ('source',*extra):
                    b = cube(ref)
                    fixed = (arm.startswith('zero') or arm=='both') and ref in ('source','zero')
                    for seed in (['fixed'] if fixed else ([*SEEDS,'mean'] if len(SEEDS)>1 else SEEDS)):
                        sel = slice(0,1) if seed=='fixed' else (slice(None) if seed=='mean' else [SEEDS.index(seed)])
                        d = a[sel].astype(float)-b[sel]
                        pp = 100*d.mean((0,1))
                        lo,hi = np.quantile(pp[draws].mean(1),[.025,.975])
                        rows.append(dict(run_id=cfg['run_id'],head=h,group=group,seed=seed,arm=arm,reference=ref,
                            n=d.size,correct=a[sel].sum(),accuracy=a[sel].mean(),fixes=(d>0).sum(),
                            losses=(d<0).sum(),pp=pp.mean(),lo=lo,hi=hi))
    return {'summary.csv':g.csv_bytes([r for r in rows if r['group'] in ('original','noise','other','all10','deformations','added5','alternate2','shifted')]),
            'per_corruption.csv':g.csv_bytes([r for r in rows if r['group'] in KINDS])}


if __name__=='__main__':
    dest,sha,deadline = sys.argv[1:]
    out = Path(dest)
    run(out,sha,float(deadline))
    for name,body in recount(lambda n:(out/n).read_bytes()).items():
        g.store.sealed(out/name,body)
    print('PILOT_VERIFIED',out.name,flush=True)
