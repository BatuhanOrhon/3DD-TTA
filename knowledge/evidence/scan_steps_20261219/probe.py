"""Paired ScanObjectNN-C noise and proximal controls using fixed early and late views."""
from pathlib import Path
import io
import json
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'knowledge/evidence/scan_gap_20261202')]
from scripts import scan_gsd_readouts as g
from scripts.cloudfixer_surface_four_runtime import AUTHOR_STATES, model_hash, deterministic_proximal
from paired_probe import (SEED, CONDITIONS, OutputPose, SURFACE_ARM, POLICIES, author_definitions,
                          author_prior, official_item, sample, scan_archive)

IDS = np.sort(np.random.default_rng(SEED).choice(g.N, 32, replace=False))
KINDS = (*CONDITIONS, 'background')
EXTRA = tuple(c for c in g.CONDITIONS[1:] if c not in KINDS)
HEADS = ('curvenet', 'dgcnn')
TAGS = ('author', 'local')
BASE = ('source', 'cf30', 'noisy80', 'pre80', 'post80', 'pre50', 'post50')
CHAINS = ('d', 'no_pose', 'zero_noise', 'no_scd', 'archived')
VIEWS = (*BASE, *(f'{a}_{t}' for a in CHAINS for t in (20, 10, 0)))
ALL = tuple(g.CONDITIONS[1:])
ZERO_BASE = ('source', 'cf30', 'zero_input', 'zero_pre80', 'zero_post80', 'zero_pre50', 'zero_post50')
ZERO_CHAINS = ('zero_d', 'zero_off', 'archived')
ZERO_VIEWS = (*ZERO_BASE, *(f'{a}_{t}' for a in ZERO_CHAINS for t in (20, 10, 0)))


@torch.no_grad()
def trajectory(prior, x, mask, idx, noise, ops, *, zero_start=False):
    if zero_start:
        noise = torch.zeros_like(noise)
    trace = []
    pose = OutputPose(x, mask, idx, SURFACE_ARM)
    def observe(t, state, pre, clean, alpha, sigma):
        if t == 80:
            trace.extend((state / alpha, pre, clean))
        if t == 50:
            trace.extend((pre, clean))
    def rotate(t, pre, ref):
        return pose.update(t, pre, ref) if t == 50 else None
    policy = POLICIES['proximal_pm']
    with deterministic_proximal():
        on, meta = sample(prior, x, mask, noise, output_rotation=rotate, observe=observe, **policy)
        if meta['candidate_indices'] != [20, 10, 0] or len(trace) != 5 or len(pose.updates) != 1:
            raise ValueError('Trajectory mismatch')
        off, _ = sample(prior, x, mask, noise, **policy)
        accepted = pose.updates[0]['reason'] == 'accepted'
        if not accepted:
            torch.testing.assert_close(on, off, rtol=0, atol=0)
        frames = [*trace, on[0], off[0]]
        if not zero_start:
            zero, _ = sample(prior, x, mask, torch.zeros_like(noise), **policy)
            plain, _ = sample(prior, x, mask, noise, **dict(policy, tau=0.))
            frames.extend((zero[0], plain[0]))
        frames = torch.cat(frames)
        def frame(v):
            return ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](v[None]), 'x', np.pi/2)
        return torch.cat([frame(v) for v in frames]).cpu().numpy(), accepted


def read_assets(official, inputs, device):
    archive, spec = scan_archive(inputs)
    with archive:
        prior = author_prior(official, archive, spec, device)
    if model_hash(prior) != AUTHOR_STATES['prior']:
        raise ValueError('Prior mismatch')
    ops = author_definitions(official/'utils/pc_utils.py', ('rotate_shape_tensor', 'scale_to_unit_cube_torch'),
                             dict(np=np, torch=torch))
    return prior, official_item(official), ops


def materialize(raw, y, kind, ident, assets, device, *, zero_start=False):
    prior, item, ops = assets
    ds = SimpleNamespace(pc_list=raw, label_list=y, corruption=kind, rotate=True, jitter=False,
                         random_rotation=False, subsample=2048)
    np.random.seed(int(ident))
    x, label, mask, index = item(ds, int(ident))
    if label != y[ident]:
        raise ValueError('Wrong object')
    x = torch.as_tensor(x, device=device, dtype=torch.float32)[None]
    mask = torch.as_tensor(mask, device=device).reshape(1, -1).bool()
    idx = torch.as_tensor(index, device=device).reshape(1, -1)
    torch.manual_seed(int(ident))
    return trajectory(prior, x, mask, idx, torch.randn_like(x), ops, zero_start=zero_start)


def validate(r, views=VIEWS):
    x = r['logits']
    if (x.shape != (2, 2, len(views), len(IDS), 15) or not np.isfinite(x).all()
            or x.dtype != np.float32 or not np.array_equal(r['ids'], IDS)
            or np.shape(r['accepted']) != IDS.shape or np.shape(r['labels']) != IDS.shape
            or not np.isin(r['labels'], np.arange(15)).all()
            or not all(0 < r[k] < np.inf for k in ('peak_mib', 'seconds'))
            or not (0 <= r['max_abs_delta'] < np.inf)):
        raise ValueError('Invalid step packet')


def votes(scores):
    zero = len(scores) == len(ZERO_VIEWS)
    ok = dict(zip(ZERO_BASE if zero else BASE, scores.argmax(-1)))
    for i, name in enumerate(ZERO_CHAINS if zero else CHAINS):
        offset = len(BASE) + 3*i
        group = scores[offset:offset+3]
        if i == 0:
            prefix = 'zero_' if zero else ''
            ok.update(zip([prefix+t for t in ('t20','t10','t0')], group.argmax(-1)))
        ok[name] = g.probabilities(group).mean(0).argmax(-1)
    return ok



def run(data, out, package, cutoff, *, extra=False, zero_start=False):
    kinds = EXTRA if extra else KINDS
    folder_name = 'scan_steps_extra_20261219' if extra else 'scan_steps_20261219'
    views_plan = ZERO_VIEWS if zero_start else VIEWS
    if zero_start:
        kinds, folder_name = ALL, 'scan_steps_zero_20261219'
    from scripts.diagnose_decoded_spectral import apply_backend_policy
    drive = Path('/content/drive')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    gpu = torch.cuda.get_device_name()
    if ('A100' not in gpu or not drive.is_mount() or torch.cuda.device_count() != 1
            or out.resolve().parent != drive/'MyDrive/thesis/result'/folder_name):
        raise ValueError('Unexpected runtime')
    backend = apply_backend_policy('controlled')
    inputs = Path('/content/lion_scan_inputs.zip')
    if g.report.file_sha(inputs) != g.scan.ASSETS['input_sha256']:
        raise ValueError('Wrong input receipt')
    for p, h in [('cf.zip', g.report.CF_ARCHIVE_SHA), ('t50.zip', g.T50_SHA)]:
        if g.report.file_sha(data / p) != h:
            raise ValueError('Wrong archive')
    assets = read_assets(ROOT/'official', inputs, 'cuda')
    models = {head:[g.load_model(head,t,data/'model') for t in TAGS] for head in HEADS}
    def states():
        return [model_hash(assets[0])] + [g.scan.source.state_hash(m) for pair in models.values() for m in pair]
    frozen = states()
    folder = Path('data/scanobjectnn_c')
    y = np.load(folder/'label.npy', allow_pickle=False).reshape(-1)
    key = g.store.seal_json(out,'config.json',dict(run_id=out.name, package=package, input=g.scan.ASSETS['input_sha256'],
         ids=IDS.tolist(), heads=HEADS, tags=TAGS, views=views_plan, policy=POLICIES['proximal_pm'], conditions=kinds,
         seed=SEED, bootstrap_seed=g.DRAWS, states=frozen, cf=g.report.CF_ARCHIVE_SHA, t50=g.T50_SHA))
    memory = torch.cuda.mem_get_info()
    g.store.seal_json(out, f'env_{time.time_ns()}.json', dict(boot=boot, gpu=gpu, memory=memory, torch=str(torch.__version__),
                    cuda=torch.version.cuda, python=sys.version, command=sys.argv, backend=backend))
    print('MEMORY', memory, flush=True)
    def load(name):
        if g.report.file_sha(folder/name) != g.scan.ASSETS['files']['data/scanobjectnn_c/'+name]['sha256']:
            raise ValueError('Scan input changed')
    load('label.npy')
    largest = 'upsampling' if extra or zero_start else 'background'
    load(f'data_{largest}_5.npy')
    warm = g.store.scan.load_points(folder,largest)
    materialize(warm, y, largest, IDS[0], assets, 'cuda', zero_start=zero_start)
    for h in HEADS:
        w = g.measure(h, models[h], warm[IDS], [])
        print('WARM', h, w['seconds'], w['peak_mib'], flush=True)
    completed = {}
    with ZipFile(data/'cf.zip') as old, ZipFile(data/'t50.zip') as new:
        for kind in kinds:
            load(f'data_{kind}_5.npy')
            raw = g.store.scan.load_points(folder,kind)
            meta = dict(config=key, condition=kind, ids=IDS, labels=y[IDS], raw_sha=g.sha(raw[IDS].tobytes()))
            def compute():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                series, flags, cache = [], [], {}
                for i in IDS:
                    if time.time() >= cutoff or not drive.is_mount():
                        raise RuntimeError('Drive or deadline')
                    begin = int(i//32)*32
                    if begin not in cache:
                        ids = np.arange(begin, min(begin+32, g.N))
                        cache[begin] = g.repairs(old, new, data, kind, ids, y, raw.shape[1])
                    cf,a,b,c = (v[i-begin] for v in cache[begin])
                    views, accepted = materialize(raw, y, kind, i, assets, 'cuda', zero_start=zero_start)
                    series.append(np.concatenate([cf[None], views, np.stack([a,b,c])]))
                    flags.append(accepted)
                peak = torch.cuda.max_memory_allocated()/2**20
                values = np.stack(series,axis=1)
                logits = []
                for h in HEADS:
                    m = g.measure(h, models[h], raw[IDS], list(values))
                    peak = max(peak,m['peak_mib'])
                    logits.append(m['logits'][:, [0, *range(len(g.fields(h,'original')),m['logits'].shape[1])]])
                if zero_start:
                    # The first state divided by alpha must reproduce the framed observation.
                    x = raw[IDS] - raw[IDS].mean(1, keepdims=True)
                    frame = x / np.linalg.norm(x, axis=-1, keepdims=True).max(1, keepdims=True)
                    delta = np.abs(values[1] - frame)
                    if delta.max() > 3e-5:
                        raise ValueError('Zero start changed the observation')
                else:
                    delta = np.abs(values[6:9] - values[-3:])
                return dict(logits=np.stack(logits), accepted=np.array(flags), seconds=time.monotonic()-start,
                            peak_mib=peak, max_abs_delta=delta.max(), mean_abs_delta=delta.mean())
            name = kind+'.npz'
            row, h = g.store.publish_block(out,name,meta,compute,lambda r: validate(r, views_plan),producer_boot=boot)
            assert g.sha(g.store.contents(out,name)) == h
            completed[name] = h
            print('SEALED',time.strftime('%FT%TZ',time.gmtime()),kind,row['seconds'],row['peak_mib'],
                  row['max_abs_delta'],flush=True)
    if frozen != states():
        raise ValueError('Frozen weights changed')
    g.store.seal_json(out,'complete.json',dict(config=key, blocks=completed))



def read_panel(read, *, classes=False):
    config = g.checked(read,'config.json')
    cfg = json.loads(config)
    kinds = EXTRA if cfg['conditions'] == list(EXTRA) else KINDS
    if cfg['conditions'] == list(ALL):
        kinds = ALL
    views = ZERO_VIEWS if kinds == ALL else VIEWS
    if (cfg['views'] != list(views) or cfg['heads'] != list(HEADS) or cfg['tags'] != list(TAGS)
            or cfg['ids'] != IDS.tolist() or cfg['conditions'] != list(kinds)
            or cfg['states'][0] != AUTHOR_STATES['prior'] or cfg['bootstrap_seed'] != g.DRAWS):
        raise ValueError('Wrong step config')
    blocks, panel = {}, {}
    labels = None
    for kind in kinds:
        name = kind+'.npz'
        data = g.checked(read,name)
        blocks[name] = g.sha(data)
        with np.load(io.BytesIO(data),allow_pickle=False) as b:
            r = dict(b)
        validate(r, views)
        if labels is None:
            labels = r['labels']
        if r['config'] != g.sha(config) or r['condition'] != kind or not np.array_equal(labels,r['labels']):
            raise ValueError('Step identity mismatch')
        for h, logits in zip(HEADS,r['logits']):
            for t, score in zip(TAGS,logits):
                pred = votes(score)
                panel[kind,h,t] = pred if classes else {k:v==labels for k,v in pred.items()}
    if json.loads(g.checked(read,'complete.json')) != dict(config=g.sha(config),blocks=blocks):
        raise ValueError('Wrong inventory')
    return cfg, panel, labels


def evaluate(run_id, panel, groups, comparisons=None):
    draws = np.random.default_rng(g.DRAWS).integers(len(IDS), size=(10000,len(IDS)))
    rows = []
    refs = dict(pre80='noisy80', post80='pre80', pre50='post80', post50='pre50', t20='post50', t10='t20',
                t0='t10', d='t0', no_pose='d', zero_noise='no_pose', no_scd='no_pose', archived='d')
    if comparisons:
        refs = comparisons
    elif 'zero_d' in panel[next(iter(panel))]:
        refs = dict(zero_d='archived', zero_off='zero_d', zero_post80='zero_pre80', zero_t20='zero_post50')

    for h in HEADS:
        for tag in TAGS:
            for group, conds in groups.items():
                for arm in (comparisons or panel[conds[0],h,tag]):
                    a = np.stack([panel[k,h,tag][arm] for k in conds])
                    for ref in (['source',refs[arm]] if arm in refs else ['source']):
                        b = np.stack([panel[k,h,tag][ref] for k in conds])
                        d = a.astype(float)-b
                        lo,hi = np.quantile(100*d.mean(0)[draws].mean(1),[.025,.975])
                        rows.append(dict(run_id=run_id,head=h,tag=tag,group=group,arm=arm,reference=ref,n=a.size,
                            correct=a.sum(),accuracy=a.mean(),fixes=(d>0).sum(),losses=(d<0).sum(),pp=100*d.mean(),lo=lo,hi=hi))
    return rows


def recount(read):
    cfg, panel, _ = read_panel(read)
    kinds = cfg['conditions']
    groups = {k:[k] for k in kinds}
    summary, subset = ('remaining10', EXTRA) if kinds == list(EXTRA) else ('four', CONDITIONS)
    if kinds == list(ALL):
        summary, subset = 'all15', ALL
    groups[summary] = subset
    rows = evaluate(cfg['run_id'], panel, groups)
    return {'summary.csv':g.csv_bytes([r for r in rows if r['group']==summary]), 'per_corruption.csv':g.csv_bytes(rows)}


def combine(first, extra, zero=None):
    cfg, panel, labels = read_panel(first, classes=zero is not None)
    other, add, new_labels = read_panel(extra, classes=zero is not None)
    fields = ('input', 'policy', 'states', 'cf', 't50', 'seed', 'ids', 'heads', 'tags', 'views', 'bootstrap_seed')
    if (any(cfg[k] != other[k] for k in fields) or not np.array_equal(labels, new_labels)
            or cfg['conditions'] != list(KINDS) or other['conditions'] != list(EXTRA)
            or set(panel) & set(add) or set(KINDS + EXTRA) != set(g.CONDITIONS[1:])):
        raise ValueError('Overlapping or incompatible panels')
    panel.update(add)
    noise = ('uniform', 'gaussian', 'impulse', 'upsampling')
    groups = dict(all15=g.CONDITIONS[1:], noise=noise, other=[c for c in g.CONDITIONS[1:] if c not in noise])
    run_id = cfg['run_id']+'+'+other['run_id']
    if zero is None:
        return g.csv_bytes(evaluate(run_id, panel, groups))
    control, new, zlabels = read_panel(zero, classes=True)
    if (control['conditions'] != list(ALL) or not np.array_equal(zlabels, labels)
            or any(cfg[k] != control[k] for k in fields if k != 'views')):
        raise ValueError('Zero-noise panel mismatch')
    for key, scores in new.items():
        baseline = panel[key]
        for a, b in [('source','source'), ('cf30','cf30'), ('archived','d'), ('zero_off','zero_noise')]:
            if not np.array_equal(scores[a], baseline[b]):
                raise ValueError('Mismatched prior decisions '+str(key))
        panel[key] = {k:v==labels for k,v in (baseline | scores).items()}
    contrasts = dict(zero_pre80='pre80', zero_post80='post80', zero_pre50='pre50', zero_post50='post50',
                     zero_t20='t20', zero_t10='t10', zero_t0='t0', zero_d='d', zero_off='no_pose')
    return g.csv_bytes(evaluate(run_id+'+'+control['run_id'], panel, groups, contrasts))


if __name__=='__main__':
    args = sys.argv[1:]
    extra, zero = args[-1:] == ['--extra'], args[-1:] == ['--zero-start']
    directory, dest, digest, end = args[:-1] if extra or zero else args
    out = Path(dest)
    run(Path(directory),out,digest,float(end),extra=extra,zero_start=zero)
    for name, body in recount(lambda k:(out/k).read_bytes()).items():
        g.store.sealed(out/name,body)
    print('STEPS_VERIFIED',out.name,flush=True)
