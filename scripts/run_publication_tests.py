"""B1 paired Point2Vec experiments. Run in the verified cf_point2vec environment."""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_diffusion import sample, verify_gamma
from cloudfixer_rotation import OutputPose, clip_rotation, rotation_angle, pca_basis
from cloudfixer_store import sha
from scripts import publication_protocol as protocol
from scripts import run_scan_t50 as scan
from scripts.run_cloudfixer_scan import xyz_dataset
from scripts.cloudfixer_surface_four_runtime import (
    AUTHOR_STATES, assert_origin, host_rng, score_clouds, shared_trajectory, tensor_hash)
from scripts.run_cloudfixer_point2vec import (
    CF_OPTIONS, POLICIES, deterministic_proximal, load_head, model_hash, timed)
from scripts.setup_cloudfixer_point2vec_colab import check_inputs, runtime_identity, sha as file_sha
from scripts.surface_grid_geometry import GridConfig, GridPose

SHAPE = 'diffusion_model_transformer_shapenet.npy'


def setup(args):
    if args.task == 'scan':
        spec, directory, labels, _ = scan.load_inputs(args)
        env = scan.Geometry(args, spec, directory, labels)
        if args.prior == 'shapenet':
            path = args.assets / 'checkpoints' / SHAPE
            expected = json.loads((ROOT/'knowledge/evidence/pointda10_scannet_t50_20261201/official_assets.json').read_bytes())
            if file_sha(path) != expected['files'][SHAPE]['sha256']:
                raise ValueError('Unverified ShapeNet checkpoint')
            state = torch.load(path, map_location='cpu', weights_only=True)
            if (state.keys() != env.prior.state_dict().keys()
                    or {k for k in state if not k.startswith('dynamics.')} != {'gamma.gamma', 'buffer'}
                    or not torch.equal(state['gamma.gamma'], env.prior.gamma.gamma.detach().cpu())):
                raise ValueError('Incompatible XYZ weights or gamma')
            env.prior.dynamics.load_state_dict({k[9:]: v for k, v in state.items()
                                                if k.startswith('dynamics.')}, strict=True)
        return env
    if args.prior != 'modelnet40':
        raise ValueError('ModelNet pilot uses the original prior')
    device = scan.gpu_setup('geometry')
    manifest = args.assets / 'manifest.json'
    spec = json.loads(manifest.read_bytes())
    checkpoint = args.official/'checkpoints'/spec['classifier']['classifier_filename']
    check_inputs(args.official, manifest, checkpoint)
    device['point2vec_environment'] = runtime_identity()
    diffusion = args.official/'checkpoints/diffusion_model_transformer_modelnet40.npy'
    if file_sha(diffusion) != spec['diffusion_sha256']:
        raise ValueError('Wrong diffusion checkpoint')
    directory = Path('/content/3DD-TTA/data/modelnet40_c')
    for name, digest in spec['dataset_files'].items():
        if file_sha(directory/name) != digest:
            raise ValueError('ModelNet array mismatch ' + name)
    labels = np.load(directory/'label.npy', allow_pickle=False).reshape(-1)
    if labels.shape != (2468,) or set(labels.tolist()) != set(range(40)):
        raise ValueError('Invalid labels')
    os.chdir(args.official)
    sys.path.insert(0, str(args.official))
    import adapt
    from utils import pc_utils
    assert_origin(adapt, args.official/'adapt.py')
    assert_origin(sys.modules[adapt.ModelNet40C.__module__], args.official/'datasets/dataloader.py')
    assert_origin(pc_utils, args.official/'utils/pc_utils.py')
    head = load_head(checkpoint, spec['classifier'])
    prior = adapt.get_model(SimpleNamespace(model='transformer', probabilistic_model='diffusion',
        diffusion_steps=500, diffusion_noise_schedule='polynomial_2', diffusion_noise_precision=1e-5,
        diffusion_loss_type='l2'), torch.device('cuda'))
    intended = prior.gamma.gamma.detach().clone()
    prior.load_state_dict(torch.load(diffusion, map_location='cpu', weights_only=True), strict=True)
    device['gamma'] = verify_gamma(prior.gamma.gamma, intended)
    prior = prior.cuda().eval().requires_grad_(False)
    if model_hash(prior) != AUTHOR_STATES['prior']:
        raise ValueError('Frozen prior state mismatch')
    return SimpleNamespace(prior=prior, head=head, models=dict(prior=prior, point2vec=head),
                           directory=directory, labels=labels, pc=pc_utils, device_info=device, adapt=adapt)


def use_dgcnn(env, root):
    from pointnet2_ops import pointnet2_utils
    from scripts import eval_multibackbone_source as src

    manifest = json.loads((ROOT/'cfgs/confirm_dgcnn.json').read_bytes())
    for name, digest in manifest['files'].items():
        if file_sha(root/name) != digest:
            raise ValueError('DGCNN source or weights mismatch: ' + name)
    cfg = dict(manifest['config'], asset_root=str(root))
    model = src.load_classifier(cfg, manifest)
    if src.state_hash(model) != manifest['state']:
        raise ValueError('Unexpected frozen DGCNN state')

    def fps(points, count):
        idx = pointnet2_utils.furthest_point_sample(points.contiguous(), count)
        return pointnet2_utils.gather_operation(points.transpose(1,2).contiguous(), idx).transpose(1,2).contiguous()

    def forward(x):
        points = env.pc.rotate_shape_tensor(env.pc.scale_to_unit_cube_torch(x), 'x', np.pi/2)
        pos, features = src.preprocess(points.contiguous(), cfg, fps)
        return model(pos, features=features)

    env.device_info['dgcnn'] = dict(classifier=cfg, state=manifest['state'],
                                    native=src.file_identity(Path(pointnet2_utils._ext.__file__)))
    env.head = forward
    env.models = dict(prior=env.prior, dgcnn=model)


def array_path(env, condition):
    name = 'original' if condition in protocol.ROTATIONS else condition
    return env.directory / ('data_' + name + '.npy')


def dataset(env, condition):
    points = np.load(array_path(env, condition), mmap_mode='r', allow_pickle=False)
    if len(points) != len(env.labels) or points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError('Unexpected point array dimensions')
    name = 'original' if condition in protocol.ROTATIONS else condition.rsplit('_', 1)[0]
    return xyz_dataset(env.adapt, points, env.labels, name)


def item(env, data, condition, seed, ident):
    rng = seed * 100003 + ident
    with host_rng():
        np.random.seed(rng)
        xyz, label, valid, indices = data[ident]
    if int(np.asarray(label).item()) != env.labels[ident]:
        raise ValueError('Item label mismatch')
    x = torch.as_tensor(xyz, device='cuda', dtype=torch.float32)[None]
    mask = torch.as_tensor(valid, device='cuda').reshape(1, -1)
    ind = torch.as_tensor(indices, device='cuda').reshape(1, -1)
    original = torch.tensor(data.pc_list[ident], device='cuda', dtype=x.dtype)[None]
    raw = env.pc.rotate_shape_tensor(original, 'x', -np.pi/2).contiguous()
    rotation = protocol.transform(condition, ident)
    if condition in protocol.ROTATIONS:
        x = x @ x.new_tensor(rotation)
        if condition.startswith('noisy_'):
            noise = np.random.default_rng(920000+ident).normal(0, .02, tuple(x.shape))
            x = x + x.new_tensor(noise)
        # Recreate the same corruption in the pre-standardization scale.
        raw = raw @ raw.new_tensor(rotation)
        if condition.startswith('noisy_'):
            raw = raw + raw.new_tensor(noise) * (original.std()/torch.tensor(xyz, device='cuda', dtype=x.dtype).std())
    return (rng, x, mask, ind), raw, rotation


def propose(name, q, x, mask, ind):
    row = {}
    low, high, cap = protocol.LIMITS.get(name, protocol.LIMITS['D'])
    if name == 'B':
        pose = OutputPose(x, mask, ind, 'pose_pca_t50')
    else:
        pose = GridPose(q if name == 'C' else x, mask, ind, GridConfig(min_angle=low, max_angle=high))
    trial = pose.pca(x if name == 'F' else q, row)
    if trial is None:
        return None, row['reason']
    angle = rotation_angle(trial)
    if angle <= 1e-6:
        return None, 'unstable'
    return clip_rotation(trial, angle, math.radians(cap)), 'accepted'


def cosine_cf(adapt):
    """One controlled edit in memory. The original author module is untouched."""
    src = inspect.getsource(adapt.cloudfixer)
    linear = 'args.lam_h * (1 - iter / args.n_update) + args.lam_l * iter / args.n_update'
    if src.count(linear) != 1:
        raise ValueError('Unrecognized CloudFixer lambda schedule')
    cosine = 'args.lam_l + (args.lam_h-args.lam_l)*(1+math.cos(math.pi*iter/args.n_update))/2'
    scope = dict(vars(adapt), math=math)
    exec(compile(src.replace(linear, cosine), 'controlled_cosine_cf.py', 'exec'), scope)
    return scope['cloudfixer']


def read_batch(head, cloud, seed):
    with torch.no_grad(), host_rng(), torch.random.fork_rng(devices=[0] if cloud.is_cuda else []):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        return head(cloud.contiguous())


def read(head, cloud, seed):
    return read_batch(head, cloud, seed)[0]


def standard(env, record, classes):
    clouds, seeds, updates = shared_trajectory(env.prior, [record])
    logits = score_clouds(env.head, clouds, seeds, num_classes=classes)[0]
    return clouds, seeds, updates[0], logits


def plain_repair(env, record, name, steps):
    rng, x, mask, ind = record
    with host_rng(), torch.random.fork_rng(devices=[0] if x.is_cuda else []):
        random.seed(rng)
        np.random.seed(rng)
        torch.manual_seed(rng)
        fn = env.cosine if name == 'cosine' else env.adapt.cloudfixer
        options = SimpleNamespace(**dict(CF_OPTIONS, n_update=steps))
        return fn(options, env.parallel, x, mask.unsqueeze(-1), ind).detach()


def plain(env, record, seed, name, steps):
    return read(env.head, plain_repair(env, record, name, steps), seed)


@torch.no_grad()
def residual_geometry(x, rotation, poses):
    """Bidirectional nearest-point error for the remaining pose, in RMS-radius units."""
    if np.array_equal(rotation, np.eye(3)):
        return np.zeros(len(poses))
    centered = x - x.mean(1, keepdim=True)
    base = centered @ x.new_tensor(rotation.T.copy())
    scale = centered.square().sum(-1).mean().sqrt().clamp_min(1e-8)
    values = []
    for pose in poses:
        distances = torch.cdist(centered @ pose, base)
        values.append(.5*(distances.min(-1).values.mean()+distances.min(-2).values.mean())/scale)
    return torch.stack(values).cpu().numpy()


def evaluate(env, record, raw, rotation, arms, cf, *, order_shift=None):
    rng, x, mask, ind = record
    k = 15 if len(env.labels) == 581 else 40
    metrics = {}

    def measure(name, fn, *args):
        result, sec, memory = timed(lambda: fn(*args))
        metrics[name] = (sec*1000, memory)
        return result

    # Precompute the terminal FPS seed when CF is scheduled before the trajectory.
    if order_shift is not None:
        generator = torch.Generator(device='cpu').manual_seed(rng)
        if not x.is_cuda:
            torch.randn(x.shape, generator=generator, dtype=x.dtype)
        terminal_seed = torch.randint(2**31, (501,), generator=generator, device='cpu')[0].item()
    methods = ['D', *cf]
    i = order_shift or 0
    results = {}
    for name in methods[i:] + methods[:i]:
        if name == 'D':
            clouds, seeds, update, d = measure('D', standard, env, record, k)
            probes = [seeds[0][j] for j in protocol.PROBES]
            if order_shift is not None and terminal_seed != probes[-1]:
                raise ValueError('Unmatched classifier seed')
            terminal_seed = probes[-1]
            if order_shift is None:
                raw_score = measure('raw', read, env.head, raw, terminal_seed)
                frame_score = measure('frame', read, env.head, x, terminal_seed)
        else:
            results[name] = measure(name, plain, env, record, terminal_seed, name, cf[name])
    if order_shift is not None:
        raw_score = measure('raw', read, env.head, raw, terminal_seed)
        frame_score = measure('frame', read, env.head, x, terminal_seed)
    fixed = [results[name] for name in cf]
    measured = [metrics[name] for name in ['D', 'raw', 'frame', *cf]]
    terminal = score_clouds(env.head, clouds[:, -1:].expand_as(clouds), seeds, num_classes=k)[0]
    identity = torch.eye(3, device=x.device, dtype=x.dtype)
    motion = x.new_tensor(update['pose'])
    with torch.no_grad(), deterministic_proximal(), torch.random.fork_rng(devices=[0] if x.is_cuda else []):
        torch.manual_seed(rng)
        noise = torch.randn_like(x)
        if torch.randint(2**31, (501,), device='cpu').tolist() != seeds[0]:
            raise ValueError('Probe RNG mismatch')
        def trajectory(change=None, tau=.1):
            views, meta = sample(env.prior, x, mask, noise, output_rotation=change,
                                 **dict(POLICIES['proximal_pm'], tau=tau))
            if meta['denoiser_calls'] != 9 or tuple(meta['candidate_indices']) != protocol.PROBES:
                raise ValueError('Invalid schedule')
            return views
        captured = []
        def capture(t, q, ref):
            if t == 50:
                captured.append(q)
        base = trajectory(capture)
        q, = captured
        def score(views):
            return score_clouds(env.head, views, seeds, num_classes=k)[0]
        a = score(base)
        if update['reason'] != 'accepted' and (not torch.equal(base, clouds) or not torch.equal(a, d)):
            raise ValueError('Rejected D differs from an independent no-pose run')
        check, why = propose('D', q, x, mask, ind)
        if why != update['reason'] or not torch.equal(identity if check is None else check, motion):
            raise ValueError('Controlled pose differs from frozen D')
        valid = OutputPose(x, mask, ind, 'pose_pca_t50').valid
        basis, _ = pca_basis(q[0, valid].double().cpu().numpy())
        rows = {'A': (identity, 'disabled', a), 'D': (motion, why, d)}
        cache = {p.cpu().numpy().tobytes(): logits for p, _, logits in rows.values()}
        for name in arms:
            if name in rows:
                continue
            if name == 'E':
                rows[name] = (motion, why, score(base @ motion) if why == 'accepted' else a)
            elif name == 'tau02':
                pose = OutputPose(x, mask, ind, 'pose_pca_surface_t50')
                logits = score(trajectory(pose.update, .2))
                rows[name] = (pose.pose, pose.updates[0]['reason'], logits)
            else:
                delta, reason = propose(name, q, x, mask, ind)
                if delta is None:
                    rows[name] = (identity, reason, a)
                    continue
                key = delta.cpu().numpy().tobytes()
                if key not in cache:
                    cache[key] = score(trajectory(lambda t, clean, ref: delta if t == 50 else None))
                rows[name] = (delta, reason, cache[key])
    poses, reasons, logits = zip(*(rows[name] for name in arms))
    return dict(logits=torch.stack(logits).cpu().numpy(), cf=torch.stack(fixed).cpu().numpy(),
                source=torch.stack([raw_score, frame_score]).cpu().numpy(), terminal3=terminal.cpu().numpy(),
                input_sha=tensor_hash(x, mask, ind, noise), transform=rotation, probe_seeds=probes,
                residual_nn=residual_geometry(x, rotation, poses),
                pose=torch.stack(poses).cpu().numpy(), reason=reasons, proposal=protocol.degrees(basis),
                applied=[math.degrees(rotation_angle(p)) for p in poses],
                ms=np.array(measured)[:, 0], peak_mib=np.array(measured)[:, 1])


def calibrate(env, task, prior, base, boot):
    free, total = torch.cuda.mem_get_info()
    print('B1 latency protocol, free/total bytes', free, total, flush=True)
    path = base/'calibration.json'
    restored = json.loads(scan.contents(base, path.name)) if path.exists() and scan.sidecar(path).exists() else None
    measurements = []
    for cond in ('background_5', 'upsampling_5', 'rotation_5'):
        data = dataset(env, cond)
        for i in (0, 1, 2):
            record, raw, rotation = item(env, data, cond, 0, i)
            row = evaluate(env, record, raw, rotation, protocol.ARMS[task], {'CF': 30})
            if i:
                measurements.append(row['ms'])
    ms = np.median(measurements, axis=0)
    count = int(np.clip(np.rint(30 * (ms[0]-ms[2])/max(ms[3]-ms[2], .001)), 1, 30))
    if path.exists() and not restored:
        orphan = json.loads(path.read_bytes())
        if set(orphan) != {'short', 'median_ms', 'boot'} or not 1 <= orphan['short'] <= 30:
            raise ValueError('Invalid calibration')
        scan.seal_json(base, path.name, orphan)
        restored = orphan
    if restored:
        count = restored['short']
    elif prior != 'modelnet40' or not 1 <= count <= 30:
        raise ValueError('Calibrate on ModelNet weights first')
    else:
        scan.seal_json(base, path.name, dict(short=count, median_ms=ms.tolist(), boot=boot))
    print('WARMUP', ms.tolist(), 'short CF steps', count, flush=True)
    return count, dict(free=free, total=total, warmup_ms=ms.tolist())


def run(args):
    if not Path('/content/drive').is_mount() or not args.out.resolve().is_relative_to(
            Path('/content/drive/MyDrive/thesis/result/publication_tests_20261215')):
        raise RuntimeError('Verified Drive mount required')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    args.output = args.out/'input_audit'
    if args.task == 'scan' and args.panel != 'base':
        raise ValueError('Only the locked Scan panel is available')
    if args.head and (args.task != 'pose' or not args.confirm):
        raise ValueError('Balanced controls require disjoint ModelNet40-C inputs')
    if args.panel in ('signed','timing') and not args.head:
        raise ValueError('Select a confirmation head')
    env = setup(args)
    if args.head == 'dgcnn':
        use_dgcnn(env, args.assets/'dgcnn')
    env.parallel = torch.nn.DataParallel(env.prior).eval()
    env.cosine = cosine_cf(env.adapt)
    weights = scan.verify_frozen(env.models)
    output = args.out/args.prior/(args.panel + ('_confirm' if args.confirm else ''))
    ids = protocol.ids_for(args.task, args.confirm)
    arms = protocol.ARMS[args.task]
    conditions = protocol.PANELS[args.panel]
    arrays = {array_path(env, c) for c in conditions}
    short, memory = calibrate(env, args.task, args.prior, args.out, boot)
    cf = dict(CF=30, short=short)
    if args.head:
        cf = dict(CF=30, cf9=9, cf10=10)
    elif args.task == 'pose' and args.panel == 'base':
        cf['cosine'] = 30
    key = str(time.time_ns())
    run_id = '20261215T203248Z_' + args.task + '_' + args.prior + '_' + output.name
    spec = dict(schema=1, run_id=run_id, task=args.task, panel=args.panel, prior=args.prior, confirmation=args.confirm,
                ids=ids.tolist(), seeds=protocol.SEEDS, conditions=conditions, bs=1, block=protocol.BLOCK,
                arms=arms, limits=protocol.LIMITS, probes=protocol.PROBES, weights=weights,
                schedule=POLICIES['proximal_pm'], cf=cf, options=CF_OPTIONS, tau02=.2,
                timings=['D', 'raw', 'frame', *cf],
                denoiser_calls=dict(D=9, raw=0, frame=0, **cf),
                classifier_calls=dict(D=3, raw=1, frame=1, **{k: 1 for k in cf}),
                dataset={p.name: file_sha(p) for p in arrays},
                source_sha256=args.package_sha, versions={k: env.device_info[k] for k in ('python', 'torch', 'numpy', 'cuda', 'cudnn')})
    if args.head:
        spec.update(head=args.head, order='cyclic by within-seed position + seed, raw and frame last',
                    run_id='20261217T074035Z_'+args.head+'_'+output.name)
    digest = scan.seal_json(output, 'config.json', spec)
    scan.seal_json(output, 'environment_'+key+'.json', dict(boot=boot, memory=memory, device=env.device_info,
                    argv=sys.argv, deadline_epoch=args.deadline_epoch, config=digest))
    blocks = {}
    start_time = time.monotonic()
    for cond in conditions:
        data = dataset(env, cond)
        for seed in protocol.SEEDS:
            for start in range(0, len(ids), protocol.BLOCK):
                scan.deadline(args)
                group = ids[start:start+protocol.BLOCK]
                name = f'{cond}_s{seed}_b{start:03d}.npz'
                expected = dict(ids=group, labels=env.labels[group], task=args.task, prior=args.prior,
                                condition=cond, seed=seed, arms=arms, cf_names=list(cf), config=digest)
                def compute():
                    rows = []
                    for offset, ident in enumerate(group):
                        scan.deadline(args)
                        record, raw, rotation = item(env, data, cond, seed, int(ident))
                        shift = (start+offset+seed) % (len(cf)+1) if args.head else None
                        rows.append(evaluate(env, record, raw, rotation, arms, cf, order_shift=shift))
                    return {k: np.stack([v[k] for v in rows]) for k in rows[0]}
                row, h = scan.publish_block(output, name, expected, compute, protocol.validate, producer_boot=boot)
                if sha(scan.contents(output, name)) != h:
                    raise IOError('Drive payload readback mismatch')
                blocks[name] = h
                print('SEALED', len(blocks), name, h, 'elapsed', round(time.monotonic()-start_time, 2),
                      'median_ms', np.median(row['ms'], axis=0).round(1).tolist(), flush=True)
    if weights != scan.verify_frozen(env.models):
        raise ValueError('Weights changed')
    scan.seal_json(output, 'complete.json', dict(config=digest, blocks=blocks))
    print('PUBLICATION_PANEL_VERIFIED', output, digest, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=protocol.N)
    p.add_argument('prior', choices=['modelnet40', 'shapenet'])
    p.add_argument('panel', choices=protocol.PANELS)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--official', type=Path, required=True)
    p.add_argument('--head', choices=['point2vec', 'dgcnn'])
    p.add_argument('--confirm', action='store_true')
    p.add_argument('--package-sha', required=True)
    p.add_argument('--deadline-epoch', type=float, required=True)
    run(p.parse_args())
