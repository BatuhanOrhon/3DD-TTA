#!/usr/bin/env python3
"""Run the frozen ScanObjectNN-C t50 surface baseline in its two original head environments."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import canonical, sha
from research_artifacts import CORRUPTIONS
from scripts import eval_multibackbone_source as source
from scripts import run_cloudfixer_scan as scan
from scripts.run_cloudfixer_surface_four import BLOCK_SIZE, batches, checked, disk_reader, predictions, sealed, sidecar

MANIFEST_SHA = '718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97'
PROBES = (20, 10, 0)
PROFILE_IDS = (0, 1, 2, 3)
CALIBRATION_SIZES = (1, 2, 4)
SOURCES = ('scripts/run_scan_t50.py', 'scripts/run_cloudfixer_scan.py', 'scripts/cloudfixer_surface_four_runtime.py',
           'scripts/run_cloudfixer_surface_four.py', 'scripts/run_cloudfixer_point2vec.py',
           'scripts/run_cloudfixer_multibackbone.py',
           'scripts/setup_cloudfixer_point2vec_colab.py', 'scripts/eval_multibackbone_source.py',
           'scripts/verify_multibackbone_pointmae_parity.py', 'cloudfixer_store.py', 'classifier_backbones.py',
           'cloudfixer_diffusion.py', 'pointcloud_proximal.py', 'cloudfixer_rotation.py', 'cloudfixer_background.py',
           'knowledge/evidence/cloudfixer_rotation_refocus_20261122/frame_check.py')


def deadline(args):
    if time.time() >= args.deadline_epoch:
        raise TimeoutError('Campaign deadline reached before starting next work unit')


def contents(root, name):
    return checked(disk_reader(root), name)


def seal_json(root, name, value):
    data = canonical(value)
    sealed(root / name, data)
    return sha(data)


def block_name(head, condition, start):
    return f'{head}_{condition}_{start:04d}.npz'


def publish_block(root, name, expected, compute, validate, *, producer_boot=None):
    """Recover a payload whose process stopped between its atomic write and its sidecar."""
    path = root / name
    if path.exists() or sidecar(path).exists():
        data = contents(root, name) if sidecar(path).exists() else path.read_bytes()
        with np.load(io.BytesIO(data), allow_pickle=False) as saved:
            if len(set(saved.files)) != len(saved.files):
                raise ValueError('Duplicate fields in ' + name)
            row = dict(saved)
    else:
        row = dict(compute(), **expected)
        if producer_boot is not None:
            row['producer_boot'] = producer_boot
        data = None
    if any(not np.array_equal(row[k], v) for k, v in expected.items()):
        raise ValueError('Block identity, IDs or labels mismatch: ' + name)
    validate(row)
    if data is None:
        data = scan.npz(**row)
    if not sidecar(path).exists():
        sealed(path, data)
    return row, sha(data)


def identity(head, condition, ids, labels, config, profile, runtime):
    return dict(head=head, condition=condition, ids=np.asarray(ids, dtype=np.int64), labels=labels[ids],
                config_sha256=config, profile_sha256=profile, runtime_sha256=runtime, probe_indices=PROBES)


def validate_scores(row):
    size = len(row['ids'])
    if any(np.asarray(row[k]).dtype.kind not in 'iu' or np.asarray(row[k]).shape != (size,)
           for k in ('ids', 'labels')):
        raise ValueError('Expected integer original IDs and labels')
    logits = np.asarray(row['logits'])
    if logits.shape != (size, 3, 15) or logits.dtype != np.float32 or not np.isfinite(logits).all():
        raise ValueError('Expected three finite float32 ScanObjectNN score vectors')
    for field in ('model_ms', 'peak_mib'):
        check_measurement(row, field, size)


def check_measurement(row, field, size):
    v = np.asarray(row[field])
    if v.shape != (size,) or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError('Invalid measurement: ' + field)


def validate_geometry(row, points):
    validate_scores(row)
    n = len(row['ids'])
    check_measurement(row, 'geometry_ms', n)
    clouds = np.asarray(row['clouds'])
    if clouds.dtype != np.float32 or clouds.shape != (n, 3, points, 3) or not np.isfinite(clouds).all():
        raise ValueError('Invalid classifier-frame candidate geometry')
    seeds = np.asarray(row['probe_seeds'])
    if seeds.shape != (n, 3) or seeds.dtype.kind not in 'iu' or np.any((seeds < 0) | (seeds >= 2**31)):
        raise ValueError('Invalid probe RNG seeds')
    pose = np.asarray(row['pose'])
    angle = np.asarray(row['angle_deg'])
    if (pose.shape != (n, 3, 3) or not np.isfinite(pose).all() or angle.shape != (n,)
            or not np.isfinite(angle).all() or np.any((angle < 0) | (angle > 30.001))
            or np.asarray(row['reason']).shape != (n,)
            or not set(np.asarray(row['reason']).tolist()) <= {'accepted', 'unstable', 'surface_support', 'surface_veto'}):
        raise ValueError('Invalid t50 pose diagnostics')


def concatenate(parts):
    return {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}


def verify_frozen(models):
    for model in models.values():
        if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
            raise ValueError('A model is unfrozen')
    return {k: source.state_hash(v) for k, v in models.items()}


def load_inputs(args):
    path = args.assets / 'manifest.json'
    if source.file_identity(path)['sha256'] != MANIFEST_SHA:
        raise ValueError('Expected the published five-head ScanObjectNN-C input manifest')
    spec = json.loads(path.read_bytes())
    for name, expected in spec['files'].items():
        source.verify_identity(source.asset_path(args.assets, name), expected)
    dataset = spec['datasets']['scanobjectnn_c']
    if spec['fulltest_manifest_sha256'] != scan.MANIFEST or (dataset['n_examples'], dataset['split']) != (581, 'main_split'):
        raise ValueError('Unexpected ScanObjectNN-C split')
    directory = args.assets / 'datasets/scanobjectnn_c'
    labels = np.load(directory / 'label.npy', allow_pickle=False)
    if labels.shape != (scan.N,) or labels.dtype.kind not in 'iu' or set(labels.tolist()) != set(range(15)):
        raise ValueError('Expected 581 labels covering the 15 Scan classes')
    sources = {f: source.file_identity(ROOT / f)['sha256'] for f in SOURCES}
    for folder in ('models_mate', 'tools', 'utils_mate'):
        sources.update({str(p.relative_to(ROOT)): source.file_identity(p)['sha256']
                        for p in sorted((ROOT / folder).rglob('*.py'))})
    config = dict(dataset='scanobjectnn_c', split='main_split', seed=0, severity=5, objects=scan.N,
                  corruptions=CORRUPTIONS, heads=scan.HEADS, block_size=BLOCK_SIZE, method='pose_pca_surface_t50',
                  probe_indices=PROBES, steps=8, start=80, tau=.1, retained=.95, denoiser_calls=9,
                  readout='equal mean of float64 class softmax probabilities', input_manifest_sha256=MANIFEST_SHA,
                  dataset_files=dataset['files'], author_commit=spec['author_commit'], source_files=sources,
                  checkpoint_sha256={k: v['sha256'] for k,v in spec['files'].items() if k.startswith('checkpoints/')},
                  rng='seed 0 + original ID for input and geometry; identical per-ID Torch probe seeds for all heads',
                  frame='native t20/t10/t0 -> official unit-sphere normalization and inverse X rotation; '
                        'Point2Vec applies the identical transform internally; four Scan heads use original adapters')
    return spec, directory, labels, seal_json(args.output, 'config.json', config)


def gpu_setup(stage):
    from scripts.run_cloudfixer_multibackbone import require_workspace_config
    require_workspace_config()
    import torch
    expected = 'cf_point2vec' if stage == 'geometry' else '3dd_tta_env'
    if Path(sys.prefix).name != expected or torch.cuda.device_count() != 1 or 'A100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected one A100 and ' + expected)
    setup = json.loads(Path('/content/cli_setup_verification.json').read_bytes())
    if setup.get('status') != 'passed' or setup.get('torch_cuda') != '12.1':
        raise ValueError('Canonical ten-cell setup verification is missing')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    hardware = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,driver_version',
                                        '--format=csv,noheader'], text=True).strip()
    return dict(driver=hardware.split(',')[-1].strip(), python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0),
                capability=torch.cuda.get_device_capability(0), total_memory=torch.cuda.get_device_properties(0).total_memory,
                cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'], tf32=False, cudnn_deterministic=True)


class Geometry:
    def __init__(self, args, spec, directory, labels):
        import torch
        from scripts.cloudfixer_surface_four_runtime import assert_origin, AUTHOR_STATES
        from scripts.setup_cloudfixer_point2vec_colab import check_inputs, load_scan_head, runtime_identity, SCAN_CHECKPOINT
        from scripts.run_cloudfixer_point2vec import model_hash
        from cloudfixer_diffusion import verify_gamma
        self.directory, self.labels = directory, labels
        self.device_info = gpu_setup('geometry')
        checkpoint = args.assets / 'checkpoints' / spec['point2vec_filename']
        check_inputs(args.official, args.assets / 'manifest.json', checkpoint)
        self.device_info['point2vec_environment'] = runtime_identity(SCAN_CHECKPOINT)
        os.chdir(args.official)
        sys.path.insert(0, str(args.official))
        import adapt
        from utils import pc_utils
        assert_origin(adapt, args.official / 'adapt.py')
        assert_origin(sys.modules[adapt.ModelNet40C.__module__], args.official / 'datasets/dataloader.py')
        assert_origin(pc_utils, args.official / 'utils/pc_utils.py')
        self.adapt, self.pc, self.condition = adapt, pc_utils, None
        self.head = load_scan_head(checkpoint)
        prior = adapt.get_model(SimpleNamespace(model='transformer', probabilistic_model='diffusion',
            diffusion_steps=500, diffusion_noise_schedule='polynomial_2', diffusion_noise_precision=1e-5,
            diffusion_loss_type='l2'), torch.device('cuda'))
        intended = prior.gamma.gamma.detach().clone()
        weights = torch.load(args.assets / 'checkpoints/diffusion_model_transformer_modelnet40.npy',
                             map_location='cpu', weights_only=True)
        prior.load_state_dict(weights, strict=True)
        self.device_info['gamma'] = verify_gamma(prior.gamma.gamma, intended)
        self.prior = prior.cuda().eval().requires_grad_(False)
        if model_hash(self.prior) != AUTHOR_STATES['prior']:
            raise ValueError('Frozen prior state differs from the surface baseline')
        self.models = dict(prior=self.prior, point2vec=self.head)

    def items(self, condition, ids):
        import torch
        from scripts.cloudfixer_surface_four_runtime import host_rng
        if self.condition != condition:
            self.raw = scan.load_points(self.directory, condition)
            self.dataset = scan.xyz_dataset(self.adapt, self.raw, self.labels, condition)
            self.condition = condition
        result = []
        for ident in ids:
            with host_rng():
                np.random.seed(int(ident))
                x, label, mask, indices = self.dataset[int(ident)]
            if np.asarray(label).item() != self.labels[ident]:
                raise ValueError('Official item changed the original label')
            result.append((int(ident), torch.from_numpy(x)[None].cuda().float(),
                           torch.from_numpy(mask).reshape(1, -1).cuda().bool(),
                           torch.from_numpy(indices).reshape(1, -1).cuda()))
        return result

    def frame(self, x):
        return self.pc.rotate_shape_tensor(self.pc.scale_to_unit_cube_torch(x), 'x', np.pi/2).contiguous()

    def evaluate(self, items, *, independent=False):
        import torch
        from cloudfixer_rotation import rotation_policy, SURFACE_ARM
        from scripts.cloudfixer_surface_four_runtime import shared_trajectory, score_clouds, host_rng
        from scripts.run_cloudfixer_point2vec import deterministic_proximal
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        clouds, seeds, updates = shared_trajectory(self.prior, items)
        b = len(clouds)
        with deterministic_proximal():
            framed = torch.stack([torch.cat([self.frame(view[None].contiguous()) for view in row]) for row in clouds])
        torch.cuda.synchronize()
        sampled = time.monotonic()
        logits = score_clouds(self.head, clouds, seeds, num_classes=15)
        torch.cuda.synchronize()
        ended = time.monotonic()
        peak = torch.cuda.max_memory_allocated() / 2**20
        if independent:
            ident, x, mask, indices = items[0]
            raw = torch.tensor(self.raw[ident], device=x.device, dtype=x.dtype)[None]
            torch.testing.assert_close(self.frame(x), self.pc.scale_to_unit_cube_torch(raw), atol=3e-5, rtol=3e-5)
            actual_frames = []
            def observe(module, args):
                actual_frames.append(args[0].detach().clone())
            hook = self.head.tokenizer.register_forward_pre_hook(observe)
            try:
                with torch.random.fork_rng(devices=[0]), host_rng():
                    torch.manual_seed(ident)
                    def direct(cloud):
                        seed = torch.initial_seed()
                        np.random.seed(seed)
                        random.seed(seed)
                        return self.head(cloud)
                    ref = rotation_policy(self.prior, direct, x, mask, indices, SURFACE_ARM)
            finally:
                hook.remove()
            if (b != 1 or ref.diagnostics['denoiser_calls'] != 9 or ref.diagnostics['classifier_calls'] != 3
                    or not torch.equal(ref.clouds, clouds) or not torch.equal(ref.logits, logits)
                    or not torch.equal(torch.stack(actual_frames, 1), framed)
                    or updates[0] != ref.diagnostics['updates'][0]):
                raise ValueError('Shared sampler disagrees with independent B1 t50, frame, pose or Point2Vec logits')
        return dict(clouds=framed.cpu().numpy(), logits=logits.cpu().numpy(),
                    probe_seeds=np.array([[s[t] for t in PROBES] for s in seeds], dtype=np.int64),
                    pose=np.array([u['pose'] for u in updates]), reason=np.array([u['reason'] for u in updates]),
                    angle_deg=np.array([u['applied_degrees'] for u in updates]),
                    geometry_ms=np.full(b, 1000*(sampled-started)/b), model_ms=np.full(b, 1000*(ended-sampled)/b),
                    peak_mib=np.full(b, peak))


def equivalent(actual, reference):
    # Geometry is replayed in another environment by four heads. Exact framed inputs certify
    # their RNG-addressed B1 forward contract without loading those classifiers here.
    geometry_equal = np.array_equal(actual['clouds'], reference['clouds'])
    logits_a, logits_b = actual['logits'], reference['logits']
    logits_close = np.allclose(logits_a, logits_b, atol=1e-4, rtol=1e-4)
    decisions = (np.array_equal(logits_a.argmax(-1), logits_b.argmax(-1)) and
                 np.array_equal(predictions(logits_a)[0], predictions(logits_b)[0]))
    same_pose = (np.array_equal(actual['reason'], reference['reason'])
                 and np.allclose(actual['pose'], reference['pose'], atol=1e-4, rtol=1e-4)
                 and np.allclose(actual['angle_deg'], reference['angle_deg'], atol=1e-4, rtol=1e-4))
    same_seeds = np.array_equal(actual['probe_seeds'], reference['probe_seeds'])
    return dict(equivalent=bool(geometry_equal and logits_close and decisions and same_pose and same_seeds),
                framed_clouds_exact=geometry_equal, max_abs_cloud_error=float(abs(actual['clouds'] - reference['clouds']).max()),
                max_abs_logit_error=float(abs(logits_a-logits_b).max()), pose_equal=bool(same_pose),
                probe_seeds_equal=same_seeds, decisions_equal=decisions)


def read_profile(root, condition, config, runtime):
    data = contents(root, 'profile_' + condition + '.json')
    row = json.loads(data)
    chosen = row['batch_size']
    if (row['condition'] != condition or row['config_sha256'] != config or row['runtime_sha256'] != runtime
            or type(chosen) is not int or chosen not in CALIBRATION_SIZES or row['independent_b1_ids'] != [0, 1]
            or not {1, chosen} <= {t['size'] for t in row['trials'] if t['equivalent'] and t['headroom']}):
        raise ValueError('Invalid geometry calibration for ' + condition)
    return row, sha(data)


def calibrate(args, geometry, condition, config, runtime, *, replay_saved=False):
    import torch
    out = args.output
    ids = list(PROFILE_IDS)
    items = geometry.items(condition, ids)
    name = 'smoke_' + condition + '.npz'
    expected = identity('geometry', condition, ids, geometry.labels, config, 'b1_smoke', runtime)
    def baseline():
        geometry.evaluate(items[:1])
        return concatenate([geometry.evaluate([item], independent=(i < 2)) for i, item in enumerate(items)])
    existing = (out / name).exists()
    ref, smoke_sha = publish_block(out, name, expected, baseline, lambda v: validate_geometry(v, geometry.raw.shape[1]),
                                   producer_boot=args.boot_id)
    if existing and replay_saved:
        live = concatenate([geometry.evaluate([item], independent=(i < 2)) for i, item in enumerate(items)])
        if not equivalent(live, ref)['equivalent'] or not np.array_equal(live['logits'], ref['logits']):
            raise ValueError('Existing B1 smoke differs from current runtime: ' + condition)
    profile_path = out / ('profile_' + condition + '.json')
    if profile_path.exists():
        profile = json.loads(profile_path.read_bytes())
        if profile['smoke_sha256'] != smoke_sha:
            raise ValueError('Saved calibration and B1 smoke differ')
        sealed(profile_path, canonical(profile))
        profile, digest = read_profile(out, condition, config, runtime)
        if replay_saved and profile['batch_size'] > 1:
            size = profile['batch_size']
            live = concatenate([geometry.evaluate(items[i:i+size]) for i in range(0, len(items), size)])
            if not equivalent(live, ref)['equivalent']:
                raise ValueError('Existing selected batch differs from B1 on this runtime')
        return digest
    trials = []
    total = torch.cuda.get_device_properties(0).total_memory
    for size in CALIBRATION_SIZES:
        deadline(args)
        try:
            if size == 1:
                row = ref
            else:
                geometry.evaluate(items[:size])
                row = concatenate([geometry.evaluate(items[i:i+size]) for i in range(0, len(items), size)])
            spare = torch.cuda.mem_get_info()[0]
            trials.append(dict(equivalent(row, ref), size=size, free_after_bytes=spare,
                               headroom=spare >= max(2*2**30, total//10), peak_mib=float(row['peak_mib'].max()),
                               objects_per_second=1000/float((row['geometry_ms'] + row['model_ms']).mean())))
            if not trials[-1]['headroom']:
                break
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            trials.append(dict(size=size, equivalent=False, headroom=False, out_of_memory=True))
            torch.cuda.empty_cache()
            break
    chosen = max((t for t in trials if t['equivalent'] and t['headroom']), key=lambda t:t['objects_per_second'])
    profile = dict(condition=condition, config_sha256=config, runtime_sha256=runtime, smoke_sha256=smoke_sha,
                   ids=ids, independent_b1_ids=ids[:2], batch_size=chosen['size'], trials=trials)
    print('CALIBRATED', condition, chosen['size'], flush=True)
    return seal_json(out, profile_path.name, profile)


def read_geometry(out, name, expected, points):
    def missing():
        raise FileNotFoundError(out / name)
    return publish_block(out, name, expected, missing, lambda v: validate_geometry(v, points))


def process_geometry(args, geometry, condition, config, runtime):
    out = args.output
    profile, profile_sha = read_profile(out, condition, config, runtime)
    points = scan.load_points(geometry.directory, condition).shape[1]
    for start in range(0, scan.N, BLOCK_SIZE):
        deadline(args)
        stop = min(start + BLOCK_SIZE, scan.N)
        ids = list(range(start, stop))
        suffix = block_name('geometry', condition, start)
        expected = identity('geometry', condition, ids, geometry.labels, config, profile_sha, runtime)
        def evaluate():
            return concatenate([geometry.evaluate(geometry.items(condition, group))
                                for group in batches(start, stop, profile['batch_size'])])
        geo, digest = publish_block(out, suffix, expected, evaluate, lambda v: validate_geometry(v, points),
                                    producer_boot=args.boot_id)
        def validate_copy(v):
            validate_scores(v)
            if not all(np.array_equal(v[key], geo[key]) for key in ('logits', 'model_ms', 'peak_mib')):
                raise ValueError('Point2Vec archive and geometry block scores differ')
        name = block_name('point2vec', condition, start)
        publish_block(out, name, dict(expected, head='point2vec', geometry_sha256=digest),
                      lambda: {k:geo[k] for k in ('logits', 'model_ms', 'peak_mib')}, validate_copy,
                      producer_boot=str(geo['producer_boot']))
        print('CHECKPOINT', condition, start, stop, suffix, name, flush=True)


class FourHeads:
    def __init__(self, args, spec, directory):
        import torch
        self.device_info = gpu_setup('heads')
        os.chdir(ROOT)
        from pointnet2_ops import pointnet2_utils
        def fps(points, n):
            points = points.contiguous()
            idx = pointnet2_utils.furthest_point_sample(points, n)
            return pointnet2_utils.gather_operation(points.transpose(1,2).contiguous(), idx).transpose(1,2).contiguous()
        self.fps = fps
        self.models, self.configs = {}, {}
        for h in scan.HEADS[1:]:
            cfg = source.resolve_config(source.parse_args(['--preview', '--dataset', 'scanobjectnn_c',
                '--backbone', h, '--asset-root', str(args.assets), '--dataset-root', str(directory),
                '--label-path', str(directory / 'label.npy'), '--result-root', str(args.output),
                '--pointmae-checkpoint', 'checkpoints/scanobject_jt.pth', '--pointmae-config', 'source_snapshot/cfgs/tta_scanobj.yaml']))
            self.models[h] = source.load_classifier(cfg, spec)
            self.configs[h] = cfg
        if verify_frozen(self.models) != spec['states']:
            raise ValueError('Frozen four-head Scan state differs from the historical full test')
        so = Path(sys.modules['pointnet2_batch_cuda'].__file__)
        source.verify_identity(so, spec['files'][so.name])
        self.device_info['extensions'] = {k: source.file_identity(Path(v.__file__))['sha256']
            for k,v in list(sys.modules.items()) if str(getattr(v, '__file__', '')).endswith('.so')
            and any(p in k for p in ('pointnet2', 'knn_cuda', 'chamfer', 'pvcnn'))}

    def evaluate(self, h, geo):
        import torch
        from scripts.cloudfixer_surface_four_runtime import score_clouds
        clouds = torch.from_numpy(geo['clouds']).cuda()
        seeds = [dict(zip(PROBES, map(int, row))) for row in geo['probe_seeds']]
        def forward(v):
            return scan.source_readout(self.models[h], v, self.configs[h], self.fps)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        logits = score_clouds(forward, clouds, seeds, num_classes=15)
        torch.cuda.synchronize()
        size = len(clouds)
        return dict(logits=logits.cpu().numpy(), model_ms=np.full(size, 1000*(time.monotonic()-start)/size),
                    peak_mib=np.full(size, torch.cuda.max_memory_allocated()/2**20))


def head_smoke(args, heads, labels, directory, config, runtime, geo_runtime):
    rows = {}
    for condition in CORRUPTIONS:
        deadline(args)
        profile, profile_sha = read_profile(args.output, condition, config, geo_runtime)
        expected = identity('geometry', condition, list(PROFILE_IDS), labels, config, 'b1_smoke', geo_runtime)
        geo, digest = read_geometry(args.output, 'smoke_'+condition+'.npz', expected, scan.load_points(directory, condition).shape[1])
        if digest != profile['smoke_sha256']:
            raise ValueError('Profile/geometry smoke SHA mismatch')
        entries = {}
        for h in scan.HEADS[1:]:
            scores = heads.evaluate(h, geo)
            validate_scores(dict(scores, ids=geo['ids'], labels=geo['labels']))
            first = {k:geo[k][:1] for k in ('clouds', 'probe_seeds')}
            replay = heads.evaluate(h, first)
            if not np.array_equal(scores['logits'][:1], replay['logits']):
                raise ValueError('Object-addressed B1 head replay mismatch for ' + h)
            entries[h] = dict(logits_sha256=sha(scores['logits'].tobytes()),
                              probe_predictions=scores['logits'].argmax(-1).tolist(),
                              pm=predictions(scores['logits'])[0].tolist(), exact_b1_replay=True)
        rows[condition] = dict(profile_sha256=profile_sha, smoke_sha256=digest, heads=entries)
    return dict(config_sha256=config, runtime_sha256=runtime, geometry_runtime_sha256=geo_runtime, calibrations=rows)


def process_heads(args, heads, labels, directory, config, runtime, geo_runtime):
    out = args.output
    smoke_raw = contents(out, 'head_smoke.complete.json')
    smoke, smoke_sha = json.loads(smoke_raw), sha(smoke_raw)
    if (smoke['config_sha256'], smoke['runtime_sha256'], smoke['geometry_runtime_sha256']) != (config, runtime, geo_runtime):
        raise ValueError('Head smoke provenance disagrees with the active runtime')
    for condition in CORRUPTIONS:
        _, profile_sha = read_profile(out, condition, config, geo_runtime)
        if smoke['calibrations'][condition]['profile_sha256'] != profile_sha:
            raise ValueError('Geometry profile differs from calibrated head smoke')
        points = scan.load_points(directory, condition).shape[1]
        for start in range(0, scan.N, BLOCK_SIZE):
            deadline(args)
            ids = list(range(start, min(start + BLOCK_SIZE, scan.N)))
            geo_key = block_name('geometry', condition, start)
            expected = identity('geometry', condition, ids, labels, config, profile_sha, geo_runtime)
            geo, digest = read_geometry(out, geo_key, expected, points)
            for h in scan.HEADS[1:]:
                expected = identity(h, condition, ids, labels, config, profile_sha, runtime)
                expected.update(geometry_sha256=digest, head_smoke_sha256=smoke_sha)
                name = block_name(h, condition, start)
                publish_block(out, name, expected, lambda: heads.evaluate(h, geo), validate_scores,
                              producer_boot=args.boot_id)
            print('CHECKPOINT', condition, start, len(ids), 'four heads', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('profile', 'geometry', 'head_smoke', 'heads'))
    for key in ('assets', 'official', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--deadline-epoch', type=float, required=True)
    args = parser.parse_args(argv)
    args.assets, args.official, args.output = [p.resolve() for p in (args.assets, args.official, args.output)]
    if (not os.path.ismount('/content/drive') or args.output.parent !=
            Path('/content/drive/MyDrive/thesis/result/scanobjectnn_c/pose_pca_surface_t50')):
        raise ValueError('Expected the campaign directory on the mounted thesis Drive')
    if not np.isfinite(args.deadline_epoch):
        raise ValueError('Expected a finite campaign deadline')
    deadline(args)
    spec, directory, labels, config = load_inputs(args)
    if args.phase in ('geometry', 'profile'):
        stage = 'geometry'
        worker = Geometry(args, spec, directory, labels)
    else:
        stage = 'heads'
        worker = FourHeads(args, spec, directory)
    states = verify_frozen(worker.models)
    runtime = seal_json(args.output, 'runtime_'+stage+'.json', dict(worker.device_info, states=states, config_sha256=config))
    args.boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    gpu_uuid = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
    completion = dict(config_sha256=config, runtime_sha256=runtime)
    boot = dict(completion, boot_id=args.boot_id, gpu_uuid=gpu_uuid,
                setup_sha256=source.file_identity(Path('/content/cli_setup_verification.json'))['sha256'])
    seal_json(args.output, 'boot_'+stage+'_'+args.boot_id+'.json', boot)
    calibration = 'profile' if stage == 'geometry' else 'head_smoke'
    marker = calibration+'_'+args.boot_id+'.verified.json'
    if args.phase != calibration and json.loads(contents(args.output, marker)) != boot:
        raise ValueError('Missing matching calibration on this boot')
    if args.phase == 'profile':
        replay = not (args.output / marker).exists()
        completion['profiles'] = {c:calibrate(args, worker, c, config, runtime, replay_saved=replay) for c in CORRUPTIONS}
    elif args.phase == 'geometry':
        all_profiles = json.loads(contents(args.output, 'profile.complete.json'))
        for c in CORRUPTIONS:
            if all_profiles['profiles'][c] != read_profile(args.output, c, config, runtime)[1]:
                raise ValueError('Profile completion SHA mismatch')
            process_geometry(args, worker, c, config, runtime)
    else:
        geo_runtime = sha(contents(args.output, 'runtime_geometry.json'))
        if args.phase == 'head_smoke':
            completion = head_smoke(args, worker, labels, directory, config, runtime, geo_runtime)
        else:
            previous = json.loads(contents(args.output, 'geometry.complete.json'))
            if previous != dict(config_sha256=config, runtime_sha256=geo_runtime):
                raise ValueError('Geometry completion mismatch')
            process_heads(args, worker, labels, directory, config, runtime, geo_runtime)
    if verify_frozen(worker.models) != states:
        raise RuntimeError('Frozen state changed during ' + args.phase)
    seal_json(args.output, args.phase+'.complete.json', completion)
    if args.phase == calibration:
        seal_json(args.output, marker, boot)
    print('COMPLETE', args.phase, flush=True)


if __name__ == '__main__':
    main()
