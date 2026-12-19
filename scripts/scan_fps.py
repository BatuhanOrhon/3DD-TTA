"""Replay the two archived XYZ repairs with output FPS or source FPS indices."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import sha
from scripts import submit_scan as scan
from scripts.publication_protocol import probabilities
from scripts.report_publication_tests import checked, csv_bytes

PLAN = scan.PLAN
REFERENCE = '1e86b078ea6955b45b355ac35a05973c90de2d7e94dfbedc3e82c9a2bb1a2730'
ARMS = ('source', 'CF30', 'XYZ', 'CF30_fixed', 'XYZ_fixed')
BOOTSTRAP = 20261219


def predictions(logits: np.ndarray) -> np.ndarray:
    if logits.shape[1:] not in ((5, 15), (9, 15)) or not np.isfinite(logits).all():
        raise ValueError('Expected nine finite 15-class logit vectors')
    splits = [1, 2] if logits.shape[1] == 5 else [1, 2, 5, 6]
    return np.column_stack([probabilities(v).mean(1).argmax(-1)
                            for v in np.split(logits, splits, axis=1)])


def validate(row: dict) -> None:
    n = len(row['ids'])
    if np.shape(row['logits']) != (n, 9, 15):
        raise ValueError('Unexpected FPS block size')
    for k in ('ms', 'peak_mib'):
        if np.shape(row[k]) != (n,) or not np.isfinite(row[k]).all() or np.any(np.asarray(row[k]) <= 0):
            raise ValueError('Invalid ' + k)
    changed = np.asarray(row['changed'])
    if changed.shape != (n, 4) or np.any((changed < 0) | (changed > PLAN['fps'])):
        raise ValueError('Invalid index counts')
    if not np.array_equal(predictions(row['logits'])[:, :3], row['expected']):
        raise ValueError('Historical source, CF30 or XYZ predictions changed')


def classify(points, head, ops):
    """One source plus four archived, ordered views. Keep Point-MAE internal grouping intact."""
    import torch
    index = None
    current, fixed, changes = [], [], []
    for cloud in points:
        xyz = scan.frame(cloud.contiguous()[None])
        ids = ops.furthest_point_sample(xyz, PLAN['fps'])

        def read(idx):
            chosen = ops.gather_operation(xyz.transpose(1, 2).contiguous(), idx)
            return head(chosen.transpose(1, 2).contiguous(), features=None)[0]

        current.append(read(ids))
        if index is None:
            index = ids
        else:
            fixed.append(read(index))
            changes.append((ids != index).sum())
    return torch.stack(current + fixed).cpu().numpy(), torch.stack(changes).cpu().numpy()


def run(reference: Path, work: Path, package: str, deadline: float) -> None:
    import torch
    from pointnet2_ops import pointnet2_utils
    from scripts.diagnose_decoded_spectral import apply_backend_policy

    drive = Path('/content/drive')
    if not drive.is_mount() or work.resolve().parent != drive / 'MyDrive/thesis/result/scan_fps_20261219':
        raise RuntimeError('Expected the dedicated Drive store')
    if sha(reference.read_bytes()) != REFERENCE:
        raise ValueError('Wrong 64-object archive')
    backend = apply_backend_policy('controlled')
    gpu = torch.cuda.get_device_name()
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if 'A100' not in gpu or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one A100')
    root = Path.cwd()
    for name, expected in scan.ASSETS['files'].items():
        if name.startswith('lion_ckpts/'):
            continue
        obj = scan.source.file_identity(root / name)
        if (obj['bytes'], obj['sha256']) != (expected['bytes'], expected['sha256']):
            raise ValueError('Invalid Scan asset ' + name)
    labels = np.load(root / 'data/scanobjectnn_c/label.npy', allow_pickle=False).reshape(-1)
    base = dict(asset_root=str(root), backbone='pointmae', dataset=PLAN['source'], num_classes=15,
                input_layout='bnc', pointmae_config='cfgs/tta_scanobj.yaml',
                pointmae_checkpoint='pointnet_ckpts/scanobject_jt.pth')
    model = scan.source.load_classifier(base, scan.ASSETS).eval().requires_grad_(False)
    if scan.source.state_hash(model) != PLAN['model_hashes'][-1]:
        raise ValueError('Point-MAE state changed')
    work.mkdir(exist_ok=True, parents=True)
    config = dict(run_id=work.name, package=package, reference=REFERENCE, plan=PLAN, arms=ARMS,
                  bootstrap_seed=BOOTSTRAP, sampling='native FPS vs input indices, B1')
    key = scan.store.seal_json(work, 'config.json', config)
    memory = torch.cuda.mem_get_info()
    env = dict(gpu=gpu, free_total=memory, torch=str(torch.__version__), python=sys.version,
               cuda=torch.version.cuda, backend=backend, boot=boot, command=sys.argv)
    scan.store.seal_json(work, 'env_' + str(time.time_ns()) + '.json', env)
    print('A100 B1', gpu, memory, flush=True)

    @torch.no_grad()
    def score(raw, views):
        out = []
        for src, repaired in zip(raw, views):
            if time.time() >= deadline or not drive.is_mount():
                raise RuntimeError('Time limit or Drive loss')
            pts = torch.as_tensor(np.concatenate([src[None], repaired]), dtype=torch.float32, device='cuda')
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            logits, changed = classify(pts, model, pointnet2_utils)
            torch.cuda.synchronize()
            out.append((logits, changed, 1000 * (time.perf_counter() - start),
                        torch.cuda.max_memory_allocated() / 2**20))
        return {k: np.stack(v) for k, v in zip(('logits', 'changed', 'ms', 'peak_mib'), zip(*out))}

    completed = {}
    with ZipFile(reference) as z:
        for cond, seed, ids, suffix in scan.schedule():
            src = scan.store.scan.load_points(root / 'data/scanobjectnn_c', cond)[ids]
            with np.load(io.BytesIO(z.read('xyz_' + suffix)), allow_pickle=False) as geo, \
                 np.load(io.BytesIO(z.read('score_' + suffix)), allow_pickle=False) as scores:
                for block in (geo, scores):
                    if (block['ids'].tolist() != ids or block['raw_sha'] != sha(src.tobytes())
                            or block['condition'] != cond or block['seed'] != seed
                            or not np.array_equal(block['labels'], labels[ids])):
                        raise ValueError('Historical input mismatch ' + suffix)
                views = geo['views']
                old = scores['logits'][:, :5]
                expected = predictions(old)
            identity = dict(config=key, condition=cond, seed=seed, ids=ids, labels=labels[ids],
                            expected=expected, raw_sha=sha(src.tobytes()))
            if not completed or (cond == 'upsampling' and ids[0] == PLAN['ids'][0] and seed == 0):
                warm = score(src[:1], views[:1])
                np.testing.assert_array_equal(predictions(warm['logits'])[:, :3], expected[:1])
                print('WARM', cond, warm['ms'], warm['peak_mib'], flush=True)
            row, h = scan.store.publish_block(work, suffix, identity, lambda: score(src, views), validate,
                                              producer_boot=boot)
            if sha(scan.store.contents(work, suffix)) != h:
                raise RuntimeError('Drive did not retain ' + suffix)
            completed[suffix] = h
            print('SEALED', time.strftime('%FT%TZ', time.gmtime()), len(completed), suffix,
                  row['ms'].mean(), row['peak_mib'].max(), flush=True)
    if scan.source.state_hash(model) != PLAN['model_hashes'][-1]:
        raise ValueError('Point-MAE state changed during replay')
    scan.store.seal_json(work, 'complete.json', dict(config=key, blocks=completed))
    print('FPS_REPLAY_COMPLETE', len(completed), flush=True)


def recount(read) -> dict:
    config = checked(read, 'config.json')
    cfg = json.loads(config)
    if (cfg['reference'] != REFERENCE or cfg['plan'] != PLAN or cfg['arms'] != list(ARMS)
            or cfg['bootstrap_seed'] != BOOTSTRAP):
        raise ValueError('Protocol changed')
    scores, inventory, labels = {}, {}, {}
    for cond, seed, ids, suffix in scan.schedule():
        b = checked(read, suffix)
        inventory[suffix] = sha(b)
        with np.load(io.BytesIO(b), allow_pickle=False) as block:
            row = dict(block)
        validate(row)
        if (row['config'] != sha(config) or row['condition'] != cond or row['seed'] != seed
                or row['ids'].tolist() != ids or row['labels'].shape != (len(ids),)
                or any(not 0 <= y < 15 or labels.setdefault(i, y) != y for i, y in zip(ids, row['labels']))):
            raise ValueError('Block identity changed ' + suffix)
        ok = predictions(row['logits']) == row['labels'][:, None]
        scores.setdefault((cond, seed), []).append(ok)
    if json.loads(checked(read, 'complete.json')) != dict(config=sha(config), blocks=inventory):
        raise ValueError('Incomplete FPS run')
    draws = np.random.default_rng(BOOTSTRAP).integers(len(labels), size=(10000, len(labels)))
    results = []
    for group in [*PLAN['conditions'], 'all15']:
        conditions = PLAN['conditions'][1:] if group == 'all15' else [group]
        panel = np.stack([np.concatenate(scores[c, s]) for c in conditions for s in PLAN['seeds']])
        for i, j in [(1, 0), (2, 0), (3, 0), (4, 0), (3, 1), (4, 2), (2, 1), (4, 3)]:
            now, ref = panel[..., i], panel[..., j]
            d = now.astype(float) - ref
            effects = 100 * d.mean(0)
            lo, hi = np.quantile(effects[draws].mean(1), [.025, .975])
            results.append(dict(run_id=cfg['run_id'], group=group, arm=ARMS[i], reference=ARMS[j],
                                n=now.size, correct=now.sum(), reference_correct=ref.sum(), accuracy=now.mean(),
                                fixes=(d > 0).sum(), losses=(d < 0).sum(), pp=effects.mean(), lo=lo, hi=hi,
                                by_seed='|'.join(str(now[k::3].sum()) for k in range(3))))
    return {'summary.csv': csv_bytes([a for a in results if a['group'] in ('original', 'all15')]),
            'per_corruption.csv': csv_bytes(results)}


if __name__ == '__main__':
    archive, target, package_hash, cutoff = sys.argv[1:]
    out = Path(target)
    run(Path(archive), out, package_hash, float(cutoff))
    for name, body in recount(lambda k: (out / k).read_bytes()).items():
        scan.store.sealed(out / name, body)
    print('FPS_RECOUNT_VERIFIED', out.name, flush=True)
