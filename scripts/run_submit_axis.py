"""Single-pass, paired B1 test of the frozen wide-axis decision. No labels enter the policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_publication_tests as run
from scripts import publication_protocol as p
from scripts import run_scan_t50 as store
from scripts.axis_gate_replay import prefer_wide
from cloudfixer_store import sha

PLAN = json.loads((ROOT/'cfgs/submit_axis.json').read_bytes())
PATH = Path('/content/drive/MyDrive/thesis/result/submit_controls_20261217')


def rotation(condition):
    if condition in ('original', 'rotation_5'):
        return np.eye(3)
    axis, angle, sign = condition.split('_')
    v = np.asarray({'z': [0, 0, 1], 'x': [1, 0, 0], 'xyz': [1, 1, 1], 'tilt': PLAN['tilt']}[axis])
    x, y, z = v / np.linalg.norm(v)
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    a = np.deg2rad(int(angle)) * {'pos': 1, 'neg': -1}[sign]
    return np.eye(3) + np.sin(a)*k + (1-np.cos(a))*(k @ k)


def proposal(arm, q, x, mask, ind):
    if arm != 'axis':
        return run.propose(arm, q, x, mask, ind)
    trial, reason = run.propose('move60', q, x, mask, ind)
    if trial is None:
        return None, reason
    matrix = trial.detach().cpu().numpy()
    if prefer_wide(matrix):
        return trial, reason
    angle = p.degrees(matrix.astype(float))
    if angle > 30.001:
        return None, 'axis_veto'
    if angle >= 29.999:  # Resolve floating-point ambiguity at the original 30 degree boundary.
        return run.propose('D', q, x, mask, ind)
    return trial, reason


class Pose:
    def __init__(self, arm, x, mask, ind):
        self.arm, self.args, self.updates = arm, (x, mask, ind), []

    def update(self, index, q, reference):
        if index != 50 or self.updates:
            raise ValueError('Expected just one t50 decision')
        delta, reason = proposal(self.arm, q, *self.args)
        matrix = np.eye(3) if delta is None else delta.cpu().numpy()
        self.updates.append(dict(index=index, pose=matrix.tolist(), reason=reason))
        return delta


def trajectory(model, items, arm):
    if arm == 'D':
        return run.shared_trajectory(model, items)
    if arm not in PLAN['arms']:
        raise ValueError('Unknown arm')
    return run.shared_trajectory(model, items, pose_factory=lambda *xs: Pose(arm, *xs))


def evaluate(model, heads, record, transform, shift):
    """Each arm generates its own trajectory. Both heads see exactly the same three clouds."""
    arms = PLAN['arms']
    output = {}
    for arm in arms[shift:] + arms[:shift]:
        (clouds, seeds, updates), elapsed, peak = run.timed(lambda: trajectory(model, [record], arm))
        readings, ms, mib = {}, [elapsed*1e3], [peak]
        order = list(heads)
        if shift % 2:
            order.reverse()
        for name in order:
            scores, dt, mem = run.timed(lambda: run.score_clouds(heads[name], clouds, seeds)[0])
            readings[name] = scores.cpu().numpy(), dt*1e3, mem
        for name in heads:
            ms.append(readings[name][1])
            mib.append(readings[name][2])
        output[arm] = dict(logits=np.stack([readings[h][0] for h in heads]),
                           pose=np.array(updates[0]['pose'], np.float32), reason=updates[0]['reason'],
                           probe_seeds=[seeds[0][i] for i in p.PROBES], ms=ms, peak_mib=mib)
    row = {k: np.stack([output[m][k] for m in arms]) for k in output['D']}
    x = record[1]
    row.update(input_sha=run.tensor_hash(*record[1:]), transform=transform, order=shift,
               residual_nn=run.residual_geometry(x, transform, [x.new_tensor(m) for m in row['pose']]))
    return row


def validate(row):
    n = len(row['ids'])
    shapes = dict(logits=(n,4,2,3,40), pose=(n,4,3,3), transform=(n,3,3), residual_nn=(n,4),
                  ms=(n,4,3), peak_mib=(n,4,3), probe_seeds=(n,4,3), labels=(n,), order=(n,))
    for key, shape in shapes.items():
        v = np.asarray(row[key])
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError('Invalid '+key)
    if np.any(np.asarray(row['ms']) <= 0) or np.any(np.asarray(row['peak_mib']) <= 0):
        raise ValueError('Invalid measurements')
    if not np.allclose(row['transform'], rotation(str(row['condition'])), atol=1e-7, rtol=0):
        raise ValueError('Wrong rotation')
    poses = row['pose']
    if not (np.allclose(np.linalg.det(poses), 1, atol=1e-5) and
            np.allclose(poses @ poses.swapaxes(-1,-2), np.eye(3), atol=1e-5)):
        raise ValueError('Invalid SO(3) transform')
    if (p.degrees(poses.astype(float)) > np.array([30,60,30,60])+.001).any():
        raise ValueError('Angle limit exceeded')
    if not np.all(row['probe_seeds']==row['probe_seeds'][:,:1]):
        raise ValueError('Probe random draws differ')
    pick = np.where(prefer_wide(poses[:,3]), 3, 0)
    if not np.array_equal(poses[:,1], poses[np.arange(n),pick]):
        raise ValueError('Single-pass pose differs from replay')
    scores = p.probabilities(row['logits']).mean(-2).argmax(-1)
    if not np.array_equal(scores[:,1], scores[np.arange(n),pick]):
        raise ValueError('Single-pass decisions differ from replay')


def main(args):
    if not Path('/content/drive').is_mount() or args.out.resolve().parent != PATH:
        raise ValueError('Invalid Drive path')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    args.task, args.prior = 'pose', 'modelnet40'
    env = run.setup(args)
    point2vec = env.head
    run.use_dgcnn(env, args.assets/'dgcnn')
    env.models['point2vec'] = point2vec
    heads = dict(point2vec=point2vec, dgcnn=env.head)
    if store.verify_frozen(env.models) != PLAN['weights']:
        raise ValueError('Unregistered model state')
    for key, h in PLAN['input_digests'].items():
        if run.file_sha(env.directory/key) != h:
            raise ValueError('Dataset drift')
    free = torch.cuda.mem_get_info()
    print('B1_MEMORY', free, flush=True)
    warm = []
    for cond in ('upsampling_5','rotation_5','original'):
        data = run.dataset(env, cond)
        record, _, _ = run.item(env, data, cond, 0, 0)
        trial = evaluate(env.prior, heads, record, np.eye(3), 0)
        warm.append([cond,trial['ms'].tolist(),trial['peak_mib'].tolist()])
        print('SMOKE', cond, warm[-1][1], flush=True)
    spec = dict(plan=PLAN, run_id=args.out.name, package_sha=args.package_sha, schedule=run.POLICIES['proximal_pm'],
                batch=1, probes=p.PROBES, denoiser_calls=9, version=1)
    digest = store.seal_json(args.out, 'config.json', spec)
    store.seal_json(args.out, 'environment_'+str(time.time_ns())+'.json',
                    dict(boot=boot, free_total=free, device=env.device_info, warm=warm, argv=sys.argv, config=digest))
    blocks = {}
    start = time.monotonic()
    for cond in PLAN['conditions']:
        transform = rotation(cond)
        base = cond if cond == 'rotation_5' else 'original'
        data = run.dataset(env, base)
        for seed in PLAN['seeds']:
            for pos in range(0,len(PLAN['ids']),PLAN['block']):
                store.deadline(args)
                ids = PLAN['ids'][pos:pos+PLAN['block']]
                name = f'{cond}_s{seed}_b{pos:03d}.npz'
                expected = dict(ids=ids,labels=env.labels[ids],seed=seed,condition=cond,config=digest)
                def compute():
                    rows = []
                    for j, ident in enumerate(ids):
                        store.deadline(args)
                        (rng,x,mask,ind), _, _ = run.item(env, data, base, seed, ident)
                        if cond != base:
                            x = x @ x.new_tensor(transform)
                        rows.append(evaluate(env.prior, heads, (rng,x,mask,ind), transform, (pos+j+seed)%4))
                    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
                row, h = store.publish_block(args.out,name,expected,compute,validate,producer_boot=boot)
                if sha(store.contents(args.out,name)) != h:
                    raise IOError('Drive block changed')
                blocks[name] = h
                print('SEALED',len(blocks),name,h,'elapsed',round(time.monotonic()-start,2),flush=True)
    if store.verify_frozen(env.models) != PLAN['weights']:
        raise ValueError('Weights changed')
    store.seal_json(args.out, 'complete.json', dict(blocks=blocks,config=digest))
    print('AXIS_RUN_COMPLETE', args.out.name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('out','assets','official'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--package-sha',required=True)
    parser.add_argument('--deadline-epoch',type=float,required=True)
    main(parser.parse_args())
