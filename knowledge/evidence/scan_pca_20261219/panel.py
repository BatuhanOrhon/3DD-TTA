"""Paired OBJ_BG development panel. PCA input changes, application remains at t50."""
import io
import json
from pathlib import Path

import numpy as np
import torch

from knowledge.evidence.scan_development_20261219 import pilot as v
from cloudfixer_rotation import pca_basis
from scripts.publication_protocol import degrees

META = v.metadata('repeat')
IDS = np.asarray(META['ids'])
REF = json.loads((Path(v.__file__).parent / 'repeat/receipt.json').read_bytes())
KINDS = ('rotation', 'original', *v.NOISE)
SLOTS = (6, 0, 1, 2, 3, 4)
ARMS = ('f', 'q80', 'scd80', 'd', 'off')
STAGES = ('input', 'state80', 'pre80', 'post80', 'pre50', 'post50')
STARTS = ('random', 'zero')
LATE = (20, 10, 0)
REASONS = ('accepted', 'unstable', 'surface_veto', 'surface_support', 'budget')
g = v.g


def require_repeat():
    if (v.PANEL != 'repeat' or v.META != META or len(IDS) != 120
            or len(v.KINDS) != 11 or tuple(v.KINDS.index(k) for k in KINDS) != SLOTS
            or META['archive'] != REF['data'] or v.SEEDS != (0, 1, 2)):
        raise ValueError('Run with SCAN_DEV_PANEL=repeat and the original 11-condition manifest')


def key(seed, kind, j):
    # Keep the 11-condition keys even though this panel scores only six conditions.
    return (seed * 11 + SLOTS[KINDS.index(kind)]) * 2309 + int(IDS[j])


def schedule():
    for seed in (0, 1, 2):
        for kind in KINDS:
            for i in (0, 32, 64, 96):
                yield seed, kind, slice(i, min(i + 32, 120)), f'{kind}_{seed}_{i:02}.npz'


def starts(seed):
    return STARTS if seed == 0 else STARTS[:1]


def views(seed):
    names = (*STAGES[1:], *(f'{arm}_{t}' for arm in ARMS for t in LATE))
    return ('source', *(s + '_' + name for s in starts(seed) for name in names))


def predictions(scores, seed):
    names = views(seed)
    pred = dict(zip(names, scores.argmax(-1)))
    for start in starts(seed):
        for arm in ARMS:
            k = start + '_' + arm
            i = names.index(k + '_20')
            pred[k] = g.probabilities(scores[i:i + 3]).mean(0).argmax(-1)
    return pred


def input_cloud(item, raw, labels, j, kind, seed, device):
    ds = v.SimpleNamespace(pc_list=raw, label_list=labels, corruption=kind, rotate=True,
                           jitter=False, random_rotation=False, subsample=2048)
    rng = key(seed, kind, j)
    np.random.seed(rng)
    points, label, mask, idx = item(ds, j)
    if label != labels[j] or rng != v.draw_slot(seed, kind) * 2309 + int(IDS[j]):
        raise ValueError('Unexpected sample or draw')
    x = torch.as_tensor(points, device=device, dtype=torch.float32)[None]
    valid = torch.as_tensor(mask, device=device).reshape(1, -1).bool()
    ind = torch.as_tensor(idx, device=device).reshape(1, -1)
    torch.manual_seed(rng)
    return x, valid, ind, torch.randn_like(x)


def diagnostics(pose, clouds):
    # Exactly the same deduplicated indices and seeded halves as the acceptance rule.
    points = clouds[:, pose.valid].double().cpu().numpy()
    rows = []
    for xyz in points:
        basis, gap = pca_basis(xyz)
        a, b = (pca_basis(xyz[h])[0] for h in pose.halves)
        rms = np.sqrt(np.square(xyz - points[0]).sum(-1).mean())
        rows.append((gap, degrees(a.T @ b), degrees(basis), rms))
    return np.asarray(rows)


@torch.no_grad()
def trajectory(prior, x, valid, ind, noise):
    trace = [x]

    def observe(t, state, pre, post, alpha, sigma):
        if t == 80:
            trace.extend((state / alpha, pre, post))
        if t == 50:
            trace.extend((pre, post))

    def sample(delta):
        def rotate(t, q, reference):
            return delta if t == 50 else None
        out, meta = v.p.sample(prior, x, valid, noise, observe=observe if delta is None else None,
                               output_rotation=None if delta is None else rotate, **v.POLICY)
        if meta['candidate_indices'] != list(LATE):
            raise ValueError('Unexpected probes')
        return out[0]

    # The off path records the unrotated SCD result. All paths share the prefix to t50.
    off = sample(None)
    if len(trace) != len(STAGES):
        raise ValueError('Incomplete trace')
    early = torch.cat(trace)
    rotations, reasons, late = [], [], []
    reused = {None: off}
    for q in (x, trace[2], trace[3], trace[4]):
        pose = v.p.OutputPose(x, valid, ind, v.p.SURFACE_ARM)
        delta = pose.update(50, q, x)
        reasons.append(REASONS.index(pose.updates[0]['reason']))
        matrix = pose.pose.cpu().numpy()
        rotations.append(matrix)
        cache_key = None if delta is None else matrix.tobytes()
        if cache_key not in reused:
            reused[cache_key] = sample(delta)
        late.append(reused[cache_key])
    frames = torch.cat([early[1:], *late, off])
    return frames, dict(rotation=np.stack(rotations), reason=np.asarray(reasons, dtype=np.int8),
                        metrics=diagnostics(pose, early), clouds=early.cpu().numpy())


def materialize(assets, raw, y, j, kind, seed, device='cuda', reference=False):
    prior, item, ops = assets
    x, valid, ind, eps = input_cloud(item, raw, y, j, kind, seed, device)

    def frame(z):
        return ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](z), 'x', np.pi / 2)

    src = ops['scale_to_unit_cube_torch'](torch.as_tensor(raw[j], device=device)[None])
    torch.testing.assert_close(frame(x), src, atol=3e-5, rtol=3e-5)
    outputs, info = [], []
    with v.p.deterministic_proximal():
        for start in starts(seed):
            noise = eps if start == 'random' else torch.zeros_like(eps)
            if reference:
                _, on, off, accepted = v.trajectory(prior, x, valid, ind, noise)
                outputs.extend((on, off))
                info.append(dict(accepted=accepted))
            else:
                frames, row = trajectory(prior, x, valid, ind, noise)
                outputs.append(frames)
                info.append(row)
    frames = frame(torch.cat(outputs)).cpu().numpy()
    records = {k: np.stack([a[k] for a in info]) for k in info[0]}
    if not reference and len(frames) + 1 != len(views(seed)):
        raise ValueError('Unexpected view count')
    if not np.isfinite(frames).all():
        raise ValueError('Nonfinite trajectory')
    return frames, records


def identity(seed, kind, take, x, labels):
    return dict(ids=IDS[take], labels=labels[take], condition=kind, seed=seed,
                raw_sha=g.sha(x[take].tobytes()),
                keys=np.array([key(seed, kind, j) for j in range(take.start, take.stop)]))


def reference_data(archive):
    """Extract historical decisions for auditing. No historical score enters the model."""
    from zipfile import ZipFile
    require_repeat()
    if g.report.file_sha(archive) != REF['sha256']:
        raise ValueError('Unrecognized L4 reference')
    blocks = {}
    with ZipFile(archive) as z:
        cfg, _ = v.read_panel(z.read)
        if cfg['states'] != REF['state_sha256'] or cfg['package'] != REF['package']:
            raise ValueError('Reference model or code differs')
        for seed, kind, take, name in schedule():
            with np.load(io.BytesIO(g.checked(z.read, name)), allow_pickle=False) as old:
                names = ['source', 'd', 'off'] + ([] if seed else ['zero', 'zero_off'])
                pred = [v.decision(a, seed) for a in old['logits']]
                row = dict(pred=np.array([[a[k] for k in names] for a in pred]),
                           accepted=old['accepted'][:, ::2])
                for k in ('ids', 'labels', 'condition', 'seed', 'raw_sha'):
                    row[k] = old[k]
                blocks[name] = row
    return blocks


def controls(row, reference=False):
    seed = int(row['seed'])
    if reference:
        # Old trajectory order per start is [D20, D10, D0, off20, off10, off0].
        logits = row['logits']
        pred = [logits[:, 0].argmax(-1)]
        for i in range(1, logits.shape[1], 3):
            pred.append(g.probabilities(logits[:, i:i+3]).mean(1).argmax(-1))
        return np.stack(pred, axis=1), row['accepted']
    names = ['source'] + [s + '_' + a for s in starts(seed) for a in ('d', 'off')]
    pred = [predictions(h, seed) for h in row['logits']]
    return np.array([[p[k] for k in names] for p in pred]), row['reason'][:, :, 3] == 0


def compare_reference(row, old, reference=False):
    if any(not np.array_equal(row[k], old[k]) for k in ('ids', 'labels', 'condition', 'seed', 'raw_sha')):
        raise ValueError('Unpaired reference')
    pred, accept = controls(row, reference)
    if pred.shape != old['pred'].shape or accept.shape != old['accepted'].shape:
        raise ValueError('Wrong control shape')
    return np.argwhere(pred != old['pred']), np.argwhere(accept != old['accepted'])


def validate(row, reference=False):
    seed = int(row['seed'])
    n = len(row['ids'])
    s = len(starts(seed))
    count = 1 + s * 6 if reference else len(views(seed))
    if (seed not in (0, 1, 2) or n not in (24, 32) or str(row['condition']) not in KINDS
            or row['logits'].dtype != np.float32 or row['logits'].shape != (3, count, n, 15)
            or not np.isfinite(row['logits']).all()
            or not all(0 < row[k] < np.inf for k in ('seconds', 'peak_mib'))):
        raise ValueError('Invalid scores or timing')
    if reference:
        if row['accepted'].shape != (n, s) or row['accepted'].dtype != np.bool_:
            raise ValueError('Invalid control flags')
        return
    rot, why = row['rotation'], row['reason']
    points = 2048 if row['condition'] == 'upsampling' else 1024
    if (rot.shape != (n, s, 4, 3, 3) or why.shape != (n, s, 4)
            or not np.isin(why, np.arange(len(REASONS))).all()
            or row['metrics'].shape != (n, s, 6, 4) or row['clouds'].shape != (n, s, 6, points, 3)
            or not all(np.isfinite(row[k]).all() for k in ('rotation', 'metrics', 'clouds'))):
        raise ValueError('Invalid geometry')
    angles = degrees(rot.astype(float))
    if (not np.allclose(rot @ rot.swapaxes(-1, -2), np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(rot), 1., atol=1e-6)
            or not np.all(rot[why != 0] == np.eye(3))
            or not np.all((angles[why == 0] >= 4.999) & (angles[why == 0] <= 30.001))):
        raise ValueError('Invalid applied rotation')
    if seed == 0:
        np.testing.assert_array_equal(row['clouds'][:, 0, 0], row['clouds'][:, 1, 0])
        np.testing.assert_allclose(row['clouds'][:, 1, 1], row['clouds'][:, 1, 0], atol=1e-6)
    for j, start in enumerate(starts(seed)):
        for scores in row['logits']:
            pred = predictions(scores, seed)
            for i, arm in enumerate(ARMS[:-1]):
                rejected = why[:, j, i] != 0
                if np.any(pred[start+'_'+arm][rejected] != pred[start+'_off'][rejected]):
                    raise ValueError('Rejected rotation changed a decision')
