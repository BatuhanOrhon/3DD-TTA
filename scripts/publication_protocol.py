"""Frozen panels and readouts for the paired publication review."""
from __future__ import annotations

import numpy as np

from research_artifacts import CORRUPTIONS

N = {'pose': 2468, 'scan': 581}
PROBES = (20, 10, 0)
SEEDS = (0, 1, 2)
BLOCK = 8
BASE = ['original'] + [c + '_5' for c in CORRUPTIONS]
ANGLES = [f'{axis}_{d}' for d in (3, 10, 20, 30, 35, 45, 60, 90) for axis in ('z', 'xyz', 'noisy')]
SIGNED = [f'{c}_{sign}' for c in ('z_30','z_60','xyz_45','noisy_45','xyz_60') for sign in ('pos','neg')]
ROTATIONS = ANGLES + SIGNED
PANELS = {
    'signed': SIGNED,
    'timing': ['background_5', 'upsampling_5', 'rotation_5'],
    'base': BASE,
    'angles': [f'rotation_{s}' for s in range(1, 5)] + ANGLES,
    'severity': [f'{c}_{s}' for s in range(1, 5) for c in CORRUPTIONS if c != 'rotation'],
}
# Values are minimum proposal, maximum proposal, maximum motion, all in degrees.
LIMITS = {'D': (5, 30, 30), 'low0': (0, 30, 30), 'narrow': (5, 20, 20),
          'gate60': (5, 60, 30), 'move60': (5, 60, 60)}
ARMS = {'pose': ['A', 'B', 'C', 'D', 'E', 'F', *list(LIMITS)[1:]],
        'scan': ['A', 'D', 'tau02']}


def ids_for(task, confirmation=False):
    rng = np.random.default_rng(20261215 + int(task == 'scan'))
    ids = rng.choice(N[task], 64, replace=False)
    if confirmation:
        return rng.choice(np.setdiff1d(np.arange(N[task]), ids), 64, replace=False)
    return ids


def transform(condition, ident):
    """Row vectors in the prior frame. XYZ rotates around a diagonal axis."""
    if condition in SIGNED:
        base, sign = condition.rsplit('_', 1)
        return transform(base, int(sign == 'neg'))
    if condition not in ANGLES:
        return np.eye(3)
    axis, angle = condition.split('_')
    a = np.deg2rad(float(angle)) * (-1 if ident % 2 else 1)
    x, y, z = np.array([0., 0., 1.]) if axis == 'z' else np.ones(3) / np.sqrt(3)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a)*k + (1-np.cos(a))*(k @ k)


def degrees(matrix):
    return np.rad2deg(np.arccos(np.clip((np.trace(matrix, axis1=-2, axis2=-1)-1)/2, -1, 1)))


def probabilities(logits):
    x = logits.astype(np.float64)
    p = np.exp(x-x.max(-1, keepdims=True))
    return p/p.sum(-1, keepdims=True)


def decisions(row):
    pred = {}
    source = probabilities(row['source'])
    pred['raw'], pred['frame'] = source.argmax(-1).T
    for name, scores in zip(row['arms'], probabilities(row['logits']).swapaxes(0, 1)):
        pm = scores.mean(1)
        pred[name] = pm.argmax(-1)
        if name in ('D', 'tau02'):
            pred[name+'_mix'] = (pm+source[:, 1]).argmax(-1)
        if name == 'D':
            for j, t in enumerate(PROBES):
                pred['t'+str(t)] = scores[:, j].argmax(-1)
    pred['terminal3'] = probabilities(row['terminal3']).mean(1).argmax(-1)
    for name, scores in zip(row['cf_names'], probabilities(row['cf']).swapaxes(0, 1)):
        pred[name] = scores.argmax(-1)
        if name == 'CF':
            pred['CF_mix'] = (scores+source[:, 1]).argmax(-1)
    return pred


def validate(row):
    n, a, f = len(row['ids']), len(row['arms']), len(row['cf_names'])
    k = 15 if str(row['task']) == 'scan' else 40
    shapes = dict(source=(n, 2, k), logits=(n, a, 3, k), cf=(n, f, k), terminal3=(n, 3, k),
                  pose=(n, a, 3, 3), applied=(n, a), residual_nn=(n, a), proposal=(n,), transform=(n, 3, 3),
                  ms=(n, 3+f), peak_mib=(n, 3+f), probe_seeds=(n, 3), labels=(n,))
    for key, shape in shapes.items():
        v = np.asarray(row[key])
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError('Invalid shape or nonfinite ' + key)
        if key in ('ms', 'peak_mib', 'applied', 'proposal', 'residual_nn') and np.any(v < 0):
            raise ValueError('Invalid negative value ' + key)
    if any(np.asarray(row[key]).dtype != np.float32 for key in ('source', 'logits', 'terminal3', 'cf')):
        raise ValueError('Expected float32 scores')
    reason = np.asarray(row['reason'])
    if reason.shape != (n, a) or not set(reason.flat) <= {
            'disabled', 'unstable', 'surface_support', 'surface_veto', 'accepted'}:
        raise ValueError('Invalid pose diagnostics')
    labels = np.asarray(row['labels'])
    if labels.dtype.kind not in 'iu' or np.any(labels < 0) or np.any(labels >= k):
        raise ValueError('Class index outside benchmark')
    if not np.array_equal(row['applied'] > 0., reason == 'accepted'):
        raise ValueError('Acceptance disagrees with applied angle')
    r = row['pose']
    if not (np.allclose(np.linalg.det(r), 1, atol=1e-5)
            and np.allclose(r @ r.swapaxes(-2, -1), np.eye(3), atol=1e-5)
            and np.allclose(degrees(r.astype(float)), row['applied'], atol=.04)):
        raise ValueError('Invalid SO(3) matrix or recorded angle')
    for i, name in enumerate(row['arms']):
        cap = LIMITS.get(name, (5, 30, 30))[-1]
        if (row['applied'][:, i] > cap + .001).any():
            raise ValueError('Motion exceeds cap')
        if name != 'tau02':
            rejected = reason[:, i] != 'accepted'
            if not np.array_equal(row['logits'][rejected, i], row['logits'][rejected, 0]):
                raise ValueError('Rejected pose changed the no-pose readout')
    if np.asarray(row['input_sha']).shape != (n,) or any(len(s) != 64 for s in row['input_sha']):
        raise ValueError('Missing input identity')
    if not np.array_equal(row['terminal3'][:, 2], row['logits'][:, list(row['arms']).index('D'), 2]):
        raise ValueError('Terminal seed changed')
