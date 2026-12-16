"""Geometry-only synthetic rotation, using original ModelNet points and raw PCA."""
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import publication_protocol as p
from scripts.run_publication_tests import propose
from knowledge.evidence.cloudfixer_rotation_refocus_20261122.frame_check import rotation
from cloudfixer_rotation import rotation_angle, clip_rotation

if not __debug__:
    raise RuntimeError('Assertions required')
path = Path(sys.argv[1])
digest = sha256(path.read_bytes()).hexdigest()
assert digest == '8aa5000d74a7ee7c3f827d9e80a1b325a12544a01b23aa2c76f990c0109a260c'
points = np.load(path, allow_pickle=False)
assert points.shape == (2468, 1024, 3)
ids = p.ids_for('pose')
frame = rotation(np.array([1., 0., 0.]), -90)
results = dict(sha256=digest, ids=ids.tolist(), panels={})
for condition in ['original', *p.ANGLES]:
    observations = {k: [] for k in p.LIMITS}
    for ident in ids:
        x = points[ident]-points[ident].mean(0)
        x = torch.tensor(((x/x.std()) @ frame).astype('float32'))[None]
        move = p.transform(condition, ident)
        x = x @ x.new_tensor(move)
        if condition.startswith('noisy_'):
            x += x.new_tensor(np.random.default_rng(920000+ident).normal(0, .02, tuple(x.shape)))
        mask, indices = torch.ones(1, len(x[0])), torch.arange(len(x[0]))[None]
        # The widened proposal is the same matrix on every narrower interval.
        delta, _ = propose('move60', x, x, mask, indices)
        angle = np.degrees(rotation_angle(delta)) if delta is not None else 0.
        for k, (low, high, limit) in p.LIMITS.items():
            if k == 'low0':
                trial, _ = propose(k, x, x, mask, indices)
            elif low <= angle <= high:
                trial = clip_rotation(delta, rotation_angle(delta), np.radians(limit))
            else:
                trial = None
            if k == 'D':
                exact, _ = propose('F', x, x, mask, indices)
                assert (trial is None and exact is None) or torch.equal(trial, exact)
            before = p.degrees(move)
            after = before if trial is None else p.degrees(move @ trial.numpy())
            observations[k].append((trial is not None, before, after))
    table = {}
    for k, rows in observations.items():
        accepted, before, after = np.asarray(rows).T
        table[k] = dict(accepted=int(accepted.sum()), improved=int((after < before-.01).sum()),
                        worse=int((after > before+.01).sum()), within5=int((after <= 5).sum()),
                        mean_after=float(after.mean()), mean_gain=float((before-after).mean()))
    results['panels'][condition] = table
print(json.dumps(results, indent=2))
