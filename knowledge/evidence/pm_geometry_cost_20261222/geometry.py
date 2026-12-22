"""Numerical checks of the two algebraic identities in the attribution note (CPU)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cloudfixer_diffusion import correct, trimmed_neighbors
from cloudfixer_rotation import RIGHT_AXES, pca_basis
from knowledge.evidence.cloudfixer_rotation_refocus_20261122.frame_check import normal_patches, select

torch.set_num_threads(1)
rng = np.random.default_rng(20261222)
errors = []
for _ in range(32):
    q, x = (torch.from_numpy(a) for a in rng.normal(size=(2, 1, 64, 3)))
    mask = torch.from_numpy(rng.random((1, 64)) > .15)
    f, r, a, b = trimmed_neighbors(q, x, mask, .95)
    # One row per retained edge, including the second occurrence of reciprocal pairs.
    i = torch.cat([torch.where(a[0])[0], r[b]])
    j = torch.cat([f[a], torch.where(b[0])[0]])
    H = torch.eye(64, dtype=q.dtype)[i]
    tau = .1
    direct = torch.linalg.solve(torch.eye(64) + tau*H.T@H, q[0] + tau*H.T@x[0,j])
    output = correct(q, x, mask, tau=tau, retained=.95)[0]
    torch.testing.assert_close(direct, output, rtol=0, atol=1e-12)

    R, _ = pca_basis(q[0].numpy())
    candidates = R @ RIGHT_AXES
    assert len(candidates) == 24
    assert np.linalg.norm(R-np.eye(3)) <= np.linalg.norm(candidates-np.eye(3),axis=(1,2)).min()+1e-12
    normals, weights = normal_patches(x[0].numpy())
    fits = np.abs(normals@candidates).max(-1)**2
    np.testing.assert_allclose(fits, np.broadcast_to(fits[0],fits.shape), rtol=0, atol=1e-12)
    decisions = [select(normals, weights, np.stack([np.eye(3), c])) for c in candidates]
    assert len(set(decisions)) == 1
    errors.append([float((direct-output).abs().max()), np.ptp(fits,axis=0).max(), decisions[0]])
print('32 clouds, 24 frames each. Max solve error, max score range, accepted clouds:',
      *np.max(errors,axis=0)[:2], int(np.sum(errors,axis=0)[2]))
