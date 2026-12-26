"""Train objects only. Isolate one SCD correction with a known inverse, controlled and frozen endpoints."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from cloudfixer_diffusion import correct
from knowledge.evidence.flow_matching_20261226.cloudfixer_velocity import load_prior
from knowledge.evidence.dgcnn_gate_20261220.modelnet_train import training


def normalize(x):
    x = x - x.mean(axis=0)
    return x / x.std()


@torch.no_grad()
def main(archive, source, weights):
    torch.set_num_threads(4)
    net, _ = load_prior(source, weights)
    from utils import pc_utils
    assert Path(pc_utils.__file__).resolve() == source.resolve() / "utils/pc_utils.py"
    t = torch.tensor([[80/net.T]])
    gamma = net.gamma(t)
    clouds, labels, names, _ = training(archive)
    with Path(__file__).with_name("angular_probe.csv").open() as f:
        panel = [(int(r["train_id"]), r["object"]) for r in csv.DictReader(f) if r["axis"] == "clean"]
    assert len(panel) == len({labels[i] for i, _ in panel}) == 40
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["train_id", "mode", "endpoint", "theta_deg", "sigma", "off_rmse", "raw_rmse", "aligned_rmse"])
    mask = torch.ones(1, 2048, dtype=torch.bool)
    for i, name in panel:
        assert names[i] == name
        scaled = pc_utils.scale(clouds[i], "unit_std")
        x = pc_utils.rotate_pc(scaled).astype(np.float64)
        # The author right-multiplies row vectors by R_x(-pi/2).
        np.testing.assert_allclose(x, Rotation.from_euler("x", np.pi/2).apply(scaled), atol=1e-7, rtol=0)
        rng = np.random.default_rng(20261227 + i)
        phi, theta, amplitude = rng.random(3) * [2*np.pi, np.pi/6, 1]
        r = theta * np.array([np.cos(phi), np.sin(phi), 0])
        sigma = amplitude * np.median(cKDTree(x).query(x, k=2)[0][:, 1])
        assert sigma > 0
        noisy = normalize(x + sigma*rng.standard_normal(x.shape))
        for u, modes in [(x, ("clean", "tilt")), (noisy, ("noise", "both"))]:
            # With the exact inverse, both orientations yield u. Reuse one model call.
            obs = torch.from_numpy(u).float()[None]
            alpha, std = net.alpha(gamma, obs), net.sigma(gamma, obs)
            pred = obs - (std/alpha) * net.phi(alpha*obs, t, torch.ones_like(obs[..., :1]))
            for mode, vec in zip(modes, (0*r, r)):
                rot = Rotation.from_rotvec(vec)
                y = rot.apply(u)
                aligned = rot.inv().apply(y)
                np.testing.assert_allclose(aligned, u, atol=1e-12)
                # Verify that one split step transports local changes without counting pose twice.
                s, h = 0.37, 0.23
                frame = Rotation.from_rotvec((1-s)*vec)
                z = frame.apply((1-s)*u + s*x)
                v = frame.apply(x-u)
                step = Rotation.from_rotvec(-h*vec).apply(z + h*v)
                expected = Rotation.from_rotvec((1-s-h)*vec).apply((1-s-h)*u + (s+h)*x)
                np.testing.assert_allclose(step, expected, atol=1e-12, rtol=0)
                np.testing.assert_allclose(frame.inv().apply(z + (1-s)*v), x, atol=1e-12, rtol=0)
                # The midpoint is synthetic. The frozen prior receives only the aligned observation.
                for kind, q in [("midpoint", torch.from_numpy((x + u) / 2)[None]), ("frozen", pred.double())]:
                    candidates = [q] + [
                        correct(q, torch.from_numpy(ref)[None], mask, tau=0.1, retained=0.95)
                        for ref in (y, aligned)
                    ]
                    errors = [np.sqrt(np.mean((c[0].numpy()-x)**2)) for c in candidates]
                    assert np.isfinite(errors).all()
                    if u is x and kind == "midpoint":
                        assert errors[0] == 0 and errors[2] < 1e-12
                    if not vec.any():
                        assert abs(errors[1]-errors[2]) < 1e-12
                    out.writerow([i, mode, kind, np.rad2deg(rot.magnitude()), 0 if u is x else sigma, *errors])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
