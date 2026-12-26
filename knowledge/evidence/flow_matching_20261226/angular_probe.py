"""Project a frozen XYZ clean estimate onto a rigid rotation. No labels at inference."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from knowledge.evidence.flow_matching_20261226.coupling_probe import load_prior, training


def project(x, delta):
    r = x.astype(np.float64) - x.mean(0, dtype=np.float64)
    cov = r.T @ r
    return np.linalg.solve(np.trace(cov)*np.eye(3) - cov, np.cross(r, delta).sum(0))


@torch.no_grad()
def main(source, weights, archive, panel):
    torch.set_num_threads(4)
    net, _ = load_prior(source, weights)
    from utils import pc_utils
    assert Path(pc_utils.__file__).resolve() == source.resolve() / "utils/pc_utils.py"
    data, labels, names, _ = training(archive)
    with panel.open() as f:
        ids = list(dict.fromkeys(int(r["train_id"]) for r in csv.DictReader(f)))
    assert len(ids) == len(set(labels[ids])) == 40
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["train_id", "object", "axis", "input_deg", "pred_deg", "axial_toward_deg", "error_deg"])
    t = torch.tensor([[80 / net.T]])
    g = net.gamma(t)
    for j, i in enumerate(ids):
        x = pc_utils.rotate_pc(pc_utils.scale(data[i], "unit_std"))
        angle = 15 if j % 2 == 0 else -15
        for mode, deg, idx in [("clean", 0, 0), ("x", angle, 0), ("z", angle, 2)]:
            rotation = Rotation.from_euler("x" if mode == "clean" else mode, deg, degrees=True)
            y = rotation.apply(x)
            # Validate sign, units and integration for a known rigid tangent.
            correct = -rotation.as_rotvec()
            np.testing.assert_allclose(project(y, np.cross(correct, y)), correct, atol=1e-10)
            np.testing.assert_allclose(Rotation.from_rotvec(correct).apply(y), x, atol=1e-10)
            cloud = torch.from_numpy(y).float()[None]
            alpha, sigma = net.alpha(g, cloud), net.sigma(g, cloud)
            eps = net.phi(alpha*cloud, t, torch.ones_like(cloud[..., :1]))
            # At zero added noise, the clean endpoint minus the input is -(sigma/alpha)*epsilon.
            pred = project(y, (-sigma/alpha * eps)[0].numpy())
            alignment = -np.sign(deg)*np.rad2deg(pred[idx])
            error = (Rotation.from_rotvec(pred)*rotation).magnitude()
            assert np.isfinite(error)
            writer.writerow([i, names[i], mode, deg, np.rad2deg(np.linalg.norm(pred)), alignment, np.rad2deg(error)])
        sys.stdout.flush()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
