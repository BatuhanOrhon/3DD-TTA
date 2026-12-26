"""Pair three Gaussian couplings on clean source objects. No adaptation or test reads."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from knowledge.evidence.dgcnn_gate_20261220.modelnet_train import training
from knowledge.evidence.flow_matching_20261226.cloudfixer_velocity import load_prior
from scripts.prepare_lion_paper import previous, select


def endpoints(x, rng):
    a, b = rng.standard_normal((2, *x.shape), dtype=np.float32)
    rows, cols = linear_sum_assignment(cdist(x, a, metric="sqeuclidean"))
    np.testing.assert_array_equal(rows, np.arange(len(x)))
    np.testing.assert_array_equal(np.sort(cols), rows)
    ot = a[cols]
    assert np.mean((ot-x)**2) <= np.mean((a-x)**2)
    hybrid = (0.8**0.5)*ot + (0.2**0.5)*b
    return {"independent": a, "ot": ot, "hybrid": hybrid}


@torch.no_grad()
def measure(net, x, a, k):
    t = torch.tensor([[k / net.T]])
    assert int(t * net.T) == k
    g = net.gamma(t)
    alpha, sigma = net.alpha(g, x), net.sigma(g, x)
    s = alpha / (alpha + sigma)
    z = (1-s)*a + s*x
    target = x-a
    torch.testing.assert_close(z + (1-s)*target, x, atol=1e-6, rtol=0)
    state = (alpha + sigma)*z
    eps = net.phi(state, t, torch.ones_like(x[..., :1]))
    v = (z - eps)/s
    mse = (v-target).square().mean()
    torch.testing.assert_close(mse, (eps-a).square().mean()/s.square().mean())
    energy = target.square().mean()
    return (float(s), float(energy), float(state.std(correction=0)), float(mse), float(mse/energy))


def main(source, weights, archive):
    torch.set_num_threads(4)
    net, _ = load_prior(source, weights)
    from utils import pc_utils
    assert Path(pc_utils.__file__).resolve() == source.resolve() / "utils/pc_utils.py"
    x, y, names, _ = training(archive)
    excluded = previous("dgcnn_gate_20261220/modelnet_sample.json") + previous("lion_paper_20261226/modelnet40_c.json")
    ids = select(y, excluded, n=40)
    assert len(set(y[ids])) == 40
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["train_id", "object", "pairing", "tick", "s", "target_energy", "input_std", "velocity_mse", "relative_mse"])
    for i in ids:
        seed = 20261226 + int(i)
        np.random.seed(seed)
        clean = pc_utils.random_rotate_one_axis(pc_utils.rotate_pc(pc_utils.scale(x[i], "unit_std")), "z")
        assert clean.shape == (2048, 3) and abs(clean.std()-1) < 1e-5
        for mode, start in endpoints(clean, np.random.default_rng(seed)).items():
            for tick in (80, 250):
                metrics = measure(net, torch.from_numpy(clean)[None], torch.from_numpy(start)[None], tick)
                assert np.isfinite(metrics).all()
                writer.writerow([i, names[i], mode, tick, *metrics])
        sys.stdout.flush()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
