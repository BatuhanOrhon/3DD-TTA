"""Compare two one-step proposals at identical, unguided XYZ states. CPU, no training."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from cloudfixer_diffusion import correct, sample
from scripts.run_shapenet_c import load_array
from scripts.shapenet_assets import AUDIT, XYZ, data_file, inventory
from scripts.shapenet_inference import load_models, prepare


@torch.no_grad()
def check(root):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    official = root / "official"
    inventory(root, official, ("gaussian",))
    with redirect_stdout(sys.stderr):
        env = load_models(root, official, torch.device("cpu"))
    raw = load_array(root, data_file("gaussian"))[0].copy()
    points, valid, _ = prepare(raw, "gaussian", env.ops)
    y, mask = torch.from_numpy(points)[None], torch.from_numpy(valid)[None]
    trace = []

    def observe(index, state, q, clean, alpha, sigma):
        torch.testing.assert_close(q, clean)
        s = alpha / (alpha + sigma)
        z = state / (alpha + sigma)
        if index:
            eps = (state - alpha * q) / sigma
            torch.testing.assert_close(q, z + (1 - s) * (q - eps), atol=2e-6, rtol=1e-5)
        trace.append((index, q, float(s)))

    _, meta = sample(env.prior, y, mask, torch.zeros_like(y), steps=4, start=80,
                     tau=0, observe=observe, fingerprint=True)
    assert [t for t, _, _ in trace] == meta["indices"] == [80, 60, 40, 20, 0]
    assert meta["denoiser_calls"] == 5

    def delta(q):
        return correct(q, y, mask, tau=0.1, retained=0.95) - q

    # Every prefix shares the same unmodified tail, including the final t0 prediction.
    end = delta(trace[-1][1])
    rows = []
    for (t, q, s), (_, _, next_s) in zip(trace, trace[1:]):
        factor = (next_s - s) / (1 - s)
        assert 0 < factor <= 1
        a, b = factor * delta(q), factor * end
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        rows.append(dict(t=t, local_norm=float(a.norm()), rollout_norm=float(b.norm()),
                         cosine=float(cosine_similarity(a.flatten(), b.flatten(), dim=0)),
                         difference_norm=float((a - b).norm())))
    return dict(probe="ShapeNet-C gaussian 5 row 0, XYZ 4+1, seed 0, CPU",
                torch=torch.__version__, xyz_sha256=AUDIT["files"][XYZ]["sha256"],
                trace=meta["denoiser_input_trajectory_sha256"], corrections=rows)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]).resolve()), indent=2, allow_nan=False))
