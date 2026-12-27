"""Causal callbacks for a single proximal trajectory in run_lion_paper.infer."""

import torch

from knowledge.evidence.lion_paper_20261226.adaptive_20261227.policy import decide

ARMS = ("N5", "F2", "F4", "F6", "F8", "adaptive", "geometry")
LIMIT = 0.01


def motion(before, after):
    p, q = [h.reshape(1, -1, 4)[..., :3] for h in (before, after)]
    radius = (p - p.mean(1, keepdim=True)).square().sum()
    return ((q - p).square().sum() / radius.clamp_min(1e-12)).sqrt()


def rule(name, theta, values):
    if name in ("N5", "F8"):
        return None
    if name in ("F2", "F4", "F6"):
        return lambda saved, prev, cur: 2 * len(saved) == int(name[1])
    if name not in ("adaptive", "geometry"):
        raise ValueError("Unknown stopping rule")

    def stop(saved, prev, cur):
        _, ready = decide(torch.stack(saved, 2)[:, 0], theta)
        if name == "geometry":
            change = motion(prev, cur)
            values.append(change)
            ready = ready & (change <= LIMIT)
        return bool(ready.item())

    return stop
