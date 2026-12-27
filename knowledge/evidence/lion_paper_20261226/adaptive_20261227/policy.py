"""One causal LION PM decision, shared by replay and live B1 inference."""

import math

import torch


def decide(prefix, theta, mode="adaptive"):
    if prefix.ndim != 3 or prefix.shape[1] not in (1, 2, 3, 4) or prefix.shape[2] < 2:
        raise ValueError("Expected batch x observed checkpoints x classes")
    if not 0 < theta <= 0.5 or mode not in ("adaptive", "entropy", "stable"):
        raise ValueError("Invalid exit policy")
    _, k, classes = prefix.shape
    p = prefix.double().softmax(-1).mean(1)
    top = p.argmax(-1)
    if k == 4:
        return top, torch.ones_like(top, dtype=torch.bool)
    entropy = torch.special.entr(p).sum(-1) / math.log(classes)
    certain = entropy <= theta * (0.5, 1.0, 2.0)[k - 1]
    if mode == "entropy" or (k == 1 and mode == "adaptive"):
        return top, certain
    stable = (prefix[:, -2:].argmax(-1) == top[:, None]).all(1) & (k > 1)
    return top, stable if mode == "stable" else stable & certain
