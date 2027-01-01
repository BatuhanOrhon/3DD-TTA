"""Observation-only variants. No class, type, severity or seed arguments."""
import numpy as np
import torch
from scipy.spatial import cKDTree


def blind(raw, ops, device, *, unique=True, tol=1.e-4):
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError('Invalid XYZ input')
    # Reproduce the original first-representative rule, including chains of near ties.
    idx = np.arange(len(raw))
    pairs = cKDTree(raw).query_pairs(tol * 1.001, output_type='ndarray')
    if len(pairs):
        a, b = pairs.T
        close = np.sum(np.power(raw[a]-raw[b], 2), axis=-1) < tol**2
        a, b = a[close], b[close]
        keep = ~np.isin(a, b)
        order = np.argsort(a[keep], kind='stable')
        idx[b[keep][order]] = a[keep][order]
    mask = idx == np.arange(len(idx))
    base = raw[mask] if unique and not mask.all() else raw
    center = base.mean(0, keepdims=True)
    scale = np.std(base-center)
    if not np.isfinite(scale) or scale <= 0 or mask.sum() < 2:
        raise ValueError('Degenerate input')
    aligned = ops['rotate_pc']((raw-center)/scale).astype(np.float32)
    return tuple(torch.as_tensor(v, device=device)[None] for v in (aligned, mask, idx))
