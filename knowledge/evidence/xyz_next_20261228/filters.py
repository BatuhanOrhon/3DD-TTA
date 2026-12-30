"""One raw-point selection per XYZ/CF30 pair, before the shared author reader."""
from __future__ import annotations
from collections.abc import Iterator
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from knowledge.evidence.xyz_repair_20261226.rules import spatial


def validate(points: np.ndarray) -> None:
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 9
            or not np.issubdtype(points.dtype, np.floating) or not np.isfinite(points).all()
            or not np.ptp(points, axis=0).max() > 0):
        raise ValueError('Expected at least nine finite, noncollapsed XYZ rows')


def sor2(raw: np.ndarray) -> np.ndarray:
    validate(raw)
    # Equal coordinates count as separate neighbours, just as in the original pilot.
    d = cKDTree(raw).query(raw, 9)[0][:, 1:].mean(axis=1)
    limit = d.mean() + 2*d.std(ddof=1)
    if not np.isfinite(limit):
        raise ValueError('Invalid SOR2 threshold')
    keep = d <= limit
    validate(raw[keep])
    return keep


def selections(raw: np.ndarray, random_key: int | None = None) -> Iterator:
    validate(raw)
    yield 'plain', np.ones(len(raw), bool), 0.
    start = perf_counter()
    gate = spatial(raw)[0]
    elapsed = perf_counter() - start
    validate(raw[gate])
    yield 'gate8', gate, elapsed
    start = perf_counter()
    keep = sor2(raw)
    yield 'sor2', keep, perf_counter() - start
    if random_key is not None:
        start = perf_counter()
        random = np.zeros(len(raw), bool)
        random[np.random.default_rng([20261228, random_key]).choice(len(raw), keep.sum(), replace=False)] = True
        validate(raw[random])
        yield 'random', random, perf_counter() - start


def validate_reader(points: np.ndarray, mask: np.ndarray, index: np.ndarray) -> None:
    validate(points)
    if (mask.shape != (len(points),) or mask.dtype != bool or index.shape != mask.shape
            or index.dtype.kind not in 'iu' or (index < 0).any() or (index >= len(points)).any()
            or not 9 <= mask.sum() <= 2048 or not np.array_equal(index[index], index)
            or not np.array_equal(index[mask], np.flatnonzero(mask))):
        raise ValueError('Invalid reader mask, sample count or duplicate indices')
    validate(points[mask])


def paired_row(env: tuple, cf: tuple, ds: str, kind: str, raw: np.ndarray, key: int,
               guard, *, random_control: bool = False) -> dict:
    """Use the same filtered rows for the two original L4 entrypoints. No score reuse."""
    from knowledge.evidence.xyz_l4_20261228 import worker
    if ds not in ('modelnet', 'scan') or len(raw) > 2048 or raw.dtype != np.float32:
        raise ValueError('Expected the registered DGCNN development input')
    result = {}
    for name, keep, elapsed in selections(raw, key if random_control else None):
        guard()
        points = raw[keep]
        if len(points) < 20:
            raise ValueError('Too few rows for DGCNN')
        p, mask, index = worker.x.read_input(points, 0, kind, key, env[1], 'cpu')
        validate_reader(p[0].numpy(), mask[0].numpy(), index[0].numpy())
        pair = worker.row(env, cf, ds, kind, raw, keep, key, ('xyz_filtered','cf_filtered'), guard)
        if not np.array_equal(pair['calls'], [9, 30]) or not np.isfinite(pair['logits']).all():
            raise ValueError('Invalid paired inference or call count')
        result[name] = dict(pair, original_index=np.flatnonzero(keep), filter_sec=elapsed)
    return result
