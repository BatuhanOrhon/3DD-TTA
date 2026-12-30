"""Initial XYZ noise in the common and relative modes of disjoint mutual pairs."""
import numpy as np
from scipy.spatial import cKDTree


def geometry(x, mask):
    x, mask = np.asarray(x, np.float64), np.asarray(mask)
    if (x.ndim != 2 or x.shape[1] != 3 or mask.shape != (len(x),) or
            not np.isfinite(x).all() or not np.isin(mask, [0, 1]).all() or not mask.any()):
        raise ValueError('Expected finite XYZ and a nonempty binary mask')
    ids = np.flatnonzero(mask)
    # Lexicographic order also makes the shuffled control independent of point order.
    _, first, counts = np.unique(x[ids], axis=0, return_index=True, return_counts=True)
    ids = ids[first[counts == 1]]
    points = x[ids]
    pairs = np.empty((0, 2), dtype=int)
    if len(ids) >= 2:
        dist, near = cKDTree(points).query(points, k=3)
        other = near[:, 1]
        sole = ~np.isclose(dist[:, 1], dist[:, 2], rtol=1e-12, atol=0)
        row = np.arange(len(ids))
        keep = sole & sole[other] & (other[other] == row) & (row < other)
        pairs = ids[np.stack((row[keep], other[keep]), axis=1)]
    energy = np.zeros(3)
    if len(ids):
        energy[2] = np.mean(points ** 2)
    if len(pairs):
        a, b = x[pairs.T]
        energy[:2] = np.mean((a+b)**2)/2, np.mean((a-b)**2)/2
    return len(ids), pairs, energy


def coefficients(reference, observed, ratio):
    raw = 1 + ratio * (np.asarray(reference) - observed)
    if not 0 < ratio < np.inf or raw.shape != (3,) or not np.isfinite(raw).all():
        raise ValueError('Expected three finite moments and positive alpha²/sigma²')
    return raw, np.sqrt(np.clip(raw, 0, 1))


def mix(noise, pairs, common, relative):
    result = noise * .5
    left, right = pairs.T
    a, b = noise[left], noise[right]
    # Inverse of the orthonormal two-point transform, composed with its forward map.
    same, cross = (common + relative) / 2, (common - relative) / 2
    result[left], result[right] = same*a + cross*b, same*b + cross*a
    return result


def equal_norm(noise, target):
    norm = np.linalg.norm(noise)
    return noise * (np.linalg.norm(target) / norm) if norm else np.zeros_like(noise)


def draw(noise, pairs, rho, seed):
    if not len(pairs):
        return dict.fromkeys(('pair', 'iso', 'shuffle', 'single'), .5 * noise)
    pair = mix(noise, pairs, *rho[:2])
    shuffled = np.random.default_rng([20261227, seed]).permutation(pairs.ravel()).reshape(-1, 2)
    return dict(pair=pair, iso=equal_norm(noise, pair), shuffle=mix(noise, shuffled, *rho[:2]),
                single=noise*rho[2])
