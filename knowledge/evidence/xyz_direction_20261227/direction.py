"""Frozen XYZ prior, fixed SCD reference. All forward queries count towards each method."""
from unittest.mock import patch
import torch
import cloudfixer_diffusion as diffusion

GRIDS = {8: [80, 68, 56, 44, 32, 20, 10, 0],
         9: list(range(80, -1, -10)),
         10: [80, 71, 62, 53, 44, 36, 28, 20, 10, 0]}
METHODS = ('toward10', 'away10', 'random10', 'pre10', 'invert10', 'zero10', 'half10',
           'toward9', 'zero9', 'half9', 'guide9', 'guide10')


def coefficients(model, y, index):
    t = y.new_full((1, 1), index / 500)
    assert (t * 500).long().item() == index
    g = model.gamma(t)
    return t, model.alpha(g, target_tensor=y), model.sigma(g, target_tensor=y)


def starts(y, eps, a, s, g):
    """Moving halfway to q means subtracting half the predicted noise."""
    d = (a*y - s*eps)/a - y
    toward = -0.5*eps
    length = torch.linalg.vector_norm(g)
    if length == 0 and torch.any(toward != 0):
        raise ValueError('Cannot match a nonzero direction with a zero random vector')
    random = g*(torch.linalg.vector_norm(toward)/length) if length > 0 else torch.zeros_like(g)
    return toward, random, y + 0.5*d


def invert(model, y):
    # Two deterministic DDIM updates, no SCD on this forward path.
    z = coefficients(model, y, 0)[1]*y
    for i, j in ((0, 40), (40, 80)):
        t, a, s = coefficients(model, y, i)
        eps = model.phi(z, t, torch.ones_like(y[..., :1]))
        _, an, sn = coefficients(model, y, j)
        z = an*((z - s*eps)/a) + sn*eps
    return (z - an*y)/sn


@torch.no_grad()
def sample(model, y, mask, g, method):
    if method not in METHODS or y.shape[0] != 1 or y.shape != g.shape:
        raise ValueError('Expected one cloud, a matched draw and a declared method')
    budget = 10 if method.endswith('10') else 9
    mode = method[:-len(str(budget))]
    initial, noise = y, torch.zeros_like(y)
    correct = diffusion.correct
    count = 0

    def step(q, reference, valid, **kwargs):
        nonlocal count
        assert reference is y
        if kwargs['index'] == 80 and mode == 'guide':
            q = q + 0.5*(q-y)
            count += 1
        return correct(q, reference, valid, **kwargs)

    with patch.object(model, 'phi', wraps=model.phi) as phi:
        if mode in ('toward', 'away', 'random', 'pre'):
            t, a, s = coefficients(model, y, 80)
            eps = model.phi(a*y, t, torch.ones_like(y[..., :1]))
            toward, random, pre = starts(y, eps, a, s, g)
            if mode == 'pre':
                initial = pre
            else:
                noise = {'toward': toward, 'away': -toward, 'random': random}[mode]
        elif mode == 'invert':
            noise = invert(model, y)
        elif mode == 'half':
            noise = 0.5*g
        additional = phi.call_count
        grid = GRIDS[budget - additional]
        with patch.object(diffusion, 'correct', step):
            out, meta = diffusion.sample(model, initial, mask, noise, steps=len(grid)-1,
                start=80, schedule=grid, tau=.1, retained=.95, probe_indices=[20, 10, 0],
                pose_reference=lambda i, q: y)
        assert count == int(mode == 'guide')
        assert meta['candidate_indices'] == [20, 10, 0] and meta['indices'] == grid
        assert phi.call_count == budget == meta['denoiser_calls'] + additional
    return out, additional, budget
