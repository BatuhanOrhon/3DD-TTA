import unittest
from unittest.mock import patch
import torch
from . import direction as d


class Prior:
    T = 500
    def __init__(self):
        self.seen = []

    def gamma(self, t):
        return t

    def alpha(self, t, target_tensor):
        return (1-t).reshape(1, 1, 1)

    def sigma(self, t, target_tensor):
        return t.reshape(1, 1, 1)

    def phi(self, z, t, mask):
        self.seen.append(((500*t).long().item(), z.clone()))
        return torch.ones_like(z)


class Checks(unittest.TestCase):
    def test_sign_norm_and_zero(self):
        y = torch.arange(12, dtype=torch.float64).view(1, 4, 3)
        eps, g = torch.ones_like(y), y.flip(1)
        z, r, pre = d.starts(y, eps, .8, .2, g)
        torch.testing.assert_close(z, -.5*eps)
        torch.testing.assert_close(pre, y-.125)
        torch.testing.assert_close(.8*pre, .8*y+.2*z)
        torch.testing.assert_close(r.norm(), z.norm())
        self.assertRaises(ValueError, d.starts, y, eps, .8, .2, 0*g)
        a, b, c = d.starts(y, 0*eps, .8, .2, 0*g)
        self.assertTrue(torch.equal(a, b) and torch.allclose(c, y))

    def test_reference_guidance_inversion_and_cost(self):
        y = torch.arange(12, dtype=torch.float64).view(1, 4, 3)
        mask = torch.tensor([[True, True, True, False]])
        beginnings = {}
        for name in d.METHODS:
            model, trace = Prior(), []
            def check(q, reference, valid, **kwargs):
                self.assertIs(reference, y)
                self.assertTrue(torch.equal(mask, valid))
                trace.append(q)
                return q
            with patch.object(d.diffusion, 'correct', check):
                out, probe, budget = d.sample(model, y, mask, y, name)
            self.assertEqual(probe, 2 if name=='invert10' else int(name.startswith(('toward','away','random','pre'))))
            self.assertEqual(len(model.seen), 10 if name.endswith('10') else 9)
            self.assertEqual([x[0] for x in model.seen[probe:]], d.GRIDS[budget-probe])
            beginnings[name] = model.seen[probe][1]
            q = (beginnings[name]-.16)/.84
            torch.testing.assert_close(trace[0], q+.5*(q-y) if name.startswith('guide') else q)
            self.assertEqual(out.shape, (1,3,4,3))
        torch.testing.assert_close(beginnings['toward10'], beginnings['pre10'])
        torch.testing.assert_close(beginnings['away10']+beginnings['toward10'], 2*.84*y)
        torch.testing.assert_close(beginnings['invert10'], .84*y+.16)
        torch.testing.assert_close(beginnings['guide9'], beginnings['zero9'])
