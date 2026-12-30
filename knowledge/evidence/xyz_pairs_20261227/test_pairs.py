import unittest

import numpy as np

from .pairs import coefficients, draw, equal_norm, geometry, mix


class Pairs(unittest.TestCase):
    x = np.column_stack(([4, 0, 1, 7, 8, 4, 7.1, 15], np.zeros((8, 2))))
    mask = np.array([1, 1, 1, 1, 1, 1, 0, 1])
    noise = np.arange(24, dtype=float).reshape(8, 3) - 7

    def test_mask_repeats_and_coverage(self):
        n, p, e = geometry(self.x, self.mask)
        self.assertEqual(n, 5)
        np.testing.assert_array_equal(p, [[1, 2], [3, 4]])
        self.assertEqual(len(np.unique(p)), 4)
        np.testing.assert_allclose(e, [(1+225)/12, 1/6, (1+49+64+225)/15])
        z = mix(self.noise, p, 1, 0)
        np.testing.assert_array_equal(z[p[:, 0]], z[p[:, 1]])
        other = [0, 5, 6, 7]
        np.testing.assert_array_equal(z[other], .5*self.noise[other])

    def test_degenerate_and_ties(self):
        for a in ([0], [0, 0, 0], [-1, 0, 1]):
            x = np.zeros((len(a), 3))
            x[:, 0] = a
            _, p, e = geometry(x, np.ones(len(x)))
            self.assertTrue(np.isfinite(e).all())
            self.assertFalse(len(p))
            for z in draw(x, p, [0, 1, 1], 5).values():
                np.testing.assert_array_equal(z, x*.5)
        for bad in (np.zeros(8), np.full(8, 2), np.ones(7)):
            with self.assertRaises(ValueError):
                geometry(self.x, bad)

    def test_permutation_and_norm(self):
        perm = np.random.default_rng(1).permutation(8)
        n, p, e = geometry(self.x, self.mask)
        m, q, f = geometry(self.x[perm], self.mask[perm])
        self.assertEqual(n, m)
        np.testing.assert_array_equal(e, f)
        a = draw(self.noise, p, [.1, .9, .4], 17)
        b = draw(self.noise[perm], q, [.1, .9, .4], 17)
        for k in a:
            np.testing.assert_allclose(a[k][perm], b[k])
        self.assertAlmostEqual(np.linalg.norm(a['pair']), np.linalg.norm(a['iso']))
        self.assertFalse(np.allclose(a['pair'], a['iso']))
        self.assertFalse(np.allclose(a['pair'], a['shuffle']))
        zero = np.zeros_like(self.noise)
        np.testing.assert_array_equal(equal_norm(zero, zero), zero)
        np.testing.assert_array_equal(equal_norm(self.noise, zero), zero)

    def test_isotropic_and_clipping(self):
        p = np.arange(8).reshape(-1, 2)
        for s in (0., .5, 1.):
            np.testing.assert_array_equal(mix(self.noise, p, s, s), self.noise*s)
        z = mix(self.noise, p, 0., 1.)
        np.testing.assert_array_equal(z[::2], -z[1::2])
        raw, rho = coefficients([2., 2., 2.], np.array([1., 2.375, 3.]), 2.)
        np.testing.assert_array_equal(raw, [3., .25, -1.])
        np.testing.assert_array_equal(rho, [1., .5, 0.])
        with self.assertRaises(ValueError):
            coefficients([1.]*3, np.ones(3), 0)
