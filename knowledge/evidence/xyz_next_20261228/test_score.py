import unittest

import numpy as np

from .freeze import irregularity, threshold
from .score import select, shuffles


class GeometrySelectionTest(unittest.TestCase):
    def test_unique_positions_and_linear_quantiles(self):
        x = np.random.default_rng(10).normal(size=(37, 3))
        r = np.sort(np.linalg.norm(x[:,None]-x, axis=2), axis=1)[:,8]
        expected = np.percentile(r, 90) / np.median(r)
        self.assertAlmostEqual(irregularity(x), expected)
        self.assertAlmostEqual(irregularity(np.repeat(x[::-1], 3, 0)*5+100), expected)
        self.assertIsNone(irregularity(x[:8]))

    def test_domain_mass_and_exact_crossing(self):
        self.assertEqual(threshold({'a': [1.]*40, 'b': [2.]*12+[3.]*3}), 2.)
        self.assertEqual(threshold({'a': [1.]*40, 'b': [2.]*11+[3.]*4}), 3.)

    def test_permutations_and_constant_selection(self):
        choice = np.array([[0,1,1],[1,0,1],[1,0,0],[0,0,0]], bool)
        profile, flat = shuffles(choice, 20261227, 100)
        for draw in profile:
            self.assertEqual(sorted(map(tuple, draw)), sorted(map(tuple, choice)))
        self.assertTrue((flat.sum((1,2)) == choice.sum()).all())
        self.assertTrue(np.any(flat.sum(1) != choice.sum(0)))
        for bit in (False,True):
            np.testing.assert_array_equal(select(choice, ~choice, np.full_like(choice, bit)), choice ^ bit)
