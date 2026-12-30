import unittest
import numpy as np

from .selector import choose, design, features, fit, PAIRS, scores


class SelectorTest(unittest.TestCase):
    def test_time_and_fallback(self):
        p = np.array([[.5,.1,.1,.1,.1],[.6,.6,.51,.4,.6],[.7,.6,.55,.51,.8]])
        times, missing = choose(p)
        np.testing.assert_array_equal(times, [0,3,2])
        np.testing.assert_array_equal(missing, [0,0,1])
        with self.assertRaises(ValueError):
            choose(p * np.nan)

    def test_geometry(self):
        schedule = np.tile([.98,.2],(5,1))
        x = np.random.default_rng(1).normal(size=(300,3))
        z = features(x,schedule,5)
        np.testing.assert_array_equal(z,features(np.vstack([x[::-1],x[:4]]),schedule,5))
        np.testing.assert_allclose(z,features(2*x+3,schedule,5),atol=1e-6)
        self.assertFalse(np.array_equal(z[0,:23],z[1,:23]))
        with self.assertRaises(ValueError):
            features(np.zeros((9,3)),schedule,5)

    def test_balanced_and_frozen(self):
        rng = np.random.default_rng(19)
        a = rng.normal(size=(4,300,3))
        data = design(a,{'train':a,'original':a},range(4),['train'],np.tile([.98,.2],(5,1)),5,0)
        self.assertEqual(data.shape,(4,1,3,5,24))
        net = fit(data,PAIRS[0])
        self.assertFalse(any(w.requires_grad for w in net[0].parameters()))
        np.testing.assert_array_equal(scores(net,data),scores(fit(data,PAIRS[0]),data))
