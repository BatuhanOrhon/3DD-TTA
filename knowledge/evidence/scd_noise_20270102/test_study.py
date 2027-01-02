from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from .impulse import renew
from .probe import score
from .summary import diagnostic, intervention


class StudyTest(unittest.TestCase):
    def test_cutoff_tie(self):
        hit = np.array([False] * 37 + [True, False, True])
        auc, precision = score(np.array([0.] * 37 + [1., 1., 2.]), hit)
        self.assertAlmostEqual(precision, .75)
        self.assertAlmostEqual(auc, 1 - .5 / 76)
        self.assertEqual(score(np.ones(40), hit), (.5, .05))

    def test_selective_update(self):
        eps = torch.arange(15.).view(1, 5, 3)
        ids = torch.tensor([4, 1])
        xi = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
        out, energy = renew(eps, ids, xi, torch.full((1,1,1), 5.), torch.full((1,1,1), 9.))
        expected = 5*eps
        expected[0,ids] = 4*eps[0,ids] + 3*xi
        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(energy, (expected-5*eps).square().sum().item())
        zero,_ = renew(eps, ids, xi, torch.tensor(5.), torch.tensor(0.))
        self.assertTrue(torch.equal(zero, 5*eps))

    def test_tables_from_recorded_votes(self):
        src = Path(__file__).parent
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            diagnostic(src,out)
            intervention(src,out)
            intervention(src,out,initial=True)
            for name in ('ranking.csv','effect.csv','start_effect.csv'):
                self.assertEqual((src/name).read_bytes(), (out/name).read_bytes())
