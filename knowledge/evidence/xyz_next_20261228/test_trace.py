import sys
from types import SimpleNamespace
import unittest

import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w
from knowledge.evidence.xyz_pose_20261227.rotation import rotation6
from .cf_trace import capture, check_rotation, compare
from .masks import OFFICIAL


class ToyPrior(torch.nn.Module):
    def gamma(self,t):
        return t

    def inflate_batch_array(self,t,x):
        return t[...,None]

    def alpha(self,t,x):
        return 1-t

    def sigma(self,t,x):
        return t

    def forward(self,x,**kwargs):
        return None, x*.9


class TraceTest(unittest.TestCase):
    def test_pinned_function_and_draws(self):
        fn, model = w.repair.transfer.load_cf(OFFICIAL,ToyPrior())
        y = torch.randn(1,34,3, generator=torch.Generator().manual_seed(0))
        mask = torch.ones(1,34,dtype=torch.bool)
        idx = torch.arange(34)[None]
        cfg = w.repair.sh.CF_OPTIONS
        torch.manual_seed(31)
        baseline = fn(SimpleNamespace(**cfg), model, y, mask[...,None].float(), idx).detach()
        final_rng = torch.get_rng_state()
        copies = []
        for _ in range(2):
            torch.manual_seed(31)
            result, data = capture(fn, model, cfg, y, mask, idx)
            self.assertTrue(torch.equal(result,baseline))
            self.assertTrue(torch.equal(torch.get_rng_state(),final_rng))
            self.assertIsNone(sys.gettrace())
            copies.append(data)
        self.assertTrue(all(r['max_abs']==0 for r in compare(*copies)))
        self.assertFalse(torch.equal(data['R'],data['29/rot']))
        self.assertTrue(torch.equal(data['delta'],data['29/delta']))
        self.assertGreater(float(data['delta'].abs().max()), 0.)
        copies[1]['03/eps'][0,0,0] += 1
        self.assertEqual([r['field'] for r in compare(*copies) if r['max_abs']], ['03/eps'])

    def test_right_rotation_inverse_and_relative_chain(self):
        identity = torch.eye(3, dtype=torch.float64)
        self.assertTrue(torch.equal(rotation6(identity[:2].flatten()), identity))
        y = torch.randn(1,17,3,dtype=torch.float64)
        old, points = identity, y
        for axis in identity:
            a = torch.linalg.matrix_exp(torch.linalg.cross(axis.expand_as(identity),identity)*.35)
            check_rotation(a)
            torch.testing.assert_close(y @ a @ a.T, y)
            r = rotation6(a.T[:2].flatten())
            torch.testing.assert_close(r, a)
            points = points @ (old.T @ r)
            torch.testing.assert_close(points, y @ r)
            old = r
        with self.assertRaises(AssertionError):
            check_rotation(-identity)
