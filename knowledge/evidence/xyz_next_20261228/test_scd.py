import unittest

import torch

from . import scd
from .test_sampling import ToySampler


class ScdTest(unittest.TestCase):
    def setUp(self):
        self.y=torch.randn(1,43,3,generator=torch.Generator().manual_seed(19))
        self.mask=torch.arange(43)[None]<35

    def test_both_directions_and_invalid_anchors(self):
        q=.99*self.y+torch.sin(self.y)*.1
        f,r,kf,kr=scd.x.diffusion.trimmed_neighbors(q,self.y,self.mask,.95)
        for forward,reverse in [(kf,kr),(kf,kr&False),(kf&False,kr)]:
            u=self.y.clone().requires_grad_()
            loss=scd.objective(q,u,f,r,forward,reverse)
            g,=torch.autograd.grad(loss,u)
            change=scd.observation_step(q,self.y,f,r,forward,reverse,self.mask)
            torch.testing.assert_close(change,-scd.STEP*g)
            self.assertEqual(change[~self.mask].count_nonzero(),0)

    def test_incremental_updates_and_gradient(self):
        results={}
        for name in scd.MAIN+scd.PROTECT:
            prior=ToySampler()
            out,s,m=scd.run(prior,self.y,self.mask,name)
            self.assertEqual(len(prior.times),9)
            self.assertTrue(torch.isfinite(out).all())
            results[name]=out
            if name in ('moving','fixed'):
                torch.testing.assert_close(s.sum(0),m)
                self.assertEqual(m[~self.mask].count_nonzero(),0)
                self.assertGreater(float(m.abs().max()),0.)
        self.assertFalse(torch.equal(results['fixed'],results['moving']))
        self.assertFalse(torch.equal(results['latent_grad'],results['estimate']))
        self.assertTrue(torch.equal(results['raw'],results['estimate']))
