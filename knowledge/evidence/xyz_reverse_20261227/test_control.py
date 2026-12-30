import unittest
from unittest.mock import patch
import torch
from knowledge.evidence.xyz_direction_20261227.test_direction import Prior
from .worker import damped, x


class Damping(unittest.TestCase):
    def test_first_estimate_only(self):
        prior = Prior()
        y = torch.arange(15,dtype=torch.float64).view(1,5,3)
        mask = torch.ones(1,5,dtype=torch.bool)
        times = []
        def check(q,reference,valid,**kwargs):
            self.assertIs(reference,y)
            t,state = prior.seen[-1]
            times.append(t)
            pred = (state-t/500)/(1-t/500)
            torch.testing.assert_close(q,(pred+y)/2 if t==80 else pred)
            return q
        with patch.object(x.diffusion,'correct',check):
            out,n,c = damped(prior,y,mask,torch.zeros_like(y))
        self.assertEqual((n,c,len(times)),(0,10,9))
