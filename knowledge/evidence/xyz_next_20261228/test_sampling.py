import unittest

import numpy as np
import torch

from .sampling import calibration, choose, path, probe, schedule


class ToySampler:
    T = 500

    def __init__(self):
        self.times = []

    def gamma(self,t):
        return t[...,None]

    def alpha(self,gamma,target_tensor):
        return 1-gamma

    def sigma(self,gamma,target_tensor):
        return gamma+.01

    def phi(self,y,t,mask):
        self.times.append(int((t*500).long().item()))
        return y*.3


class ScheduleTest(unittest.TestCase):
    def test_ordering_gates_and_ties(self):
        a = np.broadcast_to([1.,3.,5.],(3,40,3)).copy()
        b = np.broadcast_to([3.,5.,7.],(3,15,3)).copy()
        knots = calibration(a,b)
        np.testing.assert_array_equal(knots, [2,4,6])
        self.assertEqual(choose(4.99,knots,'T'), (40,8))
        self.assertEqual(choose(5,knots,'T'), (60,8))
        self.assertEqual(choose(2.99,knots,'N'), (60,4))
        self.assertEqual(choose(3,knots,'N'), (60,8))
        b[2,:,2] = b[2,:,1]
        with self.assertRaises(ValueError):
            calibration(a,b)

    def test_calls_indices_reuse_and_terminal(self):
        y = torch.randn((1,37,3),generator=torch.Generator().manual_seed(2))
        mask = (torch.arange(37)<23)[None]
        zero = torch.zeros_like(y)
        self.assertEqual(schedule(60,4), [60,52,38,22,0])
        self.assertEqual(schedule(40,7), [40,35,30,25,20,15,10,0])
        for t in (40,60):
            for n in (4,7,8,9):
                net = ToySampler()
                v, first = probe(net,y,mask)
                self.assertGreater(v,0)
                out,meta = path(net,y,mask,zero,t,n,first=first)
                grid = schedule(t,n)
                self.assertEqual(net.times, ([60] if t==40 else [])+grid)
                self.assertEqual(meta['actual_calls'],len(net.times))
                self.assertEqual(meta['candidate_indices'],grid[-3:])
                other, _ = path(ToySampler(),y,mask,zero,t,n)
                self.assertTrue(torch.equal(out,other))
        net = ToySampler()
        _, first = probe(net,y,mask)
        out,meta = path(net,y,mask,y*.5,60,4,first=first,merge_guidance=True)
        self.assertEqual(len(net.times),meta['actual_calls'])
        self.assertEqual(len(net.times),6)
        self.assertFalse(meta['probe_shared'])
        with self.assertRaises(ValueError):
            path(net,y+1,mask,zero,60,4,first=first)
