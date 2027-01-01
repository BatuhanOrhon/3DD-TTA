"""Deterministic CPU checks independent of any panel or checkpoint."""
import unittest
import numpy as np
import torch

from .experiments import expand
from .reader import blind
from .sampler import Arm, correct, solve
from .worker import live


class Toy:
    T = 500

    def __init__(self):
        self.visits = []

    def gamma(self, t):
        return t

    def alpha(self, g, target_tensor):
        return 1.-g[...,None]**2

    def sigma(self, g, target_tensor):
        return g[...,None]+.003

    def phi(self, state, t, node):
        assert not torch.is_grad_enabled() and node.shape == state.shape[:-1]+(1,)
        self.visits.append(round(500*t.item()))
        return .1*state


def prep(y):
    return y,torch.ones(y.shape[:2],dtype=torch.bool),torch.arange(y.size(1))[None]


class TestDRN(unittest.TestCase):
    def test_reader(self):
        cloud = np.array([[0,0,0],[1,1,1],[0,0,0],[1,1,1.00005],[0,1,1]],np.float32)
        ops = dict(rotate_pc=lambda v:v)
        y,mask,idx = blind(cloud,ops,'cpu')
        self.assertEqual(idx.tolist(),[[0,1,0,1,4]])
        self.assertEqual(int(blind(cloud,ops,'cpu',tol=1.e-6)[1].sum()),4)
        self.assertAlmostEqual(y[mask].std(unbiased=False).item(),1.,places=6)
        self.assertLess(float(y[mask].mean(0).abs().max()),1.e-6)
        with self.assertRaises(ValueError):
            blind(cloud*0,ops,'cpu')

    def test_reference_and_permutation(self):
        y = torch.randn(1,1024,3,generator=torch.Generator().manual_seed(11))
        pair,noise,ids = expand(y,7)
        self.assertEqual(len(ids),0)
        p = prep(y)
        for pose in (False,True):
            original = live.run(Toy(),*p,'surface' if pose else 'off')[0][:,2]
            model = Toy()
            new,_ = solve(model,p,pair,noise,Arm(cap=True,pose=pose))
            self.assertTrue(torch.equal(new,original))
            self.assertEqual(model.visits,[60,52,45,38,30,22,15,8,0])
        z = y[:,:80]
        order = torch.randperm(80,generator=torch.Generator().manual_seed(11))
        a,g,_ = expand(z,77,132)
        b,h,_ = expand(z[:,order],77,132)
        index = torch.cat((order,torch.arange(80,132)))
        self.assertTrue(torch.equal(a[:,index],b) and torch.equal(g,h))
        out,_ = solve(Toy(),prep(z),a,g,Arm(cap=True))
        moved,_ = solve(Toy(),prep(z[:,order]),b,h,Arm(cap=True))
        torch.testing.assert_close(out[:,index],moved,rtol=1.e-5,atol=1.e-5)

    def test_cut_and_lock(self):
        y = torch.randn(1,60,3,generator=torch.Generator().manual_seed(14))
        init,noise,_ = expand(y,123,120)
        for cap in (False,True):
            q,meta = solve(Toy(),prep(y),init,noise,Arm(cap=cap,lock=True))
            self.assertTrue(torch.equal(q[:,:60],y))
            self.assertEqual((meta['fwd'],meta['rev']),(57 if cap else 114,57))

    def test_prox_and_overshoot(self):
        q = torch.tensor([[[0.,0.,0.],[20.,0.,0.]]])
        ref = torch.tensor([[[1.,0.,0.]]]).repeat(1,16,1)
        args = (q,ref,prep(ref)[1])
        scale = (torch.tensor(.1),torch.tensor(.2),.05)
        value,stats = correct(*args,Arm(),*scale)
        self.assertGreater(float(value[0,0,0]),1.)
        self.assertEqual(stats[1],1)
        for mode in ('limit','prox','measure'):
            v,d = correct(*args,Arm(safeguard=mode),*scale)
            self.assertEqual(int(d[4]),1)
            self.assertAlmostEqual(float(d[5]),1/3,places=6)
            self.assertAlmostEqual(float(v[0,0,0]),dict(limit=1.,prox=1.6/2.6,measure=4/3)[mode],places=6)
            self.assertTrue(torch.equal(v[:,1],value[:,1]))
        for arm in (Arm(prox=True),Arm(prox=True,robust=True,beta=.5,power=.5)):
            v,_ = correct(*args,arm,*scale)
            self.assertTrue(0 < float(v[0,0,0]) < 1)
            self.assertTrue(torch.equal(v[:,1],q[:,1]))

    def test_fresh(self):
        y = torch.randn(1,50,3,generator=torch.Generator().manual_seed(71))
        def path(mode,seed):
            return solve(Toy(),prep(y),y,torch.zeros_like(y),Arm(zeta=.8,blend=mode),seed=seed)[0]
        fresh = path('fresh',1)
        self.assertTrue(torch.equal(fresh,path('fresh',1)))
        self.assertFalse(torch.equal(fresh,path('same',1)))
        self.assertFalse(torch.equal(fresh,path('fresh',2)))
        self.assertTrue(torch.equal(path('shrink',1),path('shrink',2)))


if __name__ == '__main__':
    unittest.main()
