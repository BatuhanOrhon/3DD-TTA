import unittest
import numpy as np
import torch

from . import pose_study as p
from .masks import OFFICIAL
from .test_trace import ToyPrior
from .test_sampling import ToySampler


class PoseStudyTest(unittest.TestCase):
    def test_arms_and_known_rotations(self):
        shape=p.w.repair.transfer.load_cf(OFFICIAL,ToyPrior())
        cloud=torch.randn(1,44,3,generator=torch.Generator().manual_seed(56))
        args=shape,cloud,torch.ones(1,44,dtype=torch.bool),torch.arange(44)[None],79,lambda: None
        prior=ToySampler()
        r,q=p.evaluate(prior,*args,read=lambda x,cf: x.reshape(-1,3).mean(0).numpy())
        self.assertEqual(len(p.methods({})),20)
        self.assertEqual(len(prior.times),15*9)
        self.assertEqual(q.shape,cloud.shape)
        self.assertEqual(r['logits'].shape,(20,3))
        self.assertEqual(r['calls'],[9]*7+[39]*3+[0]+[30]*4+[9]*5)
        t=p.recovery(prior,*args)
        self.assertEqual(t.shape,(5,20,8))
        np.testing.assert_allclose(t[:,0,0],[10,20,30,45,30],atol=1e-4)
        self.assertTrue((t[:,0,1]>0).all())
        self.assertAlmostEqual(p.angle_ref(cloud[0],cloud[0]@cloud.new_tensor(p.rot.rigid.known_rotation(79,20))),20.,places=4)
