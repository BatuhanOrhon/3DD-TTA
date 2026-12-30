import unittest
import numpy as np
import torch
from .rotation import ANGLES, chamfer, degrees, known_rotation, optimize, rotation6


class PoseTest(unittest.TestCase):
    def test_orthogonal(self):
        for a in ANGLES:
            r = known_rotation(3,a)
            self.assertAlmostEqual(float(degrees(r)),a)
            v = torch.tensor(r.T[:2].ravel())
            np.testing.assert_allclose(rotation6(v).numpy(),r,atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(r),1.)

    def test_stop_gradient_and_direction(self):
        y = torch.randn((64,3),dtype=torch.double,generator=torch.Generator().manual_seed(10))
        r = torch.tensor(known_rotation(42,5))
        q = (y@r).requires_grad_()
        loss = chamfer(y,q)
        d = torch.cdist(y,q).square()
        torch.testing.assert_close(loss,d.min(0).values.mean()+d.min(1).values.mean())
        with torch.no_grad():
            for steps in (1,8):
                a = optimize(y,q,steps)
                self.assertLess(chamfer(y@a,q),loss)
                self.assertLess(degrees((r.T@a).numpy()),5)
                self.assertIsNone(q.grad)
                self.assertFalse(a.requires_grad)
        torch.testing.assert_close(optimize(y,y,1),torch.eye(3,dtype=y.dtype))
        self.assertRaises(ValueError,optimize,y,q,0)
