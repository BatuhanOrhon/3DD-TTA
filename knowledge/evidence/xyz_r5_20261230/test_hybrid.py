import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from knowledge.evidence.xyz_next_20261228.test_sampling import ToySampler
from . import hybrid
from .decisions import roughness, support
from .extend import paired_rotation, propose


class DecisionsTest(unittest.TestCase):
    def setUp(self):
        self.points=np.random.default_rng(20261230).normal(size=(46,3))
        self.r=Rotation.from_rotvec([.3,.2,.15]).as_matrix()

    def test_roughness(self):
        value=roughness(self.points)
        self.assertAlmostEqual(value,roughness(self.points@self.r+17))
        self.assertAlmostEqual(value,roughness(self.points.repeat(2,axis=0)))
        with self.assertRaises(AssertionError):
            roughness(self.points[:16])

    def test_alignment_and_cap(self):
        target=self.points@self.r
        fit,_=paired_rotation(self.points,target)
        np.testing.assert_allclose(fit,self.r,atol=1.e-12)
        with self.assertRaises(AssertionError):
            paired_rotation(self.points,target[::-1])
        choices=propose(self.points,dict(incremental=fit),True)
        self.assertAlmostEqual(Rotation.from_matrix(choices['scale2'][0]).magnitude(),np.pi/6)
        np.testing.assert_array_equal(choices['gate2'][0],choices['hybrid_gate2'][0])

    def test_offline_and_online(self):
        seq=np.stack([np.linalg.matrix_power(self.r,k) for k in range(1,9)])
        y=torch.from_numpy(self.points)[None]
        self.assertEqual(hybrid.supported(y,torch.from_numpy(self.r)),support(self.points,seq)[2])
        self.assertFalse(hybrid.supported(y[:,:16],torch.from_numpy(self.r)))

    def test_single_path(self):
        y=torch.from_numpy(self.points).float()[None]
        args=y,torch.ones_like(y[:,:,0],dtype=torch.bool),torch.arange(y.shape[1])[None]
        for result,arm,steps in ((True,'incremental',8),(False,'surface',1)):
            net=ToySampler()
            with patch.object(hybrid,'supported',return_value=result) as gate:
                value,meta=hybrid.run(net,*args)
            gate.assert_called_once()
            self.assertEqual((meta['arm'],meta['pose_steps'],len(net.times)),(arm,steps,9))
            control,_=hybrid.rot.run(ToySampler(),*args,arm)
            self.assertTrue(torch.equal(value,control))
