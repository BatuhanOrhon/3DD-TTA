"""One command per registered arm group, on synthetic CPU geometry only."""
import unittest
from unittest.mock import patch

import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w
from .cf_trace import capture
from .masks import OFFICIAL
from .rotation import ARMS, decompose, run
from .test_sampling import ToySampler
from .test_trace import ToyPrior


class RotationTest(unittest.TestCase):
    def setUp(self):
        self.y = torch.randn(1,46,3,generator=torch.Generator().manual_seed(25))
        self.mask = torch.ones(1,46,dtype=torch.bool)
        self.idx = torch.arange(46)[None]

    def xyz(self,arm,trace=None):
        model = ToySampler()
        out,meta = run(model,self.y,self.mask,self.idx,arm,cf_trace=trace)
        self.assertEqual(len(model.times),9)
        self.assertEqual(meta['total_calls'],39 if arm in ARMS['R2'] else 9)
        self.assertTrue(torch.isfinite(out).all())
        return out, meta['rotations']

    def cf(self,lock=False):
        fn,model = w.repair.transfer.load_cf(OFFICIAL,ToyPrior())
        options = dict(w.repair.sh.CF_OPTIONS)
        if lock:
            options['input_lr'] = 0.
        torch.manual_seed(123)
        return capture(fn,model,options,self.y,self.mask,self.idx)[1]

    def test_R0(self):
        off, _ = self.xyz('off')
        direct, _ = self.xyz('pca')
        gated, rotations = self.xyz('surface')
        self.assertTrue(torch.equal(gated,direct if rotations else off))

    def test_R1(self):
        off, _ = self.xyz('off')
        for arm in ('r1','r8'):
            raw, _ = self.xyz(arm)
            for flag in (True,False):
                with patch('knowledge.evidence.xyz_pose_20261227.rotation.accept',return_value=flag):
                    gated, _ = self.xyz(arm+'_surface')
                    self.assertTrue(torch.equal(gated,raw if flag else off))

    def test_R2(self):
        trace = self.cf()
        off, _ = self.xyz('off')
        direct, applied = self.xyz('cf',trace)
        self.assertTrue(torch.equal(applied[0],trace['R'][0]))
        for flag in (True,False):
            with patch('knowledge.evidence.xyz_pose_20261227.rotation.accept',return_value=flag):
                gated, _ = self.xyz('cf_surface',trace)
                self.assertTrue(torch.equal(gated,direct if flag else off))

    def test_R3(self):
        full, locked = self.cf(), self.cf(True)
        parts = decompose(self.y,full,locked)
        self.assertEqual(tuple(parts),ARMS['R3'])
        self.assertTrue(torch.equal(parts['both'],full['final']))
        self.assertTrue(torch.equal(parts['locked'],locked['final']))
        locked['12/eps'] += 1
        with self.assertRaises(ValueError):
            decompose(self.y,full,locked)

    def test_R4(self):
        base, _ = self.xyz('terminal_off')
        for arm in ('terminal_pca','fixed','refresh'):
            result, steps = self.xyz(arm)
            self.assertTrue(torch.equal(base[:,:2],result[:,:2]))
            expected = base[:,2]@steps[-1] if steps else base[:,2]
            self.assertTrue(torch.equal(expected,result[:,2]))

    def test_R5(self):
        _, steps = self.xyz('incremental')
        self.assertEqual(len(steps),8)
        product = old = torch.eye(3)
        for r in steps:
            product = product @ (old.T@r)
            torch.testing.assert_close(product,r)
            old = r
