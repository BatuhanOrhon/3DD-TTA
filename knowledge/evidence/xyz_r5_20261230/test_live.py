import unittest
from types import SimpleNamespace
import numpy as np
import torch

from knowledge.evidence.xyz_next_20261228.test_trace import ToyPrior, OFFICIAL, w
from knowledge.evidence.xyz_next_20261228.test_sampling import ToySampler
from . import factorial as cf


class LiveTest(unittest.TestCase):
    def setUp(self):
        self.y=torch.randn((1,50,3),generator=torch.Generator().manual_seed(614))
        self.m=torch.ones((1,50),dtype=torch.bool)
        self.idx=torch.arange(50)[None]

    def test_factorial(self):
        pair=w.repair.transfer.load_cf(OFFICIAL,ToyPrior())
        cfg=cf.prepare({},(ToySampler(),),pair,None,None,'cpu')['config']
        key=25
        torch.manual_seed(key)
        ref=pair[0](SimpleNamespace(**w.repair.sh.CF_OPTIONS),pair[1],self.y,self.m[...,None].float(),self.idx)
        records=[]
        for arm in cf.ARMS:
            draws=cf.Draws(key,arm,cfg['fixed'])
            out=cf.predict(pair,self.y,self.m,self.idx,key,draws)
            if arm in ('iid_new','repeat_new'):
                self.assertTrue(torch.equal(ref,out))
            records.append(draws.summary())
        t,u,g,used=zip(*records)
        np.testing.assert_array_equal(t[:3],t[3:6])
        self.assertEqual((len(set(u)),len(set(g)),len(set(used))),(1,1,2))
        self.assertEqual(set(t[1]),{cfg['fixed']})
        self.assertGreater(len(set(t[2])),15)

    def test_pose(self):
        from . import pose_live as p
        from unittest.mock import patch
        self.m[0,36:]=False
        prior=ToySampler()
        args=prior,self.y,self.m,self.idx
        values={arm:p.run(*args,arm) for arm in p.ARMS}
        self.assertEqual(len(prior.times),9*len(p.ARMS))
        selected='incremental' if values['hybrid'][2]==8 else 'surface'
        for k in (0,1):
            self.assertTrue(torch.equal(values['hybrid'][k],values[selected][k]))
        with patch.object(p,'axis_gate',return_value=False):
            self.assertTrue(torch.equal(p.run(*args,'axis')[0],values['off'][0]))
        with patch.object(p,'axis_gate',return_value=True):
            self.assertEqual(p.run(*args,'axis')[2],4)
        trace=[]
        p.shared(*args,diagnostics=trace)
        self.assertEqual(len(trace),8)
        self.assertEqual(len(p.profile(self.y,trace)['reused_ms']),7)

    def test_schedule(self):
        from . import adaptive_live as a
        prior=ToySampler()
        m=self.m
        m[0,33:]=False
        cfg=dict(threshold=(0.,1.),knots=[[.01,.1,.2]]*2,rho=[0.,.1,.2],calibrated=[True,True])
        args=prior,self.y,m,29
        values={arm:a.sample(*args,arm,cfg) for arm in a.ARMS}
        self.assertTrue(torch.equal(values['adaptive'][0],values['fixed60'][0]))
        self.assertEqual(values['adaptive'][1],9)
        self.assertEqual(len(prior.times),sum(x[1] for x in values.values()))
        cfg['threshold']=(1.e6,0.)
        for suffix in ('','_merged'):
            out,count,_,_=a.sample(*args,'adaptive'+suffix,cfg)
            self.assertEqual(count,7)
            self.assertTrue(torch.equal(out,values['short'+suffix][0]))
        self.assertEqual(prior.times[-7:],a.SHORT)
        feat=a.dimensions(self.y[0].numpy())
        np.testing.assert_allclose(feat,a.dimensions(self.y[0].double().numpy()*2.7+5))
        self.assertEqual(a.options([.2,.01],cfg),(60,0.,0.,False))
        self.assertEqual(a.options([.2,.2],cfg),(60,0.,0.,True))
        self.assertEqual(a.options([.01,.01],cfg),(40,.5,.5,True))
        single=dict(cfg,calibrated=[False,True],scale16=True)
        self.assertEqual(a.options([.2,.01],single),(40,.5,.5,True))
        self.assertFalse(a.options([.01,.2],dict(single,scale16=False))[-1])
