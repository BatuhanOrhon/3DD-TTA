import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import adaptive as study
from .masks import readers
from .test_sampling import ToySampler


class AdaptiveTest(unittest.TestCase):
    def test_endpoint_clipping_and_shared_profile(self):
        v=np.array([0.,1.,2.,3.,5.])
        knots=np.array([1.,2.,3.])
        rho=np.array([0.,.1,.2])
        np.testing.assert_allclose(study.amplitude(v,knots,rho),[.5,.5,.5*np.sqrt(.75),0.,0.])
        matrix={'x':{k:dict(enumerate(v)) for k in ('clean','noisy')}}
        groups,rms=study.locked_choices(matrix,knots,rho)
        amps,perm=groups['x']
        self.assertEqual(len(set(perm)),5)
        self.assertAlmostEqual(np.square(amps[:,perm]).sum(),rms**2*10)

    def test_live_actions_and_controls(self):
        raw=np.random.default_rng(40).normal(size=(45,3)).astype('f')
        env=(ToySampler(),readers()[0])
        ds,key='scan',111
        q=raw[study.w.spatial(raw)[0]]
        y,mask,_=study.w.x.read_input(q,0,'original',key,env[1],'cpu')
        v,_=study.probe(env[0],y,mask)
        rho=[0.,.2,.4]
        samples,nuis=study.controls(env[0],y,mask,key,rho)
        self.assertEqual(np.shape(samples),(3,3))
        self.assertEqual(len(nuis),7)
        self.assertTrue(np.isfinite(nuis).all())
        ctx=dict(v={(ds,key):v},h={(ds,key):1.},knots=np.array([1.,2.,3.]),shuffle={(ds,key):.3},
                 config=dict(rho=rho,policies=study.POLICIES,energy=.25))
        def measure():
            return study.measure(env,None,ds,'original',raw,key,lambda:None,{},ctx,'cpu')
        with patch.object(study.w.pose.pilot,'classify',lambda env,ds,o:o[0,2,0].numpy()):
            r=measure()
            self.assertEqual(tuple(r['calls']),(9,9,9,9,5,5,8,8,10,10))
            self.assertEqual(tuple(r['adaptive_calls']),(10,5,9,10,9,9))
            ctx['knots']=np.array([0.,v*.25,v*.5])
            s=measure()
            self.assertEqual(tuple(s['adaptive_calls']),(9,9,9,9,9,9))
            ctx['config']['policies']=()
            self.assertNotIn('adaptive_logits',measure())

    def test_pairing_and_matched_cost(self):
        from .adaptive_report import comparisons
        p=np.tile(np.array([0,1,1,0])[:,None],(1,16))
        q=1-p
        decision=p.astype(bool)
        hits=dict(t60=q,t40=p,T=np.where(decision,p,q),t60n9=p,t40n9=q)
        cost={name:dict(seconds=np.ones_like(p)) for name in hits}
        cost['T']['choice']=decision
        rows=[r for r in comparisons('modelnet',hits,cost,dict(T=9+p)) if r['group']=='all15']
        self.assertEqual(len(rows),8)
        self.assertTrue(all(r['diff_pp']==50 and r['calls']==9.5 for r in rows))
        self.assertEqual(next(r['gain'] for r in rows if r['control']=='t40'),30)
