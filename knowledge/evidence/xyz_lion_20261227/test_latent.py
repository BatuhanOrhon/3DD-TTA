from types import SimpleNamespace
import unittest
import numpy as np
import torch

from .latent import METHODS, points, geometry_of, variations, variant, initial_probe


class Transfer(unittest.TestCase):
    def test_channels_and_sign(self):
        rng = torch.Generator().manual_seed(91)
        h,g = [torch.randn(1,8192,1,1,generator=rng) for _ in range(2)]
        original = g.clone()
        state = dict(local_latent=h,noise=g,shape_latent=h[:,:16])
        alpha = torch.tensor(.94)
        def eps(x,t,condition_input,clip_feat):
            self.assertEqual(t.item(),71)
            self.assertIs(condition_input,state['shape_latent'])
            torch.testing.assert_close(points(x)[:,:3],points(h)[:,:3]*alpha.sqrt())
            torch.testing.assert_close(points(x)[:,3],points(h)[:,3]*alpha.sqrt()+points(g)[:,3]*(1-alpha).sqrt())
            return h
        lion = SimpleNamespace(vae=SimpleNamespace(global2style=lambda z:z),priors=[None,eps])
        _,_,ref = geometry_of(h)
        paired,diag = variations(state,ref-[.03,.01,.02],20,1)
        np.testing.assert_allclose(diag[-3:]**2,[.4,.8,.6])
        result = {}
        away = initial_probe(lion,state,alpha)
        for m in METHODS:
            v = variant(state,paired,away,m)
            self.assertIs(v['local_latent'],h)
            self.assertIs(v['shape_latent'],state['shape_latent'])
            a = points(v['noise'])
            self.assertTrue(torch.equal(a[:,3],points(g)[:,3]))
            result[m]=a[:,:3]
        self.assertTrue(torch.equal(original,g))
        self.assertTrue(torch.equal(result['full'],points(g)[:,:3]))
        self.assertEqual(result['zero'].abs().max(),0)
        torch.testing.assert_close(result['away'],points(h)[:,:3]*.5)
        torch.testing.assert_close(result['away'],-result['toward'])
        torch.testing.assert_close(result['random'].norm(),result['away'].norm())
        torch.testing.assert_close(result['pair'].norm(),result['iso'].norm())
        self.assertRaises(ValueError,points,h[:,:6144])


class Integrity(unittest.TestCase):
    def test_report_and_accounting(self):
        from .report import validate, tables, KINDS, BUDGETS
        ids = np.arange(15)
        parts = {}
        for j,k in enumerate(KINDS):
            b = dict(ids=ids,labels=ids,keys=ids+2309*j,condition=k,dataset='scan',
                methods=METHODS,calls=np.tile(BUDGETS,(15,1)),executed=np.tile([73,9,9],(15,1)),
                logits=np.zeros((15,9,15),np.float32),seconds=np.ones((15,9)),elapsed=10,
                peak_mib=np.ones((15,9)),common_seconds=np.full((15,3),.1),
                norms=np.tile([0,1,2,1,1,1,.5,.5,.5],(15,1)),
                diagnostics=np.tile([2048,500,1,1,1,1,1,1,1,1,1],(15,1)),
                shared_sha256=np.array([[str(i).zfill(64)]*7 for i in ids]))
            validate(b,'scan',k,ids,ids)
            parts[k]=b
        self.assertEqual(len(tables('toy','scan',parts)['paired.csv'].splitlines()),1+14*18)
        b['executed'][0,0] = 72
        self.assertRaises(AssertionError,validate,b,'scan',k,ids,ids)
