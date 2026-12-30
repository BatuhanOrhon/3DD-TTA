from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import worker as w


class Channels(unittest.TestCase):
    def test_shared_latents_cost_and_single_channel(self):
        class VAE:
            decoder = torch.nn.Identity()
            global2style = torch.nn.Identity()

        prior, head = torch.nn.Identity(), torch.nn.Identity()
        model = SimpleNamespace(vae=VAE(), priors=[None,prior])
        gen = torch.Generator().manual_seed(31)
        h,z,g = [torch.randn(1,8192,1,1,generator=gen) for _ in range(3)]
        original = g.clone()
        state = dict(local_latent=h,shape_latent=z,noise=g,rng_after_prepare='same')
        seen = []
        def fake_decode(env,ds,arm,center,scale):
            self.assertIs(arm['local_latent'],h)
            self.assertIs(arm['shape_latent'],z)
            for _ in range(8):
                prior(h)
            seen.append(w.points(arm['noise']))
            return head(model.vae.decoder(h))[:,:15,0,0].numpy()[0]
        with patch.object(w.lion,'state_for',return_value=(state,None,None)), \
             patch.object(w.lion,'decode',side_effect=fake_decode), \
             patch.object(w.lion,'_restore_rng') as restore, \
             patch.object(w.lion,'stamp',side_effect=range(12)), \
             patch.object(torch.cuda,'reset_peak_memory_stats'), \
             patch.object(torch.cuda,'max_memory_allocated',return_value=2**20):
            row = w.predict((model,None,None,{'scan':head}),'scan',None,1,lambda:None)
        self.assertEqual(restore.call_count,5)
        self.assertEqual(row['executed'],[40,5,5])
        self.assertEqual(row['seconds'],[2]*5)
        self.assertEqual(len(prior._forward_hooks),0)
        self.assertTrue(torch.equal(g,original))
        for i,(a,b) in enumerate(((0,1),(.5,1),(1,1),(0,0),(1,0))):
            np.testing.assert_array_equal(seen[i],w.points(g)*torch.tensor([a,a,a,b]))
        for i,m in enumerate(('zero','half','full')):
            baseline = w.lion.variant(state,{},None,m)
            self.assertTrue(torch.equal(seen[i],w.points(baseline['noise'])))

    def test_fourth_interaction_sign(self):
        from .verify import interactions
        hit = np.zeros((16,105,5),dtype=bool)
        hit[1:,:,0] = True
        hit[1:,:,4] = True
        result = {r['group']:r for r in interactions('scan',hit)}
        self.assertEqual(result['original']['interaction_pp'],0)
        self.assertEqual(result['all15']['interaction_pp'],200)
        self.assertAlmostEqual(result['other14']['lo'],200)
        self.assertAlmostEqual(result['rotation']['hi'],200)
