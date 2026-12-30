from unittest import TestCase
import numpy as np

from .lion import ARMS, check, settings


class MatchedLION(TestCase):
    def test_n8_and_channel_four(self):
        self.assertEqual(settings()['scales'],dict(zero=[0.,1.],half=[.5,1.],full=[1.,1.]))
        ids=np.array([17])
        labels=np.array([2])
        b=dict(dataset='scan',condition='uniform',ids=ids,keys=ids+2309,labels=labels,methods=ARMS,
               logits=np.zeros((1,3,15),np.float32),elapsed=1.,calls=np.full((1,3),8),
               seconds=np.ones((1,3)),peak_mib=np.ones((1,3)),encode_seconds=np.array([.2]),
               norms=np.array([[[0.,5.],[2.,5.],[4.,5.]]]),executed=[[24,3,3]],shared_sha256=np.full((1,6),'d'*64))
        check(b,'scan','uniform',ids,labels)
        b['norms'][0,1,1]=0.
        with self.assertRaises(AssertionError):
            check(b,'scan','uniform',ids,labels)
