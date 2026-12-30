import unittest
from unittest.mock import patch
import numpy as np
from . import worker as w


class GatherTest(unittest.TestCase):
    def test_same_prediction_for_same_time(self):
        ds,n = 'scan',15
        ids = np.arange(n)
        order = np.tile(ids[::-1],(16,1))
        chosen = np.random.default_rng(1).integers(0,5,(16,n,3))
        missing = chosen==2
        p = np.eye(n,dtype=np.float32)[:,None,:] * (np.arange(15,dtype=np.float32)[None,:,None]+1)
        parts = {}
        for j,k in enumerate(w.KINDS):
            b = dict(dataset=ds,condition=k,ids=ids,labels=ids,keys=ids+2309*j,methods=w.METHODS,
                     logits=p,calls=np.full((n,15),9),seconds=np.ones((n,15)),peak_mib=np.ones((n,15)),elapsed=1)
            w.validate(b,ds,k,ids,ids)
            parts[k]=b
        with patch.object(w,'policy',return_value=(chosen,missing,order)):
            view,controls = w.gather(ds,parts)
            for j,k in enumerate(w.KINDS):
                b = view[k]
                def values(name):
                    return b['logits'][:,b['methods'].index(name)].max(-1)-1
                np.testing.assert_array_equal(values('full_selected'),chosen[j,:,0])
                np.testing.assert_array_equal(values('zero_selected_shuffle'),5+chosen[j,::-1,0])
                np.testing.assert_array_equal(values('pair_first'),10+np.where(missing[j,:,0],0,chosen[j,:,0]))
            self.assertEqual(len(w.tables('toy',ds,parts)['paired.csv'].splitlines()),1+18*sum(map(len,controls.values())))
