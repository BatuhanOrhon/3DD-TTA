import json
import unittest

import numpy as np
import torch

from .diagnostic import archive, methods


class DiagnosticTest(unittest.TestCase):
    def test_lossless_mapping_and_first_gradient(self):
        tr={name:{'00/t':torch.tensor(0.),'00/eps':torch.zeros(4),'00/chamfer_grad':torch.ones(4)}
            for name in methods({})}
        tr['plain'].pop('00/chamfer_grad')
        tr['cross']['00/chamfer_grad'][3]+=1e-5
        a=archive(tr)
        info=json.loads(a['trace'])
        self.assertEqual(len(a),5)
        self.assertEqual([f for f,d in info['checks']['order'] if d],['00/chamfer_grad'])
        for name,trace in tr.items():
            for field,data in trace.items():
                h,dtype,shape=info['mapping'][name][field]
                np.testing.assert_array_equal(a[h].view(dtype).reshape(shape),data.numpy())
        tr['cross']['00/eps'][0]=1
        with self.assertRaises(AssertionError):
            archive(tr)
