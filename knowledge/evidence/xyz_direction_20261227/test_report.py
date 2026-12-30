import csv
import unittest
import numpy as np
from .report import KINDS, METHODS, selection, tables, validate


class Scores(unittest.TestCase):
    def test_matched_budgets(self):
        y = np.repeat(np.arange(15),8)
        ids = selection(y,2309)
        np.testing.assert_array_equal(y[ids],np.arange(15))
        parts = {}
        for i,k in enumerate(KINDS):
            b = dict(dataset='scan',condition=k,ids=ids,keys=ids+i*2309,labels=y[ids],methods=METHODS,
                     calls=np.tile([10]*7+[9]*4+[10],(15,1)),extra=np.tile([1,1,1,1,2,0,0,1,0,0,0,0],(15,1)),
                     logits=np.zeros((15,12,15),np.float32),seconds=np.ones((15,12)),peak_mib=np.ones((15,12)),elapsed=1)
            b['logits'][1,0,1] = i
            validate(b,'scan',k,ids,y[ids])
            parts[k]=b
        rows = list(csv.DictReader(tables('toy','scan',parts)['paired.csv'].splitlines()))
        self.assertEqual(len(rows),18*14)
        self.assertTrue(all(r['control'][-1]==r['method'][-1] for r in rows))
        ref=next(r for r in rows if r['group']=='all15' and r['method']=='toward10' and r['control']=='zero10')
        self.assertEqual((ref['gain'],ref['loss']),('15','0'))
        b['calls'][1, 0] = 9
        self.assertRaises(AssertionError, validate, b,'scan',k,ids,y[ids])
