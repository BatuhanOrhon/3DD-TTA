import csv
from io import StringIO
from unittest import TestCase
import numpy as np
from .tables import KINDS, SYSTEM, tables


class SubjectPairs(TestCase):
    def test_clusters_and_interaction(self):
        # The same two objects recur across all corruptions. The first alone is rescued.
        hits=np.array([[1,0,0,0],[1,1,1,1]],dtype=int)
        b=dict(ids=np.array([19,35]),methods=SYSTEM,labels=np.zeros(2,int),logits=np.stack([hits,1-hits],-1))
        blocks={k:b for k in KINDS}
        blocks['original']=dict(b,logits=np.stack([1-hits,hits],-1))
        res=tables('test','modelnet',blocks)
        rows=list(csv.DictReader(StringIO(res['paired.csv'])))
        self.assertEqual(len(rows),20*5)
        all15=[r for r in rows if r['group']=='all15']
        self.assertEqual((all15[0]['gain'],all15[0]['loss']),('15','0'))
        self.assertEqual([float(all15[0][k]) for k in ('diff_pp','lo','hi')],[50.,0.,100.])
        self.assertEqual(float(all15[-1]['diff_pp']),50.)
        self.assertEqual([r['n'] for r in rows if r['group']=='no_camera'],['26']*5)
        self.assertEqual(float(rows[0]['diff_pp']),-50.)
