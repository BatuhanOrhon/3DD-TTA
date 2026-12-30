from unittest import TestCase
import numpy as np
from .report import costs, pairs, select
from .tables import SYSTEM, KINDS


class Development(TestCase):
    def test_shared_work(self):
        # One input reuses the two raw scores, the other's mask triggers a recomputation.
        b=dict(ids=np.array([14,15]),labels=np.array([0,1]),methods=SYSTEM,
               logits=np.array([[[2.,0.],[1.,2.]]*2,[[0.,2.],[2.,0.],[2.,0.],[0.,2.]]]),
               seconds=np.array([[0,0,1,3],[.5,2,1,3]]),calls=np.array([[0,0,9,30],[9,30,9,30]]),
               peak_mib=np.array([[0,0,500,600],[400,500,500,600]]),filter_sec=.01,
               angle=np.array([[10,0,10,0],[0,0,10,0]]))
        x,y,_,_=list(costs('test','scan',{'original':b}))
        self.assertEqual((x['calls'],x['ms'],x['peak_mib'],x['filter_ms'],x['pose']),(18,750.,500.,5.,1))
        self.assertEqual((y['calls'],y['ms'],y['filter_ms']),(60,2500.,5.))
        part=select({k:b for k in KINDS},np.array([False,True]),SYSTEM)
        rows=list(pairs('test','scan',part,'remainder'))
        self.assertEqual([(r['net'],r['hits']) for r in rows if r['group']=='all15'],
                         [('15','15'),('-15','0'),('15','15'),('-15','0'),('30','')])

    def test_all_crossed_paths_receive_the_same_mask(self):
        from .verify import MODES
        arms=MODES['cross']
        self.assertEqual(arms,('half_pose','xyz_filtered','cf_filtered','zero_60','half_60'))
        b=dict(methods=arms,seconds=np.ones((1,5)),calls=np.array([[9,9,30,9,9]]),
               peak_mib=np.ones((1,5)),filter_sec=.003,angle=np.array([[0,14,0,0,0]]))
        rows=list(costs('test','modelnet',{'original':b}))
        self.assertEqual([r['filter_ms'] for r in rows],[3.]*5)
        self.assertEqual([r['calls'] for r in rows],[9,9,30,9,9])
