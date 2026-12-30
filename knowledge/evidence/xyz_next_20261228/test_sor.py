import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import sor
from .masks import OFFICIAL, readers
from .test_trace import ToyPrior


class SorTest(unittest.TestCase):
    def test_observer_pinned_cf(self):
        cf=sor.w.repair.transfer.load_cf(OFFICIAL,ToyPrior())
        g=torch.Generator().manual_seed(62)
        y=torch.randn((1,45,3),generator=g)
        mask=torch.ones((1,45,1))
        idx=torch.arange(45)[None]
        records=[]
        fn,_=sor.observe(cf,records)
        for f in (cf[0],fn,fn):
            torch.manual_seed(686)
            result=f(SimpleNamespace(**sor.w.repair.sh.CF_OPTIONS),cf[1],y,mask,idx)
            if f is cf[0]:
                baseline,rng=result,torch.get_rng_state()
            else:
                self.assertTrue(torch.equal(result,baseline) and torch.equal(torch.get_rng_state(),rng))
        a,b=sor.metadata(records)
        np.testing.assert_array_equal(a,b)

    def test_orders_and_call_counts(self):
        env=(None,readers()[0])
        cloud=np.random.default_rng(328).normal(size=(120,3)).astype('f')
        cloud[-1]+=100
        def cf(opts,model,y,mask,idx):
            for i in range(30):
                torch.rand(1,1)
                torch.randn_like(y)
        def row(env,pair,ds,kind,raw,keep,key,arms,guard):
            y=torch.from_numpy(raw[keep])[None]
            if 'cf_filtered' in arms:
                torch.manual_seed(key)
                pair[0](None,None,y,y[...,0],y[...,0].int())
            calls=[dict(xyz_filtered=9,cf_filtered=30,source_filtered=0)[m] for m in arms]
            return dict(calls=np.array(calls),seconds=np.ones(len(arms)),peak_mib=np.ones(len(arms)),
                        logits=np.ones((len(arms),40)),angle=np.zeros(len(arms)))
        with patch.object(sor.w,'row',row):
            results=[sor.measure(env,(cf,None),'modelnet','original',cloud,1,lambda:None,dict(mode=m),{})
                     for m in ('pilot','controls','remaining','reverse')]
        for r,count in zip(results,(117,129,117,90)):
            self.assertEqual(r['calls'].sum(),count)
            np.testing.assert_array_equal(results[0]['extra']['sor2'],r['extra']['sor2'])
        for r in results[1::2]:
            np.testing.assert_array_equal(results[0]['cf_sha'],r['cf_sha'][2::-1])

    def test_paired_effects(self):
        from .sor_report import pairs
        z=np.zeros((16,3),int)
        a=z.copy()
        a[1,0]=a[2,2]=a[5,1]=1
        b=z.copy()
        b[5,1]=1
        c=z.copy()
        c[1,0]=1
        results=list(pairs('scan','pilot',dict(xyz_plain=z,xyz_sor2=a,cf_plain=z,cf_sor2=b,
                                               cf2_plain=z,cf2_sor2=c)))
        lookup={(r['group'],r['method'],r['control']):r for r in results}
        self.assertEqual(lookup['all15','xyz_filter_effect','cf_filter_effect']['net'],2)
        self.assertEqual(lookup['no_background','xyz_sor2','cf2_sor2']['net'],1)
        self.assertEqual(lookup['noise4','xyz_sor2','xyz_plain']['n'],12)
        self.assertEqual(lookup['all15','cf2_sor2','cf_sor2']['loss'],1)
