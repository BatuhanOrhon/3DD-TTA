import csv
import unittest
import numpy as np
from . import report as r


class Replay(unittest.TestCase):
    def setUp(self):
        z=np.zeros((2,9,15),np.float32)
        z[:,[0,1,2,3],1]=1
        z[:,4:,0]=1
        self.b=dict(dataset='scan',condition='original',ids=np.array([2,7]),labels=np.array([0,0]),
                    keys=[2,7],methods=r.METHODS,moves=np.zeros((2,9),bool),
                    logits=z,seconds=1.,peak_mib=0.)

    def validate(self):
        r.validate('scan','original',[2,7],[0,0],self.b)

    def test_panel(self):
        self.validate()
        t=r.tables('scan','local',{k:self.b for k in r.KINDS})
        pairs=list(csv.DictReader(t['paired.csv'].splitlines()))
        def lookup(m,base):
            return next(p for p in pairs if p['method']==m and p['reference']==base and p['group']=='all15')
        self.assertEqual(lookup('D','A')['fixes'],'30')
        self.assertEqual(float(lookup('F-D','C-A')['pp']),0.)

    def test_swapped_order(self):
        for key in ('labels','keys','ids'):
            with self.subTest(key=key),self.assertRaises(AssertionError):
                r.validate('scan','original',[2,7],[0,0],dict(self.b,**{key:[7,2]}))

    def test_veto_with_changed_scores(self):
        self.b['logits'][1,6,3]=2
        with self.assertRaises(AssertionError):
            self.validate()

    def test_bad_recheck(self):
        self.b['moves'][1,8]=True
        with self.assertRaises(AssertionError):
            self.validate()

    def test_phase_records_submitted_bytes(self):
        from .submit import build
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            s=root/'setup_r1'
            s.mkdir()
            (s/'owner.json').write_text('{"session":"tta-xyz-joint-l4-20261226-r1","deadline_epoch":1234}')
            (s/'canonical_verified.json').write_text('{"status":"passed"}')
            (root/'mock.uploaded').write_text('sample')
            build(root,'demo',dict(upload='mock',parts=[],source='sample'),['modelnet'])
            phase=(root/'demo.py').read_text()
            ns={}
            exec(phase.split('_joint_ns={}\n')[0],ns)
            self.assertEqual(phase,ns['_joint_bytes'])

    def test_extraction(self):
        from .retrieve import extract
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from zipfile import ZipFile
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            with ZipFile(root/'safe.zip','x') as z:
                z.writestr('scan/data','ok')
            extract(root/'safe.zip',root/'safe')
            self.assertEqual((root/'safe/scan/data').read_text(),'ok')
            with ZipFile(root/'bad.zip','x') as z:
                z.writestr('../leak','bad')
            with self.assertRaises(AssertionError):
                extract(root/'bad.zip',root/'rejected')
            self.assertFalse((root/'leak').exists())

    def test_half(self):
        b=dict(self.b,methods=r.HALF,moves=self.b['moves'][:,:4],logits=self.b['logits'][:,:4])
        r.validate('scan','original',[2,7],[0,0],b)
        t=r.tables('scan','half',{'original':b})
        self.assertEqual(len(list(csv.DictReader(t['summary.csv'].splitlines()))),4)

    def test_uniform_selection_expectation(self):
        from .selection import expected
        # Exactly one of the two eligible interventions would fix an error.
        a=np.array([[1,1,1,0],[0,0,1,0],[0,0,0,0]]).T
        moves=np.array([[1,1,0,0],[0,0,1,0],[0,0,0,0]]).T
        kept=np.array([[1,0,0,0],[0,0,1,0],[0,0,0,0]]).T
        d=a.copy()
        d[:,0]=[1,0,0,0]
        np.testing.assert_allclose(expected(d,moves,kept,np.ones((1,4))),[[.5,1.,0.]])

    def test_paired_heads(self):
        from .compare import compare
        h=dict(self.b,methods=r.HALF,moves=self.b['moves'][:,:4],logits=self.b['logits'][:,:4].copy())
        rows=compare('scan',[self.b]*16,[h]*16)
        pair=next(p for p in rows if p['group']=='all15' and p['method']=='D' and p['reference']=='G')
        self.assertEqual(pair['pp'],100)
        h['logits'][0,0,4]=2
        with self.assertRaises(AssertionError):
            compare('scan',[self.b]*16,[h]*16)
