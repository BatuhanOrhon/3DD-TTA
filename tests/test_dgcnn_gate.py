import io
import unittest
from zipfile import ZipFile
from knowledge.evidence.dgcnn_gate_20261220.verify import check, paired
from knowledge.evidence.dgcnn_gate_20261220.timing import METHODS, tables, validate


class TimingChecks(unittest.TestCase):
    def example(self):
        trials = {m:dict(ms=1,peak=1,pred=1) for m in METHODS}
        trials['conditional'].update(called=True, source=0, terminal=1, lion=0, pred=0)
        trials['LION_G'].update(pred=0, called=True)
        return dict(label=0, trials=trials)

    def test_optional_call(self):
        r = self.example()
        validate(r)
        r['trials']['conditional'].update(source=1, called=False, pred=1, lion=None)
        validate(r)
        r['trials']['conditional']['pred']=0
        with self.assertRaises(ValueError):
            validate(r)

    def test_modelnet_head(self):
        r = self.example()
        r['label'] = 39
        r['trials']['XYZ_PM']['pred'] = 39
        validate(r, 40)
        with self.assertRaises(ValueError):
            validate(r, 15)

    def test_archive_and_paired_speed(self):
        r = self.example()
        r['trials']['CF30_native']['ms'] = 2
        stats = paired([r]*240)
        self.assertEqual(stats['speedup_95']['conditional'],[2.0,2.0])
        self.assertEqual(stats['lion_calls'],240)
        with ZipFile(io.BytesIO(),'w') as z:
            z.writestr('../invalid','')
            with self.assertRaises(ValueError):
                check(z)

    def test_paired_report(self):
        kinds = ['original'] + list(range(15))
        rows = [dict(self.example(),kind=k,id=25) for k in kinds]
        report, details = tables(rows,kinds,[25])
        self.assertIn('all15,conditional,15,15,100.000000',report)
        self.assertEqual(len(details.splitlines()),81)
        with self.assertRaises(ValueError):
            tables(rows[::-1],kinds,[25])
