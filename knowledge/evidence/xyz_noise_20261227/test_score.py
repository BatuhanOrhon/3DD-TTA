import csv
from pathlib import Path
import unittest
import numpy as np
from knowledge.evidence.xyz_noise_20261227.score import variation, choose, summarize


class NoiseSelection(unittest.TestCase):
    def test_rule_and_invariance(self):
        x = np.random.default_rng(7).normal(size=(57, 3))
        changed = np.vstack([x[::-1], x[0]])[:, [1,2,0]] * 5 + 3
        self.assertAlmostEqual(variation(x), variation(changed))
        s = np.array([[1,2,3], [3,3,0]])
        np.testing.assert_array_equal(choose(s), [[2,1,0],[0,0,2]])
        np.testing.assert_array_equal(choose(s,np.array([1,3])), [[1,1,0],[0,0,2]])

    def test_equal_frequency_control(self):
        correct = np.array([[[1,1,0],[1,0,1]], [[1,0,0],[0,0,1]]])
        choices = np.array([[0,0],[0,2]])
        rows = list(summarize('unit','off','own',correct,choices))
        self.assertEqual((rows[0]['selected'],rows[0]['shuffled'],rows[0]['oracle']), (2,1,1))
        self.assertEqual(rows[1]['selected'], 2)

    def test_saved_fixed_totals_against_prior_tables(self):
        here = Path(__file__).parent
        with (here / 'selection.csv').open() as f:
            summary = list(csv.DictReader(f))
        self.assertEqual(len(summary),12)
        for row in summary:
            ds = row['dataset']
            data = {}
            for prefix in ('','half_'):
                path = here.parent / 'xyz_joint_classify_20261226' / f'{prefix}{ds}_per_corruption.csv'
                with path.open() as f:
                    for a in csv.DictReader(f):
                        if (a['group']=='original') == (row['group']=='clean'):
                            data.setdefault(a['group'],{})[a['method']] = int(a['correct'])
            self.assertEqual(len(data)*120,int(row['n']))
            keys = 'FIC' if row['pose']=='verified' else 'DGA'
            for k,c in zip(keys, ('zero','half','full'),strict=True):
                self.assertEqual(sum(v[k] for v in data.values()),int(row[c]))
            self.assertEqual(sum(max(v[k] for k in keys) for v in data.values()),int(row['oracle']))
