import unittest
from unittest.mock import patch

import numpy as np

from .filters import paired_row, selections, sor2, validate_reader
from .masks import blind_indices, readers


class FilterTest(unittest.TestCase):
    def test_permutation_transform_duplicates_and_threshold(self):
        rng = np.random.default_rng(372)
        cloud = np.r_[rng.normal(size=(80, 3)), np.zeros((3, 3)), [[90., 0., 0.]]]
        kept = sor2(cloud)
        self.assertFalse(kept[-1])
        self.assertTrue(kept[-4:-1].all())
        order = rng.permutation(len(cloud))
        np.testing.assert_array_equal(sor2(cloud[order]*8+5), kept[order])
        # Nine coincident neighbours at each location make d = threshold = 0.
        tied = np.repeat(np.eye(3), 9, axis=0)
        self.assertTrue(sor2(tied).all())
        np.testing.assert_array_equal(blind_indices(tied), np.repeat([0,9,18], 9))
        line = np.zeros((60, 3))
        line[:,0] = np.arange(60)*1.e-9
        self.assertGreaterEqual(sor2(line).sum(), 9)

    def test_fail_closed(self):
        for bad in (np.ones((8,3)), np.eye(10), np.zeros((16,3)),
                    np.full((12,3), np.inf), np.full((12,3), np.nan),
                    np.r_[np.zeros((9,3)), [[1., 0., 0.]]]):
            with self.assertRaises(ValueError):
                sor2(bad)
        xyz = np.arange(36.).reshape(-1,3)
        with self.assertRaises(ValueError):
            validate_reader(xyz, np.arange(12)<8, np.arange(12))
        with self.assertRaises(ValueError):
            validate_reader(xyz, np.ones(12, bool), np.arange(12)+1)

    def test_six_arms_and_count_matched_control(self):
        from knowledge.evidence.xyz_l4_20261228 import worker
        raw = np.random.default_rng(45).normal(size=(64,3)).astype('f')
        raw[-1] += 100
        env = (None, readers()[0])
        seen = []
        def row(env, cf, ds, kind, cloud, keep, key, methods, guard):
            self.assertIs(cloud, raw)
            self.assertEqual(methods, ('xyz_filtered','cf_filtered'))
            self.assertEqual(key, 47)
            seen.append(np.flatnonzero(keep))
            return dict(calls=np.array([9,30]), logits=np.ones((2,15)))
        with patch.object(worker, 'row', row):
            values = paired_row(env, (), 'scan', 'original', raw, 47, lambda: None)
        self.assertEqual(list(values), ['plain','gate8','sor2'])
        self.assertEqual(sum(v['calls'].sum() for v in values.values()), 117)
        for idx, v in zip(seen, values.values()):
            np.testing.assert_array_equal(idx, v['original_index'])
        np.testing.assert_array_equal(seen[2], np.flatnonzero(sor2(raw)))
        controls = [list(selections(raw, 47))[-1][1] for _ in range(2)]
        self.assertEqual(controls[0].sum(), len(seen[2]))
        np.testing.assert_array_equal(*controls)
