import json
from pathlib import Path
import unittest

import numpy as np

from knowledge.evidence.xyz_joint_20261226 import panel

HERE = Path(__file__).parent


class TrainingPanelTest(unittest.TestCase):
    def test_balanced_repeatable_disjoint(self):
        for dataset, classes in [('modelnet', 40), ('scan', 15)]:
            y = np.repeat(np.arange(classes), 40)
            fg = np.tile(np.arange(40), classes) if dataset == 'scan' else None
            prior = np.arange(0, len(y), 10)
            a, b = panel.choose(dataset, y, prior, fg)
            self.assertEqual(len(set(a) | set(b)), 240)
            self.assertFalse((set(a) | set(b)) & set(prior))
            for split, again in zip((a, b), panel.choose(dataset, y, prior, fg)):
                np.testing.assert_array_equal(split, again)
                np.testing.assert_array_equal(np.bincount(y[split]), np.full(classes, 120//classes))
                if fg is not None:
                    np.testing.assert_array_equal(np.bincount(y[split]*4+fg[split]//10), np.full(60, 2))

    def test_reject_short_stratum(self):
        with self.assertRaises(ValueError):
            panel.choose('scan', np.repeat(np.arange(15), 15), np.array([], int), np.arange(225))

    def test_locked_ids_and_conditions(self):
        for ds in panel.SOURCES:
            raw = (HERE/f'{ds}_split.json').read_bytes()
            receipt = json.loads((HERE/f'{ds}_receipt.json').read_bytes())
            self.assertEqual(panel.dev.sha(raw), receipt['split_sha256'])
            meta = json.loads(raw)
            ids = meta['development'] + meta['reserved']
            self.assertEqual(len(set(ids)), 240)
            self.assertFalse(set(ids).intersection(panel.excluded(ds)))
            self.assertEqual(meta['conditions'], list(panel.KINDS))
            self.assertEqual(receipt['inputs'], 1920)
            self.assertEqual(set(receipt['payloads']), {k+'.npy' for k in ('ids','labels',*panel.KINDS)})
