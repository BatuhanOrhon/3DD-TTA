import unittest

import numpy as np

from scripts.run_pointda10_scannet_t50 import (
    evaluate, input_hash, LABELS, validate_batches,
)


class PointDAT50Tests(unittest.TestCase):
    def test_recount_uses_equal_probabilities_and_paired_source(self):
        labels = np.arange(len(LABELS))
        source = np.eye(10) * 3
        probes = np.repeat(source[:, None, :], 3, axis=1)
        probes[0, :2] = 0
        probes[0, :2, 1] = 8
        probes[0, 2, 0] = 100
        result = evaluate(labels, source, probes, np.ones(10))
        self.assertEqual(result["methods"]["source"]["correct"], 10)
        self.assertEqual(result["methods"]["terminal"]["correct"], 10)
        self.assertEqual(result["methods"]["pm"]["correct"], 9)
        self.assertEqual(result["methods"]["pm"]["recall"][0]["n_correct"], 0)
        self.assertEqual(result["paired_pm_vs_source"], dict(repair=0, harm=1))

    def test_input_hash_binds_mask_and_indices(self):
        xyz = np.ones((2, 3), dtype=np.float32)
        mask = np.array([True, False])
        indices = np.array([0, 0], dtype=np.int64)
        original = input_hash(xyz, mask, indices)
        self.assertNotEqual(original, input_hash(xyz, ~mask, indices))
        self.assertNotEqual(original, input_hash(xyz, mask, indices + 1))

    def test_rejects_wrong_sample_identity_and_nonfinite_logits(self):
        rows = [dict(id=i, label=i, input_sha256="a" * 64) for i in range(2)]
        unit = dict(direction="modelnet", stage="source", ids=[0, 1])
        block = dict(ids=np.arange(2), labels=np.arange(2),
                     input_sha256=np.array(["a" * 64, "a" * 64]),
                     logits=np.zeros((2, 10), dtype=np.float32),
                     seconds=np.ones(2))
        validate_batches(block, unit, rows)
        block["input_sha256"][1] = "b" * 64
        with self.assertRaises(ValueError):
            validate_batches(block, unit, rows)
        block["input_sha256"][1] = "a" * 64
        block["logits"][1, 1] = float("nan")
        with self.assertRaises(ValueError):
            validate_batches(block, unit, rows)
