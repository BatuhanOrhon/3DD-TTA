import csv
import unittest
import numpy as np

from .report import ARMS, CONTROLS, KINDS, tables


class Score(unittest.TestCase):
    def test_held_and_paired(self):
        # The same one of two objects flips on every corruption. Clean flips the other way.
        arms = ARMS+CONTROLS
        parts = {}
        for k in KINDS:
            logits = np.zeros((2, len(arms), 2))
            logits[:, :, 0] = 1
            logits[0, 0 if k == 'original' else 1, 1] = 2
            parts[k] = dict(logits=logits, methods=arms, labels=np.zeros(2))
        data = tables('run', 'scan', parts)
        pairs = {r['group']:r for r in csv.DictReader(data['paired.csv'].splitlines()) if r['control']=='iso'}
        self.assertEqual(float(pairs['original']['diff_pp']), -50)
        for group, gain in (('all15', 15), ('other14', 14), ('rotation', 1)):
            row = pairs[group]
            self.assertEqual((int(row['gain']), int(row['loss'])), (gain, 0))
            self.assertEqual([float(row[k]) for k in ('lo', 'diff_pp', 'hi')], [0, 50, 100])
