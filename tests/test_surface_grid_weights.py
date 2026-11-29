import json

import numpy as np

from scripts.analyze_surface_grid_weights import BASELINE, correct, holdout_ids, weight_grid
from scripts.prepare_surface_grid import ROOT, make_manifest


def test_registered_weights_split_and_tie():
    options = weight_grid()
    assert len(options) == len(set(options)) == 67 and options[0] == BASELINE
    assert set(map(sum, options[1:])) == {10}
    assert list(options[1:4]) == [(3, 3, 4), (3, 4, 3), (4, 3, 3)]
    grid = make_manifest()
    old = json.loads((ROOT / "cfgs/cloudfixer_surface512.json").read_bytes())
    panel = holdout_ids(grid, old)
    assert len(set(panel)) == 128 and not set(panel).intersection(
        grid["dev_ids"] + grid["validation_ids"] + old["ids"] + old["excluded"]
    )
    p = np.zeros((2, 1, 4, 3, 40))
    p[:, :, :, 0, 1] = p[:, :, :, 1, 1] = p[:, :, :, 2, 0] = 1
    np.testing.assert_array_equal(correct(p, np.array([1]), BASELINE), np.ones((2, 1, 4)))
    np.testing.assert_array_equal(correct(p, np.array([1]), (0, 0, 10)), np.zeros((2, 1, 4)))
