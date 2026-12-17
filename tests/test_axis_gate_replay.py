import numpy as np
from scripts.axis_gate_replay import prefer_wide
from scripts.publication_protocol import transform


def test_only_wide_diagonal_proposals_are_selected():
    angles = ['xyz_20', 'xyz_30', 'xyz_35', 'xyz_45', 'z_45', 'z_60']
    for sign in (0, 1):
        poses = np.array([transform(c, sign) for c in angles], dtype=np.float32)
        np.testing.assert_array_equal(prefer_wide(poses), [False, False, True, True, False, False])
    assert not prefer_wide(np.eye(3))
