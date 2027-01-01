"""Verify the archived counts and demonstrate tie breaking in both SCD updates."""
import csv
from pathlib import Path
from statistics import median

import torch

from cloudfixer_diffusion import trimmed_neighbors
from knowledge.evidence.cf9_components_20261223.geometry import gradient
from pointcloud_proximal import proximal_chamfer

ROOT = Path(__file__).parent


def check():
    q = torch.zeros(1, 3, 3, dtype=torch.float64)
    q[0, 2, 0] = 20
    y = torch.tensor([[[1., 0., 0.], [10., 0., 0.]]], dtype=q.dtype)
    pairs = trimmed_neighbors(q, y, torch.ones(1, 2, dtype=torch.bool), .95)
    for fn in (gradient, proximal_chamfer):
        result = fn(q, y, *pairs, .1)
        assert result[0, 0, 0] > result[0, 1, 0]

    with (ROOT / 'counts.csv').open() as f:
        counts = list(csv.DictReader(f))
    assert len(counts) == 32 and sum(int(r['n']) for r in counts) == 3840
    assert {r['raw'] for r in counts if r['kind'] == 'lidar'} == {'768'}
    assert all(int(r['repeated_clouds']) == 1 for r in counts if r['kind'] == 'occlusion')

    with (ROOT / 'trace.csv').open() as f:
        rows = list(csv.DictReader(f))
    lidar = [r for r in rows if r['kind'] == 'lidar']
    cutout = [r for r in rows if r['kind'] == 'cutout']
    assert len(rows) == len({(r['dataset'], r['uid'], r['kind']) for r in rows}) == 120
    assert len(lidar) == len(cutout) == 55
    assert sum(8 * int(r['filtered']) for r in rows) == 738368
    assert max(int(r['max_degree']) for r in rows) == 12 and all(r['above_12'] == '0' for r in rows)
    assert all(r['unique'] == r['filtered'] == '724' for r in cutout)
    assert all(r['forward'] == '729' and r['split_pre'] == '0' and
               min(int(r['split_post']), int(r['split_final'])) > 0 for r in lidar)
    assert sum(int(r['filtered']) - int(r['unique']) for r in lidar) == 21370
    assert [sum(int(r[k]) for r in lidar) for k in ('split_post', 'split_final')] == [15157, 18232]
    assert [median(int(r[k]) for r in lidar) for k in ('unique', 'terminal_unique')] == [398, 635]


if __name__ == '__main__':
    check()
