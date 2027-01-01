"""Trace the archived t60 surface arm on development inputs, without classifier calls."""
import csv
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_r5_20261230.pose_live import w, run


def trace(prior, y, mask, index):
    gradient = w.x.gradient
    _, first, inverse = np.unique(y[0].numpy(), axis=0, return_index=True, return_inverse=True)
    representative = first[inverse]
    stats = dict(anchors=int(mask.sum()), unique=len(first))
    degrees = []

    def split(v):
        gaps = torch.linalg.vector_norm(v[0] - v[0, representative], dim=-1)
        return int((gaps > 1e-4).sum())

    def observe(q, ref, f, r, kf, kr, tau):
        out = gradient(q, ref, f, r, kf, kr, tau)
        if not degrees:
            stats.update(forward=int(kf.sum()), reverse=int(kr.sum()),
                         split_pre=split(q), split_post=split(out))
        degrees.append(kf.long().scatter_add(1, r, kr.long()))
        return out

    with patch.object(w.x, 'gradient', observe):
        predictions, _, _ = run(prior, y, mask, index, 'surface')
    assert len(degrees) == 8 and int(mask.sum() * .95) == stats['reverse']
    assert stats['forward'] == int(.95 * y.size(1))
    degree = torch.cat(degrees)
    terminal = predictions[:, -1]
    return dict(**stats, split_final=split(terminal), terminal_unique=len(torch.unique(terminal[0], dim=0)),
                max_degree=int(degree.max()), above_12=int((degree > 12).sum()))


def main(folder, dest):
    prior, reader = w.x.load(folder, 'cpu')[:2]
    for t in (80, 60, 52, 45, 38, 30, 22, 15, 8, 0):
        time = torch.tensor([[t / 500]])
        g = prior.gamma(time)
        a, s = [float(fn(g, target_tensor=time[..., None])) for fn in (prior.alpha, prior.sigma)]
        print(t, a, s, s / a)
    with (dest / 'trace.csv').open('x') as file:
        writer = None
        for ds in ('modelnet', 'scan'):
            panel, _, stride = w.inputs(folder, ds, False)
            take = np.flatnonzero(np.isin(panel['ids'], w.CHECK[ds]['half_missing']))
            assert len(take) == (40 if ds == 'modelnet' else 15)
            for kind in ('lidar', 'cutout', 'original', 'uniform', 'background', 'density_inc', 'occlusion'):
                block = panel[kind]
                for i in (take if kind in ('lidar', 'cutout') else take[:1]):
                    uid = int(panel['ids'][i])
                    key = uid + stride * w.KINDS.index(kind)
                    raw = block[i]
                    filtered = raw[w.spatial(raw)[0]]
                    args = w.x.read_input(filtered, 0, kind, key, reader, 'cpu')
                    row = dict(dataset=ds, kind=kind, uid=uid, raw=len(raw), filtered=len(filtered),
                               **trace(prior, *args))
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row, lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                print(ds, kind, row)
            panel.close()


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
