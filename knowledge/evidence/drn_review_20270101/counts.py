"""Measure actual row counts and exact repeats before and after the archived k=8 filter."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from knowledge.evidence.xyz_l4_20261228.worker import inputs, KINDS, spatial


def counts(folder):
    for ds in ('modelnet', 'scan'):
        panel, _, _ = inputs(folder, ds, False)
        for kind in KINDS:
            block = panel[kind]
            rows = []
            for raw in block:
                keep = spatial(raw)[0]
                distinct = np.unique(raw, axis=0)
                x = np.unique(raw[keep], axis=0)
                nearest = cKDTree(x).query(x, 2)[0][:, 1].min()
                shift = np.linalg.norm(distinct.mean(0) - raw.mean(0)) / np.std(raw - raw.mean(0))
                rows.append([len(distinct), len(x), nearest, shift])
            u, v, d, shift = np.asarray(rows).T
            assert len(u) == 120 and np.isfinite(rows).all()
            yield dict(dataset=ds, kind=kind, n=len(u), raw=block.shape[1],
                       unique_min=int(u.min()), unique_max=int(u.max()), repeated_clouds=int(sum(u < block.shape[1])),
                       median_shift=round(float(np.median(shift)), 6), filtered_unique_min=int(v.min()),
                       filtered_unique_max=int(v.max()), filtered_under1024=int(sum(v < 1024)),
                       filtered_near_1e6=int(sum(d < 1e-6)), filtered_near_1e4=int(sum(d < 1e-4)))
        panel.close()


if __name__ == '__main__':
    table = list(counts(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=table[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(table)
