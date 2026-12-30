"""Lock H using only raw geometry and clean pilot membership. No prediction files."""
import json
from math import lcm

import numpy as np
from scipy.spatial import cKDTree

from knowledge.evidence.xyz_repair_20261226.rules import spatial
from .audit import CHECK, KINDS, PILOT, ROOT, RUNS, STRIDE, csv_text, digest, panel, save, sha


def irregularity(points: np.ndarray) -> float | None:
    u = np.unique(points, axis=0)
    if len(u) < 9:
        return None
    radii = cKDTree(u).query(u, 9)[0][:, -1]
    median, upper = np.quantile(radii, [.5, .9], method='linear')
    return float(upper / median) if median > 0 else None


def threshold(clean: dict) -> float:
    # Integer masses avoid crossing the 90% boundary through floating point roundoff.
    unit = lcm(*(len(values) for values in clean.values()))
    samples = sorted((h, unit//len(values)) for values in clean.values() for h in values)
    total = 0
    for h, weight in samples:
        total += weight
        if 10*total >= 9*unit*len(clean):
            return h
    raise ValueError('No clean pilot calibration rows')


def freeze() -> None:
    assert __debug__
    clean = {ds: [] for ds in PILOT}
    rows = []
    for ds, pilot in PILOT.items():
        with panel(ds) as data:
            ids = data['ids']
            for j, kind in enumerate(KINDS):
                clouds = data[kind]
                keep = np.stack([spatial(raw)[0] for raw in clouds])
                assert digest(keep.tobytes()) == CHECK[ds]['masks'][kind]
                for uid, raw, valid in zip(ids, clouds, keep, strict=True):
                    h = irregularity(raw[valid])
                    if uid in pilot and j == 0 and h is not None:
                        clean[ds].append(h)
                    rows.append(dict(dataset=ds, condition=kind, id=uid, key=uid+j*STRIDE[ds],
                                     kept=valid.sum(), H=h))
    assert [len(a) for a in clean.values()] == [40,15] and len(rows) == 3840
    cutoff = threshold(clean)
    for row in rows:
        row['amplitude'] = .5 if row['H'] is not None and row['H'] > cutoff else 0
    save('decisions.csv', csv_text(rows))
    config = dict(run=RUNS['cross'], decision_sha256=sha(ROOT/'decisions.csv'),
                  script_sha256=sha(ROOT/'freeze.py'), clean={ds:len(a) for ds,a in clean.items()},
                  threshold=cutoff, fallback=sum(r['H'] is None for r in rows),
                  half=sum(r['amplitude'] == .5 for r in rows), rows=len(rows),
                  rule='H > threshold', seed=20261227, repetitions=10000)
    save('frozen.json', json.dumps(config, indent=2)+'\n')
    print(config)


if __name__ == '__main__':
    freeze()
