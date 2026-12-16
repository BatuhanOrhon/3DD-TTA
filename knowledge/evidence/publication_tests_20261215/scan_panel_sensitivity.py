"""Sampling variability of the fixed 64-object design on archived seed-0 Point2Vec decisions."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import report_scan_t50 as scan
from scripts.publication_protocol import ids_for

archive = Path(sys.argv[1])
digest = '1450012b5c76bf9d9739670fe89d519c9cbbc0deb00b7155af34452abfd0e25b'
scan.verify(archive, digest)
with ZipFile(archive) as z:
    labels = scan.labels_from(z.read('label.npy'))
    cf = np.frombuffer(z.read(scan.CF_PRED), np.uint8).reshape(len(scan.HEADS), 15, scan.N)
    cf = cf[scan.HEADS.index('point2vec')] == labels
    pm = np.empty_like(cf)
    for i, kind in enumerate(scan.CORRUPTIONS):
        for ids in scan.blocks(scan.BLOCK):
            key = f'store/point2vec_{kind}_{ids[0]:04d}.npz'
            with np.load(io.BytesIO(z.read(key)), allow_pickle=False) as b:
                pm[i, ids] = scan.probabilities_and_terminal(b['logits'])[0] == labels[ids]
scan.require((pm.sum(), cf.sum()) == (4014, 4939), 'Full counts changed')
fixed = ids_for('scan')
rng = np.random.default_rng(20261216)
samples = np.stack([rng.choice(scan.N, len(fixed), replace=False) for _ in range(10000)])
scan.require(np.array_equal(samples[0], fixed), 'Different panel')
rot = scan.CORRUPTIONS.index('rotation')
result = {}
for group, rows in [('all15', np.arange(15)), ('rotation', [rot]), ('other14', np.delete(np.arange(15), rot))]:
    # All corruptions of an object stay together. This is a finite-set range, not a CI for a new prior.
    change = (pm[rows].astype(float) - cf[rows]).mean(0) * 100
    panel = change[samples].mean(1)
    result[group] = dict(full_pp=change.mean(), fixed_pp=panel[0], n=len(rows)*len(fixed),
                         fixed_pm=int(pm[rows][:, fixed].sum()), fixed_cf=int(cf[rows][:, fixed].sum()),
                         random_panel_pp_p025_p50_p975=np.quantile(panel, [.025, .5, .975]).tolist())
print(json.dumps(dict(archive_sha256=digest, seed=20261216, draws=len(samples), ids=fixed.tolist(),
                      experiment='historical Point2Vec seed 0, t50 late PM minus plain CF', groups=result), indent=2))
