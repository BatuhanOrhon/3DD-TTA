"""CPU-only training geometry, using exact eligible counts and no class labels."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import h5py
import numpy as np
import scipy
import torch

from knowledge.evidence.xyz_joint_classify_20261226 import inference as x, worker
from .pairs import coefficients, geometry

SEED = 20261227
ROOT = Path(__file__).resolve().parents[1]


def cohort(path, split):
    assert worker.digest(path) == split['source_sha256']
    old = set()
    for key in split['excluded_manifests']:
        old.update(json.loads((ROOT/key).read_bytes())['ids'])
    assert len(old) == split['excluded']
    blocked = old.union(split['development'], split['reserved'])
    assert len(blocked) == len(old)+240
    total = split['source_size']
    pool = np.setdiff1d(np.arange(total), list(blocked))
    candidates = np.sort(np.random.default_rng([SEED, total]).choice(pool, 240, replace=False))
    if split['dataset'] == 'modelnet':
        pieces, start = [], 0
        with ZipFile(path) as z:
            for i in range(5):
                key = 'modelnet40_ply_hdf5_2048/ply_data_train%d.h5' % i
                with h5py.File(io.BytesIO(z.read(key)), 'r') as h:
                    end = start + len(h['data'])
                    pieces.append(h['data'][candidates[(candidates>=start) & (candidates<end)]-start])
                    start = end
        assert start == total
        points = np.concatenate(pieces)
    else:
        with h5py.File(path) as h:
            assert len(h['data']) == total
            points = h['data'][candidates]
    assert points.shape == (240, 2048, 3) and points.dtype == np.float32 and np.isfinite(points).all()
    good = [i for i, a in enumerate(points) if len(np.unique(a, axis=0)) == 2048]
    keep = np.sort(np.random.default_rng([SEED, total, 1]).choice(good, 120, replace=False))
    ids = candidates[keep]
    assert len(set(ids)) == 120 and not set(ids).intersection(blocked)
    return ids, np.stack([np.random.default_rng([20261219, int(i)]).permutation(a)
                          for i, a in zip(ids, points[keep])]), len(good)


def stats(a, kind, reader):
    pts, mask, _ = x.read_input(a, 0, kind, 0, reader, 'cpu')
    return geometry(pts[0].numpy(), mask[0].numpy())


def run(folder, out, sources):
    assert __debug__
    prior, reader = x.load(folder, 'cpu')[:2]
    t = torch.tensor([[80/500]])
    gamma = prior.gamma(t)
    ratio = float((prior.alpha(gamma, t)/prior.sigma(gamma, t)).square().item())
    meta = dict(seed=SEED, ratio=ratio, inputs=x.INPUT, prior=x.source.AUTHOR_STATES['prior'],
                numpy=np.__version__, scipy=scipy.__version__, h5py=h5py.__version__)
    for ds, path in zip(('modelnet', 'scan'), sources):
        split = json.loads((folder/(ds+'_split.json')).read_bytes())
        panel, _, _ = worker.inputs(folder, ds, False)
        ids, clean, good = cohort(path, split)
        rows = []
        for k in worker.r.KINDS:
            for a in panel[k]:
                n, p, e = stats(a, k, reader)
                rows.append((n, len(p), *e))
        counts = sorted({row[0] for row in rows if row[1]})
        print(ds, 'clean usable', good, 'counts', len(counts), min(counts), max(counts), flush=True)
        table = {}
        for n in counts:
            ref = [stats(a[:n], 'original', reader) for a in clean]
            assert all(m == n and len(p) for m, p, e in ref)
            table[n] = np.mean([e for m, p, e in ref], axis=0).tolist()
        diag = []
        for n, length, *observed in rows:
            if length:
                raw, rho = coefficients(table[n], np.array(observed), ratio)
                diag.append((n, 2*length/n, *observed, *raw, *rho))
        a = np.array(diag)
        print(ds, 'coverage', a[:,1].mean(), 'fallback', len(rows)-len(a), 'raw<0', (a[:,5:8]<0).mean(0),
              'raw>1', (a[:,5:8]>1).mean(0), 'rho means', a[:,8:].mean(0),
              'equal', (a[:,8]==a[:,9]).mean(), 'both_full', (a[:,8:10]==1).all(1).mean(), flush=True)
        meta[ds] = dict(ids=ids.tolist(), usable=good, training=split['source_sha256'],
                        panel=worker.digest(folder/(ds+'_dev.zip')), table=table)
        panel.close()
    with out.open('x') as f:
        json.dump(meta, f, sort_keys=True, allow_nan=False, indent=1)
        f.write('\n')
    print('CALIBRATED', worker.digest(out), flush=True)


if __name__ == '__main__':
    folder, out, mn, scan = map(Path, sys.argv[1:])
    run(folder, out, [mn, scan])
