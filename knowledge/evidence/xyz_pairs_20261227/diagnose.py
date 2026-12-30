"""Replay the train-only geometry without running either neural network."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text
from .worker import REF, REFERENCE, KINDS, digest, inputs, x
from .pairs import geometry, coefficients, draw


def stats(ds, k, rows):
    a = np.asarray(rows)
    rho = a[:, 4:7]
    correlation = {}
    if k == 'all15':
        for f, values in [('count', a[:, 0]), ('scale', a[:, 11])]:
            for j, name in enumerate(('sum', 'diff', 'single')):
                correlation[f+'_'+name] = float(spearmanr(values, rho[:, j])[0])
    return dict(dataset=ds, group=k, n=len(a), valid_min=int(a[:, 0].min()), valid_max=int(a[:, 0].max()),
                coverage=a[:, 1].mean(), no_pair=int((a[:, 1]==0).sum()),
                mean_sum=rho[:, 0].mean(), mean_diff=rho[:, 1].mean(), mean_single=rho[:, 2].mean(),
                sum_low=int((a[:, 7]<0).sum()), sum_high=int((a[:, 7]>1).sum()),
                diff_low=int((a[:, 8]<0).sum()), diff_high=int((a[:, 8]>1).sum()),
                equal=int((rho[:, 0]==rho[:, 1]).sum()), norm_over_full=a[:, 2].mean(),
                max_iso_error=a[:, 3].max(), max_shuffle_norm_difference=a[:, 10].max(),
                near_full_single=int((rho[:, 2] >= .999).sum()),
                **{k:correlation.get(k, '') for k in ('count_sum', 'count_diff', 'count_single',
                                                      'scale_sum', 'scale_diff', 'scale_single')})


def run(folder):
    assert __debug__ and digest(REF) == REFERENCE and digest(folder.parent/'inputs.zip') == x.INPUT
    ref = json.loads(REF.read_bytes())
    reader = x.source.official_item(folder/'official')
    rows = []
    for ds in ('modelnet', 'scan'):
        data, _, stride = inputs(folder, ds, False)
        full = []
        for idx, k in enumerate(KINDS):
            block = []
            for a, ident in zip(data[k], data['ids']):
                key = idx*stride+int(ident)
                cloud, mask, _ = x.read_input(a, 0, k, key, reader, 'cpu')
                n, p, e = geometry(cloud[0].numpy(), mask[0].numpy())
                assert len(p) and len(np.unique(p)) == 2*len(p) and mask[0].numpy()[p].all()
                raw, rho = coefficients(ref[ds]['table'][str(n)], e, ref['ratio'])
                # A fixed CPU array is enough to test the invariants without using target labels.
                g = np.random.default_rng(key).standard_normal((len(a), 3))
                z = draw(g, p, rho, key)
                norms = {name: np.linalg.norm(noise.astype('f').astype(float)) for name, noise in z.items()}
                error = abs(norms['pair']-norms['iso'])/norms['pair']
                assert error < 2e-6
                block.append([n, 2*len(p)/n, norms['pair']/np.linalg.norm(g), error,
                              *rho, *raw, abs(norms['pair']-norms['shuffle'])/norms['pair'],
                              np.std(a-a.mean(0))])
            rows.append(stats(ds, k, block))
            if idx:
                full.extend(block)
        data.close()
        rows.append(stats(ds, 'all15', full))
    print(csv_text(rows), end='')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
