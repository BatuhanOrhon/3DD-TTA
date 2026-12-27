"""Exploratory replay of the paired Scan DGCNN archive. See xyz_contributions_20261226.md."""
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.cf9_pair_20261223.history import replay, scan, verify


def read_scan():
    # Run with the archive checkout on PYTHONPATH. The original reader checks all
    # ZIPs, blocks, labels, object IDs, timing masks, predictions and condition totals.
    if not __debug__:
        raise ValueError("The original archive reader needs assertions enabled")
    receipts = Path(scan.__file__).with_name('scan_receipts.json')
    raw = receipts.read_bytes()
    assert scan.sha(raw) == '77c3fa96d46b5d577c960e5bdce926c3e8fdc5cbc94148d79452b81da80a1398'
    config, pred, times = replay('scan', scan)
    assert config['run'] == '20261223T095700Z_cf9_components'
    assert config['views'] == list(scan.VIEWS) and config['conditions'] == list(scan.KINDS)
    assert config['timed']['scan'] == scan.selection('scan')
    assert times.shape == (len(scan.KINDS), scan.TIMED, len(scan.METHODS))
    y = verify.labels('scan')
    arms = ('XYZ_PM', 'no_pose', 'no_scd', 'gradient')
    cols = [scan.VIEWS.index(k+'0') for k in arms]
    terminal = []
    for r in json.loads(raw):
        data = (receipts.parents[3] / r['local']).read_bytes()
        assert scan.sha(data) == r['sha256']
        with ZipFile(BytesIO(data)) as archive:
            for start in range(0, len(y), scan.BLOCK):
                with np.load(BytesIO(archive.read(f'blocks/{start:04d}.npz')), allow_pickle=False) as b:
                    terminal.append(b['logits'][:, cols].argmax(-1))
    final = np.concatenate(terminal).T.reshape(len(arms), len(scan.KINDS), len(y))
    # The stored three-view t0 and the separately classified t0 must agree here.
    np.testing.assert_array_equal(final[0], pred['XYZ_t0'])
    for arm, result in zip(arms[1:], final[1:]):
        pred[arm + '_t0'] = result
    return config, {k: v == y for k, v in pred.items()}, dict(zip(scan.METHODS, times.transpose(2, 0, 1)))


def contrasts():
    cfg, ok, times = read_scan()

    def weights(n):
        rng = np.random.default_rng(cfg['bootstrap'])
        return rng.multinomial(n, np.full(n, 1/n), cfg['bootstrap_draws']) / n

    w, tw = weights(ok['XYZ_PM'].shape[1]), weights(scan.TIMED)
    kinds = np.array(scan.KINDS)
    groups = {'all15': kinds != 'original', 'clean': kinds == 'original',
              'rotation': kinds == 'rotation', 'other14': ~np.isin(kinds, ['rotation', 'original'])}
    pairs = [('XYZ_PM', k) for k in scan.METHODS if k != 'XYZ_PM']
    pairs += [('XYZ_t0', k) for k in ('no_scd_t0', 'gradient_t0', 'no_pose_t0', 'aligned', 'CF30')]
    pairs += [('XYZ_PM', 'no_pose_t0'), ('no_pose', 'no_pose_t0')]
    pairs += [(k, 'CF9') for k in ('no_scd', 'gradient', 'XYZ_t0', 'no_pose_t0')]
    for name, mask in groups.items():
        for a, b in pairs:
            x, y = ok[a][mask], ok[b][mask]
            diff = 100 * (x.mean(0) - y.mean(0))
            lo, hi = np.quantile(w @ diff, [.025, .975])
            # Never assign a latency to a decision reconstructed from stored logits.
            timing = [None] * 5
            if a in times and b in times:
                ta, tb = times[a][mask].mean(0), times[b][mask].mean(0)
                timing = [ta.mean(), tb.mean(), (ta-tb).mean(), *np.quantile(tw @ (ta-tb), [.025, .975])]
            row = dict(group=name, method=a, base=b, n=x.size, correct=x.sum(), reference=y.sum(),
                       fixes=(x & ~y).sum(), losses=(~x & y).sum(),
                       pp=diff.mean(), lo_pp=lo, hi_pp=hi)
            row.update(zip(('ms', 'base_ms', 'delta_ms', 'lo_ms', 'hi_ms'), timing))
            yield {k: round(float(v), 6) if isinstance(v, np.floating) else v for k, v in row.items()}


if __name__ == '__main__':
    sys.stdout.buffer.write(scan.csv_bytes(list(contrasts())))
