"""Offline, post-hoc pose selection and time controls for archived B1 panels."""
import csv
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import publication_protocol as p
from scripts.report_publication_tests import verify


def panel(path):
    spec, data, _ = verify(path)
    assert spec['timings'][0] == 'D' and spec['task'] == 'pose' and spec['cf']['CF'] == 30
    assert spec['arms'][:6] == list('ABCDEF') and len(spec['ids']) == 64
    kinds = {'base': p.BASE[1:], 'angles': p.ANGLES, 'signed': p.SIGNED,
             'timing': p.PANELS['timing']}[spec['panel']]
    keys = [(kind, seed) for kind in kinds for seed in p.SEEDS]
    hits = {m: np.stack([data[k][m] for k in keys]).astype(float) for m in data[keys[0]]}
    records = []
    with ZipFile(path) as z:
        for kind, seed in keys:
            for start in range(0, 64, p.BLOCK):
                block = z.read(f'{kind}_s{seed}_b{start:03d}.npz')
                with np.load(io.BytesIO(block), allow_pickle=False) as row:
                    take = row['reason'][:, 3] == 'accepted'
                    eligible = row['reason'][:, 1] == 'accepted'
                    assert not (take & ~eligible).any()
                    # D must be a switch between exactly the two available trajectories.
                    for field in ('logits', 'pose'):
                        x = row[field]
                        np.testing.assert_array_equal(x[:, 3], x[np.arange(len(take)), take.astype(int)])
                    np.testing.assert_array_equal(row['pose'][:, 3], row['pose'][:, 4])
                    records.append((take, eligible, row['applied'][:, 1], row['ms']))
    take, eligible, angles, ms = (np.concatenate(r).reshape(len(keys), 64, *r[0].shape[1:])
                                  for r in zip(*records))
    a, b, d = (hits[k] for k in 'ABD')
    np.testing.assert_array_equal(d, np.where(take, b, a))
    assert (ms > 0).all() and a.size == len(kinds)*3*64
    assert np.all((angles[eligible] >= 4.99) & (angles[eligible] <= 30.01))
    # Row zero is the observed sample. Each resample keeps all seeds and corruptions of an object.
    rng = np.random.default_rng(20261223)
    w = np.vstack([np.ones(64), rng.multinomial(64, np.full(64, 1/64), size=10000)])

    def totals(mask):
        return w @ mask.sum(0)

    def result(name, moves, correct, time=None, swappable=''):
        delta = (totals(d) - correct) * 100 / a.size
        lo, hi = np.quantile(delta[1:], [.025, .975])
        timing = ('', '') if time is None else (time.mean(), time.mean()/ms[:, :, 0].mean())
        return (spec['run_id'], name, moves, correct[0], 100*correct[0]/a.size, delta[0], lo, hi, *timing, swappable)

    moves = {'A': 0, 'B': int(eligible.sum()), 'D': int(take.sum()), 'E': int(take.sum())}
    for name in ['A', 'B', 'D', 'E', 'F', 'CF', 'short', 'cf9', 'cf10']:
        if name in hits:
            time = ms[:, :, spec['timings'].index(name)] if name in spec['timings'] else None
            label = 'CF' + str(spec['cf'][name]) if name in spec['cf'] else name
            yield result(label, moves.get(name, ''), totals(hits[name]), time)

    if spec['panel'] == 'base':
        # Diagnostic with corruption identity unavailable to the classifier.
        rotation = np.array([kind == 'rotation_5' for kind, _ in keys])[:, None]
        yield result('B_on_rotation', int((eligible & rotation).sum()), totals(np.where(rotation, b, a)))
        yield result('D_on_rotation', int((take & rotation).sum()), totals(np.where(rotation, d, a)))

    seed = np.array([s for _,s in keys])[:, None]
    angle = np.clip((angles//5).astype(int)-1, 0, 4)
    by_type = np.arange(len(keys))[:, None]
    for name, strata in [('random', seed), ('angle5', seed*5+angle),
                         ('type', by_type), ('type_angle5', by_type*5+angle),
                         ('small_first', seed), ('large_first', seed)]:
        estimated, used = totals(a), np.zeros(len(w))
        swappable = 0
        groups = np.broadcast_to(strata, a.shape)
        for group in np.unique(groups[eligible]):
            mask = eligible & (groups == group)
            count = totals(take & mask)
            if count.max() == 0:
                continue
            if (mask & ~take).any():
                swappable += int(count[0])
            if name.endswith('_first'):
                row, col = np.where(mask)
                order = np.argsort(angles[row, col] * (1 if name == 'small_first' else -1), kind='stable')
                freq = w[:, col[order]]
                k = np.clip(count[:, None] - (freq.cumsum(1)-freq), 0, freq)
                estimated += k @ (b-a)[row, col][order]
                used += k.sum(1)
            else:
                # Exact expected number correct for uniform selection without replacement.
                n = totals(mask)
                rate = count / np.maximum(1, n)
                estimated += rate * totals((b-a)*mask)
                used += rate*n
        np.testing.assert_allclose(used, totals(take), rtol=0, atol=1e-10)
        yield result(name, int(used[0].round()), estimated, swappable=swappable)


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['run', 'control', 'moves', 'correct_or_expected', 'pct', 'D_minus_control_pp',
                  'lo', 'hi', 'mean_ms', 'control_ms_over_D_ms', 'swappable_D'])
    for path in sys.argv[1:]:
        for row in panel(Path(path)):
            out.writerow([f'{v:.6f}' if isinstance(v, float) else v for v in row])
