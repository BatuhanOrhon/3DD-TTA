"""Print paired accuracy and pose diagnostics from one verified ModelNet40-C pilot ZIP."""
import csv
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import publication_protocol as p
from scripts.report_publication_tests import verify


def diagnostics(row):
    p.validate(row)
    names = row['arms'].tolist()
    reasons = row['reason']
    if not np.array_equal(reasons[:, names.index('gate60')], reasons[:, names.index('move60')]):
        raise ValueError('Acceptance changed when only the motion cap should change')
    if not np.array_equal(row['pose'][:, names.index('D')], row['pose'][:, names.index('E')]):
        raise ValueError('Different motions for the output-only control')
    c = str(row['condition'])
    expected = np.stack([p.transform(c, ident) for ident in row['ids']])
    np.testing.assert_allclose(row['transform'], expected, atol=1e-7)
    result = dict(accepted=reasons == 'accepted', veto=reasons == 'surface_veto',
                  motion=row['applied'], above30=row['applied'] > 30.001)
    if c in p.ANGLES:
        residual = p.degrees(expected[:, None] @ row['pose'])
        diff = residual - p.degrees(expected)[:, None]
        nn = row['residual_nn']
        pred = p.decisions(row)
        ok = np.stack([pred[name] == row['labels'] for name in names], axis=1)
        result.update(fix_vs_A_worse_deg=(diff > .001) & ok & ~ok[:, :1],
                      loss_vs_A_better_deg=(diff < -.001) & ~ok & ok[:, :1],
                      remaining_deg=residual, nn=nn, improved=diff < -.001, worsened=diff > .001,
                      worse_deg_better_nn=(diff > .001) & (nn < nn[:, :1] - 1e-6))
    return result


def report(path):
    spec, data, _ = verify(path)
    limits = {k: tuple(v) for k, v in spec['limits'].items()}
    if (spec['task'], spec['prior'], spec['confirmation'], limits) != ('pose', 'modelnet40', False, p.LIMITS):
        raise ValueError('Expected the locked ModelNet40-C pilot')
    with ZipFile(path) as z:
        rows = {}
        for name in z.namelist():
            if name.endswith('.npz'):
                with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as raw:
                    r = dict(raw)
                rows.setdefault((str(r['condition']), int(r['seed'])), []).append(diagnostics(r))
    groups = {c: [c] for c in spec['conditions']}
    if spec['panel'] == 'base':
        groups.update(all15=p.BASE[1:], other14=[c for c in p.BASE[1:] if c != 'rotation_5'])
    draws = np.random.default_rng(20261215).integers(len(spec['ids']), size=(10000, len(spec['ids'])))
    for group, conditions in groups.items():
        keys = [(c, seed) for c in conditions for seed in p.SEEDS]
        blocks = [r for k in keys for r in rows[k]]
        methods = spec['arms']
        answers = {m: np.stack([data[k][m] for k in keys]) for m in methods}
        for i, method in enumerate(methods):
            ref = 'A' if method == 'D' else 'D'
            for reference in ([ref, 'gate60'] if method == 'move60' else [ref]):
                x, y = answers[method], answers[reference]
                effect = 100*(x.astype(float)-y).mean(0)
                lo, hi = np.quantile(effect[draws].mean(1), [.025, .975])
                out = dict(group=group, method=method, reference=reference, n=x.size,
                           correct=x.sum(), fixes=(x & ~y).sum(), breaks=(~x & y).sum(),
                           pp=effect.mean(), lo=lo, hi=hi)
                for key in blocks[0]:
                    values = np.concatenate([b[key][:, i] for b in blocks])
                    if len(values) != x.size:
                        raise ValueError('Missing pose observations')
                    out[key] = values.sum() if values.dtype == bool else values.mean()
                yield out


if __name__ == '__main__':
    rows = list(report(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(max(rows, key=len)), lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, '.7f') if isinstance(v, np.floating) else v for k, v in row.items()})
