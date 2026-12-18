"""Recount with the historical PM reader and audit pose decisions or paired effects."""
import argparse
import csv
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.cloudfixer_surface_four_runtime import pm_decision
from scripts.publication_protocol import degrees
from scripts.report_submit_axis import pairs
from scripts.report_submit_full import recount, verify
from scripts.submit_full import schedule, HEADS, ARMS


def paired_effects(cfg, correct, terminal):
    n, seed = cfg['plan']['n'], cfg['plan']['bootstrap_seed']
    draws = np.random.default_rng(seed).integers(n, size=(10000, n))
    # Resample an entire CF batch across all conditions, weighting the short last batch by size.
    starts = np.arange(0, n, cfg['batch'])
    sizes = np.diff(np.append(starts, n))
    blocks = np.random.default_rng(seed).integers(len(sizes), size=(10000, len(sizes)))
    denominator = sizes[blocks].sum(1)
    selected = {head: [h] for h, head in enumerate(HEADS)}
    selected.update(mean3=range(len(HEADS)), without_pointmae=[i for i, h in enumerate(HEADS) if h != 'pointmae'])
    for head, indices in selected.items():
        def by_object(x):
            return x[:, indices].T.reshape(-1, n)
        a = by_object(correct[:, :, 1])
        for ref, outcomes in [('CF30', correct[:, :, 0]), ('CF10', correct[:, :, 2]),
                              ('F', correct[:, :, 3]), ('D_t0', terminal[:, :, 1])]:
            b = by_object(outcomes)
            stats = pairs(a, b, draws)
            diff = (a.astype(float) - b).mean(axis=0) * 100
            totals = np.add.reduceat(diff, starts)
            assert np.isclose(totals.sum() / n, stats['pp'])
            lo, hi = np.quantile(totals[blocks].sum(1) / denominator, [.025, .975])
            yield dict(seed=cfg['seed'], head=head, reference=ref, **stats, batch_lo=lo, batch_hi=hi)


def audit(path, paired=False):
    cfg = verify(path, count=recount, marker=b'FULL_RUN_COMPLETE')
    assert ARMS == ['CF30', 'D', 'CF10', 'F'] and cfg['plan']['views'] == [1, 3, 1, 3]
    data = []
    with ZipFile(path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read('per_corruption.csv').decode())))
        for cond, ids, _, key in schedule(cfg['seed'], cfg['batch']):
            with np.load(io.BytesIO(z.read(key)), allow_pickle=False) as block:
                generator = torch.Generator().manual_seed(int(block['rng']))
                draws = torch.randint(2**31, (501,), generator=generator)
                assert block['probe_seeds'].tolist() == draws[[20, 10, 0]].tolist(), (
                    f'{key}: replay the CPU draws with the original PyTorch 2.1.2')
                x = block['logits'].reshape(-1, 8, 40)
                last = x[:, [0, 3, 4, 7]].argmax(-1)
                pred = last.copy()
                pred[:, 1] = pm_decision(x[:, 1:4])
                pred[:, 3] = pm_decision(x[:, 5:8])
                shape = (len(ids), len(HEADS), len(ARMS))
                y = block['labels'][:, None, None]
                data.append((np.repeat(cond, len(ids)), degrees(block['pose'].astype(float)),
                             pred.reshape(shape), pred.reshape(shape) == y, last.reshape(shape) == y))
    conditions, angles, pred, correct, terminal = map(np.concatenate, zip(*data))
    moved = angles > 0.001
    assert np.all((angles[moved] >= 4.999) & (angles[moved] <= 30.001))
    groups = {c: conditions == c for c in cfg['plan']['conditions']}
    groups.update(other14=~groups['rotation_5'], all15=np.ones(len(conditions), dtype=bool))
    assert len(rows) == len(groups) * len(HEADS) * 3
    for row in rows:
        mask = groups[row['group']]
        h, ref = HEADS.index(row['head']), ARMS.index(row['reference'])
        a, b = correct[mask, h, 1], correct[mask, h, ref]
        counts = dict(n=len(a), correct=a.sum(), reference_correct=b.sum(),
                      fixes=(a & ~b).sum(), losses=(b & ~a).sum(),
                      t0=terminal[mask, h, 1].sum(), ref_t0=terminal[mask, h, ref].sum())
        assert all(int(row[k]) == v for k, v in counts.items()), row
    if paired:
        yield from paired_effects(cfg, correct, terminal)
        return
    for group in ('rotation_5', 'other14'):
        for apply_d, apply_f in ((0, 0), (1, 0), (0, 1), (1, 1)):
            mask = groups[group] & (moved[:, 0] == apply_d) & (moved[:, 1] == apply_f)
            for h, head in enumerate(HEADS):
                d, f = correct[mask, h, 1], correct[mask, h, 3]
                yield dict(seed=cfg['seed'], group=group, head=head, apply_d=apply_d, apply_f=apply_f,
                           n=len(d), changes=(pred[mask, h, 1] != pred[mask, h, 3]).sum(),
                           d_correct=d.sum(), f_correct=f.sum(), fixes=(d & ~f).sum(), losses=(f & ~d).sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--paired', action='store_true', help='report all-15 effects by object and batch')
    args = parser.parse_args()
    rows = list(audit(args.archive, args.paired))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
