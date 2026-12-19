"""Offline recovery and retention from the two signed Scan archives, seed 0."""
import csv
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

EVIDENCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVIDENCE / 'scan_gap_20261202'))
from archive_probe import T50_SHA, historical, r


def decisions(cf_path, t50_path):
    r.require(r.file_sha(cf_path) == r.CF_ARCHIVE_SHA and r.file_sha(t50_path) == T50_SHA,
              'Expected the verified November CF and December t50 archives')
    with (EVIDENCE / 'scan_axis_20261204/readout_cells.csv').open() as f:
        counts = {(a['head'], a['condition']): a for a in csv.DictReader(f)}
    out = np.empty((len(r.HEADS), len(r.CORRUPTIONS), 3, r.N), dtype=bool)
    with ZipFile(cf_path) as old, ZipFile(t50_path) as z:
        y = r.labels_from(z.read('label.npy'))
        ref = z.read(r.CF_PRED)
        r.require(r.sha(ref) == r.CF_PRED_SHA, 'Wrong CF reference')
        base = np.frombuffer(ref, np.uint8).reshape(len(r.HEADS), len(r.CORRUPTIONS), r.N)
        for h, head in enumerate(r.HEADS):
            for j, kind in enumerate(r.CORRUPTIONS):
                src, cf, pm = out[h, j]
                for ids in r.blocks(4):
                    name = f"{'geo' if head == 'point2vec' else head}_{kind}_{ids[0]:04d}"
                    block = historical(old, name)
                    r.check_ids(block, ids, y, name)
                    preds = r.checked_logits(block, head, len(ids), name).argmax(-1)
                    np.testing.assert_array_equal(preds[:, 2], base[h, j, ids])
                    src[ids], cf[ids] = preds[:, 1] == y[ids], preds[:, 2] == y[ids]
                for ids in r.blocks(r.BLOCK):
                    name = f'store/{head}_{kind}_{ids[0]:04d}.npz'
                    raw, _ = r.checked_object(z.read, name)
                    with np.load(io.BytesIO(raw), allow_pickle=False) as block:
                        r.check_ids(block, ids, y, name)
                        r.require(str(block['condition']) == kind and str(block['head']) == head
                                  and block['probe_indices'].tolist() == [20, 10, 0], 'Wrong readout')
                        scores = r.checked_logits(block, 'logits', len(ids), name)
                        pm[ids] = r.probabilities_and_terminal(scores)[0] == y[ids]
                expected = [int(counts[head, kind][k]) for k in ('source', 'cf', 'pm')]
                np.testing.assert_array_equal(out[h, j].sum(-1), expected)
    return out


def summarize(data):
    # A draw keeps all conditions and classifiers of an object together.
    draws = np.random.default_rng(20261219).integers(r.N, size=(10000, r.N))
    groups = [('all', data)] + list(zip(r.HEADS, data)) + list(zip(r.CORRUPTIONS, data.swapaxes(0, 1)))
    for name, rows in groups:
        src, cf, pm = np.moveaxis(rows.reshape(-1, 3, r.N), 1, 0)
        for method, ok in [('D', pm), ('CF30', cf)]:
            fixes, losses = (~src & ok).sum(), (src & ~ok).sum()
            r.require(src.sum() + fixes - losses == ok.sum(), 'Invalid transition totals')
            effect = (ok.astype(float) - src).mean(0) * 100
            lo, hi = np.quantile(effect[draws].mean(1), [.025, .975])
            yield [name, method, src.size, src.sum(), ok.sum(), fixes, losses,
                   *(f'{v:.4f}' for v in (effect.mean(), lo, hi))]


if __name__ == '__main__':
    cf_path, t50_path = map(Path, sys.argv[1:])
    data = decisions(cf_path, t50_path)
    np.testing.assert_array_equal(data.sum((0, 1, 3)), [19906, 21830, 18677])
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('group method n source correct fixes losses delta_pp lo95 hi95'.split())
    writer.writerows(summarize(data))
