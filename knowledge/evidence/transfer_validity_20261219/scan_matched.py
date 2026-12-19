"""Recount the 64-object matched Scan panel by clean and corrupted source decisions."""
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

EVIDENCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVIDENCE / 'scan_gap_20261202'))
from prior_probe import chamfer, digest, read_scan, scan_archive
from paired_probe import frame
from scripts.report_submit_scan import verify, PLAN, schedule, probabilities


def panel(inputs, path):
    receipt = json.loads((EVIDENCE / 'submit_controls_20261217/scan_receipt.json').read_text())
    if path.with_suffix('.sha256').read_text().strip() != receipt['sha256'] or verify(path)['plan'] != PLAN:
        raise ValueError('Wrong matched panel')
    assets, manifest = scan_archive(inputs)
    with assets, ZipFile(path) as run:
        labels = read_scan(assets, manifest, 'label.npy').reshape(-1)
        clean = read_scan(assets, manifest, 'data_original.npy')
        blocks = {}
        for cond, seed, ids, suffix in schedule():
            if cond not in blocks:
                raw = clean if cond == 'original' else read_scan(assets, manifest, f'data_{cond}_5.npy')
                blocks[cond] = []
            with np.load(io.BytesIO(run.read('score_' + suffix)), allow_pickle=False) as scores, \
                 np.load(io.BytesIO(run.read('xyz_' + suffix)), allow_pickle=False) as xyz:
                np.testing.assert_array_equal(scores['labels'], labels[ids])
                np.testing.assert_array_equal(scores['ids'], ids)
                if digest(raw[ids].tobytes()) != str(scores['raw_sha']):
                    raise ValueError('Unmatched input ' + suffix)
                views = np.split(scores['logits'], np.cumsum(PLAN['views'])[:-1], axis=1)
                ok = [probabilities(a).mean(1).argmax(-1) == labels[ids] for a in views]
                ok.append(views[2][:, -1].argmax(-1) == labels[ids])
                cd = [[chamfer(frame(clean[i]), frame(x)) for x in (raw[i], v[0], v[-1])]
                      for i, v in zip(ids, xyz['views'])]
                blocks[cond].append(np.column_stack([*ok, cd]))
    return np.stack([np.concatenate(b) for b in blocks.values()]).reshape(
        len(blocks), len(PLAN['seeds']), len(PLAN['ids']), -1)


def summarize(data):
    arms = [*PLAN['arms'], 'XYZ_t0']
    assert arms == ['source', 'CF30', 'XYZ', 'LION', 'old', 'XYZ_t0']
    np.testing.assert_array_equal(data[1:, :, :, :6].sum((0, 1, 2)), [1095, 1265, 1019, 1115, 1150, 1026])
    assert np.isfinite(data).all() and not data[0, :, :, 6].any()
    np.testing.assert_array_equal(data[:, :, :, 0], np.repeat(data[:, :1, :, 0], 3, 1))
    draws = np.random.default_rng(20261219).integers(len(PLAN['ids']), size=(10000, len(PLAN['ids'])))
    clean = data[0, :, :, 0].astype(bool)
    yield ('group arm n correct clean_ok_src_ok clean_ok_src_wrong clean_wrong_src_ok clean_wrong_src_wrong '
           'lost_both_right fixed_corruption lost_src_only fixed_both_wrong cd2_x1000 vs_cf lo95 hi95').split()
    for name, rows in [('all15', data[1:]), *zip(PLAN['conditions'], np.split(data, len(data)))]:
        src = rows[..., 0].astype(bool)
        strata = [clean & src, clean & ~src, ~clean & src, ~clean & ~src]
        for i, arm in enumerate(arms):
            ok = rows[..., i].astype(bool)
            changes = [(group & (ok != src)).sum() for group in strata]
            assert src.sum() - changes[0] + changes[1] - changes[2] + changes[3] == ok.sum()
            geom = [''] * 4
            if arm in ('source', 'CF30', 'XYZ_t0'):
                cd = 1000 * rows[..., {'source': 6, 'CF30': 7, 'XYZ_t0': 8}[arm]]
                effect = (cd - 1000 * rows[..., 7]).mean((0, 1))
                lo, hi = np.quantile(effect[draws].mean(1), [.025, .975])
                geom = [f'{v:.5f}' for v in (cd.mean(), effect.mean(), lo, hi)]
            yield [name, arm, ok.size, ok.sum(), *(g.sum() for g in strata), *changes, *geom]


if __name__ == '__main__':
    csv.writer(sys.stdout, lineterminator='\n').writerows(summarize(panel(*map(Path, sys.argv[1:]))))
