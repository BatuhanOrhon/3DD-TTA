"""Screen source-PCA reach on ScanObjectNN-C. Does not predict F accuracy."""
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from scan_transitions import EVIDENCE, decisions, r
from prior_probe import checked, read_scan, scan_archive
from paired_probe import official_item
from scripts.run_publication_tests import propose


def gates(inputs, official):
    checked((official / 'datasets/dataloader.py').read_bytes(), '2db915713b2b5592070da2bd6a750a171af48a13c395f55ddbfaa76469626162')
    checked((official / 'utils/pc_utils.py').read_bytes(), 'a13d74e5579abe93e4809771c35d2f8f6b20c4cefa7568ccafc1bade07c51399')
    item = official_item(official)
    with (EVIDENCE / 'scan_gap_20261202/pose.csv').open() as f:
        old = {(a['condition'], int(a['id'])): a for a in csv.DictReader(f)}
    assert len(old) == len(r.CORRUPTIONS) * r.N
    archive, manifest = scan_archive(inputs)
    d, f = np.zeros((2, len(r.CORRUPTIONS), r.N), dtype=bool)
    with archive:
        y = read_scan(archive, manifest, 'label.npy').reshape(-1)
        for j, kind in enumerate(r.CORRUPTIONS):
            raw = read_scan(archive, manifest, f'data_{kind}_5.npy')
            ds = SimpleNamespace(pc_list=raw, label_list=y, corruption=kind, rotate=True,
                                 jitter=False, random_rotation=False, subsample=2048)
            for i in range(r.N):
                x, label, mask, ind = item(ds, i)
                prev = old[kind, i]
                assert label == int(prev['label']) == y[i]
                x = torch.tensor(x, dtype=torch.float32)[None]
                trial, reason = propose('F', x, x, torch.tensor(mask).reshape(1, -1),
                                        torch.tensor(ind).reshape(1, -1))
                d[j, i] = prev['reason'] == 'accepted'
                f[j, i] = trial is not None
                assert f[j, i] == (reason == 'accepted')
            print(kind, d[j].sum(), f[j].sum(), file=sys.stderr, flush=True)
    assert d.sum() == 676
    return d, f


def compare(inputs, official, cf, t50):
    d, f = gates(inputs, official)
    _, baseline, ours = np.moveaxis(decisions(cf, t50), 2, 0)
    yield 'group n d_only f_only both neither cf_net cf_net_neither cf_win_neither d_win_neither errors_reachable'.split()
    def row(name, a, b, ref, pm):
        fixed = ~(a | b)
        net = ref.astype(int) - pm
        return [name, a.size, (a & ~b).sum(), (b & ~a).sum(), (a & b).sum(), fixed.sum(),
                net.sum(), (fixed * net).sum(), (fixed & (net == 1)).sum(),
                (fixed & (net == -1)).sum(), ((~fixed) & ~pm).sum()]
    yield row('all', d, f, baseline, ours)
    for h, name in enumerate(r.HEADS):
        yield row(name, d, f, baseline[h], ours[h])
    for j, name in enumerate(r.CORRUPTIONS):
        yield row(name, d[j], f[j], baseline[:, j], ours[:, j])


if __name__ == '__main__':
    csv.writer(sys.stdout, lineterminator='\n').writerows(compare(*map(Path, sys.argv[1:])))
