"""After-run diagnostic on verified GSD source replays. Positional argument is the raw ZIP."""
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import scan_gsd_readouts as g


def predictions(path):
    with ZipFile(path) as z:
        head = json.loads(g.checked(z.read, 'config.json'))['head']
        if head not in g.HEADS:
            raise ValueError('Unknown classifier')
        receipt = json.loads((Path(__file__).parent/head/'receipt.json').read_bytes())
        if g.report.file_sha(path) != receipt['sha256']:
            raise ValueError('Unverified archive')
        scores = []
        for cond, ids, name in g.schedule():
            if cond == 'original':
                continue
            with np.load(io.BytesIO(g.checked(z.read, name)), allow_pickle=False) as b:
                x = b['logits']
                assert np.array_equal(ids, b['ids']) and cond == b['condition']
                decisions = [x[:, 0].argmax(-1), x[:, -4].argmax(-1),
                             g.probabilities(x[:, -3:]).mean(1).argmax(-1)]
                scores.append(np.stack(decisions, 1) == b['labels'])
    ok = np.concatenate(scores, 2).reshape(len(g.classifiers(head)), 3, 15, g.N)
    return head, ok


def paired(path):
    head, ok = predictions(path)
    src, cf, d = ok[0]
    noise = np.isin(g.CONDITIONS[1:], ['uniform', 'gaussian', 'impulse', 'upsampling'])
    for name, mask in [('noise', noise), ('other', ~noise)]:
        yield [head, name, src[mask].size, *(int(x[mask].sum()) for x in (src, cf, d))]
    if len(ok) == 2:
        local = ok[1, 0]
        masks = [src & local, src & ~local, ~src & local, ~src & ~local]
        np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(src.shape))
        for m, name in zip(masks, ['both', 'author_only', 'local_only', 'neither']):
            yield [head, name, int(m.sum()), *(int((x & m).sum()) for x in (src, cf, d))]
        draws = np.random.default_rng(20261219).integers(g.N, size=(10000, g.N))
        for col, method in enumerate(['CF30', 'D'], 1):
            a = ok[0, col].astype(float) - src
            b = ok[1, col].astype(float) - local
            delta = 100 * (a-b).mean(0)
            lo, hi = np.quantile(delta[draws].mean(1), [.025, .975])
            yield [head, 'interaction_pp', method, *[round(float(x), 4) for x in (delta.mean(), lo, hi)]]



def author_panel(paths):
    panels = dict(predictions(Path(p)) for p in paths)
    if set(panels) != set(g.HEADS) or len(paths) != len(panels):
        raise ValueError('Expected one archive per head')
    return np.moveaxis(np.stack([panels[h][0] for h in g.HEADS]), 1, 0)


def pooled(paths):
    """Use one draw per object across all three heads and all corruptions."""
    s, b, a = author_panel(paths)
    noise = np.isin(g.CONDITIONS[1:], ['uniform', 'gaussian', 'impulse', 'upsampling'])
    draws = np.random.default_rng(20261219).integers(g.N, size=(10000, g.N))
    for name, mask in [('all15', noise | ~noise), ('noise', noise), ('other', ~noise),
                       ('rotation', np.isin(g.CONDITIONS[1:], ['rotation']))]:
        for col, v, w in [('D-source', a, s), ('CF30-source', b, s), ('D-CF30', a, b)]:
            d = v[:, mask].astype(float) - w[:, mask]
            delta = 100*d.mean((0, 1))
            lo, hi = np.quantile(delta[draws].mean(1), [.025, .975])
            yield [name, col, int(v[:, mask].sum()), int(w[:, mask].sum()), d.size,
                   int((d > 0).sum()), int((d < 0).sum()), *[round(float(x), 4) for x in (delta.mean(), lo, hi)]]


def reach(inputs, official, *paths):
    """Only changing the PCA proposal cannot affect an input rejected by both rules."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'transfer_validity_20261219'))
    from scan_proposals import gates

    s, cf, pm = author_panel(paths)
    d, f = gates(inputs, official)
    fixed = ~(d | f)
    assert d.shape == s.shape[1:] and fixed.sum() == 8005
    yield 'group inputs neither source_net source_net_neither cf_net cf_net_neither reachable_errors'.split()
    def row(name, mask, src, ref, ours):
        errors = ~mask & ~ours
        a, b = src.astype(int) - ours, ref.astype(int) - ours
        return [name, mask.size, mask.sum(), a.sum(), (a * mask).sum(), b.sum(), (b * mask).sum(), errors.sum()]
    total = row('all', fixed, s, cf, pm)
    assert total[3:] == [1031, 993, 2076, 1928, 892]
    yield total
    for j, h in enumerate(g.HEADS):
        yield row(h, fixed, s[j], cf[j], pm[j])
    for i, name in enumerate(g.CONDITIONS[1:]):
        yield row(name, fixed[i], s[:, i], cf[:, i], pm[:, i])


if __name__ == '__main__':
    if sys.argv[1:2] == ['--pca']:
        csv.writer(sys.stdout, lineterminator='\n').writerows(reach(*map(Path, sys.argv[2:])))
        sys.exit()
    stream = paired(Path(sys.argv[1])) if len(sys.argv) == 2 else pooled(sys.argv[1:])
    for row in stream:
        print(*row)
