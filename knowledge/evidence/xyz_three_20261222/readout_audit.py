"""Recount existing scores only. Run as a module with the original result/ as argument."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from ..paired_final_20261220 import verify
from . import protocol as p
from .compare import HEADS, HERE, read

NAMES = ('aligned', 'terminal', 'XYZ_PM', 'conditional', 'input_XYZ0', 'XYZ0')
PAIRS = ((2, 1), (3, 1), (3, 2), (2, 0), (2, 4), (3, 4), (2, 5))


def replay(root, ds, labels, protocol):
    folder = Path(protocol.__file__).parent
    receipts = json.loads((folder / f'{ds}_receipts.json').read_bytes())
    assert [r['kind'] for r in receipts] == list(p.KINDS)
    counts = {(r['group'], r['head'], r['method']): r for r in read(folder / f'{ds}_per_corruption.csv')}
    directory = 'scanobjectnn_c' if ds == 'scan' else 'modelnet40_c'
    panels = []
    for r in receipts:
        k = r['kind']
        path = root / directory / folder.name / f"{r['run']}_{ds}_{k}.zip"
        assert path.name == r['name'] and path.stat().st_size == r['bytes']
        assert r['dataset'] == ds and r['n'] == len(labels)
        assert p.sha(path.read_bytes()) == r['sha256']
        blocks = []
        with ZipFile(path) as z:
            verify.check(z, 96_000_000)
            index = json.loads(z.read('index.json'))
            assert (index['run'], index['dataset'], index['kind']) == (r['run'], ds, k)
            assert index['config'] == p.sha(p.dump(json.loads(z.read('config.json'))))
            for start in range(0, len(labels), p.BLOCK):
                name = f'{start:04d}.npz'
                data = z.read('blocks/' + name)
                assert p.sha(data) == index['blocks'][name]
                with ZipFile(io.BytesIO(data)) as inner:
                    verify.check(inner, 2_000_000)
                with np.load(io.BytesIO(data), allow_pickle=False) as f:
                    b = dict(f)
                protocol.validate(b, ds, k, start, labels, index['config'])
                blocks.append(b)
            assert len(blocks) == len(index['blocks']) == r['blocks']
        scores = np.concatenate([b['logits'] for b in blocks])
        pred = np.concatenate([b['pred'] for b in blocks])
        # XYZ0 belongs to the three-view call. The gate uses a separately classified terminal.
        src, last, zero = [protocol.VIEWS.index(v) for v in ('aligned', 'terminal', 'XYZ0')]
        pm, cond = (pred[..., protocol.METHODS.index(m)] for m in NAMES[2:4])
        frame, t, t_in_pm = (scores[..., j, :].argmax(-1) for j in (src, last, zero))
        mix = p.pm(scores[..., [src, zero], :])
        assert np.all((cond == t) | (cond == frame))
        for h, head in enumerate(protocol.HEADS):
            for j, method in enumerate(protocol.METHODS):
                row = counts[k, head, method]
                assert int(row['correct']) == (pred[:, h, j] == labels).sum()
            assert int(counts[k, head, 'conditional']['calls']) == (frame[:, h] != t[:, h]).sum()
        panels.append(np.stack([frame, t, pm, cond, mix, t_in_pm], -1))
    return np.stack(panels)


def rows(root, ds):
    y = (root / 'preparation' / verify.HERE.name / f'{ds}_labels.npy').read_bytes()
    assert p.sha(y) == json.loads((verify.HERE / 'assets.json').read_bytes())[ds]['label.npy']['sha256']
    labels = np.load(io.BytesIO(y), allow_pickle=False).reshape(-1)
    n = len(labels)
    assert n == p.SETS[ds][0] and HEADS == verify.p.HEADS + p.HEADS
    data = np.concatenate([replay(root, ds, labels, q) for q in (verify.p, p)], axis=2)
    # Sample objects once, keeping every model and corruption of an object together.
    w = np.random.default_rng(p.SEED + 1).multinomial(n, np.full(n, 1/n), 10000) / n
    for group, a in [('clean', data[:1]), ('all15', data[1:]), *zip(p.KINDS[1:], data[1:, None])]:
        for i, head in enumerate((*HEADS, 'all5')):
            scores = a if head == 'all5' else a[:, :, i:i+1]
            ok = scores == labels[None, :, None, None]
            src, t, _, cond, _, zero = np.moveaxis(scores, -1, 0)
            row = dict(dataset=ds, group=group, head=head, n=t.size,
                       **{m: int(ok[..., j].sum()) for j, m in enumerate(NAMES)},
                       terminal_disagreements=int((zero != t).sum()), calls=int((src != t).sum()),
                       switches=int((t != cond).sum()), fixes=int((ok[..., 3] & ~ok[..., 1]).sum()),
                       losses=int((~ok[..., 3] & ok[..., 1]).sum()),
                       pm_fixes_input=int((ok[..., 2] & ~ok[..., 0]).sum()),
                       pm_losses_input=int((~ok[..., 2] & ok[..., 0]).sum()))
            assert row['fixes'] - row['losses'] == row['conditional'] - row['terminal']
            assert row['pm_fixes_input'] - row['pm_losses_input'] == row['XYZ_PM'] - row['aligned']
            if group in ('clean', 'all15'):
                means = ok.mean(axis=(0, 2))
                delta = 100 * np.stack([means[:, j] - means[:, k] for j, k in PAIRS], -1)
                limits = np.quantile(w @ delta, [.025, .975], axis=0)
                for col, (j, k) in enumerate(PAIRS):
                    for suffix, value in zip(('pp', 'lo', 'hi'), [delta[:, col].mean(), *limits[:, col]]):
                        row[f'{NAMES[j]}_minus_{NAMES[k]}_{suffix}'] = round(float(value), 6)
            yield row


if __name__ == '__main__':
    result = [row for ds in p.SETS for row in rows(Path(sys.argv[1]), ds)]
    sys.stdout.buffer.write(p.csv_bytes(result))
