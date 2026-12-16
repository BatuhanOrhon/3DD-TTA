"""Post-hoc matched analysis of two historical ScanObjectNN-C runs. No tuning."""
from pathlib import Path
import io
import json
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import report_scan_t50 as scan

lion, xyz = map(Path, sys.argv[1:])
if not __debug__:
    raise RuntimeError('Assertions required')
digests = {'lion': '33f42d83015de283c7b72d149c8967efdffcb868ae49c707726a41086855ab7a',
           'xyz': '1450012b5c76bf9d9739670fe89d519c9cbbc0deb00b7155af34452abfd0e25b'}
assert scan.file_sha(lion) == digests['lion'] and scan.file_sha(xyz) == digests['xyz']
kinds = scan.CORRUPTIONS
scores = {k: np.full((15, scan.N), -1, int) for k in ('old', 'new', 'xyz', 'old_t0', 'new_t0', 'xyz_t0')}


def insert(kind, row, field, key):
    i, ids = kinds.index(kind), row['ids']
    assert len(np.unique(ids)) == len(ids) and (scores[key][i, ids] == -1).all()
    assert np.array_equal(row['labels'], labels[ids])
    logits = row[field].astype(float)
    assert logits.shape == (len(ids), 4 if key == 'old' else 3, 15) and np.isfinite(logits).all()
    p = np.exp(logits-logits.max(-1, keepdims=True))
    scores[key][i, ids] = (p/p.sum(-1, keepdims=True)).mean(1).argmax(-1)
    scores[key+'_t0'][i, ids] = logits[:, -1].argmax(-1)


with zipfile.ZipFile(xyz) as z:
    labels = scan.labels_from(z.read('label.npy'))
    cf = z.read(scan.CF_PRED)
    assert scan.sha(cf) == scan.CF_PRED_SHA
    scores['cf'] = np.frombuffer(cf, np.uint8).reshape(5, 15, scan.N)[scan.HEADS.index('pointmae')]
    for name in z.namelist():
        if name.startswith('store/pointmae_') and name.endswith('.npz'):
            with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as row:
                assert str(row['head']) == 'pointmae'
                insert(str(row['condition']), row, 'logits', 'xyz')
with zipfile.ZipFile(lion) as z:
    for name in z.namelist():
        if not name.startswith('unit_'):
            continue
        rec = json.loads(z.read(name))
        data = z.read(rec['payload'])
        assert scan.sha(data) == rec['sha256']
        with np.load(io.BytesIO(data), allow_pickle=False) as row:
            assert row['ids'].tolist() == rec['unit']['ids']
            for key in ('old', 'new'):
                insert(rec['unit']['corruption'], row, key, key)
assert all(((v >= 0) & (v < 15)).all() for v in scores.values())
correct = {key: value == labels for key, value in scores.items()}
counts = {key: int(value.sum()) for key, value in correct.items()}
assert [counts[k] for k in ('old', 'new', 'xyz')] == [3278, 3173, 2756]
draws = np.random.default_rng(20261215).integers(scan.N, size=(10000, scan.N))


def delta(a, b, panel):
    x, y = correct[a][panel], correct[b][panel]
    per_object = (x.astype(float)-y).mean(0)*100
    interval = np.percentile(per_object[draws].mean(1), [2.5, 97.5])
    return dict(correct=int(x.sum()), reference=int(y.sum()), n=x.size, fixes=int((x & ~y).sum()),
                breaks=int((~x & y).sum()), pp=float(per_object.mean()), ci=interval.tolist())


panels = {'all15': np.arange(15), 'rotation': [kinds.index('rotation')],
          'other14': [i for i,c in enumerate(kinds) if c != 'rotation']}
pairs = [('new', 'xyz'), ('new_t0', 'xyz_t0'), ('new', 'cf'), ('old', 'cf'), ('xyz', 'cf')]
out = dict(sha256=digests, counts=counts, n=15*scan.N,
           comparisons={a+'-'+b: {k: delta(a, b, ids) for k, ids in panels.items()} for a,b in pairs},
           by_corruption={c: {k: int(v[i].sum()) for k,v in correct.items()} for i,c in enumerate(kinds)})
print(json.dumps(out, indent=2, ensure_ascii=False))
