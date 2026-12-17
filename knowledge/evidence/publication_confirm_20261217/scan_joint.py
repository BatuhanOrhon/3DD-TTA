"""Apply one frozen Point-MAE observation readout symmetrically to four historical repairs."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root/'knowledge/evidence/scan_gap_20261202'))
from archive_probe import historical, r, T50_SHA
from scripts.publication_protocol import probabilities

plain, xyz, lion = map(Path, sys.argv[1:])
if not __debug__:
    raise RuntimeError('Assertions required')
digests = [r.CF_ARCHIVE_SHA, T50_SHA, '33f42d83015de283c7b72d149c8967efdffcb868ae49c707726a41086855ab7a']
assert [r.file_sha(p) for p in (plain, xyz, lion)] == digests
head = b'53f6c2e46d3c982c9c144a9c822acf5852ef626e2e3124ec0d165c64b9535dac'
probs = {k: np.full((15,r.N,15), np.nan) for k in ('source', 'CF', 'XYZ', 'LION', 'old', 'XYZ_t0', 'LION_t0')}
with ZipFile(plain) as a, ZipFile(xyz) as b, ZipFile(lion) as c:
    assert head in b.read('config.json') and head in c.read('config.json')
    labels = r.labels_from(b.read('label.npy'))
    frozen = b.read(r.CF_PRED)
    assert r.sha(frozen) == r.CF_PRED_SHA
    cf = np.frombuffer(frozen, np.uint8).reshape(5,15,r.N)[r.HEADS.index('pointmae')]
    for i, kind in enumerate(r.CORRUPTIONS):
        for ids in r.blocks(4):
            block = historical(a, f'pointmae_{kind}_{ids[0]:04d}')
            r.check_ids(block, ids, labels, kind)
            original = r.checked_logits(block,'pointmae',len(ids),kind)
            probs['source'][i,ids] = probabilities(original[:,1])
            probs['CF'][i,ids] = probabilities(original[:,2])
        for ids in r.blocks(r.BLOCK):
            blob, _ = r.checked_object(b.read, f'store/pointmae_{kind}_{ids[0]:04d}.npz')
            with np.load(io.BytesIO(blob), allow_pickle=False) as row:
                r.check_ids(row, ids, labels, kind)
                assert str(row['head'])=='pointmae' and row['probe_indices'].tolist()==[20,10,0]
                views = probabilities(r.checked_logits(row,'logits',len(ids),kind))
                assert views.shape == (len(ids), 3, 15)
                probs['XYZ'][i,ids] = views.mean(1)
                probs['XYZ_t0'][i,ids] = views[:, -1]
    np.testing.assert_array_equal(probs['CF'].argmax(-1), cf)
    for name in c.namelist():
        if not name.startswith('unit_'):
            continue
        rec = json.loads(c.read(name))
        raw = c.read(rec['payload'])
        assert r.sha(raw)==rec['sha256']
        i = r.CORRUPTIONS.index(rec['unit']['corruption'])
        with np.load(io.BytesIO(raw),allow_pickle=False) as row:
            ids = row['ids']
            assert ids.tolist()==rec['unit']['ids'] and len(set(ids))==len(ids)
            np.testing.assert_array_equal(row['labels'], labels[ids])
            assert np.isnan(probs['LION'][i,ids]).all()
            assert row['new'].shape == (len(ids), 3, 15)
            probs['LION_t0'][i,ids] = probabilities(row['new'][:, -1])
            for key, arm in [('LION','new'),('old','old')]:
                probs[key][i,ids] = probabilities(row[arm]).mean(1)
for v in probs.values():
    assert np.isfinite(v).all() and np.allclose(v.sum(-1), 1)
for arm in ('CF','XYZ','LION','old'):
    probs[arm+'_mix'] = (probs[arm]+probs['source'])/2
ok = {k:v.argmax(-1)==labels for k,v in probs.items()}
assert [int(ok[a].sum()) for a in ('CF','XYZ','LION','old')]==[3520,2756,3173,3278]
assert ok['LION_t0'].sum() == 3158
ok['pair'] = (probs['XYZ'] + probs['LION']).argmax(-1) == labels
ok['ceiling'] = ok['XYZ'] | ok['LION']
draws = np.random.default_rng(20261215).integers(r.N, size=(10000,r.N))
def contrast(a,b):
    x,y = ok[a],ok[b]
    effect = (x.astype(float)-y).mean(0)*100
    return dict(correct=int(x.sum()), fixes=int((x & ~y).sum()), losses=int((~x & y).sum()),
                pp=float(effect.mean()), ci=np.quantile(effect[draws].mean(1),[.025,.975]).tolist())
effect = ((ok['LION'].astype(float)-ok['XYZ']) -
          (ok['LION_t0'].astype(float)-ok['XYZ_t0'])).mean(0)*100
print(json.dumps(dict(sha256=digests, checkpoint=head.decode(), n=labels.size*15,
    vs_source={k:contrast(k,'source') for k in ok if not k.endswith('_t0') and k not in ('pair','ceiling')},
    readout=dict(pm=contrast('LION','XYZ'), t0=contrast('LION_t0','XYZ_t0'),
                 pm_shift={m:contrast(m,m+'_t0') for m in ('LION','XYZ')},
                 interaction=dict(pp=float(effect.mean()),ci=np.quantile(effect[draws].mean(1),[.025,.975]).tolist()),
                 pair_vs_lion=contrast('pair','LION'), pair_vs_cf=contrast('pair','CF'),
                 ceiling_vs_cf=contrast('ceiling','CF')),
    vs_mixed_CF={k:contrast(k,'CF_mix') for k in ('LION_mix','XYZ_mix','old_mix')},
    mix_gain={k:contrast(k+'_mix',k) for k in ('CF','XYZ','LION','old')}),indent=2))
