"""Post-hoc narrower gates, conditional on the original accepted t50 proposals."""
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2]))
from scripts import analyze_cloudfixer_surface_four as score

if not __debug__:
    raise RuntimeError('Run with assertions enabled')
archive = Path(sys.argv[1])
digest = json.loads((here.parent/'surface512_20261123/result.json').read_text())['sha256']
assert score.file_sha(archive) == digest
results, labels = {}, {}
kinds = (*score.CORRUPTIONS, 'clean')
with ZipFile(archive) as z:
    for name in z.namelist():
        if not name.endswith('.npz') or 'smoke' in name:
            continue
        with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as data:
            rows = json.loads(data['records'].tobytes())
        a, d = (np.asarray([r['arms'][key]['logits'] for r in rows])
                for key in ('identity', 'pose_pca_surface_t50'))
        assert np.isfinite(a).all() and np.isfinite(d).all()
        pred, ref = score.pm_and_terminal(d)[0], score.pm_and_terminal(a)[0]
        for j, r in enumerate(rows):
            key = r['condition'], r['id'], r['seed']
            assert key not in results and labels.setdefault(r['id'], r['label']) == r['label']
            update, = r['arms']['pose_pca_surface_t50']['diagnostics']['updates']
            deg = update['applied_degrees']
            assert update['index'] == 50
            if update['reason'] == 'accepted':
                assert 5-1e-4 <= deg <= 30+1e-4
            else:
                assert deg == 0 and np.array_equal(a[j], d[j])
            results[key] = (deg, pred[j] == r['label'], ref[j] == r['label'])
ids = sorted(labels)
assert len(results) == 16*512*3 and len(ids) == 512
degrees, yes, no = np.array([[[results[c, i, s] for s in range(3)] for i in ids] for c in kinds]).transpose(3,0,1,2)
yes, no = yes.astype(bool), no.astype(bool)
distance = np.min(np.abs(degrees[degrees>0, None]-np.arange(5, 31, 5)))
assert distance > .00001
index = kinds.index('rotation')
groups = dict(rotation=[index], clean=[15], all15=list(range(15)), other14=[j for j in range(15) if j != index])
draws = np.random.default_rng(20261215).integers(512, size=(10000, 512))
out = dict(sha256=digest, min_boundary_distance_deg=float(distance), rejected_identical=int((degrees==0).sum()), panels={})
for lo, hi in [(5,10), (5,15), (5,20), (5,25), (5,30), (10,30), (15,30), (20,30), (25,30)]:
    gate = (degrees >= lo) & (degrees <= hi)
    current = np.where(gate, yes, no)
    counts = {}
    for name, ix in groups.items():
        x, y = current[ix], no[ix]
        diff = (x.astype(float)-y).mean((0, 2))*100
        counts[name] = dict(n=x.size, accepted=int(gate[ix].sum()), correct=int(x.sum()), reference=int(y.sum()),
                            fixes=int((x & ~y).sum()), breaks=int((~x & y).sum()), pp=float(diff.mean()),
                            ci=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist())
    out['panels'][f'{lo}-{hi}'] = counts
assert out['panels']['5-30']['rotation']['fixes'] == 284
print(json.dumps(out, indent=2))
