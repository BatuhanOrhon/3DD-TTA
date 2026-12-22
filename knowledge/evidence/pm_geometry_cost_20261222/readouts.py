"""Recount existing 64-object ModelNet40-C B1 panels, excluding clean samples."""
import csv
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.publication_protocol import BASE, SEEDS, PROBES, probabilities
from scripts.report_publication_tests import verify


def panel(path):
    spec, data, _ = verify(path)
    assert spec['task'] == 'pose' and spec['panel'] == 'base' and spec['cf']['CF'] == 30
    assert len(spec['ids']) == 64 and PROBES == (20, 10, 0)
    groups = [(c, s) for c in BASE[1:] for s in SEEDS]
    blocks = {k: [] for k in groups}
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if name.endswith('.npz'):
                with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as r:
                    key = (str(r['condition']), int(r['seed']))
                    if key in blocks:
                        blocks[key].append({k: r[k] for k in ('ids','labels','source','logits','ms')})
    def stack(field):
        return np.stack([np.concatenate([b[field] for b in blocks[k]])
                         for k in groups])
    ids = stack('ids')
    assert (ids == spec['ids']).all()
    labels, ms = stack('labels'), stack('ms')
    assert labels.shape == (45, 64) and np.isfinite(ms).all() and ms.min() > 0
    ok = {name: np.stack([data[k][name] for k in groups])
          for name in ('D','frame','raw','CF','t0','terminal3')}
    _, ten, zero = probabilities(stack('logits')[:, :, spec['arms'].index('D')]).transpose(2,0,1,3)
    raw, frame = probabilities(stack('source')).transpose(2,0,1,3)
    for name, prob in [('raw',raw), ('frame',frame), ('t0',zero)]:
        np.testing.assert_array_equal(prob.argmax(-1) == labels, ok[name])
    for name, prob in [('frame+t0',frame), ('raw+t0',raw), ('t10+t0',ten)]:
        ok[name] = (prob+zero).argmax(-1) == labels
    draws = np.random.default_rng(20261222).integers(64, size=(10000,64))
    for ref in ('D','t10+t0'):
        for name, correct in ok.items():
            if ref != 'D' and name != 'frame+t0':
                continue
            delta = ok[ref].astype(float) - correct
            lo, hi = np.quantile(delta.mean(0)[draws].mean(1)*100, [.025,.975])
            timing = ['']*4
            if name in spec['timings']:
                t = ms[:,:,spec['timings'].index(name)]
                timing = [f'{v:.4f}' for v in (t.mean(), np.median(t), np.percentile(t,95), 1000/t.mean())]
            yield [spec['run_id'], name, correct.size, correct.sum(), f'{correct.mean()*100:.4f}',
                   ref, (delta>0).sum(), (delta<0).sum(), f'{delta.mean()*100:.4f}',
                   f'{lo:.4f}', f'{hi:.4f}', *timing]


if __name__ == '__main__':
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow('run,method,n,correct,accuracy_pct,reference,ref_fixes,ref_losses,ref_minus_method_pp,lo,hi,mean_ms,p50_ms,p95_ms,items_s'.split(','))
    for archive in sys.argv[1:]:
        out.writerows(panel(Path(archive)))
