"""CPU paired effects on the signed training pilot. Identical filter inputs cancel exactly."""
import csv
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from knowledge.evidence.xyz_next_20261228.audit import BASE
from .decisions import CHECK, KINDS, ROOT, STRIDE, panel, sha, spatial, x
from .extend import degrees, paired_rotation
from .live_report import PREP
from .paired_live import RUNS
from . import pose_live as pose


@torch.no_grad()
def infer(env, ds, args, truth=None):
    y, mask, index = args
    out, r, code = pose.run(env[0], y, mask, index, 'hybrid')
    assert code in (0, 1, 8)
    logits = pose.classify(env, ds, out)
    trial = pose.extension(y, r, 2) if code == 8 else None
    final, prediction = r, logits
    if trial is not None:
        out[:, 2] = out[:, 2] @ (r.T @ trial)
        final, prediction = trial, pose.classify(env, ds, out)
    a, b = (m.double().numpy() for m in (r, final))
    assert degrees(b) <= 30.001
    row = dict(route=code, extended=int(trial is not None), angle=degrees(a), applied=degrees(b),
               hybrid=logits.argmax(), gate20=prediction.argmax())
    if truth is not None:
        row.update(initial=degrees(truth), before=degrees(truth@a), after=degrees(truth@b))
    return row, np.stack([logits, prediction])


def turn_inputs(base, native, key):
    clean, m, idx = base
    y, mask, index = native
    assert torch.equal(m, mask) and torch.equal(idx, index)
    truth, _ = paired_rotation(clean[0].double().numpy(), y[0].double().numpy())
    yield 'native', native, truth
    axis = np.random.default_rng([20261230, key]).normal(size=3)
    axis /= np.linalg.norm(axis)
    for name, angle in [('matched', degrees(truth)), ('small', 10.), ('large', 45.)]:
        r = Rotation.from_rotvec(axis*np.deg2rad(angle)).as_matrix()
        assert abs(degrees(r) - angle) < 1.e-6
        yield name, (clean @ clean.new_tensor(r), m, idx), r


def measure(job, dest):
    assert __debug__ and job in ('filter', 'axes')
    torch.set_num_threads(2)
    torch.manual_seed(20261226)
    env = x.load(BASE/'unpacked', 'cpu')
    run = RUNS['direction']
    receipt = json.loads((ROOT/(run+'.json')).read_bytes())
    assert receipt['status']=='complete' and receipt['inputs']==x.INPUT
    for ds in ('modelnet', 'scan'):
        logits, rows, equal = [], [], 0
        with panel(ds) as data:
            take = np.flatnonzero(np.isin(data['ids'], CHECK[ds]['half_missing']))
            assert len(take) == (40 if ds == 'modelnet' else 15)
            clean = data['original']
            for kind in (KINDS if job=='filter' else ['rotation']):
                f = PREP/run/ds/(kind+'.npz')
                assert sha(f) == receipt['domains'][ds]['blocks'][kind]
                raw = data[kind]
                with np.load(f, allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['ids'], data['ids'][take])
                    np.testing.assert_array_equal(z['labels'], data['labels'][take])
                    for pos, i in enumerate(take):
                        uid, key = int(z['ids'][pos]), int(z['keys'][pos])
                        assert key == uid + KINDS.index(kind)*STRIDE[ds]
                        keep = spatial(raw[i])[0]
                        np.testing.assert_array_equal(keep, z[f'{i}_keep'])
                        def prepare(points):
                            return x.read_input(points, 0, kind, key, env[1], 'cpu')
                        if job=='axes':
                            assert keep.all()
                            cases = turn_inputs(prepare(clean[i]), prepare(raw[i]), key)
                        elif keep.all():
                            assert np.array_equal(raw[i], raw[i][keep])
                            equal += 1
                            continue
                        else:
                            cases = [('plain', prepare(raw[i]), None), ('filtered', prepare(raw[i][keep]), None)]
                        for case, args, truth in cases:
                            now = monotonic()
                            result, scores = infer(env, ds, args, truth)
                            assert np.isfinite(scores).all()
                            if job=='filter' and len(rows)<6:
                                ref, repeated = infer(env, ds, args, truth)
                                assert result == ref and np.array_equal(scores, repeated)
                            rows.append(dict(dataset=ds, kind=kind, uid=uid, key=key, case=case,
                                             label=int(z['labels'][pos]), dropped=int((~keep).sum()), **result))
                            logits.append(scores)
                            print(ds, kind, uid, case, len(rows), round(monotonic()-now, 2), flush=True)
        if job=='filter':
            assert len(rows)==(60 if ds=='modelnet' else 28) and equal+len(rows)//2==len(take)*16
        else:
            assert len(rows)==4*len(take)
        target = dest/(job+'_'+ds)
        with target.with_suffix('.csv').open('x') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        with target.with_suffix('.npy').open('xb') as f:
            np.save(f, np.stack(logits), allow_pickle=False)
        print('DONE', ds, len(rows), equal, flush=True)


if __name__ == '__main__':
    measure(sys.argv[1], Path(sys.argv[2]))
