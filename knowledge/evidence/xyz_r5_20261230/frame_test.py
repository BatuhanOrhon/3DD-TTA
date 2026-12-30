"""Hold the patches and physical proposals fixed, change only the coordinate basis."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

from .decisions import (KINDS, ROOT, POSE, block, csv_text, normal_patches, panel, readers,
                        save, select, sha, spatial, x)
from .extend import degrees, propose
from .live_report import PREP
from .paired_live import RUNS


def decisions(normals, weights, pair, key):
    def change(s):
        return select(normals@s, weights, s.T@pair@s)
    accepted = select(normals, weights, pair)
    assert change(np.eye(3)) == change(np.eye(3)[:, [1, 2, 0]]) == accepted
    frames = Rotation.random(8, random_state=np.random.default_rng([20261231, int(key)])).as_matrix()
    return accepted, sum(change(s) != accepted for s in frames)


def audit():
    assert __debug__
    reader = readers()[0]
    rid = RUNS['direction']
    rc = json.loads((ROOT/(rid+'.json')).read_bytes())
    assert rc['rid'] == rid and rc['status'] == 'complete'
    rows = []
    for ds in ('modelnet', 'scan'):
        with panel(ds) as data:
            for kind in KINDS[1:]:
                file = PREP/rid/ds/(kind+'.npz')
                assert sha(file) == rc['domains'][ds]['blocks'][kind]
                raw = data[kind]
                with block(POSE, ds, kind) as src, np.load(file, allow_pickle=False) as z:
                    for field in ('ids','keys','labels'):
                        np.testing.assert_array_equal(src[field], z[field])
                    col = list(z['methods']).index
                    counts, rotations, chain = z['counts'], z['matrices'], src['incremental']
                    for j,(uid,key) in enumerate(zip(z['ids'], z['keys'])):
                        i, = np.flatnonzero(data['ids'] == uid)
                        mask = spatial(raw[i])[0]
                        assert np.array_equal(mask, z[f'{i}_keep']) and np.array_equal(mask, src[f'{i}_keep'])
                        y = x.read_input(raw[i][mask], 0, kind, int(key), reader, 'cpu')[0][0].numpy()
                        normals, weights = normal_patches(y)
                        r = np.linalg.matrix_power(chain[j,0].astype(float), 8)
                        use, flips = decisions(normals, weights, np.stack([np.eye(3), r]), key)
                        assert use == int(counts[j,col('hybrid')]==8)
                        row = dict(dataset=ds,kind=kind,key=key,r5=use,first_flips=flips,
                                   angle='',capped='',extended='',final_flips='')
                        if use:
                            end = rotations[j,col('hybrid')].astype(float)
                            trial = propose(y, dict(incremental=end,surface=np.eye(3)), True)['scale2'][0]
                            extend, flips = decisions(normals, weights, np.stack([end, trial]), key)
                            assert extend == int(counts[j,col('gate20')]==9)
                            row.update(angle=degrees(end), capped=int(degrees(end)>15), extended=extend, final_flips=flips)
                        rows.append(row)
                print(ds, kind, len(rows), flush=True)
    assert len(rows)==825 and sum(r['r5'] for r in rows)==80
    save('frame_test.csv', csv_text(rows))


if __name__ == '__main__':
    audit()
