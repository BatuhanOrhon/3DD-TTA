"""Secondary Scan P3 comparisons. Input is the directory of the sealed pilot ZIPs."""
from pathlib import Path
from zipfile import ZipFile
import io
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.report_publication_tests import verify
from scripts.publication_protocol import BASE, SEEDS
from cloudfixer_store import sha


def load(path):
    spec, data, inputs = verify(path)
    if (spec['task'], spec['panel'], spec['confirmation'], spec['conditions']) != ('scan', 'base', False, BASE):
        raise ValueError('Expected Scan pilot only')
    with ZipFile(path) as z:
        blocks = sorted(json.loads(z.read('complete.json'))['blocks'])
        sources = []
        for name in blocks:
            with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as a:
                sources.append(a['source'])
    return spec, data, inputs, np.concatenate(sources)


def compare(folder):
    paths = [folder/(prior+'_base_pilot.zip') for prior in ('modelnet40', 'shapenet')]
    (m, dm, im, xm), (s, ds, ix, xs) = map(load, paths)
    if (m['prior'], s['prior']) != ('modelnet40', 'shapenet') or m['weights']['prior'] == s['weights']['prior']:
        raise ValueError('Prior control failed')
    def controls(spec):
        return {**spec, 'run_id': None, 'prior': None, 'weights': {'point2vec': spec['weights']['point2vec']}}
    if controls(m) != controls(s) or im.keys() != ix.keys() or any(
            not np.array_equal(x, y) for k in im for x, y in zip(im[k], ix[k])):
        raise ValueError('Different treatment controls or unpaired inputs')
    if not np.array_equal(xm.argmax(-1), xs.argmax(-1)):
        raise ValueError('Source predictions changed across priors')
    draws = np.random.default_rng(20261215).integers(len(m['ids']), size=(10000, len(m['ids'])))
    def contrast(a, b):
        delta = a.astype(float) - b
        by_object = 100 * delta.mean((0, 1))
        return dict(n=a.size, correct=int(a.sum()), reference=int(b.sum()),
                    fixes=int((a & ~b).sum()), breaks=int((~a & b).sum()),
                    pp=float(by_object.mean()), by_seed=(100 * delta.mean((0, 2))).tolist(),
                    ci=np.quantile(by_object[draws].mean(1), [.025, .975]).tolist())
    result = {}
    for group, conditions in [('all15', BASE[1:]), ('clean', BASE[:1]), ('rotation', ['rotation_5']),
                              ('other14', [c for c in BASE[1:] if c != 'rotation_5'])]:
        def ok(dataset, method):
            return np.array([[dataset[(c, seed)][method] for seed in SEEDS] for c in conditions])
        pairs = [('D','CF'), ('D','short'), ('D','A'), ('D','t0'), ('tau02','D'), ('tau02','frame'),
                 ('D_mix','D'), ('D_mix','frame'), ('D_mix','CF_mix'), ('tau02_mix','CF_mix'), ('CF','frame')]
        row = {label: {a+'-'+b: contrast(ok(d,a), ok(d,b)) for a,b in pairs}
               for label, d in [('modelnet40',dm), ('shapenet',ds)]}
        row['shape_minus_model'] = {name: contrast(ok(ds,name),ok(dm,name))
                                    for name in ('D','A','CF','short','tau02','D_mix','CF_mix','tau02_mix')}
        result[group] = row
    return dict(sha256=[sha(p.read_bytes()) for p in paths],source_max_abs_logit_delta=float(abs(xm-xs).max()),
                seeds=list(SEEDS),bootstrap_seed=20261215,objects=len(m['ids']),groups=result)


if __name__ == '__main__':
    print(json.dumps(compare(Path(sys.argv[1])), indent=2))
