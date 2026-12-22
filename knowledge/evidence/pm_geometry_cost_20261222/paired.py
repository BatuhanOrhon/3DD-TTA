"""Recount frozen paired archives. Published scores are descriptive, never paired."""
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from knowledge.evidence.paired_final_20261220 import verify as v
from scripts.publication_protocol import probabilities

p = v.p
RUN = '20261220T182000Z_paired_final'
METHODS = (*p.METHODS, 'D_t0', 'frame+D0', 'raw+D0', 'D10+D0', 'frame+XYZ0', 'XYZ10+XYZ0')


def blocks(root, ds, row, labels):
    k = row['kind']
    directory = 'modelnet40_c' if ds == 'modelnet' else 'scanobjectnn_c'
    file = root / directory / v.HERE.name / f'{RUN}_{ds}_{k}.zip'
    payload = file.read_bytes()
    assert p.sha(payload) == row['archive_sha256']
    with ZipFile(io.BytesIO(payload)) as z:
        v.check(z, 96_000_000)
        index = json.loads(z.read('index.json'))
        assert (index['run'], index['dataset'], index['kind']) == (RUN, ds, k)
        assert index['config'] == p.sha(p.dump(json.loads(z.read('config.json'))))
        return [v.unpack(z.read('blocks/'+name), ds, k, int(name[:-4]), labels,
                         index['config'], digest) for name, digest in sorted(index['blocks'].items())]


def replay(root, ds, rows, scores, times, groups):
    n = p.SETS[ds][0]
    y = (root/'preparation'/v.HERE.name/(ds+'_labels.npy')).read_bytes()
    assert p.sha(y) == json.loads((v.HERE/'assets.json').read_text())[ds]['label.npy']['sha256']
    labels = np.load(io.BytesIO(y), allow_pickle=False).reshape(-1)
    assert len(rows) == 15 and {r['kind'] for r in rows} == set(p.KINDS[1:])
    all_ok, by_device = [], {}
    for row in rows:
        pack = blocks(root, ds, row, labels)
        np.testing.assert_array_equal(np.concatenate([b['ids'] for b in pack]), np.arange(n))
        a = np.concatenate([b['logits'] for b in pack])
        pred = np.concatenate([b['pred'] for b in pack])
        raw, frame, _, twenty, ten, zero = probabilities(a[:,:,:6]).transpose(2,0,1,3)
        np.testing.assert_array_equal((twenty+ten+zero).argmax(-1), pred[:,:,2])
        zten, zzero = probabilities(a[:,:,7:9]).transpose(2,0,1,3)
        extra = [zero, frame+zero, raw+zero, ten+zero, frame+zzero, zten+zzero]
        pred = np.concatenate([pred, np.stack([x.argmax(-1) for x in extra], -1)], -1)
        ok = pred == labels[:,None,None]
        all_ok.append(ok)
        for h, head in enumerate(p.HEADS):
            groups.writerow([ds, row['kind'], head, n, *ok[:,h].sum(0)])
        for b in pack:
            if len(b['ms']):
                by_device.setdefault(str(b['attempt']), []).append(b['ms'])
    all_ok = np.stack(all_ok)
    weights = np.random.default_rng(20261222).multinomial(n, np.full(n,1/n), 10000).astype(float)/n
    for h, head in enumerate(p.HEADS):
        for ref, subset in [('D', METHODS[:10]), ('D10+D0', ('frame+D0',)),
                            ('XYZ_PM', ('frame+XYZ0',)), ('XYZ10+XYZ0', ('frame+XYZ0',))]:
            for name in subset:
                hit = all_ok[:,:,h,METHODS.index(name)]
                delta = all_ok[:,:,h,METHODS.index(ref)].astype(float) - hit
                lo,hi = np.quantile(weights @ (100*delta.mean(0)), [.025,.975])
                scores.writerow([ds, head, name, hit.size, hit.sum(), f'{100*hit.mean():.5f}', ref,
                                 (delta>0).sum(), (delta<0).sum(), f'{100*delta.mean():.5f}',
                                 f'{lo:.5f}', f'{hi:.5f}'])
        assert sum(len(np.concatenate(ts)) for ts in by_device.values()) == 15*p.TIMED
        for attempt, arrays in sorted(by_device.items()):
            for j, method in enumerate(p.METHODS):
                ms = np.concatenate(arrays)[:,h,j]
                times.writerow([ds, head, method, attempt, ms.size, f'{ms.mean():.5f}',
                                f'{np.percentile(ms,95):.5f}', f'{1000/ms.mean():.5f}'])


if __name__ == '__main__':
    root, folder = map(Path, sys.argv[1:])
    with (HERE/'inputs.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (folder/'full.csv').open('w') as s, (folder/'timing.csv').open('w') as t, (folder/'correct.csv').open('w') as g:
        scores, times, groups = [csv.writer(f, lineterminator='\n') for f in (s,t,g)]
        scores.writerow('dataset,head,method,n,correct,accuracy_pct,ref,ref_fixes,ref_losses,ref_minus_method_pp,lo,hi'.split(','))
        times.writerow('dataset,head,method,attempt,n,mean_ms,p95_ms,items_s'.split(','))
        groups.writerow(['dataset','kind','head','n',*METHODS])
        for ds in p.SETS:
            replay(root,ds,[r for r in rows if r['dataset']==ds],scores,times,groups)
