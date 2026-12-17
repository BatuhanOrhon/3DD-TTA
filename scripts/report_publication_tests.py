"""Recount complete paired panels from the sealed blocks, on Drive or after download."""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudfixer_store import sha, MountStore
from scripts import publication_protocol as p


def checked(read, name):
    data = read(name)
    if sha(data) != read(name+'.sha256').decode().strip():
        raise ValueError('SHA mismatch '+name)
    return data


def recount(read):
    config = checked(read, 'config.json')
    spec = json.loads(config)
    complete = json.loads(checked(read, 'complete.json'))
    ids = p.ids_for(spec['task'], spec['confirmation'])
    conditions = p.PANELS[spec['panel']]
    if (complete['config'] != sha(config) or spec['ids'] != ids.tolist()
            or spec['conditions'] != conditions or spec['seeds'] != list(p.SEEDS)
            or spec['block'] != p.BLOCK or spec['arms'] != p.ARMS[spec['task']]):
        raise ValueError('Panel mismatch')
    run_id = spec['run_id']
    seen, per, data, inputs = set(), [], {}, {}
    truth = {}
    for cond in conditions:
        for seed in p.SEEDS:
            samples = []
            for start in range(0, len(ids), p.BLOCK):
                name = f'{cond}_s{seed}_b{start:03d}.npz'
                raw = checked(read, name)
                if sha(raw) != complete['blocks'][name]:
                    raise ValueError('Wrong block '+name)
                seen.add(name)
                with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                    row = dict(archive)
                p.validate(row)
                if (str(row['config']) != sha(config) or str(row['condition']) != cond
                        or str(row['prior']) != spec['prior'] or str(row['task']) != spec['task']
                        or row['arms'].tolist() != spec['arms'] or row['cf_names'].tolist() != spec['timings'][3:]
                        or int(row['seed']) != seed or not np.array_equal(row['ids'], ids[start:start+p.BLOCK])):
                    raise ValueError('Wrong block identity')
                if cond in p.ROTATIONS:
                    expected = np.stack([p.transform(cond, i) for i in row['ids']])
                    if not np.allclose(row['transform'], expected, rtol=0, atol=1e-7):
                        raise ValueError('Wrong signed rotation '+name)
                for ident, label in zip(row['ids'], row['labels']):
                    if truth.setdefault(int(ident), int(label)) != label:
                        raise ValueError('Label drift')
                samples.append(row)
            def cat(key):
                return np.concatenate([row[key] for row in samples])
            inputs[(cond, seed)] = (cat('input_sha'), cat('labels'), cat('probe_seeds'))
            pred = [p.decisions(row) for row in samples]
            current = {k: np.concatenate([a[k] for a in pred]) == cat('labels') for k in pred[0]}
            applied, reason = cat('applied'), cat('reason')
            for k, ok in current.items():
                line = dict(run_id=run_id, condition=cond, seed=seed, method=k, n=len(ok),
                            correct=int(ok.sum()), accuracy=float(ok.mean()), status='complete',
                            fixes_vs_frame=int((ok & ~current['frame']).sum()),
                            breaks_vs_frame=int((~ok & current['frame']).sum()),
                            accepted='', surface_veto='', mean_motion='', residual_so3='', residual_nn='', p50_ms='', p95_ms='', peak_mib='')
                if k in spec['arms']:
                    i = spec['arms'].index(k)
                    line.update(accepted=int((reason[:, i]=='accepted').sum()),
                                surface_veto=int((reason[:, i]=='surface_veto').sum()),
                                mean_motion=float(applied[:, i].mean()))
                    if cond in p.ROTATIONS:
                        line['residual_nn'] = float(cat('residual_nn')[:, i].mean())
                        line['residual_so3'] = float(p.degrees(cat('transform') @ cat('pose')[:, i]).mean())
                if k in spec['timings']:
                    i = spec['timings'].index(k)
                    line.update(p50_ms=float(np.median(cat('ms')[:, i])),
                                p95_ms=float(np.percentile(cat('ms')[:, i], 95)),
                                peak_mib=float(cat('peak_mib')[:, i].max()))
                per.append(line)
            data[(cond, seed)] = current
    if seen != set(complete['blocks']):
        raise ValueError('Unexpected block inventory')
    return spec, per, data, inputs


def paired(data, spec, other=None):
    conditions = spec['conditions']
    groups = {c: [c] for c in conditions}
    if spec['panel'] == 'base':
        groups.update(all15=conditions[1:], other14=[c for c in conditions[1:] if c!='rotation_5'])
    draws = np.random.default_rng(20261215).integers(len(spec['ids']), size=(10000, len(spec['ids'])))
    result = []
    for name, group in groups.items():
        keys = [(c, s) for c in group for s in p.SEEDS]
        def values(d, method):
            return np.stack([d[k][method] for k in keys])
        names = list(data[keys[0]])
        pairs = [(m, 'frame') for m in names] + [('D', b) for b in names if b not in ('D', 'frame')]
        if other is not None:
            pairs = [('D', 'CF')]
        for a, b in pairs:
            x, y = values(data, a), values(data, b)
            delta = x.astype(float)-y
            if other is not None:
                delta -= values(other, a).astype(float)-values(other, b)
            effect = delta.mean(0)*100
            lo, hi = np.quantile(effect[draws].mean(1), [.025, .975])
            result.append(dict(run_id=spec['run_id'], group=name, method=a, reference=b,
                               n=x.size, correct=int(x.sum()), accuracy=float(x.mean()),
                               fixes=int((x & ~y).sum()), breaks=int((~x & y).sum()),
                               paired_pp=float(effect.mean()), lo=float(lo), hi=float(hi),
                               interaction=other is not None, status='complete'))
    return result


def csv_bytes(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, '.9f') if isinstance(v, float) else v for k, v in row.items()})
    return f.getvalue().encode()


def reports(read):
    spec, per, data, inputs = recount(read)
    return {'per_corruption.csv': csv_bytes(per), 'summary.csv': csv_bytes(paired(data, spec))}, (spec, data, inputs)


def write_reports(folder):
    store = MountStore(folder)
    docs, _ = reports(store.get)
    for name, data in docs.items():
        store.put(name, data)


def verify(path):
    if sha(path.read_bytes()) != path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Archive digest mismatch')
    with ZipFile(path) as z:
        names = z.namelist()
        if (len(names) != len(set(names)) or any(Path(n).name != n or '\\' in n or n=='..' for n in names)
                or sum(m.file_size for m in z.infolist()) > 2**30 or z.testzip() is not None):
            raise ValueError('Unsafe or corrupt archive')
        docs, result = reports(z.read)
        for k, v in docs.items():
            if z.read(k) != v:
                raise ValueError('Independent recount differs from '+k)
        for k in ('notes.md', 'environment.txt', 'command.txt', 'stdout.log'):
            if not z.read(k):
                raise ValueError('Empty '+k)
    return result


if __name__ == '__main__':
    if sys.argv[1] == '--write':
        write_reports(Path(sys.argv[2]))
        sys.exit(0)
    spec, data, inputs = verify(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        baseline, other, ref = verify(Path(sys.argv[2]))
        if (spec['task'] != baseline['task'] or spec['prior'] != 'shapenet'
                or baseline['prior'] != 'modelnet40' or spec['cf'] != baseline['cf']
                or spec['source_sha256'] != baseline['source_sha256']
                or spec['weights']['point2vec'] != baseline['weights']['point2vec']
                or inputs.keys() != ref.keys() or any(not np.array_equal(a, b) for k in inputs
                    for a, b in zip(inputs[k], ref[k]))):
            raise ValueError('Unmatched priors')
        print(csv_bytes(paired(data, spec, other)).decode(), end='')
    else:
        print('VERIFIED', spec['run_id'], len(inputs)*len(spec['ids']))
