"""Pair the two immutable archives by every row, condition, model and common source."""
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.scan_mean_20261220 import analysis, study as s
from knowledge.evidence.scan_preserve_20261220 import control, latency, verify
from knowledge.evidence.scan_preserve_20261220.run import HERE, preserve, protocol


def csv(rows):
    return s.g.csv_bytes(rows).replace(b'\r\n', b'\n')


def timing(rows, ids):
    m = len(latency.METHODS)
    if len(rows) != m*16*16:
        raise ValueError('Partial latency grid')
    for i, (kind, j, order) in enumerate(latency.order()):
        pred, calls, sources = {}, {}, {}
        for pos, index in enumerate(order):
            r = rows[i*m+pos]
            name = latency.METHODS[index]
            if ((r['kind'], r['row'], r['position'], r['method']) != (kind, ids[j], pos, name)
                    or not 0 < r['ms'] < np.inf or not 0 < r['peak'] < np.inf
                    or not 0 <= r['prediction'] < 15 or type(r['lion']) is not bool):
                raise ValueError('Latency identity or measurement changed')
            pred[name], calls[name] = r['prediction'], r['lion']
            if r['source'] is not None:
                sources[name] = r['source']
        latency.validate_trial(pred, calls, sources)
    summary = []
    for group, kinds in analysis.GROUPS.items():
        for method in latency.METHODS:
            subset = [r for r in rows if r['kind'] in kinds and r['method'] == method]
            x = np.array([r['ms'] for r in subset])
            summary.append(dict(group=group, method=method, n=len(x), mean_ms=x.mean(),
                                median_ms=np.median(x), p95_ms=np.quantile(x, .95),
                                lion_calls=sum(r['lion'] for r in subset),
                                peak_mib=max(r['peak'] for r in subset)/2**20))
    return csv(summary)


def tables(main, result, meta, data):
    cfg, scores, _, poses = main
    cf, extra, _, _ = result
    for key in ('ids', 'data', 'train', 'conditions', 'heads', 'batch', 'states', 'boot'):
        if cf[key] != cfg[key]:
            raise ValueError('Unpaired '+key)
    calls = []
    for h in s.HEADS:
        for view in ('source', 'aligned'):
            np.testing.assert_array_equal(scores[h, view], extra[h, view])
        src, end, lion = (scores[h, k] for k in ('aligned', 'xyz_0', 'mean'))
        need = src != end
        lazy = end.copy()
        lazy[need] = preserve(src[need], lion[need], end[need])
        np.testing.assert_array_equal(lazy, scores[h, 'preserve'])
        for group, kinds in analysis.GROUPS.items():
            part = need[[s.KINDS.index(k) for k in kinds]]
            calls.append(dict(head=h, group=group, n=part.size, lion_calls=int(part.sum()),
                              fraction=part.mean()))
    methods = {key:verify.METHODS[key] for key in ('source','XYZ_terminal','XYZ','G','preserve')}
    methods.update(raw_source=('source',), CF30=('CF30',), CF30_native=('CF30_native',))
    pairs = [(a,b) for a in ['XYZ_terminal','XYZ','G','preserve']
             for b in ['CF30','CF30_native','raw_source']]
    pairs.extend([('CF30','CF30_native'), ('source','raw_source'), ('CF30','source')])
    report = analysis.tables((cfg, {**scores, **extra}, None, poses),
                             meta, data, methods=methods, pairs=pairs, cameras=verify.CAMERAS)
    return {'cf_estimates.csv':report['estimates.csv'], 'cf_paired.csv':report['paired.csv'],
            'lion_calls.csv':csv(calls)}


def repeat_counts(kind, runs, labels):
    before, after = (run['logits'].argmax(-1) for run in runs)
    y = labels[:s.BLOCK]
    for i, head in enumerate(s.HEADS):
        for j, method in enumerate(control.VIEWS):
            a, b = before[i, j], after[i, j]
            yield dict(kind=kind, head=head, method=method, n=len(y),
                       changed=(a != b).sum(), first_correct=(a == y).sum(), second_correct=(b == y).sum(),
                       fixes=((a != y) & (b == y)).sum(), losses=((a == y) & (b != y)).sum())


def timing_sensitivity(rows, ids, scores, labels):
    """Post hoc comparison of timed decisions with archived outputs on the same scans."""
    views = dict(CF30='CF30', CF30_native='CF30_native', XYZ_PM='xyz', XYZ_t0='xyz_0',
                 LION_G='mean', lazy='preserve', full='preserve')
    selection = sorted({r['row'] for r in rows})
    assert len(selection) == 16
    times = {m:np.zeros((16,16)) for m in views}
    changes = {m:np.zeros((2,2),int) for m in views}
    for r in rows:
        m, k, j = r['method'], s.KINDS.index(r['kind']), ids.index(r['row'])
        times[m][k,selection.index(r['row'])] = r['ms']
        before = scores['curvenet',views[m]][k,j]
        after = r['prediction']
        changes[m][int(k > 0)] += [int(before != after), int(after == labels[j])-int(before == labels[j])]
    # Draw object IDs together with all 15 corruptions. Exclude clean inputs from speed ratios.
    weights = np.random.default_rng(20261220).multinomial(16,[1/16]*16,10000)/16
    base = times['CF30_native'][1:]
    result = []
    for m, t in times.items():
        assert (t > 0).all()
        z = t[1:]
        lo,hi = np.quantile((weights @ base.mean(0))/(weights @ z.mean(0)), [.025,.975])
        clean, corrupt = changes[m]
        result.append(dict(method=m, clean_changed=clean[0], clean_net=clean[1],
                           corrupt_changed=corrupt[0], corrupt_net=corrupt[1], faster=(z < base).sum(),
                           speedup=base.mean()/z.mean(), lo=lo, hi=hi))
    return csv(result)


def audit(path, record):
    original = json.loads((HERE/'receipt.json').read_bytes())
    first = Path(original['local'])
    if s.g.report.file_sha(first) != original['sha256']:
        raise ValueError('Original archive changed')

    def paired(result, meta, data):
        with ZipFile(first) as z:
            main = s.recount(z.read, meta, data)
        report = tables(main, result, meta, data)
        with ZipFile(path) as z:
            rows = json.loads(s.g.checked(z.read, 'latency.json'))
            env = json.loads(z.read('environment.txt'))
            hardware, = [v for k, v in env.items() if k.startswith('hardware_')]
            if [p['kind'] for p in hardware['profile']] != ['upsampling','rotation']:
                raise ValueError('Missing native repeat calibration')
            repeats = []
            for profile in hardware['profile']:
                runs = json.loads(s.g.checked(z.read, 'repeat_'+profile['kind']+'.json'))
                for run in runs:
                    run['logits'] = np.asarray(run['logits'], dtype=np.float32)
                    control.validate(run)
                check = json.loads(json.dumps(control.compare_repeats(*runs)))
                if any(profile[k] != v for k, v in check.items()):
                    raise ValueError('Native repeat summary changed')
                repeats.extend(repeat_counts(profile['kind'], runs, data['labels']))
        report['cf_repeats.csv'] = csv(repeats)
        report['latency.csv'] = timing(rows, meta['ids'])
        report['timing_sensitivity.csv'] = timing_sensitivity(rows, meta['ids'], {**main[1], **result[1]}, data['labels'])
        return report

    with protocol():
        return verify.base.audit(path, dict(record, paired_sha=original['sha256']), tabulate=paired,
                                 recount=control.recount, extra=('control.py','latency.py'))


def publish(name):
    return 'cf_'+name if name in ('summary.csv', 'per_corruption.csv') else name


if __name__ == '__main__':
    record = json.loads((HERE/'cf_receipt.json').read_bytes())
    new, outputs = audit(Path(record['local']), record)
    if new != record or not all((HERE/publish(k)).read_bytes() == b for k,b in outputs.items()):
        raise ValueError('CF comparison changed')
    print('CF_CONTROL_VERIFIED', record['sha256'])
