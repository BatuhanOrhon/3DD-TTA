"""Recount the two development panels separately, including label-free decision changes."""
import json
from pathlib import Path

import numpy as np

from knowledge.evidence.scan_mean_20261220 import analysis, verify as base
from knowledge.evidence.scan_preserve_20261220.run import HERE as FOLDER, preserve, protocol

METHODS = {k: analysis.METHODS[k] for k in ('source', 'interp', 'B', 'C', 'E', 'F', 'G', 'XYZ', 'XYZ_terminal')}
METHODS['preserve'] = ('preserve',)
PAIRS = [('XYZ_terminal', 'XYZ'), ('preserve', 'XYZ_terminal'), ('preserve', 'source'),
         ('G', 'XYZ_terminal'), ('G', 'XYZ'), ('G', 'F'), ('G', 'source'),
         ('XYZ_terminal', 'source'), ('XYZ', 'source'), ('B', 'source')]
CAMERAS = ([1353], dict(lidar=[1253, 1290], occlusion=[]))


def changes(result, meta, data):
    _, scores, _, _ = result
    rows = []
    w, boot = analysis.weights(meta, data['strata'])
    for head in base.s.HEADS:
        source, lion, end = (scores[head, k] for k in ('aligned', 'mean', 'xyz_0'))
        vote = preserve(source, lion, end)
        if (head, 'preserve') in scores:
            np.testing.assert_array_equal(vote, scores[head, 'preserve'])
        for group, kinds in analysis.GROUPS.items():
            ix = [base.s.KINDS.index(k) for k in kinds]
            before, after = (pred[ix] == data['labels'] for pred in (end, vote))
            delta = after.mean(0) - before.mean(0)
            lo, hi = np.quantile(100 * (boot @ delta), [.025, .975])
            rows.append(dict(head=head, group=group, changed=int((end[ix] != vote[ix]).sum()),
                             fixes=int((~before & after).sum()), losses=int((before & ~after).sum()),
                             terminal_pct=before.mean(0) @ w * 100, preserve_pct=after.mean(0) @ w * 100,
                             pp=delta @ w * 100, lo=lo, hi=hi))
    return base.s.g.csv_bytes(rows).replace(b'\r\n', b'\n')


def tables(result, meta, data):
    report = analysis.tables(result, meta, data, methods=METHODS, pairs=PAIRS, cameras=CAMERAS)
    report['changes.csv'] = changes(result, meta, data)
    return report


def audit(path, record):
    with protocol():
        return base.audit(path, record, tabulate=tables)


def previous():
    record = json.loads((base.FOLDER/'receipt.json').read_bytes())
    _, report = base.audit(Path(record['local']), record,
                           tabulate=lambda *args: {'previous.csv': changes(*args)})
    return report['previous.csv']


if __name__ == '__main__':
    record = json.loads((FOLDER/'receipt.json').read_bytes())
    new, outputs = audit(Path(record['local']), record)
    outputs['previous.csv'] = previous()
    if new != record or not all((FOLDER/k).read_bytes() == b for k,b in outputs.items()):
        raise ValueError('Published evidence differs')
    print('ARCHIVE_RECOUNT_OK', record['sha256'])
