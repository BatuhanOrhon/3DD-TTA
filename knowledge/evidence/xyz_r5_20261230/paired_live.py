"""Pair the three signed L4 development archives. Never pool the two CF30 realizations."""
import csv
import json

import numpy as np

from knowledge.evidence.xyz_l4_20261228.tables import tables
from .decisions import ROOT, KINDS, CHECK, STRIDE, csv_text, panel, save, sha, spatial
from .live_report import PREP

RUNS = {'direction': '20261230T094611Z_xyz_direction5',
        'budget': '20261230T102739Z_xyz_budget5',
        'factors': '20261230T110424Z_xyz_factors5'}
ARMS = ('surface', 'incremental', 'hybrid', 'gate20', 'short_merged', 'adaptive_merged',
        'constant_new', 'stratified_new', 'iid_new', 'repeat_new')


def match(ds, receipts):
    blocks = {}
    with panel(ds) as data:
        take = np.flatnonzero(np.isin(data['ids'], CHECK[ds]['half_missing']))
        ids, labels = data['ids'][take], data['labels'][take]
        assert len(ids) == {'modelnet': 40, 'scan': 15}[ds]
        for j, kind in enumerate(KINDS):
            raw = data[kind]
            masks = {f'{i}_keep': spatial(raw[i])[0] for i in take}
            scores = {}
            for rc in receipts:
                path = PREP / rc['rid'] / ds / (kind + '.npz')
                assert sha(path) == rc['domains'][ds]['blocks'][kind]
                with np.load(path, allow_pickle=False) as z:
                    assert z['dataset'] == ds and z['condition'] == kind
                    for key, expected in dict(masks, ids=ids, labels=labels, keys=ids+j*STRIDE[ds]).items():
                        np.testing.assert_array_equal(z[key], expected)
                    scores.update(zip(z['methods'], z['logits'].transpose(1, 0, 2)))
            np.testing.assert_array_equal(scores['off'], scores['fixed60'])
            blocks[kind] = dict(ids=ids, labels=labels, methods=ARMS,
                                logits=np.stack([scores[a] for a in ARMS], axis=1))
    return blocks


def report():
    receipts = []
    for mode, rid in RUNS.items():
        rc = json.loads((ROOT / (rid+'.json')).read_bytes())
        assert rc['mode'] == mode and rc['rid'] == rid and rc['drive'] and rc['status'] == 'complete'
        assert rc['panel'] == 'pilot' and rc['severity'] == 5
        receipts.append(rc)
    for key in ('setup', 'boot', 'inputs', 'remote_commit', 'patch'):
        assert len({rc[key] for rc in receipts}) == 1
    rows = []
    for ds in ('modelnet', 'scan'):
        contrasts = tables('+'.join(RUNS.values()), ds, match(ds, receipts))['paired.csv']
        for row in csv.DictReader(contrasts.splitlines()):
            if row['control'] in ('iid_new', 'repeat_new') and row['group'] in ('all15', 'no_rotation', 'rotation', 'original'):
                rows.append(row)
    assert len(rows) == 2*4*(2*len(ARMS)-3)
    save('paired_cf30.csv', csv_text(rows))


if __name__ == '__main__':
    assert __debug__
    report()
