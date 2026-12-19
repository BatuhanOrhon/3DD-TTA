import csv

import numpy as np
import pytest

from scripts import scan_gsd_readouts as g


@pytest.mark.parametrize("head", g.HEADS)
def test_paired_readouts(tmp_path, monkeypatch, head):
    assert len(list(g.schedule())) == 304 and len(list(g.schedule())[-1][1]) == 5
    monkeypatch.setattr(g.report, "N", 3)
    monkeypatch.setattr(g, "N", 3)
    monkeypatch.setattr(g, "CONDITIONS", ("original", "uniform", "lidar"))
    cfg = dict(classifiers=g.classifiers(head), head=head, run_id='check', batch=g.B,
               cf=g.report.CF_ARCHIVE_SHA, t50=g.T50_SHA, seed=1, geometry_seed=0,
               data=g.scan.ASSETS['input_sha256'], bootstrap_seed=g.DRAWS)
    key = g.store.seal_json(tmp_path, 'config.json', cfg)
    blocks = {}
    for cond, ids, name in g.schedule():
        logits = np.zeros((len(g.classifiers(head)), len(g.fields(head, cond)), 3, 15), np.float32)
        if cond != 'original':
            logits[:, -3:-1, 0, 1] = 10
            logits[:, -4, 1:, 1] = 10
        meta = dict(config=key, head=head, condition=cond, ids=ids, labels=np.zeros(3, int))
        payload = dict(logits=logits, seconds=1., peak_mib=100.)
        _, blocks[name] = g.store.publish_block(tmp_path, name, meta, lambda: payload, g.validate)
        g.store.publish_block(tmp_path, name, meta, lambda: pytest.fail('recomputed'), g.validate)
    g.store.seal_json(tmp_path, 'complete.json', dict(config=key, blocks=blocks))
    read = lambda k: (tmp_path / k).read_bytes()
    doc = g.recount(read)['summary.csv']
    row, = [r for r in csv.DictReader(doc.decode().splitlines())
            if r['arm'] == 'author_pm' and r['reference'] == 'author_cf30']
    assert (row['n'], row['correct'], row['fixes'], row['losses']) == ('6', '4', '4', '2')
    (tmp_path / name).write_bytes(b'incomplete')
    with pytest.raises(ValueError, match='SHA'):
        g.recount(read)
