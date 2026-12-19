import csv

import numpy as np
import pytest

from knowledge.evidence.scan_steps_20261219 import probe as p


@pytest.mark.parametrize('kinds,total,fixes', [(p.KINDS, 128, 16), (p.EXTRA, 320, 40)])
def test_noise_effect_and_paired_corruptions(tmp_path, kinds, total, fixes):
    assert len((*p.KINDS, *p.EXTRA)) == 15 and set(p.KINDS + p.EXTRA) == set(p.g.CONDITIONS[1:])
    cfg = dict(run_id='probe', input='input', seed=p.SEED, policy='paired', cf='a', t50='b', ids=p.IDS.tolist(), views=p.VIEWS, heads=p.HEADS,
               tags=p.TAGS, conditions=kinds, states=[p.AUTHOR_STATES['prior']], bootstrap_seed=p.g.DRAWS)
    store = p.g.store
    key = store.seal_json(tmp_path, 'config.json', cfg)
    hashes = {}
    for kind in kinds:
        x = np.zeros((2, 2, len(p.VIEWS), len(p.IDS), 15), np.float32)
        for t in (20, 10):
            x[:, :, p.VIEWS.index(f'no_pose_{t}'), :4, 1] = 8
        if kind == 'background':
            x.fill(0)
        meta = dict(condition=kind, config=key, ids=p.IDS, labels=np.zeros(len(p.IDS), int))
        data = dict(logits=x, accepted=np.zeros(len(p.IDS), bool), peak_mib=2., seconds=3., max_abs_delta=0.)
        name = kind+'.npz'
        _, hashes[name] = store.publish_block(tmp_path, name, meta, lambda: data, p.validate)
    store.seal_json(tmp_path, 'complete.json', dict(config=key, blocks=hashes))
    read = lambda k: (tmp_path/k).read_bytes()
    files = p.recount(read)
    rows = list(csv.DictReader(files['summary.csv'].decode().splitlines()))
    diffs = [r for r in rows if r['arm']=='zero_noise' and r['reference']=='no_pose']
    assert len(diffs) == 4
    for r in diffs:
        assert (r['n'], r['fixes'], r['losses'], float(r['pp'])) == (str(total), str(fixes), '0', 12.5)
    with pytest.raises(ValueError, match='Overlapping'):
        p.combine(read, read)
    (tmp_path/name).write_bytes(b'bad')
    with pytest.raises(ValueError, match='SHA'):
        p.recount(read)

def test_zero_start_keeps_source_and_archived_predictions_separate():
    scores = np.zeros((len(p.ZERO_VIEWS), len(p.IDS), 15), np.float32)
    scores[len(p.ZERO_BASE):len(p.ZERO_BASE)+2, :, 1] = 8
    scores[-3:, :, 2] = 10
    votes = p.votes(scores)
    assert (votes['zero_d'] == 1).all() and (votes['archived'] == 2).all()
    assert (votes['zero_off'] == votes['source']).all() and 'd' not in votes

def test_reject_different_incorrect_control_classes(monkeypatch):
    def panel(conditions, *, classes):
        assert classes
        cfg = dict.fromkeys(('input','policy','states','cf','t50','seed','ids','heads','tags','views','bootstrap_seed'))
        cfg.update(conditions=list(conditions), run_id='test')
        labels = np.zeros(len(p.IDS), int)
        # Both predict an incorrect class, so a correctness-only check would pass.
        pred = {arm:labels+1 for arm in ('source','cf30','archived','d','zero_noise')}
        pred['zero_off'] = labels+2
        return cfg, {(c,'curvenet','author'):pred for c in conditions}, labels

    monkeypatch.setattr(p, 'read_panel', panel)
    with pytest.raises(ValueError, match='Mismatched prior decisions'):
        p.combine(p.KINDS, p.EXTRA, p.ALL)
