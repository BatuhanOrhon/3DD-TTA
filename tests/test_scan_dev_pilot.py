import csv

import numpy as np
import pytest
import torch

from knowledge.evidence.scan_development_20261219 import pilot as d
from knowledge.evidence.scan_development_20261219.transitions import transitions, seed_check, zero_pairs


def test_changes_only_first_after_proximal():
    x = torch.zeros((1,7,3))
    y = torch.ones_like(x)
    update = d.half_first(x)
    for op,expected in [('denoiser',1.),('local_matching',1.),('proximal',.5),('proximal',1.)]:
        torch.testing.assert_close(update(op,lambda:y),y*expected)


def test_pilot_fixed_control_and_signed_blocks(tmp_path):
    storage = d.g.store
    cfg = dict(run_id='test',data=d.META['archive'],ids=d.IDS.tolist(),heads=d.HEADS,conditions=d.KINDS,
               seeds=d.SEEDS,policy=d.POLICY,cf=d.CF_OPTIONS,retained_displacement=.5,
               views=[d.views(s) for s in d.SEEDS],states=[d.p.AUTHOR_STATES['prior']])
    key = storage.seal_json(tmp_path,'config.json',cfg)
    blocks = {}
    assert len(list(d.schedule()))==66
    for seed,kind,take,name in d.schedule():
        ids = d.IDS[take]
        labels = np.repeat(np.arange(15),4)[take]
        meta = dict(ids=ids,labels=labels,config=key,condition=kind,seed=seed)
        logits = np.zeros((3,len(d.views(seed)),len(ids),15),np.float32)
        for t in (20,10):
            logits[:,d.views(seed).index(f'half_{t}'),np.arange(len(ids)),labels] = 5
        data = dict(accepted=np.zeros((len(ids),2+int(seed==0)),bool),seconds=1.,peak_mib=1.,logits=logits)
        _,blocks[name] = storage.publish_block(tmp_path,name,meta,lambda:data,d.validate)
    storage.seal_json(tmp_path,'complete.json',dict(config=key,blocks=blocks))
    read = lambda k:(tmp_path/k).read_bytes()
    rows = list(csv.DictReader(d.recount(read)['summary.csv'].decode().splitlines()))
    full = [r for r in rows if r['group']=='all10' and r['head']=='curvenet']
    fix, = [r for r in full if r['arm']=='half' and r['reference']=='d' and r['seed']=='mean']
    assert (fix['n'],fix['correct'],fix['fixes'],fix['losses'])==('1800','1800','1680','0')
    zero, = [r for r in full if r['arm']=='zero' and r['reference']=='source']
    assert zero['n']=='600' and zero['seed']=='fixed'
    flow = list(csv.DictReader(transitions(read).decode().splitlines()))
    row, = [r for r in flow if (r['group'],r['head'],r['arm'])==('all10','curvenet','half')]
    assert (row['pm'],row['t0'],row['fixed_vs_t0'],row['lost_vs_t0'])==('1800','120','1680','0')
    seeds = list(csv.DictReader(seed_check(read).decode().splitlines()))
    row, = [r for r in seeds if (r['group'],r['head'])==('all10','curvenet')]
    assert (row['n'],row['source_all_correct'],row['loss_thrice'])==('600','40','0')
    assert float(row['d_terminal_three'])==pytest.approx(1/15)
    assert float(row['effect_pp'])==0
    pairs = list(csv.DictReader(zero_pairs(read).decode().splitlines()))
    row, = [r for r in pairs if (r['group'],r['head'],r['reference'])==('all10','curvenet','half')]
    assert (row['fixed_predictions'],row['comparisons'],row['losses'])==('600','1800','1680')
    (tmp_path/name).write_bytes(b'bad')
    with pytest.raises(ValueError,match='SHA'):
        d.read_panel(read)

def test_repeat_uses_only_preregistered_reserve():
    pilot = d.metadata('pilot')
    repeat = d.metadata('repeat')
    assert len(set(pilot['ids']))==60 and len(set(repeat['ids']))==120
    assert not set(pilot['ids']).intersection(repeat['ids'])
    assert repeat['ids']==pilot['reserve']
    with pytest.raises(ValueError,match='Unknown panel'):
        d.metadata('test')

def test_interaction_subtracts_ordinary_half_step_gain():
    from knowledge.evidence.scan_development_20261219.interaction import compare
    assert len(list(d.schedule([0])))==22
    logits = np.zeros((4,len(d.IDS),15),np.float32)
    logits[1:3,:,3] = 10.
    assert np.all(d.decision(logits,0,True)['joint']==3)
    a = np.ones(len(d.IDS),bool)
    controls = {(k,h,arm,s):a*(arm in ('half','zero')) for arm in ('source','cf30','d','half','zero')
                for h in d.HEADS for s in d.SEEDS for k in d.KINDS}
    joint = {(k,h,'joint',0):a for h in d.HEADS for k in d.KINDS}
    data = compare(dict(run_id='test'),controls,joint)
    rows = list(csv.DictReader(data['summary.csv'].decode().splitlines()))
    assert len(rows)==72
    assert all(float(r['pp'])==-100 for r in rows if r['contrast']=='interaction')
    assert all(float(r['pp'])==0 for r in rows if r['contrast']=='vs_zero')

def test_deformation_manifest_excludes_the_other_panels():
    panel = d.metadata('deformation')
    assert len(panel['reserve'])==180 and len(panel['ids'])==60
    assert len(panel['conditions'])==4
