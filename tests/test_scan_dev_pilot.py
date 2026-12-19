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

def test_deformation_continuation_keeps_seed_identity(monkeypatch):
    assert d.metadata('deformation_more') == d.metadata('deformation')
    monkeypatch.setattr(d, 'PANEL', 'deformation_more')
    monkeypatch.setattr(d, 'SEEDS', (1, 2))
    monkeypatch.setattr(d, 'KINDS', tuple(d.metadata('deformation')['conditions']))
    assert len(list(d.schedule(d.SEEDS))) == 16
    panel = {(k,h,arm,s):np.full(len(d.IDS), s==2) for h in d.HEADS for k in d.KINDS
             for s in d.SEEDS for arm in ('source','cf30','pre80','post80','half80','d','d_0','half','half_0','off')}
    monkeypatch.setattr(d, 'read_panel', lambda read: ({'run_id':'continuation'},panel))
    rows = list(csv.DictReader(d.recount(None)['summary.csv'].decode().splitlines()))
    assert rows and {r['seed'] for r in rows} == {'1','2','mean'}
    for r in rows:
        assert not r['arm'].startswith('zero')
        assert float(r['accuracy']) == {'1':0.,'2':1.,'mean':.5}[r['seed']]

def test_completion_is_matched_but_has_distinct_camera_and_deformation_seeds(monkeypatch):
    info = d.metadata('completion')
    assert info['ids']==d.metadata('pilot')['ids']
    matched = {(s,k):d.draw_slot(s,k) for s in d.SEEDS for k in info['alternate']}
    monkeypatch.setattr(d,'PANEL','completion')
    monkeypatch.setattr(d,'META',info)
    monkeypatch.setattr(d,'KINDS',tuple(info['conditions']))
    assert all(d.draw_slot(s,k)==slot for (s,k),slot in matched.items())
    assert sorted(d.draw_slot(s,k) for s in d.SEEDS for k in d.KINDS[1:6])==list(range(33,48))
    assert len(list(d.schedule()))==48
    for s in d.SEEDS:
        logits=np.zeros((3,len(d.views(s)),2,15),np.float32)
        row=dict(ids=[1,2], labels=np.array([0,1]),seed=s,logits=logits,
                 accepted=np.zeros((2,2 if s else 4),bool),seconds=1.,peak_mib=1.)
        d.validate(row)
        assert ('both' in d.decision(logits[0],s))==(s==0)
    assert d.views(0)[-3:]==('both_20','both_10','both_0')

def test_paired_counts_do_not_multiply_deterministic_predictions():
    from knowledge.evidence.scan_development_20261219.compare import contrasts
    a,b = np.array([True,False]),np.array([False,True])
    scores = {('clean','h',m,s):a for m in ('source','half','d','cf30') for s in (0,1,2)}
    scores['clean','h','zero',0] = b
    draws=np.array([[0,0],[1,1]])
    def pairs():
        return {(r['arm'],r['reference']):r for r in contrasts(scores,['clean'],'h',draws,False)}
    rows=pairs()
    fixed=rows['zero','source']
    assert (fixed['paired'],fixed['fixes'],fixed['losses'],fixed['pp'])==(2,1,1,0)
    assert rows['zero','d']['paired']==6 and rows['zero','d']['objects']==2
    scores['clean','h','source',2]=b
    with pytest.raises(ValueError,match='Source decisions'):
        pairs()

def test_clean_pool_rejects_reused_rows():
    from knowledge.evidence.scan_development_20261219.compare import clean_pool
    panel=({'ids':list(range(120))},{})
    with pytest.raises(ValueError,match='distinct clean'):
        clean_pool([panel,panel])

def test_orientation_matches_pilot_noise_and_reuses_rejections(monkeypatch):
    from scripts import run_publication_tests as pub
    monkeypatch.setattr(d,'POSE',True)
    monkeypatch.setattr(d,'KINDS',tuple(d.metadata('orientation')['conditions']))
    pilot = d.metadata('pilot')['conditions']
    for s in d.SEEDS:
        for kind in d.KINDS:
            assert d.draw_slot(s,kind)==s*len(pilot)+pilot.index(kind)
        assert len(d.views(s))==(10 if s else 19)
    x = torch.zeros(1,128,3)
    valid = torch.ones(x.shape[:2],dtype=torch.bool)
    ids = torch.arange(128)[None]
    calls = []

    def fake(prior,x,mask,eps,output_rotation,**kwargs):
        delta = output_rotation(50,x+1,x)
        calls.append(delta)
        return x[:,None].repeat(1,3,1,1)+len(calls), dict(candidate_indices=[20,10,0])

    def proposal(name,q,obs,mask,idx):
        assert torch.equal(q,x+1) and obs is x
        delta = torch.tensor([[0.8660254,-.5,0],[.5,0.8660254,0],[0,0,1.]]) if name=='gate60' else None
        return delta,None

    monkeypatch.setattr(d.p,'sample',fake)
    monkeypatch.setattr(pub,'propose',proposal)
    monkeypatch.setattr(d.p.OutputPose,'update',lambda *args:None)
    frames,angles = d.orientation_views(None,x,valid,ids,x)
    assert len(calls)==2 and frames[0] is frames[1] and frames[2] is not frames[0]
    np.testing.assert_allclose(angles,[0,0,30],atol=1e-5)

def test_distinct_clean_losses_and_pose_flips():
    from collections import defaultdict
    from knowledge.evidence.scan_development_20261219.compare import clean_stages
    scores = defaultdict(lambda:np.array([True,True,True]))
    for s in range(3):
        scores['original','curvenet','off',s] = np.array([False,True,True])
        scores['original','curvenet','d',s] = np.array([True,False,s!=0])
    rows = csv.DictReader(clean_stages(scores).decode().splitlines())
    row, = [r for r in rows if (r['head'],r['arm'])==('curvenet','d')]
    assert [row[k] for k in ('decisions','losses','ever_lost','always_lost','pose_fixes','pose_losses')]==[
        '9','4','2','1','3','4']

def test_source_control_weights_two_distributions_equally():
    from knowledge.evidence.scan_development_20261219.source_control import predictions
    p = np.array([[[.8,.2]], [[.3,.7]], [[.3,.7]], [[.3,.7]]])
    # One vote per view would choose class 1. A 50/50 source and late average keeps class 0.
    np.testing.assert_array_equal(predictions(np.log(p)),[[0],[1],[0]])
    q = np.array([[[.50,.01,.49]], *[[[.01,.50,.49]]]*3])
    np.testing.assert_array_equal(predictions(np.log(q)),[[0],[1],[2]])

def test_replay_reports_all_missing_inputs_and_rejects_changed_results(tmp_path):
    from knowledge.evidence.scan_development_20261219 import replay
    with pytest.raises(FileNotFoundError) as exc:
        replay.replay(tmp_path)
    assert str(exc.value).count(' <- MyDrive/') == 7
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match='Replay differs'):
        replay.check('matched_effects.csv', b'changed')
