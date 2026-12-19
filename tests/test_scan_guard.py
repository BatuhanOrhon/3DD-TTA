import numpy as np
import pytest
import torch
from knowledge.evidence.scan_guard_20261220 import guard as a


def test_first_motion_clips_only_long_steps_with_valid_distinct_anchors():
    x = torch.tensor([[[0.,0.,0.],[1.,0.,0.],[3.,0.,0.],[1.,0.,0.],[.25,0.,0.]]])
    mask = torch.tensor([[True,True,True,True,False]])
    idx = torch.tensor([[0,1,2,1,4]])
    r = a.radii(x,mask,idx)
    torch.testing.assert_close(r.flatten(),torch.tensor([1.,1.,2.,1.,.25]))
    delta = torch.tensor([[[0.,3.,4.],[0.,0.,0.],[.1,0.,0.],[0.,3.,4.],[1.,0.,0.]]])
    adjusted = a.limit(x,x+delta,r)
    torch.testing.assert_close(adjusted[0,0],torch.tensor([0.,.6,.8]))
    torch.testing.assert_close(adjusted[:,1:3],(x+delta)[:,1:3],rtol=0,atol=0)
    torch.testing.assert_close(adjusted[0,3]-x[0,3],adjusted[0,0])
    torch.testing.assert_close(adjusted[0,4],torch.tensor([.5,0.,0.]))
    with pytest.raises(ValueError,match='distinct'):
        a.radii(torch.zeros_like(x),mask,idx)
    with pytest.raises(ValueError,match='Too few'):
        a.radii(x,torch.zeros_like(mask),idx)


def test_preserve_old_keys_all_groups_and_tail_sizes():
    jobs = list(a.schedule())
    assert len(jobs)==len({j[-1] for j in jobs})==56
    assert len(a.KINDS['pilot'])==16 and len(a.KINDS['repeat'])==6
    assert sum(len(a.IDS[c][t]) for c,_,t,_ in jobs)==1680
    assert not set(a.IDS['pilot']) & set(a.IDS['repeat'])
    for group,k,take,name in jobs:
        ids = a.IDS[group]
        row = a.identity((group,k,take,name),{group:(np.zeros(len(ids)),{k:ids})})
        if k in a.EXTRA:
            slot = 32+a.v.metadata('completion')['conditions'].index(k)
        else:
            slot = a.v.metadata('pilot')['conditions'].index(k)
        np.testing.assert_array_equal(row['keys'],ids[take]+slot*2309)


def test_three_late_readouts_are_not_terminal_scores():
    logits = np.zeros((len(a.VIEWS),28,15),np.float32)
    for k in ('limit','zero'):
        for t in (20,10,0):
            logits[a.VIEWS.index(k+'_'+str(t)),:,1 if t else 2] = 6
    scores = a.decisions(logits)
    assert np.all(scores['limit']==1) and np.all(scores['limit_0']==2)
    assert np.all(scores['zero']==1) and np.all(scores['zero_0']==2)


def test_reference_frame_shape_preserves_only_relevant_views():
    def frame(x):
        assert x.shape==(40,1024,3)
        return x+2
    original = torch.randn(9,1024,3)
    output = a.frame_like_reference(frame,original)
    torch.testing.assert_close(output,original+2,atol=0,rtol=0)
    with pytest.raises(ValueError,match='normalized views'):
        a.frame_like_reference(frame,original[:8])


def test_effect_counts_distinguish_restored_hits_and_forgone_fixes():
    from knowledge.evidence.scan_guard_20261220.analysis import effects, groups
    x = np.array([[1,1,0,0]],bool)
    z = np.array([[0,1,0,1]],bool)
    l = ~z
    out = effects(x,z,l,np.array([[0,1,2,3],[3,2,1,0]]))
    for k in ('restored','new_losses','extra_fixes','forgone_fixes'):
        assert out[k]==1
    assert out['pp']==out['lo']==out['hi']==0
    g = groups('pilot')
    assert len(g['all15'])==15 and len(g['other11'])==11
    assert not set(g['noise4']) & set(g['other11'])
    assert 'original' not in g['all15']


def test_guard_recount_requires_prior_scores_and_exact_block_ids(tmp_path):
    import csv
    from knowledge.evidence.scan_guard_20261220 import evaluate as e, analysis
    store = a.g.store
    prior = tmp_path/'prior'
    prior.mkdir()
    data = {c:(np.repeat(np.arange(15),len(a.IDS[c])//15),
               {k:np.zeros((len(a.IDS[c]),5,3),np.float32) for k in kinds})
            for c,kinds in a.KINDS.items()}
    cfg = store.seal_json(tmp_path,'config.json',a.config('mock','sha','vm'))
    blocks = {}
    for job in a.schedule():
        c,k,take,name = job
        n = len(a.IDS[c][take])
        meta = dict(a.identity(job,data),config=cfg,producer_boot='vm',seconds=1.,peak_mib=2.)
        logits = np.zeros((3,len(a.VIEWS),n,15),np.float32)
        if c=='pilot' and k=='background' and not take.start:
            logits[:,a.VIEWS.index('limited80'),:2,1] = 1
            logits[:,a.VIEWS.index('limit_20'):,[0,4],1] = 1
        blob = store.scan.npz(**meta,logits=logits,
                              metrics=np.tile([4,2,5,1.,2.,1.],(n,1)),accepted=np.zeros((n,2),bool))
        store.sealed(tmp_path/name,blob)
        blocks[name]=a.g.sha(blob)
        if c=='repeat':
            old = store.scan.npz(**meta,logits=np.zeros((3,len(a.p.views(0)),n,15),np.float32),
                                 reason=np.ones((n,2,4),int))
            store.sealed(prior/name.replace('repeat_'+k,k+'_0'),old)
    store.seal_json(tmp_path,'complete.json',dict(config=cfg,blocks=blocks))
    def count():
        return e.recount(lambda k:(tmp_path/k).read_bytes(),data,lambda k:(prior/k).read_bytes())
    result = count()
    reports = e.reports(result,data)
    assert len(reports['summary.csv'].splitlines())==49
    assert len(reports['per_corruption.csv'].splitlines())==529
    paired = list(csv.DictReader(analysis.paired(result,data)['paired.csv'].decode().splitlines()))
    assert len(paired)==81 and all(float(r['pp'])==0 for r in paired)
    bg = next(r for r in paired if r['group']=='background')
    assert [bg[k] for k in ('limited80_losses','limited80_still_lost','limit_fixes')]==['2','1','1']
    data['pilot'][0][0] = 1
    with pytest.raises(AssertionError):
        count()
    data['pilot'][0][0] = 0
    (prior/'rotation_0_00.npz').write_bytes(b'bad')
    with pytest.raises(ValueError,match='SHA'):
        count()
