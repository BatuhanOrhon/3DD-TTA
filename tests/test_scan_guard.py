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
