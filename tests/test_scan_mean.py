import numpy as np
import torch

from knowledge.evidence.scan_mean_20261220 import paths
from knowledge.evidence.scan_mean_20261220.panel import KINDS, N, dev, select


def test_fresh_stratified_panel_has_15_corruptions_and_clean():
    y = np.repeat(np.arange(15), [60,161,89,272,317,119,139,179,218,187,113,84,94,212,65])
    ids, strata, groups = select(y, np.arange(len(y)))
    assert len(set(KINDS)) == 16 and KINDS[0] == 'original'
    assert len(ids) == N and len(set(strata)) == 60 and sum(g['population'] for g in groups)==2309
    assert abs(np.bincount(y[ids])/N-np.bincount(y)/len(y)).max() < 1/N
    assert not set(ids).intersection(np.concatenate(dev.split(y,True)))


class Posterior:
    def __init__(self, mu):
        self.mu = mu

    def mean(self):
        return self.mu

    def sample_given_rho(self, rho):
        return self.mu + rho


class Encoder:
    def encode_global(self,x):
        return Posterior(x+1)

    def global2style(self,z):
        return z*10

    def encode_local(self,x,style):
        return Posterior(x+style)


def test_mean_reconditions_local_and_draws_follow_object():
    x = torch.arange(8,dtype=torch.float32).reshape(4,2)
    ids = [8,29,150,750]
    state = torch.random.get_rng_state()
    z,h = paths.encode(Encoder(),x,ids,None)
    torch.testing.assert_close(z.flatten(1),x+1)
    torch.testing.assert_close(h.flatten(1),x+(x+1)*10)
    samples = [paths.encode(Encoder(),x,ids,i) for i in range(3)]
    assert len(set(z.cpu().numpy().tobytes() for z,h in samples))==3
    for full,one in zip(samples[2],paths.encode(Encoder(),x[2:3],ids[2:3],2)):
        assert torch.equal(full[2],one[0])
    assert torch.equal(state,torch.random.get_rng_state())


def test_pm_only_trajectory_and_single_decode_controls():
    scores=np.zeros((len(paths.VIEWS),1,15))
    scores[paths.VIEWS.index('A0'),0,6]=5
    for t in [20,10]:
        scores[paths.VIEWS.index('mean_'+str(t)),0,4]=5
    pred=paths.p.e.decisions(scores,paths)
    assert pred['A0']==6 and pred['mean']==4 and pred['mean_0']==0
    assert len(set(paths.VIEWS))==26 and len(paths.POSES)==6


def test_bootstrap_preserves_stratum_mass_and_draw_averaging():
    from knowledge.evidence.scan_mean_20261220.analysis import weights, METHODS
    t=np.array([0,0,0,1,1])
    w,boot=weights(dict(strata=[dict(population=10),dict(population=90)]),t,100)
    np.testing.assert_allclose(w,[1/30]*3+[.45,.45])
    np.testing.assert_allclose(boot[:,t==1].sum(1),.9)
    np.testing.assert_allclose(boot.sum(1),1.)
    assert METHODS['D']==('draw0','draw1','draw2') and METHODS['F']==('mean_0',)
    assert METHODS['G']==('mean',) and METHODS['E']==('no_pose_0',)


def test_raw_reports_require_exact_block_dimensions():
    import pytest
    from knowledge.evidence.scan_mean_20261220.study import validate, jobs, N, BLOCK
    assert len(list(jobs()))==N//BLOCK*16
    row=dict(logits=np.zeros((3,len(paths.VIEWS),BLOCK,15),np.float32), xyz_accepted=np.zeros(BLOCK,bool),
             angles=np.zeros((5,BLOCK)),seconds=1.,peak_mib=8.)
    validate(row)
    row['angles'][0,0]=31.
    with pytest.raises(ValueError):
        validate(row)
    row['angles'][:]=0.
    row['logits']=row['logits'][:,:,:-1]
    with pytest.raises(ValueError):
        validate(row)
