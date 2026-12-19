import numpy as np
import pytest
import torch

from knowledge.evidence.scan_priors_20261220 import priors as p
from knowledge.evidence.scan_priors_20261220.overlap import fingerprints


def test_same_source_uses_one_alignment_and_sampling_protocol():
    def norm(x):
        x = x-x.mean(1,keepdim=True)
        return x/x.norm(dim=-1,keepdim=True).amax(1,keepdim=True)
    x = torch.tensor([[[0.,0.,1.],[1.,2.,3.],[3.,2.,1.],[1.,2.,4.]]])
    clouds = torch.cat((x,2*x+8))
    y,kept = p.match(clouds,3,norm,lambda unit,n:torch.tensor([[3,2,0]]))
    torch.testing.assert_close(y[0],y[1])
    assert kept==1.0 and y.shape==(2,3,3)
    assert fingerprints(x.numpy())==fingerprints(x.flip(1).numpy())
    with pytest.raises(ValueError,match='indices'):
        p.match(clouds,3,norm,lambda unit,n:torch.tensor([[0,3,4]]))


def test_lion_repeat_needs_the_same_observed_cloud_and_distinct_posterior_draws():
    n=28
    trace = np.full((n,3,6),'1'*64)
    trace[:,1,3]='2'*64
    trace[:,2,3]='3'*64
    m = np.tile([1024,1,1]+3*[1,1,1,0,0],(n,1))
    r = dict(ids=np.arange(n),metrics=m,trace=trace,logits=np.zeros((3,len(p.VIEWS),n,15),np.float32),
             accepted=np.zeros((n,4),bool),seconds=1,peak_mib=100)
    p.validate(r)
    trace[:,1,3]='1'*64
    with pytest.raises(ValueError,match='latent'):
        p.validate(r)
    trace[:,1,3]='2'*64
    trace[0,1,0]='4'*64
    with pytest.raises(ValueError,match='Observations'):
        p.validate(r)


def test_native_views_and_separate_draw_pm():
    n=24
    cfg = p.config('test','sha','vm')
    assert cfg['view_seeds']['lion2_0']==2 and cfg['view_seeds']['vae1']==1
    logits = np.zeros((3,len(p.VIEWS),n,15),np.float32)
    flags = np.zeros((n,4),bool)
    row = dict(logits=logits,accepted=flags)
    ref = dict(logits=np.zeros((3,len(p.a.VIEWS),n,15),np.float32),accepted=flags[:,:2])
    p.compare(row,ref)
    for t in (20,10):
        logits[:,p.VIEWS.index('lion2_'+str(t)),:,7]=10
    scores = p.e.decisions(logits[0],p)
    assert (scores['lion2']==7).all() and (scores['lion1']==0).all()
    assert (scores['lion2_0']==0).all()
    ref['logits'][1,4,1,0]=1
    with pytest.raises(AssertionError):
        p.compare(row,ref)
