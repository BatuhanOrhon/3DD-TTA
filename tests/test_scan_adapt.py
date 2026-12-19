import numpy as np
import pytest
import torch

from knowledge.evidence.scan_adapt_20261220 import local as m


def test_sphericity_is_local_rigid_and_unique_by_source():
    # 16 neighbors on the cube's two concentric shells give equal moments at the center.
    shell = torch.cartesian_prod(*[torch.tensor([-1.,1.])]*3)
    x = torch.cat([torch.zeros(1,3),shell,shell*2])[None]
    valid = torch.ones(1,17,dtype=torch.bool)
    idx = torch.arange(17)[None]
    score = m.weights(x,valid,idx)
    torch.testing.assert_close(score,torch.ones_like(score))
    plane = torch.stack([torch.arange(17),torch.arange(17)%3,torch.zeros(17)],-1)[None]
    assert torch.count_nonzero(m.weights(plane,valid,idx))==0
    extra = torch.cat([x,x[:,2:3],torch.tensor([[[0.,0.,.02]]])],1)
    mask = torch.cat([valid,torch.tensor([[True,False]])],1)
    ids = torch.cat([idx,torch.tensor([[2,17]])],1)
    torch.testing.assert_close(m.weights(extra*2+1,mask,ids)[:,:17],score)
    with pytest.raises(ValueError,match='neighbors'):
        m.weights(x,valid & (idx!=0),idx)


def test_equal_motion_uses_excess_not_point_count():
    x = torch.zeros((1,3,3))
    post = x.clone()
    post[0,:,0] = torch.tensor([1.,3.,7.])
    cap = m.a.limit(x,post,torch.ones(1,3,1))
    w = torch.tensor([[[.7],[1.],[0.]]])
    (local,uniform),stats = m.interventions(x,post,cap,w)
    assert stats[2]==.25 and stats[3]==stats[4]==5.
    torch.testing.assert_close(local[0,:,0],torch.tensor([1.,3.,1.]))
    torch.testing.assert_close(uniform[0,:,0],torch.tensor([1.,1.5,2.5]))
    same,stats = m.interventions(x,post,post,w)
    assert stats[5]==0 and all(torch.equal(r,post) for r in same)
    with pytest.raises(ValueError,match='Invalid'):
        m.interventions(x,post,cap,w*2)


def test_control_block_rejects_unmatched_displacements():
    mtx = np.tile([16,3,32,1,2,1,.5,.1,.4,40,40,.01,1.2,1.3],(24,1))
    row = dict(ids=np.arange(24),metrics=mtx,logits=np.zeros((3,len(m.VIEWS),24,15),np.float32),
               accepted=np.zeros((24,4),bool),seconds=1,peak_mib=100)
    m.validate(row)
    mtx[0,10]+=1
    with pytest.raises(ValueError):
        m.validate(row)


def test_paired_training_schedule_and_exact_parent_checks(tmp_path):
    import io
    from knowledge.evidence.scan_adapt_20261220 import experiment as e
    a = m.a
    store = a.g.store
    prior = tmp_path/'prior'
    prior.mkdir()
    data = {c:(np.repeat(np.arange(15),len(a.IDS[c])//15),
               {k:np.zeros((len(a.IDS[c]),5,3),np.float32) for k in kinds})
            for c,kinds in a.KINDS.items()}
    cfg = store.seal_json(tmp_path,'config.json',m.config('mock','sha','vm'))
    blocks = {}
    for job in a.schedule():
        c,k,take,name = job
        n = len(a.IDS[c][take])
        meta = dict(a.identity(job,data),config=cfg,producer_boot='vm',seconds=1.,peak_mib=2.)
        logits = np.zeros((3,len(m.VIEWS),n,15),np.float32)
        for t in (20,10):
            logits[:,m.VIEWS.index('local_'+str(t)),:,1] = 2
        row = dict(meta,logits=logits,accepted=np.zeros((n,4),bool),
                   metrics=np.tile([16,3,32,1,2,1,.5,.1,.4,40,40,.01,1.2,1.3],(n,1)))
        blob = store.scan.npz(**row)
        store.sealed(tmp_path/name,blob)
        blocks[name]=a.g.sha(blob)
        old = dict(row,producer_boot=e.REF['boot'],logits=logits[:,:len(a.VIEWS)],
                   accepted=row['accepted'][:,:2],metrics=row['metrics'][:,:6])
        store.sealed(prior/name,store.scan.npz(**old))
    store.seal_json(tmp_path,'complete.json',dict(config=cfg,blocks=blocks))
    result = e.recount(lambda k:(tmp_path/k).read_bytes(),data,lambda k:(prior/k).read_bytes())
    assert (result[1]['repeat','rotation','curvenet','local']==1).all()
    assert (result[1]['repeat','rotation','curvenet','local_0']==0).all()
    assert len(e.reports(result,data)['summary.csv'].splitlines())==133
    with np.load(io.BytesIO((prior/name).read_bytes()),allow_pickle=False) as baseline:
        m.compare(row,baseline)
        row['logits'][0,0,0,0]=1.e-7
        with pytest.raises(AssertionError):
            m.compare(row,baseline)
