from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import submit_full as s
from scripts.report_submit_full import recount


def test_full_plan_balanced_and_complete():
    for seed in range(3):
        plan=list(s.schedule(seed,64))
        assert len(plan)==585
        assert len({key for *_,key in plan})==585
        assert sum(len(ids) for _,ids,_,_ in plan)==37020
        assert [order for _,_,order,_ in plan[:4]]==[(seed+i)%4 for i in range(4)]
    assert s.choose([dict(ok=True,batch=16,samples_per_second=8),
                     dict(ok=False,batch=32,samples_per_second=20)])==16
    with pytest.raises(RuntimeError):
        s.choose([dict(ok=False,batch=8)])


def test_batch_readout_rng_and_singleton():
    x=torch.randn(4,20,3)
    def forward(batch):
        return torch.randn(len(batch),40)
    state=torch.random.get_rng_state()
    expected=s.run.read_batch(forward,x,123)
    scores=s.readout(forward,torch.stack([x]*3,dim=1),[234,345,123])
    torch.testing.assert_close(expected,scores[:,-1])
    torch.testing.assert_close(s.run.read(forward,x,123),expected[0])
    assert torch.equal(state,torch.random.get_rng_state())


def test_small_cpu_full_recount_and_tamper(tmp_path,monkeypatch):
    monkeypatch.setitem(s.PLAN,'conditions',['rotation_5','uniform_5'])
    monkeypatch.setitem(s.PLAN,'n',5)
    def fake_trajectory(model,records,arm):
        clouds=torch.stack([row[1][0] for row in records])[:,None].repeat(1,3,1,1)
        rng=[torch.randint(2**31,(501,),generator=torch.Generator().manual_seed(i)).tolist()
             for i,*_ in records]
        return clouds,rng,[dict(pose=np.eye(3)) for _ in records]
    monkeypatch.setattr(s.axis,'trajectory',fake_trajectory)
    monkeypatch.setattr(s.run,'plain_repair',lambda env,row,method,steps:row[1])
    monkeypatch.setattr(s.run,'timed',lambda fn:(fn(),0.012,256.))
    cfg=dict(plan=s.PLAN,seed=0,batch=4,weights=s.PLAN['weights'],run_id='test')
    digest=s.store.seal_json(tmp_path,'config.json',cfg)
    hashes={}
    for cond,ids,order,key in s.schedule(0,4):
        heads={k:lambda x:torch.zeros(len(x),40) for k in s.HEADS}
        records=[(i,torch.ones(1,8,3),torch.ones(1,8),torch.arange(8)[None]) for i in ids]
        payload=s.evaluate(SimpleNamespace(prior=None),heads,records,order)
        expected=dict(ids=ids,seed=0,labels=ids,config=digest,condition=cond,order=order)
        _,hashes[key]=s.store.publish_block(tmp_path,key,expected,lambda:payload,s.validate,producer_boot='test')
    s.store.seal_json(tmp_path,'complete.json',dict(blocks=hashes,config=digest))
    docs,_=recount(lambda k:(tmp_path/k).read_bytes())
    assert b'all15,pointmae,D,CF30,10,2,2,' in docs['summary.csv']
    (tmp_path/key).write_bytes(b'tamper')
    with pytest.raises(ValueError):
        recount(lambda k:(tmp_path/k).read_bytes())
