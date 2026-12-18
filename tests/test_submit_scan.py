import numpy as np
import pytest
import torch

from scripts import submit_scan as s
from scripts.report_submit_scan import recount
from scripts.publication_protocol import ids_for


def test_scan_frame_and_split():
    x=torch.randn((2,1024,3))
    torch.testing.assert_close(s.frame(4*x+2),s.frame(x))
    torch.testing.assert_close(s.frame(x).norm(dim=-1).max(1).values,torch.ones(2))
    with pytest.raises(ValueError):
        s.frame(torch.zeros_like(x))
    assert len(set(s.PLAN['ids']))==64
    assert not set(s.PLAN['ids']) & set(ids_for('scan'))
    assert len(list(s.schedule()))==384


def test_readback_requires_same_raw_input_and_two_manifests(tmp_path,monkeypatch):
    monkeypatch.setitem(s.PLAN,'conditions',['original','rotation','uniform'])
    monkeypatch.setitem(s.PLAN,'seeds',[0])
    monkeypatch.setitem(s.PLAN,'ids',list(range(8)))
    config=s.store.seal_json(tmp_path,'config.json',dict(plan=s.PLAN,run_id='smoke'))
    check={}
    for mode in ('xyz','score'):
        receipts={}
        for c,seed,ids,key in s.schedule():
            info=dict(condition=c,seed=seed,ids=ids,raw_sha='input',rng=ids,labels=ids,config=config)
            item=dict(ms=np.ones((8,2)),peak_mib=np.ones((8,2)))
            if mode=='xyz':
                item['views']=np.zeros((8,4,4,3))
            else:
                bad=dict(info,raw_sha='bad')
                with pytest.raises(ValueError,match='identity'):
                    s.read_xyz(tmp_path,key,bad)
                _,info['xyz_sha']=s.read_xyz(tmp_path,key,info)
                item.update(angle=np.zeros(8),logits=np.zeros((8,12,15)),state_sha=np.full((8,5),'a'*64),
                            source_ms=np.ones((8,5)))
            name=mode+'_'+key
            _,receipts[name]=s.store.publish_block(tmp_path,name,dict(info,phase=mode),
                                                 lambda:item,s.validate,producer_boot='sample')
        s.store.seal_json(tmp_path,mode+'_complete.json',dict(config=config,blocks=receipts))
    docs,_=recount(lambda key:(tmp_path/key).read_bytes())
    assert b'all15,LION,CF30,16,2,2,' in docs['summary.csv']
