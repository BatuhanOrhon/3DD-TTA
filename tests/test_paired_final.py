import numpy as np
import pytest
from knowledge.evidence.paired_final_20261220 import a100, protocol as p
from knowledge.evidence.paired_final_20261220.collect import pending


def test_resume_counts_prior_and_new_archives_once():
    rid='run_paired_final'
    previous=f'{rid}_scan_distortion_rbf_inv.zip'
    current=f'{rid}_scan_lidar.zip'
    lines=[f'PRIOR_ARCHIVE {previous} abc',f'ARCHIVE_VERIFIED scan lidar {current} xyz 42']
    log='\n'.join(lines+[lines[0],'2026-12-20T18:40:00Z '+lines[1]])
    _,archives=pending(log,rid)
    assert archives=={('scan','distortion_rbf_inv'):[previous,'abc'],('scan','lidar'):[current,'xyz','42']}
    with pytest.raises(AssertionError):
        pending(log,'other_run')


def test_shorter_drive_log_after_cli_disconnect():
    first='BLOCK_VERIFIED modelnet impulse 0 32 70 0.45 1024 abc'
    second=first.replace(' 0 32 ',' 32 32 ')
    cli=first+'\n'+('2026-12-21T08:05:56Z '+first+'\n')*3
    remote=first+'\n'+second+'\nARCHIVE_VERIFIED modelnet impulse test_modelnet_impulse.zip xyz 42'
    assert len(remote)<len(cli)
    blocks,archives=pending(cli,'test',remote)
    assert sum(blocks.values())==64 and ('modelnet','impulse') in archives


def test_condition_is_terminal_unless_lion_confirms_source():
    a=np.zeros((4,2,len(p.VIEWS),15),np.float32)
    a[:,:,1,1]=1
    a[:3,:,9,2]=1
    a[3,:,9,1]=1
    a[0,:,10:,1]=1
    a[1,:,10:,2]=1
    a[2,:,10:,3]=1
    pred,call=p.decisions(a)
    assert pred[:,0,-1].tolist()==[1,2,2,1]
    assert np.array_equal(pred[:,0],pred[:,1])
    assert call[:,0].tolist()==[True,True,True,False]


def test_a100_dispatch_keeps_order_and_isolates_timed_blocks(monkeypatch):
    import sys
    from types import SimpleNamespace

    calls=[]
    def batch(ids,worker):
        calls.append(worker)
        return dict(ids=ids,labels=ids,keys=ids,timed=np.isin(ids,p.selection('modelnet')),
                    logits=ids,pred=ids,poses=ids,call=ids,peak=len(ids),seconds=1.)
    def serial(env,ds,k,x,y,ix,cfg,guard):
        return batch(ix,'parent')
    def submit(fn,kind,ids):
        assert fn is a100.part
        return SimpleNamespace(result=lambda:batch(ids,'worker'))
    def evaluate():
        timed=p.selection('modelnet')[0]//p.BLOCK*p.BLOCK
        for start in (0,timed,2464):
            ix=np.arange(start,min(start+32,2468))
            calls.clear()
            b=run.model.compute(None,'modelnet','impulse',None,None,ix,'cfg',None)
            assert np.array_equal(b['ids'],ix) and np.array_equal(b['pred'],ix)
            assert calls==(['parent'] if start==timed else ['parent','worker','worker'])
    run=SimpleNamespace(p=p,model=SimpleNamespace(compute=serial),main=evaluate)
    monkeypatch.setitem(sys.modules,'run',run)
    monkeypatch.setattr(a100,'calibrate',lambda *args:[SimpleNamespace(submit=submit)]*2)
    a100.main()
    assert run.model.compute is serial


@pytest.mark.parametrize('ds',p.SETS)
def test_complete_ids_and_timed_subset(ds):
    n,c=p.SETS[ds]
    labels=np.arange(n)%c
    js=[]
    blocks=[]
    for start in range(0,n,p.BLOCK):
        ix=np.arange(start,min(n,start+p.BLOCK))
        t=np.isin(ix,p.selection(ds))
        scores=np.zeros((len(ix),2,len(p.VIEWS),c),np.float32)
        pred,call=p.decisions(scores)
        b=dict(dataset=ds,kind='original',config='abc',ids=ix,labels=labels[ix],keys=ix,timed=t,
               logits=scores,pred=pred,call=call,poses=np.zeros((len(ix),2)),seconds=1,peak=1,
               ms=np.ones((t.sum(),2,6)),standalone=pred[t],standalone_calls=call[t])
        p.validate(b,ds,'original',start,labels,'abc')
        blocks.append(b)
        js.extend(ix[t])
    assert sorted(js)==sorted(p.selection(ds)) and len(set(js))==16
    rows=p.report(blocks,ds,['original'],'test')
    assert len(rows)==12 and all(r['n']==n and r['b1_n']==16 for r in rows)
    b['keys']=ix+1
    with pytest.raises(AssertionError):
        p.validate(b,ds,'original',start,labels,'abc')
