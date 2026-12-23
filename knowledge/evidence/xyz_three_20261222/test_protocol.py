"""Offline checks with deliberately conflicting votes and invalid masks."""
import numpy as np
import pytest
from knowledge.evidence.xyz_three_20261222 import protocol as p, compare


def test_decisions():
    a=np.zeros((4,3,len(p.VIEWS),15),np.float32)
    a[:,:,1:3,0]=4
    a[:,:,3:5,1]=40
    a[0,:,0,1]=2
    a[1:,:,0,2]=2
    for i,label in enumerate([2,1,3],1):
        a[i,:,5:,label]=3
    pred,call=p.decisions(a)
    assert pred[:,:,0].tolist()==[[0]*3]*4
    assert pred[:,:,1].tolist()==[[1]*3,[2]*3,[1]*3,[1]*3]
    assert call.tolist()==[[False]*3]+[[True]*3]*3
    # Independent replay using the archived six-arm decision function.
    from knowledge.evidence.paired_final_20261220.protocol import decisions
    prior=np.zeros((4,3,13,15),np.float32)
    prior[:,:,1,:]=a[:,:,0,:]
    prior[:,:,6:,:]=a[:,:,1:,:]
    old,gate=decisions(prior)
    np.testing.assert_array_equal(old[:,:,[3,5]],pred)
    np.testing.assert_array_equal(gate,call)


def test_receipt():
    ids=np.arange(p.BLOCK)
    t=np.isin(ids,p.selection('scan'))
    labels=np.arange(581)%15
    a=np.ones((p.BLOCK,3,8,15),np.float32)
    a[:,:,5:]=0
    pred,call=p.decisions(a)
    b=dict(ids=ids,keys=ids.copy(),timed=t,config='test',labels=labels[ids],kind='original',
           dataset='scan',poses=np.zeros(len(ids),bool),seconds=1,peak=1024,call=call,pred=pred,
           ms=np.ones((t.sum(),3,2)),standalone=pred[t],standalone_calls=call[t],logits=a)
    def check():
        p.validate(b,'scan','original',0,labels,'test')
    check()
    a[1,1,5,1]=1
    with pytest.raises(ValueError):
        check()
    a[1,1,5,1]=0
    b['keys'][0]=42
    with pytest.raises(AssertionError):
        check()


def test_archives():
    rows=list(compare.table())
    assert len(rows)==160
    assert compare.csv_bytes(rows)==(compare.HERE/'comparison.csv').read_bytes()
    all15={(r['dataset'],r['head']):r for r in rows if r['group']=='all15'}
    for ds,counts in [('scan',[23363,19729,24091,24244]),('modelnet',[136103,137059,135283,132180])]:
        group=[all15[ds,h] for h in compare.HEADS]
        assert all(r['n']==15*p.SETS[ds][0] for r in group)
        assert [sum(round(r[m+'_pct']*r['n']/100) for r in group) for m in compare.ARMS]==counts
        for r in compare.read(compare.HERE/(ds+'_summary.csv')):
            if r['group']=='all15':
                value=all15[ds,r['head']][r['method']+'_pct']
                assert round(value*int(r['n'])/100)==int(r['correct'])
    for ds,expected in [('scan',[(4851,3942),(3520,2756),(4939,4014)]),
                        ('modelnet',[(27772,27974),(25260,26566),(28547,28211)])]:
        for h,correct in zip(p.HEADS,expected):
            r=all15[ds,h]
            assert not r['paired_cf']
            assert tuple(round(r[k]*r['n']/100) for k in ('CF30_pct','D_pct'))==correct
    for ds,pair in [('scan',(3278,3173)),('modelnet',(23584,23854))]:
        r=all15[ds,'pointmae']
        assert tuple(round(r[k]*r['n']/100) for k in ('LION_PM_s0_pct','LION_t50_PM_s0_pct'))==pair
    r=all15['modelnet','point2vec']
    assert tuple(round(r[k]*r['n']/100) for k in ('XYZ_N8_s2_pct','D_s2_pct','CF30_s2_pct'))==(27748,28261,28596)


def test_session_totals():
    from knowledge.evidence.xyz_three_20261222.session_totals import rows
    data = list(rows())
    assert compare.csv_bytes(data) == (compare.HERE/'session_totals.csv').read_bytes()
    index = {(r['dataset'], r['scope'], r['group']): r for r in data}
    assert len(index) == len(data) == 496
    for ds, net in [('scan', 728), ('modelnet', -820)]:
        all15 = index[ds, 'all5', 'all15']
        assert all15['XYZ_PM_correct'] - all15['CF30_correct'] == net
        for m in compare.ARMS:
            key = m + '_correct'
            assert all15[key] == sum(index[ds, 'all5', k][key] for k in ('without_background', 'background'))
            assert all15[key] == sum(index[ds, h, 'all15'][key] for h in ('paired2', 'new3'))
            for i, k in enumerate(p.KINDS[2:-1], 2):
                assert index[ds, 'all5', 'through_'+k][key] == sum(index[ds, 'all5', j][key] for j in p.KINDS[1:i+1])
        assert index[ds, 'all5', 'original']['CF30_pct'] is None
        assert index[ds, 'new3', 'original']['D_pct'] is None
        assert index[ds, 'paired2', 'original']['CF30_pct'] is not None


def test_readout_audit():
    data = list(compare.read(compare.HERE / 'readout_audit.csv'))
    audit = {(r['dataset'], r['group'], r['head']): r for r in data}
    assert len(audit) == len(data) == 2 * 17 * 6
    for ds in p.SETS:
        for folder in (compare.HERE.parent / 'paired_final_20261220', compare.HERE):
            for r in compare.read(folder / (ds + '_summary.csv')):
                if r['method'] in ('XYZ_PM', 'XYZ_t0', 'conditional'):
                    row = audit[ds, 'clean' if r['group'] == 'original' else 'all15', r['head']]
                    key = 'terminal' if r['method'] == 'XYZ_t0' else r['method']
                    assert row[key] == r['correct']
                    if key == 'conditional':
                        assert row['calls'] == r['calls']
        for group in ('clean', 'all15', *p.KINDS[1:]):
            total = audit[ds, group, 'all5']
            for k in ('n', 'aligned', 'terminal', 'XYZ_PM', 'conditional', 'XYZ0',
                      'input_XYZ0', 'calls', 'switches', 'fixes', 'losses'):
                assert int(total[k]) == sum(int(audit[ds, group, h][k]) for h in compare.HEADS)
                if group == 'all15':
                    assert int(total[k]) == sum(int(audit[ds, t, 'all5'][k]) for t in p.KINDS[1:])
            assert int(total['fixes']) + int(total['losses']) <= int(total['switches']) <= int(total['calls'])
            assert int(total['conditional']) - int(total['terminal']) == int(total['fixes']) - int(total['losses'])


def test_package(tmp_path,monkeypatch):
    from knowledge.evidence.xyz_three_20261222 import build
    import io,json,zipfile
    monkeypatch.setattr(build,'PREP',tmp_path)
    build.delivery()
    compile(build.launcher(),'launch.py','exec')
    blob,files=build.package()
    assert build.package()==(blob,files)
    cfg=build.freeze(files)
    assert cfg['methods']==('XYZ_PM','conditional')
    assert cfg['heads']==p.HEADS
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        assert z.testzip() is None
        assert set(z.namelist())==files.keys()
        assert all(p.sha(z.read(n))==files[n] for n in files)
        arrays=json.loads(z.read('assets.json'))
        for ds in p.SETS:
            assert len(arrays[ds])==17
            assert len(p.selection(ds))==16
        for name in ('protocol.py','previous.py'):
            assert z.read(name)==(tmp_path/name).read_bytes()


def test_full_report():
    n=p.SETS['scan'][0]
    y=np.arange(n)%15
    pred=np.broadcast_to(y[:,None,None],(n,3,2)).copy()
    pred[::2,:,1]=(pred[::2,:,1]+1)%15
    t=np.isin(np.arange(n),p.selection('scan'))
    b=dict(labels=y,pred=pred,call=np.ones((n,3),bool),timed=t,ms=np.ones((t.sum(),3,2)),
           standalone=pred[t],standalone_calls=np.ones((t.sum(),3),bool))
    rows=p.report([b]*15,'scan',p.KINDS[1:],'fixture')
    assert len(rows)==6
    assert rows[0]['correct']==8715 and rows[1]['losses_pm']==15*291
    assert rows[1]['b1_n']==240 and rows[1]['calls']==8715
    diff=p.contrasts([b]*16,'scan')
    assert len(diff)==6 and diff[3]['group']=='all15'
    assert diff[3]['lo']<diff[3]['pp']<diff[3]['hi']<0
