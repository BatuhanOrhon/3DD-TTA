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


def test_bootstrap_matches_objects_across_repeated_latents():
    from knowledge.evidence.scan_adapt_20261220 import audit
    src=np.array([[[True,False]]])
    ref=src.copy()
    q=np.array([[[True,True]],[[False,False]],[[True,False]]])
    resamples=np.array([[0,1]]*10)
    r=audit.effects(src,ref,q,resamples)
    assert r['draws']==3 and r['n']==2 and r['lo']==r['hi']==r['pp']==0
    assert r['new_losses']==r['extra_fixes']==1/3
    assert [r[f'draw{i}_pp'] for i in range(3)]==[50,-50,0]


def test_tables_include_both_protocols_and_different_condition_groups():
    from knowledge.evidence.scan_adapt_20261220 import audit, local
    import csv
    for exp in (local,p):
        cfg=exp.config('trial','sha','vm')
        s,m,f,d={},{},{},{}
        for c,names in p.a.KINDS.items():
            n=len(p.a.IDS[c])
            d[c]=(np.zeros(n,int),None)
            for k in names:
                m[c,k]=np.ones((n,len(exp.METRICS)))
                f[c,k]=np.zeros((n,4),bool)
                for h in p.a.v.HEADS:
                    for arm in (*exp.VIEWS,*exp.ARMS):
                        s[c,k,h,arm]=np.zeros(n,int)
        r=audit.tables((cfg,s,m,f,None),d,exp)
        rows=list(csv.DictReader(r['paired.csv'].decode().splitlines()))
        assert len(rows)==84*len(audit.comparisons(exp))
        assert all(float(v['pp'])==0 for v in rows)
        assert {int(v['n']) for v in rows if v['group']=='other14'}=={840}


def test_completion_checks_control_but_counts_only_missing_rows(tmp_path):
    import csv
    from knowledge.evidence.scan_adapt_20261220 import audit
    from knowledge.evidence.scan_shared_20261220 import shared
    a, e, store = p.a, p.e, p.a.g.store
    plan = shared.config('mock','sha','vm')
    jobs = list(e.jobs(plan))
    assert len(jobs)==21 and jobs[0][-1]==shared.CONTROL
    assert len({j[-1] for j in jobs})==21
    assert len(shared.groups()['all10'])==10 and len(shared.groups()['other6'])==6
    y = np.repeat(np.arange(15),8)
    data = {'repeat':(y,{k:np.zeros((120,3,3),np.float32) for k in shared.COMMON})}
    cfg = store.seal_json(tmp_path,'config.json',plan)
    blocks = {}
    parent = tmp_path/'parent'
    parent.mkdir()
    for job in jobs:
        c,k,take,name = job
        n = len(y[take])
        trace = np.tile(np.array(['1'*64,'2'*64,'3'*64])[None,:,None],(n,1,6))
        trace[:,:,0]='0'*64
        row = dict(a.identity(job,data),config=cfg,producer_boot='vm',seconds=1.,peak_mib=2.,
                   logits=np.zeros((3,len(p.VIEWS),n,15),np.float32),accepted=np.zeros((n,4),bool),
                   metrics=np.tile([1024,1,1]+3*[1,1,1,0,0],(n,1)),trace=trace)
        blob = store.scan.npz(**row)
        store.sealed(tmp_path/name,blob)
        blocks[name] = a.g.sha(blob)
        if name==shared.CONTROL:
            store.sealed(parent/name,store.scan.npz(**dict(row,producer_boot=e.REF['boot'])))
    store.seal_json(tmp_path,'complete.json',dict(config=cfg,blocks=blocks))
    def recount():
        return e.recount(lambda k:(tmp_path/k).read_bytes(),data,lambda k:(parent/k).read_bytes(),shared)
    result = recount()
    assert set(result[2])=={('repeat',k) for k in shared.EXTRA}
    report = e.reports(result,data,shared)
    rows = list(csv.DictReader(report['summary.csv'].decode().splitlines()))
    assert len(rows)==84 and {int(r['total_examples']) for r in rows}=={600}
    (parent/shared.CONTROL).unlink()
    with pytest.raises(FileNotFoundError):
        recount()
    group = audit.tables(result,data,shared)
    paired = list(csv.DictReader(group['paired.csv'].decode().splitlines()))
    assert {r['cohort'] for r in paired}=={'repeat'} and len(paired)==144
    assert {r['n'] for r in paired if r['group']=='extra5'}=={'600'}


def test_voxel_mean_matches_cell_order_and_restores_torch_state():
    from knowledge.evidence.scan_voxel_20261220 import voxel as v
    before = torch.are_deterministic_algorithms_enabled()
    features = torch.tensor([[[1.,3.,-2.],[2.,4.,5.]]])
    coords = torch.tensor([[[0,0,1],[1,1,0],[0,0,1]]],dtype=torch.int32)
    expected = torch.zeros(1,2,2,2,2)
    expected[0,:,0,1,0] = torch.tensor([2.,3.])
    expected[0,:,1,0,1] = torch.tensor([-2.,5.])
    torch.testing.assert_close(v.ordered(features,coords,2),expected)
    assert torch.are_deterministic_algorithms_enabled()==before


def test_voxel_repetitions_retain_exact_controls_and_expose_changes():
    from knowledge.evidence.scan_adapt_20261220 import audit
    from knowledge.evidence.scan_scd_20261220.processes import differences
    from knowledge.evidence.scan_voxel_20261220 import voxel as v
    plan = v.config('mock','sha','vm')
    assert [job[-1] for job in p.e.jobs(plan)]==['repeat_rotation_00.npz']
    trace = np.tile(np.array(['1'*64,'2'*64,'3'*64])[None,None,:,None],(32,4,1,8))
    trace[:,:,:,0] = '0'*64
    row = dict(ids=np.arange(32),labels=np.zeros(32,int),keys=np.arange(32),raw_sha='x',
               trace=trace,seconds=1.,peak_mib=2.,logits=np.zeros((3,len(v.VIEWS),32,15),np.float32),
               accepted=np.zeros((32,16),bool),metrics=np.tile([1024,1,1]+3*[1,1,1,0,0]+[1,1,0,1],(32,4)))
    row['logits'][0,v.VIEWS.index('nativeB_lion0_10'),0,1]=3.
    v.validate(row)
    info,changes = audit.repeated(v.part(row,0),v.part(row,1))
    assert not info['exact_logits']
    assert sum(r['changed'] for r in changes if r['arm']=='lion0')==1
    assert differences((row,2),(row,3))['exact']
    assert differences((row,0),(row,1))['pm_changes']['curvenet']==1
    assert len(p.e.reports((plan,{('repeat','rotation',h,a):np.zeros(32,int)
                                   for h in p.a.v.HEADS for a in (*v.VIEWS,*v.ARMS)},
                                {},{},{('repeat','rotation'):[(1,2)]}),
                          {'repeat':(np.zeros(120,int),{})},v)['summary.csv'].splitlines())==328
    trace[0,1,0,6]='f'*64
    with pytest.raises(AssertionError):
        v.validate(row)


def test_scd_probe_is_scoped_to_lion_and_keeps_voxel_ordered(monkeypatch):
    import sys
    from types import SimpleNamespace
    import third_party
    import lion_surface_pm as surface
    from knowledge.evidence.scan_scd_20261220 import scd
    from knowledge.evidence.scan_voxel_20261220 import voxel as v
    ops = SimpleNamespace(avg_voxelize=None)
    lib = SimpleNamespace(functional=ops)
    monkeypatch.setattr(third_party,'pvcnn',lib,raising=False)
    monkeypatch.setitem(sys.modules,'third_party.pvcnn',lib)
    monkeypatch.setitem(sys.modules,'third_party.pvcnn.functional',ops)
    def correction(x,*,tau):
        return x+tau*torch.are_deterministic_algorithms_enabled()
    monkeypatch.setattr(surface,'correct',correction)
    vae = SimpleNamespace(encode=lambda x:x)
    def item(assets):
        assert ops.avg_voxelize is v.ordered
        for _ in range(3):
            vae.encode(None)
        for _ in range(24):
            value = surface.correct(torch.zeros(1),tau=1)
        return value.numpy(),[False],[1.],[[],[],[]]
    monkeypatch.setattr(v.p,'item',item)
    before = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        frames,_,_,_ = scd.item((None,SimpleNamespace(vae=vae)))
        np.testing.assert_array_equal(frames,[0,0,1,1])
        assert surface.correct is correction and ops.avg_voxelize is None
    finally:
        torch.use_deterministic_algorithms(before)
