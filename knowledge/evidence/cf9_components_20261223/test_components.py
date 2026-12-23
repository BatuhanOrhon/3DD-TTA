"""Offline algebra, decision, packaging and integrity checks. No benchmark inference."""
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

from knowledge.evidence.cf9_components_20261223 import protocol as p, build


def test_closed_form_and_gradient():
    torch = pytest.importorskip('torch')
    from knowledge.evidence.cf9_components_20261223.geometry import diffusion, gradient
    q = torch.tensor([[[0.,0,0],[1.,0,0],[2.,0,0]]],dtype=torch.double)
    r = torch.tensor([[[2.,0,0],[14.,0,0],[15.,0,0]]],dtype=torch.double)
    mask = torch.ones((1,3),dtype=torch.bool)
    pairs = diffusion.trimmed_neighbors(q,r,mask,.95)
    result = diffusion.correct(q,r,mask,tau=.1,retained=.95)
    explicit = gradient(q,r,*pairs,.1)
    counts = q.new_tensor([0,1,3])[None,:,None]
    torch.testing.assert_close(result,q+(explicit-q)/p.STEP*(.1/(1+.1*counts)))
    torch.testing.assert_close(explicit[0,:,0],q.new_tensor([0,1+p.STEP,3]))
    # Reassigning retained edges can beat one local step on the true rematched objective.
    def objective(z):
        return .5*((q-z).square().sum()+.1*2*diffusion.trimmed_scd(z,r,mask,.95).item())
    better = q.clone()
    better[0,:,0] = q.new_tensor([0,7/6,3])
    assert objective(better).item()==pytest.approx(6.683333333333334)
    assert objective(result).item()==pytest.approx(6.6903271553621195)
    assert objective(better)<objective(result)<objective(q)
    assert (result[0,:,0]-q.new_tensor([0,12/11,38/13])).abs().max()<1e-12
    q2 = torch.zeros_like(q)
    r2 = torch.ones_like(q)
    ids = torch.arange(3)[None]
    pair2 = (ids,ids,mask,mask)
    torch.testing.assert_close(gradient(q2,r2,*pair2,.1),diffusion.proximal_chamfer(q2,r2,*pair2,.1))


def test_shared_geometry():
    pytest.importorskip('torch')
    from knowledge.evidence.cf9_components_20261223.geometry import shared_paths
    for reason,expected in [('unstable',[0,0,0]),('surface_veto',[0,0,1]),('accepted',[1,0,1])]:
        def generate(name):
            accepted = name=='ungated' or (name=='XYZ_PM' and reason=='accepted')
            return int(accepted),dict(reason=reason if name=='XYZ_PM' else '',applied_degrees=10.*accepted)
        rows = shared_paths(generate)
        assert [q for q,_ in rows]==expected
        assert [a for _,a in rows]==[10.*v for v in expected]


def test_decisions_and_validation():
    n,c = p.SETS['scan']
    y = np.zeros(n,int)
    blocks = []
    for start in range(0,n,p.BLOCK):
        ids = np.arange(start,min(n,start+p.BLOCK))
        z = np.zeros((len(ids),len(p.VIEWS),c),np.float32)
        z[:,4,1] = 100
        z[:,5:7,0] = 6
        z[:,1,1] = 1
        angles = np.zeros((len(ids),len(p.ARMS)))
        timed = np.isin(ids,p.selection('scan'))
        pred = p.decisions(z)
        assert (pred[:,4]==0).all() and (pred[:,1]==1).all()
        b = dict(dataset='scan',kind='original',ids=ids,labels=y[ids],keys=ids.copy(),timed=timed,
                 config='synthetic',seconds=1,peak=42,poses=angles,call=angles>0,logits=z,pred=pred,
                 ms=np.ones((timed.sum(),len(p.METHODS))),standalone=pred[timed])
        p.validate(b,'scan','original',start,y,'synthetic')
        blocks.append(b)
    rows = p.report(blocks,'scan',['original'],'fixture')
    assert len(rows)==10 and rows[4]['correct']==n and rows[1]['losses_pm']==n
    assert rows[4]['median_ms']==1 and rows[4]['b1_n']==16
    blocks[0]['keys'][0] = -1
    with pytest.raises(AssertionError):
        p.validate(blocks[0],'scan','original',0,y,'synthetic')


def test_cell():
    payload,hashes = build.package()
    assert payload==build.package()[0]
    cfg = build.freeze(hashes)
    assert cfg['updates']==[9,30] and cfg['sets']==p.SETS
    with ZipFile(BytesIO(payload)) as f:
        assert f.testzip() is None and all(p.sha(f.read(k))==h for k,h in hashes.items())
        assert b'from previous import' in f.read('base.py')
        assert b'row=model.example(env,ds,k,x[:1],y[:1],key,True,verify=True)' in f.read('run.py')
        assert b'env.ask' not in f.read('parallel.py')
    for name,src in build.delivery().items():
        compile(src,name,'exec')
    launch = build.launcher()
    assert "entry=work/'parallel.py'" in launch and build.HERE.name in launch
    compile(launch,'launch.py','exec')

def test_packaged_timed_and_shared_paths(monkeypatch):
    """Exercise the packaged B1 decisions with synthetic geometry and a CPU prior."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    import sys
    torch = pytest.importorskip('torch')
    from knowledge.evidence.cf9_components_20261223 import geometry
    from cloudfixer_diffusion import proximal_chamfer

    tensor = torch.as_tensor
    monkeypatch.setattr(torch,'as_tensor',lambda x,**kw:tensor(x,**dict(kw,device='cpu')))
    monkeypatch.setattr(torch.Tensor,'cuda',lambda x:x)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    prior = SimpleNamespace(T=500,gamma=lambda t:t,alpha=lambda *a,**kw:.8,
                            sigma=lambda *a,**kw:.6,phi=lambda x,t,mask:torch.full_like(x,.25))
    raw = np.arange(12,dtype=np.float32).reshape(1,4,3)
    reader = lambda ds,j:(ds.pc_list[j],0,np.ones(4),np.arange(4))
    assets = (prior,reader,dict(rotate_shape_tensor=lambda x,*args:x,scale_to_unit_cube_torch=lambda x:x))
    policy = dict(steps=8,start=80,tau=.1,retained=.95,probe_indices=[20,10,0])
    pilot = SimpleNamespace(POLICY=policy,p=SimpleNamespace(deterministic_proximal=nullcontext))
    lengths = []
    def cf(assets,cf,raw,*args):
        lengths.append(cf[-1].n_update)
        return tensor(raw)
    def ref(*args):
        return geometry.xyz(assets,raw,[0],'original',0,'XYZ_PM',policy,nullcontext)[0],False
    base = SimpleNamespace(load=None,classifier=None,s=None,fps=None,
        paths=SimpleNamespace(p=SimpleNamespace(a=SimpleNamespace(v=pilot),xyz_path=ref)),
        latency=SimpleNamespace(cloudfixer=cf,align=lambda q,n,unit:q))
    for name,obj in [('protocol',p),('base',base),('geometry',geometry)]:
        monkeypatch.setitem(sys.modules,name,obj)
    scope = {}
    with ZipFile(BytesIO(build.package()[0])) as z:
        exec(z.read('inference.py'),scope)
    env = SimpleNamespace(assets=[assets],cf=[None,None,SimpleNamespace(n_update=30)],unit=None,
                          scan=[lambda q:q.mean((1,2))[:,None]*torch.arange(15)])
    result = scope['example'](env,'scan','original',raw,[0],0,True,verify=True)
    assert sorted(lengths)==[9,9,30,30] and (result['ms']>0).all()
    np.testing.assert_array_equal(result['standalone'],result['pred'])
    assert geometry.diffusion.proximal_chamfer is proximal_chamfer
    assert not np.array_equal(result['logits'][-3:],result['logits'][-6:-3])
