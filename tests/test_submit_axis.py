import numpy as np
import pytest
import torch

from scripts import run_submit_axis as a
from scripts import publication_protocol as p
from test_cloudfixer_diffusion import ConstantEpsilon


def test_new_ids_and_axes():
    ids = set(a.PLAN['ids'])
    assert len(ids)==64 and not ids & set(p.ids_for('pose'))
    assert not ids & set(p.ids_for('pose', True))
    for axis in ('x_60', 'z_60', 'xyz_45', 'tilt_60', 'tilt_45'):
        left, right = [a.rotation(axis+'_'+s) for s in ('pos','neg')]
        np.testing.assert_allclose(left @ right, np.eye(3), atol=1e-14)
        assert p.degrees(left) == pytest.approx(float(axis.split('_')[-1]))
    np.testing.assert_allclose(a.rotation('xyz_45_neg'),p.transform('xyz_45',1))


@pytest.mark.parametrize('condition,accepted', [('x_60_pos',False),('z_60_neg',False),
                                                ('xyz_45_neg',True),('tilt_45_pos',True)])
def test_single_pass_matches_selected_arm(condition,accepted,monkeypatch):
    rot = a.rotation(condition)
    x = torch.randn(1,64,3)
    steps = []
    def propose(arm,q,x,mask,ind):
        return (q.new_tensor(rot),'accepted') if arm=='move60' else (None,'unstable')
    monkeypatch.setattr(a.run,'propose',propose)
    monkeypatch.setattr(a.run.OutputPose,'pca',lambda *args: None)
    monkeypatch.setattr(a.run,'timed',lambda fn: (fn(),.02,4))
    def head(v):
        return torch.rand(1,40)+v.mean()
    class Model(ConstantEpsilon):
        def phi(self,*args,**kwargs):
            steps.append(1)
            return super().phi(*args,**kwargs)
    row=a.evaluate(Model(), dict(point2vec=head,dgcnn=head),
                   (12,x,torch.ones(1,64),torch.arange(64)[None]),rot,3)
    assert len(steps)==4*9
    values={k:np.stack([v]) for k,v in row.items()}
    values.update(labels=[2],ids=[12],condition=condition)
    a.validate(values)
    np.testing.assert_array_equal(row['pose'][1],row['pose'][3 if accepted else 0])
    values['probe_seeds'][0,1,0]+=1
    with pytest.raises(ValueError,match='draws'):
        a.validate(values)


def test_archive_integrity_and_pairing(tmp_path,monkeypatch):
    from scripts.report_submit_axis import recount
    from scripts.run_scan_t50 import seal_json, publish_block
    monkeypatch.setitem(a.PLAN,'conditions',['z_60_pos','z_60_neg'])
    monkeypatch.setitem(a.PLAN,'seeds',[0])
    monkeypatch.setitem(a.PLAN,'ids',list(range(8)))
    digest=seal_json(tmp_path,'config.json',dict(plan=a.PLAN,batch=1,denoiser_calls=9,
                                              probes=list(p.PROBES),run_id='abc'))
    blocks={}
    for c in a.PLAN['conditions']:
        name=f'{c}_s0_b000.npz'
        row=dict(ids=np.arange(8),labels=np.zeros(8,dtype=int),condition=c,config=digest,seed=0)
        def compute():
            scores=np.zeros((8,4,2,3,40),np.float32)
            scores[:,2,:,:,-1]=1
            return dict(logits=scores,pose=np.tile(np.eye(3),(8,4,1,1)),order=np.arange(8)%4,
                        ms=np.ones((8,4,3)),peak_mib=np.ones((8,4,3)),
                        residual_nn=np.zeros((8,4)),transform=np.tile(a.rotation(c),(8,1,1)),
                        probe_seeds=np.zeros((8,4,3),int))
        _,blocks[name]=publish_block(tmp_path,name,row,compute,a.validate,producer_boot='abc')
    seal_json(tmp_path,'complete.json',dict(config=digest,blocks=blocks))
    read=lambda k:(tmp_path/k).read_bytes()
    docs,_=recount(read)
    assert b'point2vec,z_60,F,D,16,0,16,' in docs['summary.csv']
    (tmp_path/name).write_bytes(b'invalid')
    with pytest.raises(ValueError,match='SHA'):
        recount(read)
