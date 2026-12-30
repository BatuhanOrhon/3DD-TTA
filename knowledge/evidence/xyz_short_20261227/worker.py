"""Complementary fixed grids. The five numerical parity rows never enter the score."""
import json
import sys
from unittest.mock import patch

import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226.worker import show
from knowledge.evidence.xyz_time_20261227 import pilot, worker as grid
from knowledge.evidence.xyz_reverse_20261227 import worker as repeat
from knowledge.evidence.xyz_pairs_20261227.pairs import geometry,coefficients,mix

METHODS = ('zero_60','zero_40','full_40','half_60','full_60')
NOTES = 'Complementary fixed short grids. Five separate t80 parity cases in stdout only.'
AUDIT = {'modelnet': [('density_inc',807),('density_inc',5048),('occlusion',1060),('occlusion',5048)],
         'scan': [('background',274)]}
pending = {}


def settings():
    return dict(discovery_ids=grid.digest(grid.ID_FILE),grids={k:grid.GRIDS[k] for k in ('40','60')},
                pose=False,selector=False,ratio_control_rows=5,reference=grid.REFERENCE)


def select(panel,stride,ds):
    take = repeat.select(panel,stride,ds)
    rows = []
    for k,idx in AUDIT[ds]:
        j = int(np.searchsorted(panel['ids'],idx))
        assert j not in take and panel['ids'][j]==idx
        rows.append((panel[k][j],k,idx,idx+stride*grid.KINDS.index(k)))
    pending[ds]=rows
    return take


def audit(env,ds,guard,device):
    def original(mode,t,domain,prior,y,mask,g):
        assert (mode,t,domain)==('pair',80,ds)
        n,p,e = geometry(y[0].numpy(),mask[0].numpy())
        _,rho = coefficients(grid.REFERENCE_DATA[ds]['table'][str(n)],e,grid.REFERENCE_DATA['ratio'])
        return g.new_tensor(mix(g[0].numpy().astype(np.float64),p,*rho[:2]))[None]
    for raw,k,idx,key in pending.pop(ds):
        values=[]
        with patch.object(grid,'METHODS',('pair_80',)):
            for fn in (original,grid.noise):
                with patch.object(grid,'noise',fn):
                    b=grid.predict(env,ds,raw,k,key,guard,device)
                    assert b['calls']==[9] and np.isfinite(b['logits']).all()
                    values.append(b['logits'][0].tolist())
        show('RATIO_CONTROL',json.dumps(dict(dataset=ds,kind=k,train_id=idx,logits=values),separators=(',',':')))


def predict(env,ds,raw,kind,key,guard,device='cuda'):
    if ds in pending:
        audit(env,ds,guard,device)
    def fixed(mode,t,domain,prior,y,mask,g):
        assert mode in ('zero','half','full') and t in (40,60)
        return g*{'zero':0.,'half':.5,'full':1.}[mode]
    with patch.object(grid,'METHODS',METHODS), patch.object(grid,'noise',fixed):
        return grid.predict(env,ds,raw,kind,key,guard,device)


def validate(b,ds,k,ids,labels):
    pilot.check(b,ds,k,ids,labels,METHODS)
    assert not set(ids).intersection(json.loads(grid.ID_FILE.read_bytes())[ds])


def tables(rid,ds,parts):
    return pilot.contrasts(rid,ds,parts,{'zero_60':METHODS[1:],'full_40':('zero_40','full_60')})


if __name__=='__main__':
    pilot.main(sys.modules[__name__])
