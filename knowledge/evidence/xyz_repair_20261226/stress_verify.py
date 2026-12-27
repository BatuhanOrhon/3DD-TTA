"""Recreate inputs, cached scores and every matched condition from the training receipts."""
import json
from pathlib import Path
import numpy as np
from knowledge.evidence.xyz_transfer_20261226.verify import digest
from . import stress_eval as e,stress as s
from .tables import r
from .geometry_check import pilot

HERE=Path(__file__).resolve().parent


def read(receipt,ds,k):
    rec=receipt['domains'][ds]
    path=Path(rec['path'])/(k+'.npz')
    assert rec['sha'][path.name]==digest(path)
    with np.load(path) as f:return dict(f)


def check(root,ds,plan,spec,cfg,log,path):
    main=spec['datasets'][0]
    assert spec['stress'] and spec['pilot']==json.loads((HERE/('receipt_'+main+'.json')).read_bytes())
    assert spec['pilot']['boot']==plan['boot'] and spec['pilot']['domains'][ds]['states']==cfg['states']
    if ds!='shapenet':
        assert spec['dgcheck']==json.loads((HERE/'receipt_modelnet_check.json').read_bytes())
        assert spec['dgcheck']['boot']==plan['boot'] and spec['dgcheck']['domains'][ds]['states']==cfg['states']
    assert tuple(cfg['kinds'])==e.CASES and tuple(cfg['filters'])==s.FILTERS and tuple(cfg['views'])==s.VIEWS
    assert cfg['noise_seed']==s.SEED and cfg['camera_seed']==20261231 and cfg['severities']==[1,2,3,4,5]
    blocks={}
    with np.load(path) as panel:
        idx=pilot(panel['labels'],ds)
        ids=panel['ids'][idx]
        y=panel['labels'][idx]
        assert ids.tolist()==spec['selected'][ds]==cfg['ids']
        stride=e.SHAPE_STRIDE if ds=='shapenet' else r.STRIDES[ds]
        assert cfg['stride']==stride
        for k in e.CASES:
            f=root/ds/(k+'.npz')
            token=' BLOCK_READY '+ds+' '+k+' '+digest(f)
            assert sum(l.endswith(token) for l in log)==1
            with np.load(f) as data:b=blocks[k]=dict(data)
            cam=k in s.CAM
            assert str(b['condition'])==k and str(b['dataset'])==ds
            for m,v in [('ids',ids),('labels',y),('keys',ids+r.KINDS.index(e.target(k))*stride)]:
                np.testing.assert_array_equal(b[m],v)
            assert tuple(b['methods'])==(s.VIEWS if cam else s.FILTERS)
            scores=b['logits']
            assert scores.shape==(len(y),len(b['methods']),r.DIMS[ds]) and np.isfinite(scores).all()
            assert np.isfinite(b['elapsed']).all() and (b['elapsed']>0).all()
            assert 0<float(b['seconds'])<np.inf and 0<float(b['peak_mib'])<np.inf
            old=e.cached(spec,ds,k,ids,y,read)
            raw=panel[k if cam else 'original'][idx]
            for i,x in enumerate(raw):
                z,flags=e.inputs(x,ids[i],k)
                if cam:
                    np.testing.assert_allclose(b['audit'][i],z,atol=2e-6,rtol=0)
                else:
                    np.testing.assert_array_equal(b['audit'][i],np.packbits(flags,axis=1))
                np.testing.assert_array_equal(b['active'][i],flags if cam else ~flags.all(1))
                if cam:
                    np.testing.assert_array_equal(scores[i,:2],old[i])
                    assert b['calls'][i]==3
                else:
                    memo={}
                    if old is not None:
                        memo[flags[0].tobytes()]=old[i,0]
                        if not flags[1].all():memo[flags[1].tobytes()]=old[i,1]
                    n=len(memo)
                    for mask,value in zip(flags,scores[i]):
                        np.testing.assert_array_equal(memo.setdefault(mask.tobytes(),value),value)
                    assert len(memo)-n==b['calls'][i]
    for name,body in e.tables(ds,root.name,blocks).items():assert (root/ds/name).read_text()==body,name
    print(ds,len(y),len(blocks),sum(b['calls'].sum() for b in blocks.values()),'verified')
