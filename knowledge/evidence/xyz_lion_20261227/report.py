"""LION channel integrity, isolated costs and matched model-selection contrasts."""
import numpy as np
from knowledge.evidence.xyz_time_20261227.pilot import contrasts, check, KINDS
from .latent import METHODS, BUDGETS

CONTROLS = dict(away=('toward','random','zero','half','full','pair'),
                pair=('iso','shuffle','zero','half','full'),half=('full','zero'),zero=('full',))


def tables(rid,ds,parts):
    return contrasts(rid,ds,parts,CONTROLS)


def validate(b,ds,k,ids,y):
    check(b,ds,k,ids,y,METHODS,budgets=BUDGETS)
    n = len(ids)
    assert sorted(y.tolist())==list(range(n)) and n in (15,40)
    assert b['executed'].shape==(n,3)
    np.testing.assert_array_equal(b['executed'],np.tile([73,9,9],(n,1)))
    assert b['common_seconds'].shape==(n,3) and (b['common_seconds']>0).all()
    assert np.isfinite(b['common_seconds']).all() and np.isfinite(b['norms']).all()
    assert b['norms'].shape==(n,9)
    norm = b['norms']
    assert (norm[:,0]==0).all() and (norm[:,2]>0).all()
    for a,c in ((norm[:,1]*2,norm[:,2]),(norm[:,3],norm[:,4]),(norm[:,6],norm[:,7]),(norm[:,7],norm[:,8])):
        np.testing.assert_allclose(a,c,rtol=2e-5,atol=1e-6)
    assert (norm[:,3:6]<=norm[:,2:3]*1.0001).all()
    diag = b['diagnostics']
    assert diag.shape==(n,11) and np.isfinite(diag).all()
    assert (diag[:,0]==2048).all() and ((diag[:,1]>0)&(diag[:,1]<=1024)).all()
    np.testing.assert_allclose(diag[:,8:]**2,diag[:,5:8].clip(0,1),atol=1e-12)
    hashes = b['shared_sha256']
    assert hashes.shape==(n,7) and all(len(v)==64 for v in hashes.ravel())
    assert len(set(hashes[:,1]))==n
    assert np.all(b['seconds']>b['common_seconds'][:,0:1])
