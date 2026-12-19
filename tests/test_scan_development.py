import numpy as np
import pytest

from scripts import prepare_scan_development as dev


def test_development_rows_and_preservation():
    y = np.repeat(np.arange(15), 15)
    a, b = dev.split(y)
    assert not set(a) & set(b)
    np.testing.assert_array_equal(np.bincount(y[a]), [4]*15)
    np.testing.assert_array_equal(np.bincount(y[b]), [8]*15)
    x = np.random.default_rng(9).normal(size=(6,2048,3)).astype('float32')
    state = np.random.get_state()
    full = dict(dev.clouds(x,[5,1]))
    assert list(full)==list(dev.KINDS)
    for k,v in dev.clouds(x,[1]):
        np.testing.assert_array_equal(v[0],full[k][1])
    np.testing.assert_array_equal(state[1],np.random.get_state()[1])
    assert state[2:]==np.random.get_state()[2:]


def test_flag_equivalent_cloud():
    a = np.random.default_rng(4).normal(size=(6,2048,3))
    assert dev.screen(a[:4],a[4:])>1e-8
    with pytest.raises(ValueError,match="overlap"):
        dev.screen(a[:4],a[2:3,::-1]*2 + 1)

def test_deformation_only_uses_next_four_rows_per_class():
    y = np.repeat(np.arange(15), 18)
    first, second = dev.split(y)
    third, excluded = dev.split(y, deformation=True)
    np.testing.assert_array_equal(excluded, np.sort(np.r_[first, second]))
    np.testing.assert_array_equal(np.bincount(y[third]), [4]*15)
    assert not np.intersect1d(third,excluded).size

def test_alt_sampling_preserves_source_and_sizes():
    from scripts.prepare_scan_completion import alternate
    x=np.random.default_rng(2).normal(size=(2,2048,3)).astype('float32')
    ids=np.arange(2)
    before=x.copy()
    a,b=alternate(x,ids),alternate(x,ids)
    np.testing.assert_array_equal(x,before)
    for k,n in [('original',1024),('cutout',724),('density',649)]:
        np.testing.assert_array_equal(a[k],b[k])
        assert a[k].shape==(2,n,3)
        assert set(map(tuple,a[k][0]))<=set(map(tuple,a['original'][0]))
    assert not np.array_equal(a['original'],dict(dev.clouds(x,ids))['original'])
