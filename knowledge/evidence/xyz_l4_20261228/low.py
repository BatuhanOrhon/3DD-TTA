"""Use the existing bounded duplicate check for highly repeated camera samples."""
from types import SimpleNamespace
from unittest.mock import patch
from . import worker as w


def reader(ds,i):
    assert ds.subsample==2048 and not ds.jitter and not ds.random_rotation and ds.rotate
    assert len(ds.pc_list[i])<=ds.subsample
    pts,mask,idx=w.repair.sh.prepare(ds.pc_list[i],ds.corruption,ops)
    return pts,ds.label_list[i],mask[:,None],idx


def bounded(official):
    global ops
    ops=SimpleNamespace(**w.x.author_definitions(official/'utils/pc_utils.py',
        ('rotate_pc','rotate_shape','scale'),dict(np=w.np)))
    return reader


if __name__=='__main__':
    with patch.object(w.x.source,'official_item',bounded):
        w.main()
