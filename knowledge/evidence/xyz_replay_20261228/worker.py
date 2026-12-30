"""Replay previously scored LION inputs and keep the same five physical arms."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from knowledge.evidence.xyz_channels_20261228 import worker as w

INITIAL = w.lion.DISCOVERY
WARMUP = Path(__file__).with_name('warmup.json')


def select(panel,stride,ds):
    ids = json.loads(INITIAL.read_bytes())[ds][:1 if ds=='modelnet' else 15]
    take = np.searchsorted(panel['ids'],ids)
    assert panel['ids'][take].tolist()==ids
    assert not set(ids).intersection(json.loads(WARMUP.read_bytes())[ds])
    return take


def validate(b,ds,k,ids,labels):
    w.pilot.check(b,ds,k,ids,labels,w.METHODS,budgets=8)
    assert list(ids)==json.loads(INITIAL.read_bytes())[ds][:1 if ds=='modelnet' else 15]
    np.testing.assert_array_equal(b['executed'],np.tile([40,5,5],(len(ids),1)))
    assert (b['norms'][:,2]>0).all() and np.all(b['seconds']>b['encode_seconds'][:,None])
    np.testing.assert_allclose(b['norms'],b['norms'][:,2:3]*np.array(list(w.SCALES.values())),rtol=2e-5)
    assert b['shared_sha256'].shape==(len(ids),6) and all(len(v)==64 for v in b['shared_sha256'].ravel())


def settings():
    cfg = original_settings()
    cfg.update(excluded=w.lion.digest(WARMUP),replay=w.lion.digest(INITIAL))
    return cfg


original_settings = w.settings
if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',required=True)
    parser.add_argument('--cutoff',type=int,required=True)
    parser.add_argument('--datasets',nargs='+',required=True)
    parser.add_argument('--boot',required=True)
    args = parser.parse_args()
    with patch.object(w.lion,'DISCOVERY',WARMUP), patch.multiple(w,select=select,validate=validate,settings=settings):
        w.run(args)
