"""Compare split identities offline. No model is loaded and no test metric is computed."""
import json
from pathlib import Path
import sys
import h5py
import numpy as np
from scripts import prepare_scan_development as s


def fingerprints(data):
    return {s.sha(x[np.lexsort(x.T)].tobytes()) for x in data}


def check(folder):
    train = folder/'training_objectdataset.h5'
    test = folder/'test_objectdataset.h5'
    x,y = s.read_h5(train,s.TRAIN,2309)
    t,_ = s.read_h5(test,s.TEST,581)
    counts = s.raw_counts(folder)
    keys = {p.name:[] for p in (train,test)}
    for path in (train,test):
        with h5py.File(path,'r') as h:
            keys[path.name] = sorted(h.keys())
    a,b = s.split(y)
    evidence = Path(__file__).parent.parent/'scan_development_20261219'
    for panel,ids in [(evidence,a),(evidence/'repeat',b),(evidence/'completion',a)]:
        meta = json.loads((panel/'development.json').read_bytes())
        np.testing.assert_array_equal(ids,meta['ids'])
        np.testing.assert_array_equal(np.bincount(y[ids]),[len(ids)//15]*15)
        if meta['train']!=s.TRAIN or meta['test']!=s.TEST:
            raise ValueError('H5 references disagree')
    f,g = fingerprints(x),fingerprints(t)
    if f&g or len(f)!=len(x) or len(g)!=len(t) or set(a)&set(b):
        raise ValueError('Possible duplicated scans')
    return dict(train=s.TRAIN,test=s.TEST,raw=counts,h5_keys=keys,
                train_unique=len(f),test_unique=len(g),shared_sorted_clouds=len(f&g),
                panel_counts=[len(a),len(b)],shared_train_indices=len(set(a)&set(b)),
                min_spectrum_distance=s.screen(x,t))


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
