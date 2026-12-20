"""A timing panel from the five ModelNet40 training shards. Never read test rows."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import h5py
import numpy as np
import open3d as o3d
import scipy

from knowledge.evidence.scan_mean_20261220.panel import KINDS
from scripts import prepare_scan_development as dev
from scripts.prepare_scan_completion import cameras

ARCHIVE = 'f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7'
SEED = 20261224


def training(path):
    assert dev.sha(path.read_bytes()) == ARCHIVE
    root = 'modelnet40_ply_hdf5_2048/'
    clouds, labels, names, shards = [], [], [], {}
    with ZipFile(path) as z:
        classes = z.read(root+'shape_names.txt').decode().splitlines()
        assert len(set(classes)) == 40
        training_files = z.read(root+'train_files.txt').decode().splitlines()
        for i in range(5):
            stem = root+'ply_data_train'+str(i)
            assert training_files[i] == 'data/'+stem+'.h5'
            payload = z.read(stem+'.h5')
            shards[stem+'.h5'] = dev.sha(payload)
            mapping = json.loads(z.read(root+f'ply_data_train_{i}_id2file.json'))
            with h5py.File(io.BytesIO(payload),'r') as h:
                x, y = h['data'][:], h['label'][:,0].astype(np.int64)
            assert x.shape == (len(y),2048,3) and np.isfinite(x).all()
            assert [t.split('/')[0] for t in mapping] == [classes[i] for i in y]
            clouds.append(x)
            labels.append(y)
            names.extend(mapping)
    assert len(set(names)) == len(names) == 9840 and len(np.unique(labels[0])) == 40
    return np.concatenate(clouds), np.concatenate(labels), names, shards


def generate(path, dest):
    x, y, names, shards = training(path)
    rng = np.random.default_rng(SEED)
    ids = np.array([rng.choice(np.flatnonzero(y == c)) for c in rng.choice(40,16,replace=False)])
    assert len(set(y[ids])) == 16
    arrays = dict(ids=ids, labels=y[ids], **dict(dev.clouds(x,ids)))
    deform = dict(dev.clouds(x,ids,deformation=True))
    np.testing.assert_array_equal(arrays['original'],deform.pop('original'))
    arrays.update(deform)
    arrays.update(cameras(x,ids,o3d))
    assert tuple(arrays)[2:] == KINDS
    hashes = {}
    with ZipFile(dest,'x') as z:
        for key, a in arrays.items():
            if key in KINDS:
                n = 768 if key == 'lidar' else dev.SIZES.get(key,1024)
                assert a.shape == (16,n,3) and a.dtype == np.float32 and np.isfinite(a).all()
                assert (np.ptp(a,axis=1).max(1)>0).all()
            b = io.BytesIO()
            np.save(b,a,allow_pickle=False)
            hashes[key+'.npy'] = dev.sha(b.getvalue())
            z.writestr(ZipInfo(key+'.npy'),b.getvalue(),compress_type=ZIP_DEFLATED)
    with ZipFile(dest) as z:
        assert len(z.namelist()) == 18 and z.testzip() is None
        assert all(dev.sha(z.read(k)) == h for k,h in hashes.items())
    print(json.dumps(dict(dataset='ModelNet40_H5_train',train_archive=ARCHIVE,shards=shards,
          selection_seed=SEED,ids=ids.tolist(),names=[names[i] for i in ids],labels=y[ids].tolist(),
          generator=dev.GEN,pygem=dev.PYGEM,generation_seed=dev.SEED,conditions=KINDS,severity=5,
          numpy=np.__version__,scipy=scipy.__version__,open3d=o3d.__version__,h5py=h5py.__version__,
          payloads=hashes,archive=dev.sha(dest.read_bytes()),bytes=dest.stat().st_size),indent=2))


if __name__ == '__main__':
    generate(*map(Path,sys.argv[1:]))
