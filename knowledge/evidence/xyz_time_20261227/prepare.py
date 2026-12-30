"""Separate unlabeled H5 rows for training and auditing a time discriminator."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.worker import digest
from scripts import prepare_scan_development as dev

ROOT = Path(__file__).resolve().parents[1]
TRAIN, AUDIT = 64, 32
SEED = 20261228
TRAIN_KINDS = ('uniform','gaussian','impulse','shear','cutout','density')
HELD_KINDS = ('rotation','background','upsampling','density_inc')


def split(ds):
    meta = json.loads((ROOT/'xyz_joint_20261226'/(ds+'_split.json')).read_bytes())
    ref = json.loads((ROOT/'xyz_pairs_20261227/reference.json').read_bytes())[ds]
    blocked = set(meta['development']+meta['reserved']+ref['ids'])
    for file in meta['excluded_manifests']:
        blocked.update(json.loads((ROOT/file).read_bytes())['ids'])
    assert len(blocked) == 360+meta['excluded']
    pool = np.setdiff1d(np.arange(meta['source_size']),list(blocked))
    ids = np.random.default_rng([SEED,meta['source_size']]).choice(pool,TRAIN+AUDIT,replace=False)
    assert len(set(ids))==TRAIN+AUDIT and not set(ids).intersection(blocked)
    return meta, ids, len(blocked)


def load(ds, path, ids):
    # Only geometry, no category arrays. h5py requires indices in ascending order.
    order = ids.argsort()
    take = ids[order]
    if ds == 'scan':
        with h5py.File(path) as f:
            x = f['data'][take]
    else:
        rows, start = [], 0
        with ZipFile(path) as z:
            for number in range(5):
                name = 'modelnet40_ply_hdf5_2048/ply_data_train%d.h5'%number
                with h5py.File(io.BytesIO(z.read(name))) as f:
                    end = start+len(f['data'])
                    rows.append(f['data'][take[(take>=start)&(take<end)]-start])
                    start = end
        assert start == 9840
        x = np.concatenate(rows)
    assert x.shape == (len(ids),2048,3) and x.dtype == np.float32 and np.isfinite(x).all()
    # Keep the original H5 indices in the generator's per-row RNG.
    by_id = np.zeros((int(ids.max())+1,2048,3),dtype=x.dtype)
    by_id[take] = x
    return by_id


def prepare(ds, path, dest):
    meta, ids, n = split(ds)
    assert digest(path)==meta['source_sha256'] and meta['generator']==dev.GEN
    values = load(ds,path,ids)
    body = dict(dev.clouds(values,ids))
    assert set(body)==set(('original',*TRAIN_KINDS,*HELD_KINDS))
    assert all(np.isfinite(v).all() for v in body.values())
    out = dest/(ds+'_target.npz')
    with out.open('xb') as f:
        np.savez_compressed(f,ids=ids,**body)
    with np.load(out,allow_pickle=False) as saved:
        assert np.array_equal(saved['ids'],ids) and 'labels' not in saved
    print(ds, len(ids), n, digest(out), flush=True)
    return dict(train=ids[:TRAIN].tolist(),audit=ids[TRAIN:].tolist(),excluded=n,
                source=meta['source_sha256'],sha256=digest(out),generator=dev.GEN)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('modelnet','scan','dest'):
        ap.add_argument(name,type=Path)
    a=ap.parse_args()
    record=dict(seed=SEED,train_kinds=TRAIN_KINDS,held_kinds=HELD_KINDS)
    for ds in ('modelnet','scan'):
        record[ds]=prepare(ds,getattr(a,ds),a.dest)
    with (a.dest/'target.json').open('x') as f:
        json.dump(record,f,indent=2)
        f.write('\n')
