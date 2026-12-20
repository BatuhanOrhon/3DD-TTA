"""Stratify by training class and within-class foreground quartile before any inference."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import h5py
import numpy as np
from scipy.stats import ks_2samp

from scripts import prepare_scan_development as dev
from scripts.prepare_scan_completion import cameras

N = 384
SEED = 20261220
KINDS = (*dev.KINDS, *dev.DEFORM[1:], 'occlusion', 'lidar')


def allocate(counts, total):
    scaled = counts * total
    shares = scaled // counts.sum()
    order = np.argsort(-(scaled % counts.sum()), kind='stable')
    shares[order[:total-shares.sum()]] += 1
    return shares


def select(y, foreground):
    old = np.concatenate(dev.split(y, deformation=True))
    if len(np.unique(old)) != 240:
        raise ValueError('Old development rows changed')
    eligible = np.ones(len(y), dtype=bool)
    eligible[old] = False
    counts = np.bincount(y)
    quota = allocate(counts, N)
    rng = np.random.default_rng(SEED)
    strata, records = np.empty(len(y), int), []
    for cls, size in enumerate(quota):
        rows = np.flatnonzero(y == cls)
        parts = np.array_split(rows[np.argsort(foreground[rows], kind='stable')], 4)
        need = allocate(np.array(list(map(len,parts))), size)
        for q, (part, num) in enumerate(zip(parts, need)):
            avail = part[eligible[part]]
            strata[part] = cls*4+q
            records.append(dict(cls=int(cls), quartile=q, population=len(part), eligible=len(avail),
                                rows=rng.choice(avail, size=num, replace=False).tolist()))
    ids = np.sort([i for r in records for i in r['rows']])
    if (len(np.unique(ids)) != N or not eligible[ids].all() or
            not np.array_equal(np.bincount(y[ids]),quota) or len(np.unique(strata[ids]))!=60):
        raise ValueError('Invalid panel or previously used rows')
    return ids, strata[ids], records


def describe(x, y, foreground, ids):
    eig = dev.cov_spectra(x.astype(float))
    measures = dict(foreground=foreground, extent=np.linalg.norm(np.ptp(x,axis=1),axis=1),
                    thickness=eig[:,0], middle=eig[:,1], major=eig[:,2])
    def compare(v):
        return dict(population=float(v.mean()), panel=float(v[ids].mean()),
                    standardized=float((v[ids].mean()-v.mean())/v.std()),
                    ks=float(ks_2samp(v,v[ids]).statistic))
    classes = np.bincount(y)
    delta = np.bincount(y[ids])/len(ids) - classes/len(y)
    return dict(classes=dev.SCAN_NAMES, population=classes.tolist(), panel=np.bincount(y[ids]).tolist(),
                max_class_gap_pp=float(100*abs(delta).max()), total_variation=float(abs(delta).sum()/2),
                geometry={k:compare(v.astype(float)) for k,v in measures.items()})


def main(path, dest):
    import open3d as o3d
    import scipy
    x,y = dev.read_h5(path,dev.TRAIN,2309)
    with h5py.File(path,'r') as f:
        fg = (f['mask'][:]>=0).mean(1)
    ids,strata,records = select(y,fg)
    report = dict(train=dev.TRAIN, generator=dev.GEN, pygem=dev.PYGEM, generation_seed=dev.SEED,
                  severity=5, selection_seed=SEED, numpy=np.__version__, scipy=scipy.__version__,
                  open3d=o3d.__version__, ids=ids.tolist(), strata=records, conditions=KINDS,
                  balance=describe(x,y,fg,ids), payloads={})
    print(json.dumps(report['balance']),file=sys.stderr,flush=True)
    arrays = dict(ids=ids, labels=y[ids], strata=strata, **dict(dev.clouds(x,ids)))
    deform = dict(dev.clouds(x,ids,deformation=True))
    np.testing.assert_array_equal(arrays['original'],deform.pop('original'))
    arrays.update(deform)
    arrays.update(cameras(x,ids,o3d))
    with ZipFile(dest,'x') as z:
        for k,v in arrays.items():
            if k in KINDS:
                m = 768 if k=='lidar' else dev.SIZES.get(k,1024)
                if (v.shape!=(N,m,3) or v.dtype!=np.float32 or not np.isfinite(v).all()
                        or np.any(np.ptp(v,axis=1).max(axis=1)<=0)):
                    raise ValueError('Invalid '+k)
            b=io.BytesIO()
            np.save(b,v,allow_pickle=False)
            name=k+'.npy'
            report['payloads'][name]=dev.sha(b.getvalue())
            z.writestr(ZipInfo(name),b.getvalue(),compress_type=ZIP_DEFLATED)
    with ZipFile(dest) as z:
        assert len(z.namelist())==19 and z.testzip() is None
        assert all(dev.sha(z.read(k))==h for k,h in report['payloads'].items())
    report.update(archive=dev.sha(dest.read_bytes()),bytes=dest.stat().st_size)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
