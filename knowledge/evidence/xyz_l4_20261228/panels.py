"""Recreate development corruptions at levels 1 and 3 with the original per-object streams."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import open3d as o3d

from knowledge.evidence.xyz_time_20261227.prepare import load
from knowledge.evidence.xyz_repair_20261226.receive import raw
from scripts.prepare_scan_completion import camera_ops
from scripts import prepare_scan_development as dev
from .audit import BASE, KINDS, ROOT, digest

DEST = BASE.parent/ROOT.name
REPAIR = BASE.parent/'xyz_repair_20261226'


def source(ds):
    if ds=='shapenet':
        ref=json.loads((ROOT.parent/REPAIR.name/'shape_receipt.json').read_bytes())
        path=REPAIR/'shape/train.npz'
        assert digest(path.read_bytes())==ref['sha256']
        root=REPAIR/ref['source']
        assert digest(Path(str(root)+'_complete.zip').read_bytes())=='14db42855a75e35a5a4d400cc984702cc9d9edb0266a7efa628ec5726dd9a5be'
        clouds,y,ids=raw(root)
        with np.load(path) as b:
            np.testing.assert_array_equal(ids,b['ids'])
            np.testing.assert_array_equal(y,b['labels'])
            assert np.unique(y,return_counts=True)[1].tolist()==[4]*8
        return path,clouds,ids,y
    path=BASE/'unpacked'/(ds+'_dev.zip')
    meta=json.loads((ROOT.parent/'xyz_joint_20261226'/(ds+'_split.json')).read_bytes())
    train=Path(os.environ['M']) if ds=='modelnet' else Path(os.environ['A'])/'sources/training_objectdataset.h5'
    assert digest(train.read_bytes())==meta['source_sha256']
    assert digest(path.read_bytes())==json.loads((BASE/'unpacked'/(ds+'_receipt.json')).read_bytes())['archive_sha256']
    with np.load(path) as b:
        ids,y=b['ids'],b['labels']
    assert ids.tolist()==meta['development'] and not set(ids).intersection(meta['reserved'])
    return path,load(ds,train,ids)[ids],ids,y


def build(ds):
    path,clouds,ids,y=source(ds)
    n=2048 if ds=='shapenet' else 1024
    ops={**dev.functions(),**dev.functions(True)}
    camera=camera_ops(o3d)
    camera['ORIG_NUM']=n
    assert tuple(ops)==KINDS[1:-2]
    with np.load(path) as old:
        known={k:old[k] for k in old.files if k in KINDS}
    arrays={s:{k:[] for k in KINDS[1:]} for s in (1,3,5)}
    with TemporaryDirectory() as tmp:
        ply=str(Path(tmp)/'surface.ply')
        camera['get_meshes']=lambda _:[ply]
        for i,(uid,x) in enumerate(zip(ids,clouds)):
            uid=int(uid)
            order=np.random.default_rng([dev.SEED,uid]).permutation(2048)
            np.testing.assert_array_equal(x[order[:n]],known['original'][i])
            o3d.utility.random.seed(dev.SEED+uid)
            mesh=camera['create_mesh'](x)
            assert mesh.has_triangles() and o3d.io.write_triangle_mesh(ply,mesh)
            for k in KINDS[1:]:
                stream=(dev.DEFORM if k in dev.DEFORM else dev.KINDS if k in dev.KINDS else KINDS).index(k)
                size=2*n if k=='density_inc' else n
                for s in arrays:
                    np.random.seed([dev.SEED,uid,stream])
                    if k in ops:
                        ops[k].__globals__['ORIG_NUM']=size
                        pts=ops[k](x[order[:size]].copy(),s).astype(np.float32)
                    else:
                        pts,=camera[k](s)
                        for retry in range(1,4):
                            if s==5 or np.ptp(pts,axis=0).max()>0:
                                break
                            # Keep the same object's RNG stream and retain the rejected camera output.
                            tag=f'{ds}_{uid}_{k}_{s}_degenerate_{retry}'
                            with (DEST/(tag+'.npy')).open('xb') as f:
                                np.save(f,pts,allow_pickle=False)
                            print('CAMERA_RETRY',tag,digest(pts.tobytes()),flush=True)
                            pts,=camera[k](s)
                    assert pts.ndim==2 and pts.shape[1]==3 and pts.dtype==np.float32 and np.isfinite(pts).all()
                    assert np.ptp(pts,axis=0).max()>0,(ds,uid,k,s)
                    if s==5 and k in known:
                        np.testing.assert_array_equal(pts,known[k][i],err_msg=str((ds,k,uid)))
                    arrays[s][k].append(pts)
            if i%10==0 or i+1==len(ids):
                print(ds,i+1,len(ids),'verified',flush=True)
    for s,rows in arrays.items():
        if s==5 and ds!='shapenet':
            assert set(known)==set(KINDS)
            continue
        data=dict(ids=ids,labels=y,original=known['original'],**{k:np.stack(v) for k,v in rows.items()})
        out=DEST/f'{ds}_{s}.npz'
        with out.open('xb') as f:
            np.savez_compressed(f,**data)
        with ZipFile(out) as z:
            assert z.testzip() is None
        print(out,digest(out.read_bytes()),{k:a.shape for k,a in data.items()},flush=True)


if __name__=='__main__':
    assert __debug__ and np.__version__=='2.4.6'
    for name in sys.argv[1:] or ('modelnet','scan','shapenet'):
        build(name)
