"""Small ShapeNet pilot from SHREC training only. No inference on official test data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import numpy as np
import open3d as o3d
import scipy
from scripts import prepare_scan_development as dev
from scripts.prepare_scan_completion import camera_ops
from .receive import raw

SIZES=dict(original=2048,gaussian=2048,background=2150,rotation=2048,cutout=1748,
           distortion_rbf=2048,occlusion=2048,lidar=768)


def build(root):
    xyz,y,ids=raw(root)
    ops=dev.functions()
    ops.update(dev.functions(True))
    camera=camera_ops(o3d)
    camera['ORIG_NUM']=2048
    arrays={k:[] for k in SIZES}
    with TemporaryDirectory() as tmp:
        path=str(Path(tmp)/'train.ply')
        camera['get_meshes']=lambda _:[path]
        for i,uid in enumerate(ids):
            uid=int(uid)
            order=np.random.default_rng([dev.SEED,uid]).permutation(2048)
            clean=xyz[i,order]
            arrays['original'].append(clean)
            for k in list(SIZES)[1:-2]:
                stream=(dev.DEFORM if k in dev.DEFORM else dev.KINDS).index(k)
                np.random.seed([dev.SEED,uid,stream])
                ops[k].__globals__['ORIG_NUM']=2048
                arrays[k].append(ops[k](clean.copy(),5).astype('float32'))
            o3d.utility.random.seed(dev.SEED+uid)
            mesh=camera['create_mesh'](xyz[i])
            assert mesh.has_triangles() and o3d.io.write_triangle_mesh(path,mesh)
            for j,k in enumerate(('occlusion','lidar'),14):
                np.random.seed([dev.SEED,uid,j])
                cloud,=camera[k](5)
                arrays[k].append(cloud)
            print('RENDERED',i+1,uid,flush=True)
    for k,v in arrays.items():
        a=arrays[k]=np.stack(v)
        assert a.shape==(32,SIZES[k],3) and a.dtype==np.float32 and np.isfinite(a).all()
        assert (np.ptp(a,axis=1).max(1)>0).all()
    assert (ids>=0).all() and (ids<100000).all()
    out=root.parent/'shape'/'train.npz'
    with out.open('xb') as f:np.savez_compressed(f,ids=ids,labels=y,**arrays)
    receipt=dict(archive=out.name,source=root.name,sha256=dev.sha(out.read_bytes()),sizes=SIZES,
                 numpy=np.__version__,scipy=scipy.__version__,open3d=o3d.__version__,
                 generator=dev.GEN,pygem=dev.PYGEM,seed=dev.SEED,severity=5)
    with (out.parent/'receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
    print('PANEL_READY',receipt,flush=True)


if __name__=='__main__':build(Path(sys.argv[1]))
