"""Add five missing corruptions and three alternate-sampling controls to the fixed Scan training pilot."""
import argparse
import ast
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import prepare_scan_development as dev


KINDS = ('original', *dev.DEFORM[1:], 'occlusion', 'lidar', 'cutout', 'density')


def camera_ops(o3d):
    script = dev.ROOT/'datasets_mate/create_corrupted_dataset.py'
    if dev.sha(script.read_bytes()) != dev.GEN or o3d.__version__ != '0.19.0':
        raise ValueError('Changed generator or Open3D release')
    src = script.read_text()
    # Keep native pinhole depth rendering. Disable the separate interactive preview only.
    for old,new in [
        ('viewer.create_window(width=window_width, height=window_height)',
         'if not viewer.create_window(width=window_width, height=window_height, visible=False):\n        raise RuntimeError("No renderer")'),
        ('control.convert_from_pinhole_camera_parameters(camera_parameters)',
         'if not control.convert_from_pinhole_camera_parameters(camera_parameters):\n        raise RuntimeError("Camera mismatch")'),
        ('viewer.destroy_window()', 'viewer.destroy_window()\n    if np.asarray(depth).shape != (720,1080):\n        raise ValueError("Depth dimensions")'),
        ('pcd_o3d, depth=9)', 'pcd_o3d, depth=9, n_threads=1)'),
    ]:
        if src.count(old) != 1:
            raise ValueError('Unexpected renderer')
        src = src.replace(old,new)
    functions = {'get_points','set_points','normalize','appendSpherical_np','appendCart_np',
                 'create_mesh','occlusion','occlusion_1','core_occlusion','random_pose','lidar_pose',
                 'get_default_camera_intrinsic','shuffle_data','simulate_lidar','lidar','load_mesh'}
    defs = [f for f in ast.parse(src).body if isinstance(f,ast.FunctionDef) and f.name in functions]
    if len(defs) != len(functions):
        raise ValueError('Incomplete camera dependencies')
    ops = dict(np=np,o3d=o3d,args=None,ORIG_NUM=1024,visualize_point_cloud=lambda _: None)
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(script),'exec'),ops)
    return ops


def cameras(x, ids, o3d):
    ops = camera_ops(o3d)
    results = {'occlusion':[], 'lidar':[]}
    with TemporaryDirectory() as tmp:
        path = str(Path(tmp)/'surface.ply')
        ops['get_meshes'] = lambda _: [path]
        for row in ids:
            o3d.utility.random.seed(dev.SEED + int(row))
            mesh = ops['create_mesh'](x[row])
            if not mesh.has_triangles() or not o3d.io.write_triangle_mesh(path,mesh):
                raise ValueError('Surface reconstruction failed')
            for j,k in enumerate(results,14):
                np.random.seed([dev.SEED,int(row),j])
                cloud, = ops[k](5)
                results[k].append(cloud)
            print('RENDERED',row,flush=True,file=sys.stderr)
    return {k:np.stack(v) for k,v in results.items()}


def alternate(x, ids):
    ops = dev.functions()
    results = {'original':[], 'cutout':[], 'density':[]}
    for row in ids:
        order = np.random.default_rng([dev.SEED,int(row),1]).permutation(2048)
        points = x[row,order[:1024]]
        results['original'].append(points)
        for kind in ('cutout','density'):
            np.random.seed([dev.SEED,int(row),dev.KINDS.index(kind)])
            ops[kind].__globals__['ORIG_NUM'] = 1024
            results[kind].append(ops[kind](points.copy(),5))
    return {k:np.stack(v) for k,v in results.items()}


def prepare(folder, dest):
    import open3d as o3d
    import scipy

    x,y = dev.read_h5(folder/'training_objectdataset.h5',dev.TRAIN,2309)
    pilot = json.loads((dev.ROOT/'knowledge/evidence/scan_development_20261219/development.json').read_bytes())
    ids,reserve = dev.split(y)
    if ids.tolist()!=pilot['ids'] or reserve.tolist()!=pilot['reserve'] or pilot['train']!=dev.TRAIN:
        raise ValueError('Wrong training split')
    data = dict(dev.clouds(x,ids,deformation=True))
    if not np.array_equal(data.pop('original'),np.stack([
            x[i,np.random.default_rng([dev.SEED,int(i)]).permutation(2048)[:1024]] for i in ids])):
        raise ValueError('Invalid primary sampling')
    data.update(alternate(x,ids))
    data.update(cameras(x,ids,o3d))
    spec = {k:pilot[k] for k in ('train','test','seed','generator','severity','ids','reserve')}
    spec.update(conditions=KINDS,alternate=['original','cutout','density'],pygem=dev.PYGEM,
                numpy=np.__version__,scipy=scipy.__version__,open3d=o3d.__version__,payloads={})
    arrays = {'ids':ids, 'labels':y[ids]}
    for k in KINDS:
        a = data[k]
        n = 768 if k=='lidar' else dev.SIZES.get(k,1024)
        if (a.shape!=(60,n,3) or a.dtype!=np.float32 or not np.isfinite(a).all()
                or np.any(np.ptp(a,axis=1).max(axis=1)<=0)):
            raise ValueError('Invalid cloud: '+k)
        arrays[k] = a
    with ZipFile(dest,'x') as z:
        for name,array in arrays.items():
            buf=io.BytesIO()
            np.save(buf,array,allow_pickle=False)
            if name in ('ids','labels') and dev.sha(buf.getvalue())!=pilot['payloads'][name+'.npy']:
                raise ValueError('Pilot identity mismatch')
            spec['payloads'][name+'.npy']=dev.sha(buf.getvalue())
            z.writestr(ZipInfo(name+'.npy'),buf.getvalue(),compress_type=ZIP_DEFLATED)
    spec.update(archive=dev.sha(dest.read_bytes()),bytes=dest.stat().st_size)
    print(json.dumps(spec,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('dest',type=Path)
    prepare(**vars(parser.parse_args()))
