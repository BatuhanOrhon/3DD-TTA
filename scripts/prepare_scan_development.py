"""Prepare one of two disjoint OBJ_BG development panels. No benchmark test row becomes an input."""
import argparse
import ast
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import h5py
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from knowledge.evidence.scan_origin_audit_20261202.audit import SCAN_NAMES, cov_spectra

SEED = 20261219
TRAIN = 'd334dd3e44556606b0c38560a6a2ed6b191c2e2fe6588f22e3f154d5cbdf3cb1'
TEST = '4465e207202fe9375e3c58d2e13bf44bddc1baa1fcb6b123b82f99e55353e22e'
GEN = 'e3b2d5154903775ab5f7fab01a52e72bb57e4be4bba9041ac6c771cfdc0986b3'
PYGEM = '3547487dda2f9caa2ab624592b6093ac7a8e50b18d05036bb0c2374cb879c504'  # mathLab v2.0.5
DEFORM = ('original','distortion','distortion_rbf','distortion_rbf_inv')
NOISE = ('uniform', 'gaussian', 'impulse', 'upsampling')
KINDS = ('original', *NOISE, 'background', 'rotation', 'shear', 'cutout', 'density', 'density_inc')
SIZES = dict(upsampling=2048, background=1075, cutout=724, density=649)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read_h5(path, digest, n):
    if sha(path.read_bytes()) != digest:
        raise ValueError('Unrecognized original H5')
    with h5py.File(path, 'r') as f:
        x, y, mask = (f[k][:] for k in ('data', 'label', 'mask'))
    if (x.shape != (n,2048,3) or x.dtype != np.float32 or not np.isfinite(x).all()
            or y.shape != (n,) or y.dtype != np.int32 or set(y) != set(range(15))
            or mask.dtype != np.int32 or mask.shape != x.shape[:2]
            or not np.all((mask == -1) | (mask == y[:,None])) or not np.all((mask >= 0).any(1))):
        raise ValueError('Invalid OBJ_BG file')
    return x, y


def split(y, deformation=False):
    rng = np.random.default_rng(SEED)
    n = 16 if deformation else 12
    rows = np.stack([rng.permutation(np.flatnonzero(y == k))[:n] for k in range(15)])
    if rows.shape != (15,n) or len(np.unique(rows)) != 15*n:
        raise ValueError(f'Need {n} distinct training rows per class')
    if deformation:
        return np.sort(rows[:,12:].flatten()), np.sort(rows[:,:12].flatten())
    return (np.sort(rows[:,:4].flatten()), np.sort(rows[:,4:].flatten()))


def screen(train, test):
    a, b = (cov_spectra(x.astype(np.float64)) for x in (train, test))
    distance = cKDTree(b).query(a)[0].min()
    if distance <= 1e-8 or cKDTree(a).query_pairs(1e-8):
        raise ValueError('Inspect possible overlap before selecting rows')
    return float(distance)


def raw_counts(folder):
    manifest = json.loads((ROOT/'knowledge/evidence/scan_origin_audit_20261202/audit.json').read_bytes())
    data = {}
    for url, expected in manifest['manifest_source_sha256'].items():
        name = url.rsplit('/', 1)[-1]
        buf = (folder/name).read_bytes()
        if sha(buf) != expected:
            raise ValueError('Source list changed')
        data[name] = [s.split() for s in buf.decode().splitlines() if s.strip()]
    objects = {f'{s}_{i}.bin':(s, cls) for s,i,cls,_ in data['object_labels.txt']}
    rows = data['main_split.txt']
    train, test = set(), set()
    for path, cls, *tail in rows:
        if objects[path][1] != SCAN_NAMES[int(cls)] or tail not in ([], ['t']):
            raise ValueError('Bad publisher row')
        (test if tail else train).add(path)
    if len(train)+len(test)!=len(rows) or train & test:
        raise ValueError('Duplicate publisher object')
    a,b = ({objects[k][0] for k in group} for group in (train, test))
    blocked = {s.split('_')[0] for s in b | {r[0] for r in data['scannet_test.txt']}}
    possible = [objects[k][0] for k in train if objects[k][0].split('_')[0] not in blocked]
    return dict(train=len(train), test=len(test), shared_scenes=len(a&b), candidates=len(possible),
                candidate_scenes=len(set(possible)), mapped_to_h5=False)


def functions(deformation=False):
    source = (ROOT/'datasets_mate/create_corrupted_dataset.py').read_bytes()
    if sha(source) != GEN:
        raise ValueError('Generator changed')
    names = {k:(k+'_noise' if k in ('uniform','gaussian','background','impulse') else k)
             for k in KINDS[1:]}
    env = {'np':np}
    helpers = {'normalize'}
    if deformation:
        spec = importlib.util.find_spec('pygem')
        if not spec or not spec.origin:
            raise ValueError('Require mathLab/PyGeM v2.0.5')
        files = sorted(Path(spec.origin).parent.glob('*.py'))
        if sha(b''.join(p.name.encode()+b'\0'+p.read_bytes() for p in files))!=PYGEM:
            raise ValueError('Unexpected PyGeM source')
        from pygem import FFD, RBF
        env.update(FFD=FFD,RBF=RBF)
        names = dict(zip(DEFORM[1:], ('ffd_distortion','rbf_distortion','rbf_distortion_inv')))
        helpers.update(('distortion','distortion_2','core_distortion'))
    defs = [node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef)
            and node.name in {*names.values(),*helpers}]
    exec(compile(ast.Module(body=defs, type_ignores=[]), 'create_corrupted_dataset.py','exec'), env)
    return {k:env[v] for k,v in names.items()}


def clouds(x, ids, deformation=False):
    ops = functions(deformation)
    saved = np.random.get_state()
    try:
        points = {}
        for i in ids:
            perm = np.random.default_rng([SEED, int(i)]).permutation(2048)
            points[int(i)] = x[i,perm]
        for j,kind in enumerate(DEFORM if deformation else KINDS):
            size = 2048 if kind == 'density_inc' else 1024
            if j:
                ops[kind].__globals__['ORIG_NUM'] = size
            rows = []
            for i in ids:
                np.random.seed([SEED, int(i), j])
                cloud = points[int(i)][:size].copy()
                result = ops[kind](cloud,5) if j else cloud
                rows.append(result.astype(np.float32) if deformation else result)
            result = np.stack(rows)
            if (result.dtype != np.float32 or not np.isfinite(result).all()
                    or result.shape != (len(ids), SIZES.get(kind,1024), 3)):
                raise ValueError('Bad development geometry '+kind)
            yield kind, result
    finally:
        np.random.set_state(saved)


def main(folder, output, repeat=False, deformation=False):
    if repeat and deformation:
        raise ValueError('Only one development panel per archive')
    train, y = read_h5(folder/'training_objectdataset.h5', TRAIN, 2309)
    test, _ = read_h5(folder/'test_objectdataset.h5', TEST, 581)
    distance = screen(train, test)
    ids, reserve = split(y,deformation)
    if repeat:
        ids, reserve = reserve, ids
    report = dict(train=TRAIN, test=TEST, generator=GEN, raw=raw_counts(folder), min_distance=distance,
                  ids=ids.tolist(), reserve=reserve.tolist(), seed=SEED, severity=5, numpy=np.__version__,
                  counts=np.bincount(y).tolist(), conditions=DEFORM if deformation else KINDS, payloads={})
    if deformation:
        report.update(pygem=PYGEM)
    with ZipFile(output,'x') as z:
        def write(name, value):
            b = io.BytesIO()
            np.save(b, value, allow_pickle=False)
            data = b.getvalue()
            report['payloads'][name] = sha(data)
            z.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
        write('ids.npy', ids)
        write('labels.npy', y[ids])
        for k, v in clouds(train, ids, deformation):
            write(k+'.npy', v)
    with ZipFile(output) as z:
        if (z.testzip() is not None or set(z.namelist())!=set(report['payloads'])
                or any(sha(z.read(k))!=h for k,h in report['payloads'].items())):
            raise ValueError('Pilot inputs failed archive verification')
    report.update(archive=sha(output.read_bytes()), bytes=output.stat().st_size)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output',type=Path)
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument('--deformation',action='store_true',help='Prepare 60 fresh training rows for FFD and RBF.')
    panel.add_argument('--repeat',action='store_true',help='Use only the 120 rows reserved in the pilot manifest.')
    main(**vars(parser.parse_args()))
