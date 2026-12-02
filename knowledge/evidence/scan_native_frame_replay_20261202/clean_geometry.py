"""Symmetric squared Chamfer of original archived repairs to each object's clean scan."""
import csv,hashlib,io,json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree

root=Path('/content/scan_frame_20261202')
drive=Path('/content/drive/MyDrive/thesis/result/scanobjectnn_c/native_frame_replay/scan-frame-20261202-r1')
assets=root/'assets'
spec=json.loads((assets/'manifest.json').read_bytes())
assert hashlib.sha256((assets/'manifest.json').read_bytes()).hexdigest()=='718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97'
def source(name):
    name='datasets/scanobjectnn_c/'+name
    b=(assets/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==spec['files'][name]['sha256']
    return np.load(io.BytesIO(b),allow_pickle=False)
def unit(x):
    xyz=x-x.mean(axis=1,keepdims=True)
    radius=np.linalg.norm(xyz,axis=-1).max(1)
    assert np.isfinite(radius).all() and (radius>0).all()
    return xyz/radius[:,None,None]
def cd(a,at,b,bt):
    return (np.mean(at.query(b)[0]**2)+np.mean(bt.query(a)[0]**2))*.5

clean=unit(source('data_original.npy'))
labels=source('label.npy').reshape(-1)
assert len(clean)==len(labels)==581
trees=[cKDTree(x) for x in clean]
fields=('condition','id','label','input','input_next_object','cf','t20','t10','t0')
tmp=root/'clean_geometry.csv'
with ZipFile(root/'cf.zip') as cf,ZipFile(root/'t50.zip') as t50,tmp.open('x') as f:
    wr=csv.writer(f,lineterminator='\n');wr.writerow(fields)
    cfg=json.loads(t50.read('config.json'))
    kinds=sorted(n[len('data_'):-len('_5.npy')] for n in spec['datasets']['scanobjectnn_c']['files'] if n.endswith('_5.npy'))
    assert len(kinds)==15
    for kind in kinds:
        raw=unit(source(f'data_{kind}_5.npy'))
        for start in range(0,len(raw),32):
            name=f'geometry_{kind}_{start:04}.npz'
            b=(root/'geometry'/name).read_bytes()
            assert hashlib.sha256(b).hexdigest()==t50.read('store/'+name+'.sha256').decode().strip()
            with np.load(io.BytesIO(b),allow_pickle=False) as t:
                ids=np.arange(start,min(start+32,len(raw))); clouds=t['clouds']
                assert np.array_equal(t['ids'],ids) and np.array_equal(t['labels'],labels[ids])
                assert t['probe_indices'].tolist()==[20,10,0]
            for j,i in enumerate(ids):
                if i%4==0:
                    key=f'geo_{kind}_{i:04}'
                    m=json.loads(cf.read(key+'.json'));b=cf.read('data_'+m['sha256']+'.npz')
                    assert hashlib.sha256(b).hexdigest()==m['sha256'] and m['key']==key
                    with np.load(io.BytesIO(b),allow_pickle=False) as v:
                        a=np.arange(i,min(i+4,len(raw)))
                        assert np.array_equal(a,v['ids']) and np.array_equal(labels[a],v['labels'])
                        assert np.allclose(raw[a],v['frame'],rtol=3e-5,atol=3e-5)
                        c=v['repaired']
                target,tree=clean[i],trees[i];given=raw[i];gt=cKDTree(given)
                other=(i+1)%len(raw)
                vals=[cd(given,gt,target,tree),cd(given,gt,clean[other],trees[other])]
                for x in [c[i%4],*clouds[j]]:
                    assert np.isfinite(x).all() and abs(float(np.linalg.norm(x,axis=-1).max())-1)<1e-4
                    vals.append(cd(x,cKDTree(x),target,tree))
                wr.writerow([kind,int(i),int(labels[i]),*vals])
        f.flush();print('CLEAN_GEOMETRY_CONDITION',kind,flush=True)
assert len(tmp.read_bytes().splitlines())==8716
dest=drive/tmp.name
dest.write_bytes(tmp.read_bytes())
assert dest.read_bytes()==tmp.read_bytes()
print('CLEAN_GEOMETRY_DONE',hashlib.sha256(tmp.read_bytes()).hexdigest(),flush=True)
