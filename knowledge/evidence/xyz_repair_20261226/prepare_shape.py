"""Read bounded, selected Wavefront OBJ coordinates only. No material or texture paths are opened."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import time
import numpy as np


def sample(b,seed,count=2048):
    verts=[]
    faces=[]
    for line in b.splitlines():
        f=line.split(b'#')[0].split()
        if not f:continue
        if f[0]==b'v':
            if len(f)<4:raise ValueError('vertex')
            verts.append(tuple(float(x) for x in f[1:4]))
        if f[0]==b'f':
            ids=[int(x.split(b'/')[0]) for x in f[1:]]
            if not (3<=len(ids)<=64) or 0 in ids:raise ValueError('face')
            ids=[j-1 if j>0 else len(verts)+j for j in ids]
            faces.extend((ids[0],ids[j-1],ids[j]) for j in range(2,len(ids)))
        if len(faces)>800000 or len(verts)>800000:raise ValueError('too large')
    v=np.asarray(verts)
    idx=np.asarray(faces)
    if not len(idx) or idx.min()<0 or idx.max()>=len(v) or not np.isfinite(v).all():raise ValueError('mesh')
    a=v[idx[:,0]]
    u=v[idx[:,1]]-a
    w=v[idx[:,2]]-a
    area=np.linalg.norm(np.cross(u,w),axis=1)
    if not np.isfinite(area.sum()) or area.sum()<=0:raise ValueError('area')
    rng=np.random.default_rng(seed)
    i=rng.choice(len(idx),size=count*8,p=area/area.sum())
    r,s=rng.random((2,len(i),1))
    t=np.sqrt(r)
    pool=(a[i]+t*((1-s)*u[i]+s*w[i])).astype('float32')
    d=np.full(len(pool),np.inf,np.float32)
    chosen=np.empty(count,np.int64)
    j=0
    for k in range(count):
        chosen[k]=j
        diff=pool-pool[j]
        np.minimum(d,np.einsum('ij,ij->i',diff,diff),out=d)
        j=int(d.argmax())
    x=pool[chosen]
    if len(np.unique(x,axis=0))!=count:raise ValueError('duplicate')
    x-=x.mean(0)
    x/=np.linalg.norm(x,axis=1).max()
    if not np.isfinite(x).all():raise ValueError('nonfinite')
    return x


def run(raw,choices,dest,deadline):
    for spec in choices:
        tag=spec['synset']
        p=dest/(tag+'.npz')
        if p.exists():raise FileExistsError(p)
        if time.time()>deadline:raise TimeoutError()
        path=raw/(tag+'.zip')
        print('OPEN',tag,path.stat().st_size,flush=True)
        good=[];bad=[];clouds=[]
        with ZipFile(path) as archive:
            names=archive.namelist()
            for row in spec['choices']:
                assert row['split']=='train' and row['synsetId']==tag
                name=tag+'/'+row['modelId']+'/models/model_normalized.obj'
                if names.count(name)!=1:
                    bad.append((row['id'],'missing or nonunique'));continue
                m=archive.getinfo(name)
                if not 0<m.file_size<=64*1024**2 or (m.external_attr>>16)&0o170000==0o120000:
                    bad.append((row['id'],'member type or size'));continue
                b=archive.read(name)
                seed=int(sha256(row['modelId'].encode()).hexdigest()[:16],16)
                try:
                    x=sample(b,seed)
                except (ValueError,OverflowError) as error:
                    bad.append((row['id'],str(error)[:40]));continue
                clouds.append(x)
                good.append(dict(row,source_sha256=sha256(b).hexdigest(),seed=seed))
                print('SAMPLED',tag,len(good),flush=True)
                if len(good)==4:break
        print('COVERAGE',tag,len(good),len(bad),flush=True)
        with p.open('xb') as f:
            np.savez(f,xyz=np.asarray(clouds,dtype=np.float32).reshape(-1,2048,3),label=spec['label'],
                     records=json.dumps(good),errors=json.dumps(bad))
        print('TRAIN_BLOCK',tag,sha256(p.read_bytes()).hexdigest(),flush=True)
    print('RAW_TRAIN_DONE',flush=True)
