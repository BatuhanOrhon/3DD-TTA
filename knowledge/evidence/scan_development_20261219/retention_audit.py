"""Replay Scan source retention and check whether Rotation changed shape before adaptation."""
from pathlib import Path
from zipfile import ZipFile
import io
import json
import sys

import numpy as np

from knowledge.evidence.scan_development_20261219 import compare as c


def geometry(root, panel):
    folder = c.ROOT if panel=='pilot' else c.ROOT/panel
    receipt = json.loads((folder/'receipt.json').read_bytes())
    path = root/receipt['local']
    if c.v.g.report.file_sha(path)!=receipt['sha256']:
        raise ValueError('Wrong archive')
    with ZipFile(path) as z:
        payload = z.read('proof/pilot.zip')
    if c.v.g.sha(payload)!=receipt['data']:
        raise ValueError('Wrong input data')
    with ZipFile(io.BytesIO(payload)) as inp:
        def cloud(k):
            x = np.load(io.BytesIO(inp.read(k+'.npy')),allow_pickle=False).astype(float)
            x -= x.mean(1,keepdims=True)
            return x/np.linalg.norm(x,axis=(1,2),keepdims=True)
        x,y = cloud('original'),cloud('rotation')
    u,_,vt = np.linalg.svd(x.transpose(0,2,1) @ y)
    rotation = u @ vt
    residual = np.linalg.norm(x @ rotation-y,axis=(1,2))

    def gap(a):
        s = np.linalg.eigvalsh(a.transpose(0,2,1) @ a)
        return np.diff(s,axis=1).min(1)/s[:,2]

    change = abs(gap(x)-gap(y))
    if not (np.all(np.linalg.det(rotation)>0) and residual.max()<1e-6 and change.max()<1e-6):
        raise ValueError('Inconsistent rigid input pairs')
    print(panel,len(x),'max residual',residual.max(),'max gap change',change.max())


def compare(data, conditions, n):
    def values(arm,seeds):
        return np.array([[[data[k,h,arm,s] for k in conditions] for s in seeds] for h in c.v.HEADS])
    zero = values('zero',[0])
    cf = values('cf30',[0,1,2])
    source = values('source',[0,1,2])
    if not np.all(source==source[:,:1]):
        raise ValueError('Unstable source decisions')
    loss = source[:,0] & ~zero[:,0]
    for head,bad,hits in zip(c.v.HEADS,loss,cf.sum(1),strict=True):
        print(head,'zero losses by CF30 hits (0-3)',np.bincount(hits[bad],minlength=4))
    # Average over readouts, seeds and conditions before resampling objects.
    delta = 100*(zero.astype(float)-cf).mean((0,1,2))
    assert delta.shape==(n,)
    draws = np.random.default_rng(20261219).integers(n,size=(10000,n))
    print(n,'objects, zero minus CF30 (pp)',delta.mean(),np.quantile(delta[draws].mean(1),[.025,.975]))


def audit(root):
    base = c.load(root,'pilot')
    deform = c.load(root,'deformation')
    c.extend(deform,c.load(root,'deformation_more'),'deformation_more')
    clean = c.clean_pool([base,c.load(root,'repeat'),deform])
    c.extend(base,c.load(root,'completion'),'completion')
    kinds = base[0]['conditions'][1:] + list(c.EXTRA)
    assert len(kinds)==len(set(kinds))==15
    for name in ('pilot','repeat'):
        geometry(root,name)
    compare(clean,['original'],240)
    compare(base[1],kinds,60)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
