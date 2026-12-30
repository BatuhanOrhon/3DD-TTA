"""One new t60 path per object. Prior B1 pose-off blocks are read only after scoring."""
from io import BytesIO
from pathlib import Path
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from knowledge.evidence.xyz_time_20261227 import pilot
from knowledge.evidence.xyz_time_20261227.pilot import KINDS, x, digest
from knowledge.evidence.xyz_pose_20261227.rotation import degrees

METHODS = ('surface52',)
GRID = x.diffusion.grid(steps=8,start=60)
POSE = min(GRID,key=lambda index:abs(index-50))
NOTES = 'One surface PCA test at actual t52. The matched t60 pose-off logits are from two archived runs.'
ARCHIVES = {
    'xyz_time_20261227': ('20261227T165840Z_xyz_time','f25a00efc21cfc5e4db5cdc2b4aaece84cda76214a477932c9def56163da60a5'),
    'xyz_short_20261227': ('20261227T224623Z_xyz_short2','48320dc6c6f7ebf95500e0d4eac2985c122e4975bf39d40aed2eda25b8c79037'),
}


def settings():
    assert GRID==[60,52,45,38,30,22,15,8,0] and POSE==52
    return dict(grid=GRID,pose=POSE,noise=0,archives={k:list(v) for k,v in ARCHIVES.items()})


def select(panel,stride,ds):
    assert len(panel['ids'])==120 and len(set(panel['ids']))==120
    return np.arange(120)


@torch.no_grad()
def predict(env,ds,raw,kind,key,guard,device='cuda'):
    guard()
    y,mask,idx = x.read_input(raw,0,kind,key,env[1],device)
    angle = []
    def rotate(index,q,ref):
        if index!=POSE:
            return None
        assert ref is y and not angle
        # Call the original proposal directly. OutputPose.update has a hard-coded t50 trigger.
        r = x.OutputPose(y,mask,idx,x.SURFACE_ARM).pca(q,{'index':index})
        angle.append(0. if r is None else float(degrees(r.double().cpu().numpy())))
        return r
    with x.source.deterministic_proximal(), patch.object(x.diffusion,'proximal_chamfer',x.gradient):
        if device=='cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        with patch.object(env[0],'phi',wraps=env[0].phi) as phi:
            out,meta = x.diffusion.sample(env[0],y,mask,torch.zeros_like(y),steps=8,start=60,tau=.1,
                retained=.95,probe_indices=GRID[-3:],output_rotation=rotate)
            assert meta['indices']==GRID and meta['candidate_indices']==GRID[-3:]
            assert phi.call_count==meta['denoiser_calls']==9 and len(angle)==1
        logits = pilot.classify(env,ds,out)
        if device=='cuda':
            torch.cuda.synchronize()
        seconds = time.monotonic()-start
        peak = torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0.
    return dict(logits=[logits],seconds=[seconds],peak_mib=[peak],calls=[9],angle=angle)


def validate(b,ds,k,ids,labels):
    pilot.check(b,ds,k,ids,labels,METHODS)
    angle = b['angle']
    assert angle.shape==(120,1) and np.isfinite(angle).all()
    assert ((angle==0)|((angle>=4.999)&(angle<=30.001))).all()


def paired_blocks(ds,parts):
    logits = {k:np.zeros_like(b['logits']) for k,b in parts.items()}
    filled = {k:np.zeros(120,dtype=bool) for k in parts}
    for name,(rid,h) in ARCHIVES.items():
        file = rid+'_complete.zip'
        path = Path('/content')/file
        if not path.is_file():
            path = Path('result/preparation')/name/file
        assert digest(path)==h
        with ZipFile(path) as z:
            for k,b in parts.items():
                with np.load(BytesIO(z.read(ds+'/'+k+'.npz')),allow_pickle=False) as old:
                    take = np.searchsorted(b['ids'],old['ids'])
                    assert not filled[k][take].any()
                    for f in ('ids','labels','keys'):
                        np.testing.assert_array_equal(b[f][take],old[f])
                    j = list(old['methods']).index('zero_60')
                    logits[k][take,0] = old['logits'][:,j]
                    filled[k][take] = True
    assert all(mask.all() for mask in filled.values())
    return {k:dict(b,methods=(*METHODS,'off60'),logits=np.concatenate((b['logits'],logits[k]),axis=1))
            for k,b in parts.items()}


def tables(rid,ds,parts):
    return pilot.paired(rid,ds,paired_blocks(ds,parts))


if __name__=='__main__':
    pilot.main(sys.modules[__name__])
