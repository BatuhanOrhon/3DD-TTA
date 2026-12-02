"""Test the canonical CUDA FPS on original/reframed archived geometry; no head or diffusion."""
import csv
import json
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import torch
from pointnet2_ops.pointnet2_utils import furthest_point_sample
from scripts.run_scan_native_frame import load_candidates, observation_frame, published_cloud
from scripts import run_cloudfixer_scan as scan, report_scan_t50 as report

root=Path('/content/scan_frame_20261202')
out=Path('/content/drive/MyDrive/thesis/result/scanobjectnn_c/native_frame_replay/scan-frame-20261202-r1')
directory=root/'assets/datasets/scanobjectnn_c'
labels=report.labels_from((directory/'label.npy').read_bytes())
assert report.file_sha(root/'cf.zip')==report.CF_ARCHIVE_SHA
assert report.file_sha(root/'t50.zip')=='1450012b5c76bf9d9739670fe89d519c9cbbc0deb00b7155af34452abfd0e25b'
assert torch.cuda.mem_get_info()[0] > 3 * 2**30 and 'A100' in torch.cuda.get_device_name()
fields=['condition','id','geometry','points','cutoff_unit','cutoff_restored','cutoff_membership_flips','fps_sequence_changed','fps_multiset_replacements']
with ZipFile(root/'cf.zip') as cf,ZipFile(root/'t50.zip') as t50,(root/'fps.csv').open('x') as f:
    writer=csv.writer(f);writer.writerow(fields)
    for cond in report.CORRUPTIONS:
        raw=scan.load_points(directory,cond)
        center,radius=observation_frame(raw)
        for ids in report.blocks(report.BLOCK):
            assert time.time()<1796223600
            candidates,_=load_candidates(t50,root,cond,ids,labels,raw.shape[1])
            blocks=[]
            for start in range(0,len(ids),4):
                sub=ids[start:start+4]
                b=published_cloud(cf,cond,int(sub[0]))
                report.check_ids(b,sub,labels,cond)
                blocks.append(b['repaired'])
            for arm,cloud in [('cf',np.concatenate(blocks))]+[(f't{step}',candidates[:,j]) for j,step in enumerate((20,10,0))]:
                src=torch.from_numpy(np.ascontiguousarray(cloud)).cuda()
                dest=torch.from_numpy(np.ascontiguousarray(cloud*radius[ids]+center[ids])).cuda()
                sels=[];cuts=[]
                for x in (src,dest):
                    sels.append(furthest_point_sample(x,1024).cpu().numpy())
                    cuts.append((x.square().sum(2)<=1e-3).cpu().numpy())
                for j,i in enumerate(ids):
                    a,b=sels[0][j],sels[1][j]
                    delta=np.bincount(a,minlength=cloud.shape[1])-np.bincount(b,minlength=cloud.shape[1])
                    writer.writerow([cond,int(i),arm,cloud.shape[1],int(cuts[0][j].sum()),int(cuts[1][j].sum()),int((cuts[0][j]!=cuts[1][j]).sum()),int(not np.array_equal(a,b)),int(abs(delta).sum()//2)])
        print('FPS_CHECK',cond,flush=True);f.flush()
data=(root/'fps.csv').read_bytes()
assert len(data.splitlines())==1+4*581*15
(out/'fps.csv').write_bytes(data)
assert (out/'fps.csv').read_bytes()==data
print('FPS_DONE',report.sha(data),flush=True)
