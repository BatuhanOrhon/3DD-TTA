"""Audit the visible surface in the *training* renderer before the final pose and scaling."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
import sys
import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d
from knowledge.evidence.xyz_joint_20261226.panel import mn,dev
from scripts.prepare_scan_completion import camera_ops
from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text
from .receive import raw
from .geometry_check import pilot


def audit(ds,objects,ids,panels,limit):
    ops=camera_ops(o3d)
    ops['ORIG_NUM']=panels['occlusion'].shape[1]
    original=ops['occlusion_1']
    def capture(mesh,*args,**kwargs):
        verts=ops['get_points'](mesh)
        center=(verts.min(0)+verts.max(0))/2
        scale=2./(np.ptp(verts,axis=0).max()+1e-10)
        visible=original(mesh,*args,**kwargs)
        saved.append(visible/scale+center)
        return visible
    ops['occlusion_1']=capture
    stats=[]
    with TemporaryDirectory() as d:
        path=str(Path(d)/'surface.ply')
        ops['get_meshes']=lambda _:[path]
        for j in pilot(panels['labels'],ds)[:limit]:
            uid=int(ids[j])
            cloud=objects[j] if ds=='shapenet' else objects[uid]
            o3d.utility.random.seed(dev.SEED+uid)
            mesh=ops['create_mesh'](cloud)
            assert mesh.has_triangles() and o3d.io.write_triangle_mesh(path,mesh)
            saved=[]
            np.random.seed([dev.SEED,uid,14])
            output,=ops['occlusion'](5)
            seen,=saved
            # A repeat must first regenerate the archived observation.
            ref=panels['occlusion'][j]
            err=np.max(np.abs(output-ref))
            if err>2e-5:raise ValueError((ds,j,'camera replay',err))
            tree=cKDTree(np.unique(cloud,axis=0))
            spacing=np.median(tree.query(tree.data,k=2)[0][:,-1])
            assert spacing>0
            d=tree.query(seen)[0]/spacing
            reverse=cKDTree(seen).query(tree.data)[0]/spacing
            stats.append([np.mean(d>3),np.mean(d>5),np.mean(reverse<=3),np.median(d),np.percentile(d,90),err])
            print(ds,len(stats),flush=True,file=sys.stderr)
    a=np.array(stats)
    return dict(dataset=ds,n=len(stats),beyond_3_pct=round(a[:,0].mean()*100,2),
                beyond_5_pct=round(a[:,1].mean()*100,2),coverage_3_pct=round(a[:,2].mean()*100,2),
                median_distance=round(np.median(a[:,3]),3),median_p90=round(np.median(a[:,4]),3),
                max_replay_error=float(a[:,5].max()))


if __name__=='__main__':
    dg,mn_train,scan_train,folder=map(Path,sys.argv[1:5])
    count=int(sys.argv[5])
    rows=[]
    for ds in ('modelnet','scan','shapenet'):
        panel=folder.parent/'shape/train.npz' if ds=='shapenet' else dg/(ds+'_dev.zip')
        with np.load(panel) as p:
            if ds=='shapenet':
                with redirect_stdout(sys.stderr):pts,y,ids=raw(folder)
                np.testing.assert_array_equal(ids,p['ids'])
            else:
                pts=(mn.training(mn_train)[0] if ds=='modelnet' else dev.read_h5(scan_train,dev.TRAIN,2309)[0])
            rows.append(audit(ds,pts,p['ids'],p,count))
    print(csv_text(rows),end='')
