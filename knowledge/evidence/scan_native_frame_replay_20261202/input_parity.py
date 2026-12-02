"""Run the exact published __getitem__ with each input seed schedule on Scan severity 5."""
import argparse, ast, hashlib, io, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
import numpy as np

def method_nodes(src):
    dataset=next(node for node in ast.parse(src).body if isinstance(node,ast.ClassDef) and node.name=='ModelNet40C')
    return [n for n in dataset.body if isinstance(n,ast.FunctionDef) and n.name=='__getitem__']

def compare(args):
    package,kind,ci=args
    with ZipFile(package) as archive:
        manifest=archive.read('manifest.json')
        assert hashlib.sha256(manifest).hexdigest()=='718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97'
        spec=json.loads(manifest)
        with ZipFile(io.BytesIO(archive.read('official.zip'))) as official:
            sources={}
            for name in ('datasets/dataloader.py','utils/pc_utils.py'):
                b=official.read(name)
                assert hashlib.sha256(b).hexdigest()==spec['official_files'][name]
                sources[name]=b
        def arr(name):
            name='datasets/scanobjectnn_c/'+name
            b=archive.read(name)
            assert hashlib.sha256(b).hexdigest()==spec['files'][name]['sha256']
            return np.load(io.BytesIO(b))
        xyz=arr('data_'+kind+'_5.npy')
        labels=arr('label.npy')
    ns=dict(np=np,NUM_POINTS=1024)
    functions=[n for n in ast.parse(sources['utils/pc_utils.py']).body if isinstance(n,ast.FunctionDef) and n.name in ('rotate_pc','scale','scale_to_unit_cube','rotate_shape','farthest_point_sample_np')]
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions+method_nodes(sources['datasets/dataloader.py']),type_ignores=[])),'official','exec'),ns)
    data=type('Scan',(),dict(pc_list=xyz,label_list=labels,corruption=kind,rotate=True,jitter=False,random_rotation=False,subsample=2048))()
    seen=0;valid=0
    for i in range(len(xyz)):
        if i%4==0:cf_rng=np.random.RandomState((ci+1)*len(xyz)+i).get_state()
        np.random.set_state(cf_rng)
        first=ns['__getitem__'](data,i)
        cf_rng=np.random.get_state()
        np.random.seed(i)
        second=ns['__getitem__'](data,i)
        seen+=all(np.array_equal(x,y) for x,y in zip(first,second))
        valid+=int(first[2].sum())
    assert seen==len(xyz)==581
    return dict(condition=kind,n=len(xyz),points=xyz.shape[1],identical_xyz_label_mask_index=seen,total_valid=valid)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('assets');p.add_argument('output')
    a=p.parse_args()
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    from research_artifacts import CORRUPTIONS
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(compare,[(a.assets,k,i) for i,k in enumerate(CORRUPTIONS)]))
    Path(a.output).write_text(json.dumps(results,indent=2)+'\n')
    print('identical',sum(r['identical_xyz_label_mask_index'] for r in results))
