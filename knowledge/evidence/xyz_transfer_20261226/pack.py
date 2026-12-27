"""Combine the local experiment with the reviewed ShapeNet support on the shared branch."""
from hashlib import sha256
from pathlib import Path
import subprocess
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import sys, json
P=Path(__file__).parent
REV='a544d122617c57ea12caa2c4703f725e83e76818'
BASE=P.parent/'xyz_joint_classify_20261226'
EXTRA=['cfgs/tta_shapenet.yaml','cfgs/dataset_configs/ShapeNetCore.yaml',
       'knowledge/evidence/shapenet_20261226/audit.json','knowledge/evidence/shapenet_flow_20261226/smoke.json',
       'scripts/run_shapenet_c.py','scripts/shapenet_assets.py','scripts/shapenet_inference.py',
       'scripts/run_pointda10_scannet_t50.py','scripts/verify_multibackbone_pointmae_parity.py']
for d in ('models_mate','utils_mate'):
    EXTRA.extend(n for n in subprocess.check_output(['git','ls-tree','-r','--name-only',REV,d],text=True).splitlines()
                 if n.endswith('.py') and n.count('/')==1)


def pack(prev,dest,parent=None):
    assert sha256(prev.read_bytes()).hexdigest()==json.loads((BASE/'transfer_half.json').read_bytes())['source']
    with ZipFile(prev) as z:
        files={f:Path(f).read_bytes() for f in z.namelist() if not f.endswith('pack_code.py')}
    for f in EXTRA:
        files[f]=subprocess.check_output(['git','show',REV+':'+f])
    for name in ('camera.py','report.py','scores.py','worker.py'):
        files[str((P/name).resolve().relative_to(Path.cwd()))]=(P/name).read_bytes()
    if parent:
        assert json.loads(parent.read_bytes())['datasets']==['shapenet']
        files['parent.json']=parent.read_bytes()
        f=P/'pose.py'
        files[str(f.resolve().relative_to(Path.cwd()))]=f.read_bytes()
    with ZipFile(dest,'x') as z:
        for name,body in sorted(files.items()):
            assert name.endswith(('.py','.yaml','.json')) and not name.startswith('/')
            z.writestr(ZipInfo(name),body,compress_type=ZIP_DEFLATED)
    print(len(files),sha256(dest.read_bytes()).hexdigest())


if __name__=='__main__':
    pack(*map(Path,sys.argv[1:]))
