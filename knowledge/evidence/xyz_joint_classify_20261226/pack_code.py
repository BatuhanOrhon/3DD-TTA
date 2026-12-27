"""Collect the import closure, including the deferred pose code and gate data."""
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo

from knowledge.evidence.xyz_joint_classify_20261226 import worker
from scripts.diagnose_decoded_spectral import apply_backend_policy

base=Path.cwd()
names={'knowledge/evidence/scan_priors_20261220/priors.py',
       'knowledge/evidence/cloudfixer_rotation_refocus_20261122/frame_check.py',
       'classifier_backbones.py','cfgs/submit_scan.json','cfgs/lion_scan_surface_assets.json'}
for mod in list(sys.modules.values()):
    f=getattr(mod,'__file__',None)
    if f and Path(f).is_file() and Path(f).resolve().is_relative_to(base):
        names.add(str(Path(f).resolve().relative_to(base)))
out=Path(sys.argv[1])
with ZipFile(out,'x') as z:
    for f in sorted(names):
        assert f.endswith(('.json','.py')) and not f.startswith('result/')
        z.writestr(ZipInfo(f),Path(f).read_bytes(),compress_type=ZIP_DEFLATED)
print(len(names),sha256(out.read_bytes()).hexdigest())
