"""Combine the current workers with the same reviewed ShapeNet support as the CF30 control."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from knowledge.evidence.xyz_transfer_20261226 import pack
from .audit import BASE, ROOT, digest

EXTRA={
    'xyz_pose52_20261228':['worker.py'],
    'xyz_pose_20261227':['rotation.py'],
    'xyz_pairs_20261227':['pairs.py','report.py','reference.json','worker.py'],
    'xyz_time_20261227':['pilot.py','selector.py','worker.py'],
    'xyz_repair_20261226':['worker.py','rules.py','tables.py'],
    ROOT.name:['audit.json','tables.py','worker.py'],
}


def build(out,shape=False,low=False,lion=False):
    assert sum([shape,low,lion])<=1
    extra={study:list(names) for study,names in EXTRA.items()}
    if low:
        extra[ROOT.name].append('low.py')
    if shape:
        extra['xyz_repair_20261226']+=['cross.py','policy.py']
        extra[ROOT.name].append('shape.py')
    with TemporaryDirectory() as tmp:
        core=Path(tmp)/'core.zip'
        if lion:
            core=BASE.parent/'xyz_channels_20261228/xyz_channels.zip'
            assert digest(core.read_bytes())=='05dad9a0afb2b2955bfd34b7f42e8320b1e5f9d172aa14b97d090cf65da74e4f'
            extra={ROOT.name:['tables.py','lion.py']}
        else:
            pack.pack(BASE/'half.zip',core)
        with ZipFile(core) as z:
            files={k:z.read(k) for k in z.namelist()}
    for study,names in extra.items():
        for name in names:
            f=Path('knowledge/evidence')/study/name
            assert str(f) not in files
            files[str(f)]=f.read_bytes()
    with ZipFile(out,'x') as z:
        for name,body in sorted(files.items()):
            if name.endswith('.py'):
                compile(body,name,'exec')
            z.writestr(ZipInfo(name),body,compress_type=ZIP_DEFLATED)
    print(len(files),digest(out.read_bytes()),out)


if __name__=='__main__':
    build(Path(sys.argv[1]),'--shape' in sys.argv,'--low' in sys.argv,'--lion' in sys.argv)
