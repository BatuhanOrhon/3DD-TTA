"""Receive and validate an immutable worker archive, even if the notebook stream stopped."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile
from knowledge.evidence.xyz_joint_classify_20261226.verify import verify

def extract(path,folder):
    with ZipFile(path) as z:
        members=z.infolist()
        assert 0<len(members)<256 and sum(m.file_size for m in members)<300*1024**2
        assert len(set(z.namelist()))==len(members)
        for m in members:
            key=Path(m.filename)
            assert not key.is_absolute() and '..' not in key.parts and chr(92) not in m.filename
            assert (m.external_attr>>16)&0o170000!=0o120000
        assert z.testzip() is None
        folder.mkdir()
        for m in members:
            dst=folder/m.filename
            dst.parent.mkdir(exist_ok=True,parents=True)
            with dst.open('xb') as f:f.write(z.read(m))

def receive(folder,rid,log):
    owner=json.loads((folder/'setup_r1/owner.json').read_bytes())
    lines=re.sub(r'\x1b\[[0-9;]*m','',log.read_text()).splitlines()
    [vm]=[s.split() for s in lines if s.startswith('VM_ARCHIVE /content/'+rid+'_')]
    name=Path(vm[1]).name
    assert name in (rid+'_complete.zip',rid+'_partial.zip') and vm[1]=='/content/'+name
    assert vm[2].isdigit() and re.fullmatch(r'[a-f0-9]{64}',vm[3])
    path=folder/name
    if not path.exists():
        listing=subprocess.check_output(['colab','sessions'],text=True,stderr=subprocess.STDOUT,timeout=60)
        assert '['+owner['session']+'] '+owner['endpoint'] in listing
        subprocess.run(['colab','download','-s',owner['session'],vm[1],str(path)],check=True,timeout=300)
    assert path.stat().st_size==int(vm[2]) and sha256(path.read_bytes()).hexdigest()==vm[3]
    print('ARCHIVE_VALID',name,vm[3])
    root=folder/rid
    extract(path,root)
    assert (root/'phase.py').read_bytes()==(folder/(rid+'.py')).read_bytes()
    if name.endswith('partial.zip'):
        print('PARTIAL',root)
        return
    plan=json.loads((root/'plan.json').read_bytes())
    assert plan['rid']==rid and plan['boot']==owner['boot'] and plan['session']==owner['session']
    assert sha256((root/'source.zip').read_bytes()).hexdigest()==plan['source']
    assert (root/'source.zip').read_bytes()==(folder/plan['upload']).read_bytes()
    assert sha256((root/'setup.json').read_bytes()).hexdigest()==plan['setup']
    env=json.loads((root/'remote.json').read_bytes())
    assert env['boot']==owner['boot'] and env['patch']==sha256((root/'remote.patch').read_bytes()).hexdigest()
    assert json.loads((root/'exit.json').read_bytes())['code']==0
    assert (root/'stdout.log').read_text().splitlines()[-1].endswith(' WORKER_COMPLETE '+rid)
    for ds in plan['datasets']:
        config=json.loads((root/ds/'config.json').read_bytes())
        device=json.loads((root/ds/'environment.txt').read_bytes())
        assert device['gpu']=='NVIDIA L4' and device['boot']==owner['boot'] and device['cuda']=='12.1'
        assert config['source']==plan['source'] and config['inputs']==plan['inputs'] and not config['pilot']
        assert config['device']=='cuda' and ' '.join(device['argv']) in (root/ds/'command.txt').read_text()
        assert env['cmd'][-len(plan['datasets']):]==plan['datasets']
        verify(root,folder/'unpacked',ds)
    assert 'XYZ_JOINT_DONE_'+rid in lines
    drive='/content/drive/MyDrive/thesis/result/xyz_joint_classify_20261226/'+rid+'/'+name
    assert 'DRIVE_VERIFIED '+drive+' '+' '.join(vm[2:]) in lines
    print('VERIFIED',rid,drive)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable checks')
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('rid')
    ap.add_argument('log',type=Path)
    a=ap.parse_args()
    receive(a.folder,a.rid,a.log)
