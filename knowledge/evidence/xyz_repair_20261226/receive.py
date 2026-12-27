"""Receive a bounded private archive after checking the runtime identity and receipt."""
from pathlib import Path
from hashlib import sha256
import json
import re
import sys
import subprocess
import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226.retrieve import extract

SESSION='tta-xyz-joint-t4-20261226-r2'
ENDPOINT='gpu-t4-s-usc1a1-rpyoq0ey328c'


def receive(folder,rid):
    assert re.fullmatch(r'2026\d{4}T\d{6}Z_xyz_[a-z_0-9]+',rid)
    lines=re.sub(r'\x1b\[[0-9;]*m','',(folder/(rid+'.log')).read_text()).splitlines()
    [vm]=[s.split() for s in lines if s.startswith('SHAPE_ZIP /content/'+rid+'_')]
    name=Path(vm[1]).name
    assert name in (rid+'_complete.zip',rid+'_partial.zip') and vm[1]=='/content/'+name
    assert vm[2].isdigit() and int(vm[2])<300*1024**2 and re.fullmatch('[a-f0-9]{64}',vm[3])
    path=folder/name
    if not path.exists():
        listing=subprocess.check_output(['colab','sessions'],text=True,stderr=subprocess.STDOUT,timeout=60)
        assert '['+SESSION+'] '+ENDPOINT in listing
        subprocess.run(['colab','download','-s',SESSION,vm[1],str(path)],check=True,timeout=300)
    assert path.stat().st_size==int(vm[2]) and sha256(path.read_bytes()).hexdigest()==vm[3]
    root=folder/rid
    if not root.exists():extract(path,root)
    print('ARCHIVE_VALID',name,vm[2],vm[3])
    assert name.endswith('_complete.zip') and 'TRAIN_CELL_COMPLETE '+rid in lines
    return root


def raw(root):
    data=(root.parent/'meta/choices.json').read_bytes()
    assert sha256(data).hexdigest()=='89734e80c87592c88979c9bda397394cadb08e93a705c867646c1b574f774b80'
    lines=(root/'stdout.log').read_text().splitlines()
    assert lines[-1]=='RAW_TRAIN_DONE'
    xyz=[];y=[];ids=[]
    for d in json.loads(data):
        tag=d['synset']
        path=root/(tag+'.npz')
        assert 'TRAIN_BLOCK '+tag+' '+sha256(path.read_bytes()).hexdigest() in lines
        with np.load(path,allow_pickle=False) as b:
            records=json.loads(str(b['records']))
            assert len(records)==4 and b['xyz'].shape==(4,2048,3) and b['label']==d['label']
            for i,r in enumerate(records):
                assert r['split']=='train' and r['synsetId']==tag
                assert re.fullmatch('[a-f0-9]{64}',r.pop('source_sha256'))
                assert r.pop('seed')==int(sha256(r['modelId'].encode()).hexdigest()[:16],16)
                assert r in d['choices']
                ids.append(int(r['id']))
                xyz.append(b['xyz'][i])
                y.append(d['label'])
            print(tag,d['name'],len(records),'skipped',len(json.loads(str(b['errors']))))
    xyz=np.stack(xyz)
    assert len(set(ids))==len(xyz)==32 and np.isfinite(xyz).all()
    np.testing.assert_allclose(xyz.mean(1),0,atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(xyz,axis=2).max(1),1.,atol=1e-6)
    return xyz,np.array(y),np.array(ids)


if __name__=='__main__':
    root=receive(Path(sys.argv[1]),sys.argv[2])
    if root.name.endswith('_raw_train'):raw(root)
