"""Build reproducible pilot bundle and CLI phase from the same audited inputs."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo,ZIP_DEFLATED
import numpy as np

from knowledge.evidence.xyz_transfer_20261226 import pack
from knowledge.evidence.xyz_transfer_20261226.verify import HERE as TRANSFER,digest
from knowledge.evidence.xyz_joint_classify_20261226.submit import build
from .geometry_check import pilot
from .tables import CORE,r

HERE=Path(__file__).resolve().parent
STUDY=HERE.name


def make(folder,ds,more,check=False,cross_half=None,stress=False,equal=False):
    if cross_half:assert check and ds=='shapenet' and cross_half in ('a','b','filter')
    assert ds in ('shapenet','modelnet') and all(k in r.KINDS and k not in CORE for k in more)
    assert len(more)==len(set(more))
    spec=dict(kinds=[*CORE,*more],selected={})
    prev=folder.parent/pack.BASE.name
    if check:
        from .policy import choose
        assert not more
        selection=json.loads((HERE/'choice.json').read_bytes())
        assert selection==choose()
        rec=json.loads((TRANSFER/('receipt_'+ds+'.json')).read_bytes())
        spec.update(check=True,choice=selection,parent=rec,datasets=rec['datasets'],inputs=rec['inputs'],
                    kinds=r.KINDS,weights=rec['domains'][ds]['weights'])
        if cross_half:
            from .cross import WEIGHT
            mn=json.loads((TRANSFER/'receipt_modelnet.json').read_bytes())
            matched=json.loads((HERE/'receipt_shapenet_check.json').read_bytes())
            assert matched['boot']==rec['boot']==mn['boot'] and matched['inputs']==rec['inputs']
            assert matched['domains'][ds]['states']==spec['weights']
            spec.update(cross=cross_half,matched=matched,modelnet_rid=mn['rid'],prior_hash=WEIGHT,
                        weights=[mn['domains']['modelnet']['weights'][0],spec['weights'][1]])
            if cross_half=='filter':
                spec['alt_states']=spec['weights']
                spec['weights']=rec['domains'][ds]['weights']
                spec['paired']=[json.loads((HERE/('receipt_shapenet_cross_'+h+'.json')).read_bytes()) for h in 'ab']
                assert all(r0['domains'][ds]['states']==spec['alt_states'] for r0 in spec['paired'])
        if ds=='modelnet':spec['pilot']=json.loads((HERE/'receipt_modelnet.json').read_bytes())
    elif ds=='shapenet':
        rec=json.loads((TRANSFER/'receipt_shapenet.json').read_bytes())
        train=json.loads((HERE/'shape_receipt.json').read_bytes())
        p=folder/'shape/train.npz'
        assert set(spec['kinds'])<=set(train['sizes']) and digest(p)==train['sha256']
        data=folder/('train_'+train['sha256'][:16]+'.npz')
        if not data.exists():shutil.copyfile(p,data)
        assert digest(data)==train['sha256']
        with np.load(data) as b:spec['selected'][ds]=b['ids'].tolist()
        spec.update(datasets=[ds],inputs=train['sha256'],train=train,weights=rec['domains'][ds]['weights'])
    else:
        rec=json.loads((TRANSFER/'receipt_modelnet.json').read_bytes())
        assert rec['datasets']==['modelnet','scan']
        assert rec['domains']['modelnet']['weights']==rec['domains']['scan']['weights']
        spec.update(datasets=rec['datasets'],inputs=rec['inputs'],parent=rec,weights=rec['domains'][ds]['weights'])
        for tag in rec['datasets']:
            with np.load(prev/'unpacked'/(tag+'_dev.zip')) as b:
                spec['selected'][tag]=b['ids'][pilot(b['labels'],tag)].tolist()
    modules=['worker.py','rules.py','tables.py']
    if check or stress:modules.extend(['replay.py','policy.py'])
    if cross_half:modules.append('cross.py')
    if equal:
        assert ds=='modelnet' and check and not (stress or cross_half)
        modules.append('equal.py')
        spec.update(equal=True,dgcheck=json.loads((HERE/'receipt_modelnet_check.json').read_bytes()))
    if stress:
        from .stress_eval import CASES
        assert not (check or cross_half or more)
        modules.extend(['stress.py','stress_eval.py'])
        spec.update(stress=True,kinds=CASES,pilot=json.loads((HERE/('receipt_'+ds+'.json')).read_bytes()))
        if ds=='modelnet':
            spec['dgcheck']=json.loads((HERE/'receipt_modelnet_check.json').read_bytes())
    with TemporaryDirectory() as d:
        code=Path(d)/'core.zip'
        pack.pack(prev/'half.zip',code)
        with ZipFile(code,'a') as out:
            for f in modules:
                p=HERE/f
                out.writestr(ZipInfo(str(p.relative_to(Path.cwd()))),p.read_bytes(),compress_type=ZIP_DEFLATED)
            out.writestr(ZipInfo('repair.json'),json.dumps(spec,sort_keys=True),compress_type=ZIP_DEFLATED)
        h=digest(code)
        dest=folder/('xyz_'+h[:16]+'.zip')
        if not dest.exists():shutil.copyfile(code,dest)
        assert digest(dest)==h
    print('PACKAGE',dest.name,h)


def phase(folder,upload):
    assert Path(upload).name==upload
    source=folder/upload
    h=digest(source)
    assert source.name=='xyz_'+h[:16]+'.zip'
    with ZipFile(source) as z:spec=json.loads(z.read('repair.json'))
    plan=json.loads((pack.BASE/'transfer.json').read_bytes())
    if spec['datasets']==['shapenet']:
        if not spec.get('check'):
            data='train_'+spec['inputs'][:16]+'.npz'
            assert (folder/(data+'.uploaded')).read_text()==spec['inputs']
        plan.update(parts=[],inputs=spec['inputs'])
    assert plan['inputs']==spec['inputs']
    plan.update(upload=upload,source=h,study=STUDY,integration=pack.REV,kinds=spec['kinds'])
    plan['check']=bool(spec.get('check'))
    rid=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+('_xyz_check_' if plan['check'] else '_xyz_train_')+spec['datasets'][0]
    if spec.get('cross'):
        plan['cross']=spec['cross']
        rid=rid.split('_')[0]+'_xyz_cross_'+plan['cross']
    if spec.get('equal'):
        plan['equal']=True
        rid=rid.replace('_xyz_check_','_xyz_equal_')
    if spec.get('stress'):
        plan['stress']=True
        rid=rid.replace('_xyz_train_','_xyz_stress_')
    build(folder,rid,plan,spec['datasets'])


if __name__=='__main__':
    mode,folder,name,*more=sys.argv[1:]
    if mode in ('pack','check','cross_a','cross_b','cross_filter'):
        make(Path(folder),name,more,mode!='pack',mode[6:] if mode.startswith('cross_') else None)
    elif mode=='equal':make(Path(folder),name,more,check=True,equal=True)
    elif mode=='stress':make(Path(folder),name,more,stress=True)
    elif mode=='phase':phase(Path(folder),name)
    else:raise ValueError('pack or phase')
