"""Validate a fresh immutable archive and recompute counts before using any predictions."""
import csv
from io import StringIO
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226.retrieve import extract
from knowledge.evidence.xyz_repair_20261226.rules import RULE, spatial
from .audit import BASE, ROOT, digest
from .tables import AUDIT, KINDS, NOISE, SYSTEM, tables

PREP=BASE.parent/ROOT.name
CHECK=json.loads((ROOT/'audit.json').read_bytes())
MODES=dict(parity=AUDIT,full=SYSTEM,changed=('xyz_filtered',),gap=NOISE,low=NOISE,
           shape=SYSTEM,shape_noise=NOISE,lion=('zero','half','full'),
           cross=('half_pose','xyz_filtered','cf_filtered','zero_60','half_60'))


def sha(p):
    return digest(p.read_bytes())


def compare_csv(actual,expected):
    a,b=[list(csv.DictReader(StringIO(body))) for body in (actual,expected)]
    assert len(a)==len(b)>0
    for r,t in zip(a,b):
        assert r.keys()==t.keys()
        for key in r:
            if r[key]!=t[key]:
                np.testing.assert_allclose(float(r[key]),float(t[key]),rtol=1e-10,atol=1e-9)


def read(root,ds):
    return {k:dict(np.load(root/ds/(k+'.npz'),allow_pickle=False)) for k in KINDS if (root/ds/(k+'.npz')).exists()}


def verify_domain(root,ds,plan,log):
    mode=plan['mode']
    methods=MODES[mode]
    d=root/ds
    cfg=json.loads((d/'config.json').read_bytes())
    env=json.loads((d/'environment.txt').read_bytes())
    assert cfg['source']==plan['source'] and cfg['stage']==mode and cfg['severity']==plan['severity']
    assert env['gpu']=='NVIDIA L4' and env['boot']==plan['boot'] and env['cuda']=='12.1'
    assert ' '.join(env['argv']) in (d/'command.txt').read_text() and (d/'notes.md').stat().st_size>0
    assert (d/'stdout.log').read_bytes()==(root/'stdout.log').read_bytes()
    assert cfg['run_id']==root.name and cfg['dataset']==ds and cfg['batch']==1
    assert cfg['inputs']==plan['inputs'] and cfg['extra']==plan['extra']
    assert cfg['bootstrap_seed']==20261227 and cfg['seed']==(20261227 if mode=='lion' else 20261226)
    if mode=='lion':
        from .lion import settings, check
        assert cfg['study']==settings() and cfg['study']['heads']==CHECK[ds]['states']
        assert 0<cfg['alpha_bar']<1 and cfg['rule'] is None and env['warmup']['executed']==[24,3,3]
    else:
        assert cfg['readout']=='t0' and cfg['retained']==.95 and cfg['grid']==[60,52,45,38,30,22,15,8,0]
        assert cfg['cf']['n_update']==30 and cfg['cf']['vote']==1
    assert tuple(cfg['methods'])==methods and tuple(cfg['kinds'])==KINDS
    assert cfg['rule']==(None if methods==NOISE or mode=='lion' else RULE)
    if mode=='cross':
        assert cfg['pose']==52 and cfg['noise']=='matched 0 and .5, pose on and off, filtered'
    if ds!='shapenet' and mode!='lion':
        assert cfg['prior']==CHECK[ds]['prior'] and cfg['states']==CHECK[ds]['states']
    elif ds=='shapenet':
        assert cfg['states']==[CHECK['modelnet']['prior'],'84bfa0812202b283689449a459d727c09d3ac04916c090d7d5913af59844844b']
        assert cfg['files']['checkpoints/shapenet_jt.pth']=='0e2a3ec91f747f70ca2fa9cbb8d6aef9f1902b193b303fbe7819880d0416b345'
    path=BASE/'unpacked'/(ds+'_dev.zip')
    if ds in plan['extra']:
        spec=plan['extra'][ds]
        path=PREP/spec['name']
        assert sha(path)==spec['sha']
    blocks=read(root,ds)
    assert list(blocks)==plan['kinds'][ds] and len(list(d.glob('*.npz')))==len(blocks)
    stride={'modelnet':9840,'scan':2309,'shapenet':100000}[ds]
    classes={'modelnet':40,'scan':15,'shapenet':55}[ds]
    with np.load(path) as panel:
        ids,y=panel['ids'],panel['labels']
        assert cfg['ids']==ids.tolist() and cfg['stride']==stride and len(set(ids))==len(y)
        if ds!='shapenet':
            assert ids.tolist()==json.loads((ROOT.parent/'xyz_joint_20261226'/(ds+'_split.json')).read_bytes())['development']
        else:
            with np.load(BASE.parent/'xyz_repair_20261226/shape/train.npz') as known:
                for f in ('ids','labels','original'):
                    np.testing.assert_array_equal(panel[f],known[f])
        assert np.isin(y,np.arange(classes)).all()
        hashes={}
        for k,b in blocks.items():
            h=hashes[k]=sha(d/(k+'.npz'))
            assert sum(line.endswith(' BLOCK_READY '+ds+' '+k+' '+h) for line in log)==1
            take=np.ones(len(ids),bool)
            removed=np.zeros(len(ids),int)
            if cfg['rule']:
                keep=np.stack([spatial(q)[0] for q in panel[k]])
                if ds!='shapenet':
                    assert digest(keep.tobytes())==CHECK[ds]['masks'][k]
                removed=(~keep).sum(1)
                assert b['filter_sec']>0
            if mode=='changed':take=removed>0
            if mode=='parity':take=np.isin(ids,CHECK[ds]['parity'][k])
            if mode=='gap':take=np.isin(ids,CHECK[ds]['half_missing'])
            for field,values in [('ids',ids),('labels',y),('keys',ids+stride*KINDS.index(k)),('removed',removed)]:
                np.testing.assert_array_equal(b[field],values[take])
            assert str(b['condition'])==k and str(b['dataset'])==ds and tuple(b['methods'])==methods
            assert b['logits'].shape==(take.sum(),len(methods),classes) and b['logits'].dtype==np.float32
            assert np.isfinite(b['logits']).all() and b['elapsed']>0
            assert b['calls'].shape==b['seconds'].shape==b['peak_mib'].shape==b['angle'].shape==b['logits'].shape[:2]
            assert np.isfinite(b['seconds']).all() and np.isfinite(b['peak_mib']).all()
            if mode=='lion':check(b,ds,k,ids,y)
            for j,m in enumerate(methods):
                parent={'xyz_filtered':'surface52','cf_filtered':'CF30','source_filtered':'aligned'}.get(m)
                same=(removed[take]==0) if parent in methods else np.zeros(take.sum(),bool)
                if same.any():
                    np.testing.assert_array_equal(b['logits'][same,j],b['logits'][same,methods.index(parent)])
                calls=8 if mode=='lion' else 30 if m in ('CF30','cf_filtered') else 0 if m in ('aligned','source_filtered') else 9
                np.testing.assert_array_equal(b['calls'][:,j],(~same)*calls)
                np.testing.assert_array_equal(b['seconds'][:,j]>0,~same)
                np.testing.assert_array_equal(b['peak_mib'][:,j]>0,~same)
                angle=b['angle'][:,j]
                assert ((angle==0)|((angle>=4.999)&(angle<=30.001))).all()
                if m not in ('surface52','xyz_filtered','half_pose'):assert (angle==0).all()
    for name,body in tables(root.name,ds,blocks).items():
        compare_csv((d/name).read_text(),body)
    summary=dict(hashes=hashes,n=sum(len(b['ids']) for b in blocks.values()),methods=methods,
        filter_seconds=sum(float(b['filter_sec']) for b in blocks.values()),
        changed=sum(int((b['removed']>0).sum()) for b in blocks.values()),
        warmup=env['warmup'],loaded_memory=env['loaded_memory'],costs={})
    for j,m in enumerate(methods):
        times=np.concatenate([b['seconds'][:,j] for b in blocks.values()])
        active=times[times>0]
        summary['costs'][m]=dict(calls=sum(int(b['calls'][:,j].sum()) for b in blocks.values()),
            physical=len(active),seconds=float(times.sum()),peak_mib=max(float(b['peak_mib'][:,j].max()) for b in blocks.values()),
            ms=float(1000*active.mean()) if len(active) else None,
            p95_ms=float(1000*np.percentile(active,95)) if len(active) else None)
    print(ds,summary['n'],summary['changed'],{m:(c['calls'],c['ms']) for m,c in summary['costs'].items()})
    return summary


def verify(rid):
    launch=json.loads((PREP/(rid+'.launch.json')).read_bytes())
    plan=launch['plan']
    assert plan['rid']==rid and plan['boot']=='462de78b-c3a4-4b5f-b648-d34a9cb000a1'
    assert plan['session']=='tta-xyz-setup-l4-20261228-r1' and plan['endpoint']=='gpu-l4-s-usw4c0-1meszhfcr99xp'
    text=re.sub(r'\x1b\[[0-9;]*m','',(PREP/(rid+'.log')).read_text()).splitlines()
    [vm]=[l.split() for l in text if l.startswith('VM_ARCHIVE /content/'+rid+'_')]
    path=PREP/Path(vm[1]).name
    assert path.name in [rid+'_complete.zip',rid+'_partial.zip']
    assert path.stat().st_size==int(vm[2]) and sha(path)==vm[3]
    root=PREP/rid
    if not root.exists():extract(path,root)
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert sorted(z.namelist())==sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())
        assert all(z.read(k)==(root/k).read_bytes() for k in z.namelist())
    assert sha(root/'phase.py')==launch['phase']==sha(PREP/(rid+'.py'))
    assert json.loads((root/'plan.json').read_bytes())==plan
    drive='/content/drive/MyDrive/thesis/result/'+ROOT.name+'/'+rid+'/'+path.name
    mirrored='DRIVE_VERIFIED '+drive+' '+' '.join(vm[2:]) in text
    receipt=dict(rid=rid,study=ROOT.name,archive=path.name,bytes=int(vm[2]),sha256=vm[3],drive=drive if mirrored else None,
                 phase=launch['phase'],**{k:plan[k] for k in ('source','local_head','inputs','mode','severity',
                      'setup','boot','endpoint','session','cli','cutoff','extra')})
    if path.name.endswith('_partial.zip'):
        receipt.update(status='partial',blocks=sorted(str(f.relative_to(root)) for f in root.glob('*/*.npz')))
    else:
        assert sha(root/'source.zip')==plan['source'] and sha(root/'setup.json')==plan['setup']
        assert 'XYZ_JOINT_DONE_'+rid in text and mirrored
        machine=json.loads((root/'remote.json').read_bytes())
        exit_record=json.loads((root/'exit.json').read_bytes())
        assert machine['boot']==plan['boot'] and sha(root/'remote.patch')==machine['patch']
        assert machine['commit']==json.loads((root/'setup.json').read_bytes())['remote_commit']
        log=(root/'stdout.log').read_text().splitlines()
        assert exit_record['code']==0 and log[-1].endswith(' WORKER_COMPLETE '+rid)
        receipt.update(status='complete',coverage='training development',remote_commit=machine['commit'],
                       patch=machine['patch'],started=machine['started'],finished=exit_record['finished'],
                       domains={ds:verify_domain(root,ds,plan,log) for ds in plan['datasets']})
    print(rid,path.name,vm[3],mirrored)
    return receipt


if __name__=='__main__':
    assert __debug__
    result=verify(sys.argv[1])
    dest=ROOT/(sys.argv[1]+'.json')
    if not dest.exists():
        with dest.open('x') as f:json.dump(result,f,indent=2)
    assert json.loads(dest.read_bytes())==json.loads(json.dumps(result))
