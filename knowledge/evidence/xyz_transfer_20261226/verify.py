"""Independently check row pairing, reference weights, block receipts and aggregate counts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile
import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.retrieve import extract
from . import report as r

HERE=Path(__file__).resolve().parent
STUDY=HERE.name

def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def inputs(ds,panel,config,bundle):
    if ds=='shapenet':
        with ZipFile(bundle) as f:
            audit=json.loads(f.read('knowledge/evidence/shapenet_20261226/audit.json'))
            archive=json.loads(f.read('knowledge/evidence/shapenet_flow_20261226/smoke.json'))['archive']
        assert config['inputs']==archive['sha256']==config['archive']['sha256']
        assert config['archive']['bytes']==archive['bytes'] and len(config['files'])==26
        assert config['states']==['a357218f9455f7c2898ee8e61d1be20780b744352501f2154198adfd54f56527',
              '84bfa0812202b283689449a459d727c09d3ac04916c090d7d5913af59844844b']
        name='data/shapenet_c/label.npy'
        p=panel/name
        assert digest(p)==audit['files'][name]['sha256']==config['files'][name]['sha256']
        return r.SHAPE_IDS,np.load(p,allow_pickle=False).reshape(-1)[r.SHAPE_IDS]
    registry=HERE.parent/'xyz_joint_20261226'
    ref=json.loads((registry/(ds+'_receipt.json')).read_bytes())
    manifest=registry/(ds+'_split.json')
    assert digest(manifest)==ref['split_sha256']
    split=json.loads(manifest.read_bytes())
    assert digest(panel/ref['archive'])==ref['archive_sha256']
    assert config['inputs']==json.loads((HERE.parent/'xyz_joint_classify_20261226/transfer.json').read_bytes())['inputs']
    assert config['frozen_heads']==dict(modelnet='8cbefb805cd7422d88f96c40d7fad45967810c2f2b2eeac9332dc0244314bfa1',
                                        scan='322179e9d655b0b55b1b2897056d5643836d7f92dd7ef9b384b64a1199d2afd2')
    # model_hash includes names and bytes. The separately verified classifier
    # state_hash also includes dtype and shape, so its digests differ.
    assert config['states']==[config['prior'],'3b6fc0f77ae3d897624a3e49b805c0f6fe8c61734838a07876d7fad6cd2da9ff',
                              '92029285b080ccd4353e8bb02000f8aa02344b673d32689a27db00a467811d9f']
    assert config['prior']=='b06cec8f25456e182c469304d9bfac98ea673db693fe3f92e7a3ed2251aa5574'
    with np.load(panel/ref['archive'],allow_pickle=False) as f:
        assert f['ids'].tolist()==split['development'] and not set(f['ids']).intersection(split['reserved'])
        return f['ids'],f['labels']


def verify(root,panel):
    plan=json.loads((root/'plan.json').read_bytes())
    remote=json.loads((root/'remote.json').read_bytes())
    log=(root/'stdout.log').read_text().splitlines()
    assert plan['study']==STUDY and root.name==plan['rid'] and plan['boot']==remote['boot']
    assert digest(root/'remote.patch')==remote['patch'] and digest(root/'source.zip')==plan['source']
    assert digest(root/'setup.json')==plan['setup'] and json.loads((root/'setup.json').read_bytes())['status']=='passed'
    assert json.loads((root/'exit.json').read_bytes())['code']==0 and log[-1].endswith(' WORKER_COMPLETE '+root.name)
    for ds in plan['datasets']:
        d=root/ds
        cfg=json.loads((d/'config.json').read_bytes())
        env=json.loads((d/'environment.txt').read_bytes())
        assert cfg['run_id']==root.name and cfg['source']==plan['source'] and cfg['inputs']==plan['inputs']
        assert cfg['dataset']==ds and cfg['methods']==list(r.methods(ds)) and cfg['kinds']==list(r.KINDS)
        assert cfg['stride']==r.STRIDES[ds] and cfg['geometry_batch']==1 and cfg['seed']==cfg['noise']==0
        assert cfg['guidance']=='gradient .1 / 1.2' and cfg['readout']=='t0' and cfg['severity']==5
        assert cfg['policy']==dict(steps=8,start=80,tau=.1,retained=.95,probe_indices=[20,10,0])
        assert env['boot']==plan['boot'] and env['cuda']=='12.1' and env['gpu']=='Tesla T4'
        assert ' '.join(env['argv']) in (d/'command.txt').read_text() and (d/'notes.md').stat().st_size>0
        ids,y=inputs(ds,panel,cfg,root/'source.zip')
        extra=bool(plan.get('pca_check'))
        assert extra==('paired_parent' in cfg)
        pm=bool(plan.get('pm'))
        assert pm==('pm' in cfg)
        if extra:
            with ZipFile(root/'source.zip') as z:
                parent=json.loads(z.read('parent.json'))
            assert parent['rid']==cfg['paired_parent'] and parent['boot']==plan['boot']
            assert parent['sha256']==digest(root.parent/(parent['rid']+'_complete.zip'))
            assert pm==bool(parent.get('pca_check')) and not parent.get('pm')
        np.testing.assert_array_equal(ids,cfg['ids'])
        assert {p.stem for p in d.glob('*.npz')}==set(r.KINDS)
        blocks={}
        for k in r.KINDS:
            p=d/(k+'.npz')
            token=' BLOCK_READY '+ds+' '+k+' '+digest(p)
            assert sum(l.endswith(token) for l in log)==1
            with np.load(p,allow_pickle=False) as f:
                b=blocks[k]=dict(f)
            r.validate(ds,k,b,ids,y)
            assert extra==('noPCA' in b)
            assert pm==('probes' in b)
            if extra:
                source=root.parent/parent['rid']/ds/p.name
                assert digest(source)==parent['domains'][ds]['sha'][p.name]
                with np.load(source,allow_pickle=False) as main:
                    for col in ('logits','keys','moved','elapsed','labels','ids')+(('noPCA','checked') if pm else ()):
                        np.testing.assert_array_equal(b[col],main[col])
        for name,body in r.tables(ds,root.name,blocks).items():
            assert (d/name).read_text()==body,name
        print(ds,len(ids),len(blocks),len(ids)*len(blocks)*len(cfg['methods']),'verified')


def receive(folder,rid,log):
    meta=json.loads((folder/'setup_r2/owner.json').read_bytes())
    lines=re.sub(r'\x1b\[[0-9;]*m','',log.read_text()).splitlines()
    [_,path,size,sha],=[l.split() for l in lines if l.startswith('VM_ARCHIVE /content/'+rid+'_')]
    name=Path(path).name
    assert name in (rid+'_complete.zip',rid+'_partial.zip') and path=='/content/'+name
    assert size.isdigit() and int(size)<300*1024**2 and re.fullmatch('[a-f0-9]{64}',sha)
    target=folder/name
    if not target.exists():
        listing=subprocess.check_output(['colab','sessions'],text=True,stderr=subprocess.STDOUT)
        assert '['+meta['session']+'] '+meta['endpoint'] in listing
        subprocess.run(['colab','download','-s',meta['session'],path,str(target)],timeout=420,check=True)
    assert target.stat().st_size==int(size) and digest(target)==sha
    root=folder/rid
    extract(target,root)
    assert (root/'phase.py').read_bytes()==(folder/(rid+'.py')).read_bytes()
    cfg=json.loads((root/'plan.json').read_bytes())
    assert cfg['boot']==meta['boot'] and cfg['session']==meta['session']
    assert digest(folder/cfg['upload'])==cfg['source']
    assert cfg['study']==folder.name and cfg['study'] in (STUDY,'xyz_repair_20261226')
    drive='/content/drive/MyDrive/thesis/result/'+cfg['study']+'/'+rid+'/'+name
    assert f'DRIVE_VERIFIED {drive} {size} {sha}' in lines
    print('TRANSFER',drive,size,sha)
    assert name.endswith('_complete.zip') and 'XYZ_JOINT_DONE_'+rid in lines


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('panel',type=Path)
    ap.add_argument('--receive',action='store_true')
    a=ap.parse_args()
    if a.receive:
        receive(a.root.parent,a.root.name,a.root.with_suffix('.log'))
    verify(a.root,a.panel)
