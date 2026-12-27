"""Validate the private raw pilot and archive only aggregate results in knowledge."""
from datetime import datetime,timezone
import json,os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile
import numpy as np

from knowledge.evidence.xyz_transfer_20261226.verify import digest,receive
from .geometry_check import pilot
from .submit import HERE,STUDY,TRANSFER,pack
from .rules import ARMS,spatial,RULE,mean_logprob,component_keep
from . import policy as p
from . import tables as t


def check_blocks(root,ds,spec,cfg,log):
    from knowledge.evidence.xyz_transfer_20261226.verify import inputs
    ref=spec['parent']
    assert ref==json.loads((TRANSFER/('receipt_'+ref['datasets'][0]+'.json')).read_bytes())
    assert p.choose()==spec['choice']==json.loads((HERE/'choice.json').read_bytes())
    assert cfg['selection']==spec['choice']['winner'] and cfg['parent']==ref['rid']
    assert cfg['methods']==[*p.BASE,*p.CAND,*p.CONTROLS] and tuple(cfg['kinds'])==p.r.KINDS
    shape=ds=='shapenet'
    src=ref['domains'][ds]
    prior=Path(src['path'])
    assert digest(prior/'config.json')==src['sha']['config.json'] and src['weights']==cfg['states']
    parent_cfg=json.loads((prior/'config.json').read_bytes())
    panel=Path(os.environ['SHAPE_PANEL']) if shape else root.parents[1]/pack.BASE.name/'unpacked'
    ids,y=inputs(ds,panel,parent_cfg,prior/'source.zip')
    assert cfg['ids']==ids.tolist()
    if not shape:
        assert spec['pilot']==json.loads((HERE/'receipt_modelnet.json').read_bytes())
        train=spec['pilot']['domains'][ds]
        arrays=np.load(panel/(ds+'_dev.zip'))
    blocks={}
    for k in cfg['kinds']:
        file=k+'.npz'
        path=root/ds/file
        assert sum(l.endswith(' BLOCK_READY '+ds+' '+k+' '+digest(path)) for l in log)==1
        assert digest(prior/file)==src['sha'][file]
        with np.load(path) as d:b=blocks[k]=dict(d)
        with np.load(prior/file) as data:
            t.r.validate(ds,k,data,ids,y)
            for field in ('ids','labels','keys','condition','dataset'):
                np.testing.assert_array_equal(b[field],data[field])
            np.testing.assert_array_equal(b['base'],data['logits'][:,[t.r.methods(ds).index(m) for m in p.BASE]])
        if shape:
            name='data/shapenet_c/data_'+('original' if k=='original' else k+'_5')+'.npy'
            assert digest(panel/name)==parent_cfg['files'][name]['sha256']
            raw=np.load(panel/name,mmap_mode='r')[ids]
        else:raw=arrays[k]
        assert b['extra'].shape==(len(ids),t.r.DIMS[ds]) and np.isfinite(b['extra']).all()
        v=b['variants']
        assert v.shape==(len(ids),4,t.r.DIMS[ds]) and np.isfinite(v).all()
        np.testing.assert_allclose(v[:,1],np.stack([mean_logprob(z) for z in b['prox_probes']]),atol=1e-5)
        mask=np.array([(not keep.all(),partial) for keep,partial,_ in map(spatial,raw)],bool)
        np.testing.assert_array_equal(mask,np.stack((b['filtered'],b['partial']),1))
        active=mask.any(1)
        np.testing.assert_array_equal(b['extra'][~active],b['base'][~active,2])
        np.testing.assert_array_equal(v[~active,1],v[~active,2])
        np.testing.assert_array_equal(v[~mask[:,0],1],v[~mask[:,0],3])
        np.testing.assert_array_equal(v[~mask[:,0],0],b['base'][~mask[:,0],2])
        reused=np.zeros(len(ids),bool)
        if not shape and k in spec['pilot']['kinds']:
            cache=Path(train['path'])/file
            assert digest(cache)==train['sha'][file]
            with np.load(cache) as pilot_data:
                pos=np.searchsorted(ids,pilot_data['ids'])
                np.testing.assert_array_equal(ids[pos],pilot_data['ids'])
                reused[pos]=True
                np.testing.assert_array_equal(v[pos],pilot_data['logits'][:,[ARMS.index(m) for m in p.EXTRA]])
                np.testing.assert_array_equal(b['prox_probes'][pos],pilot_data['prox_probes'])
                extra=np.where(b['filtered'][pos,None],pilot_data['logits'][:,ARMS.index('filtered')],
                               pilot_data['logits'][:,ARMS.index('inverse')])
                np.testing.assert_array_equal(b['extra'][pos][active[pos]],extra[active[pos]])
        np.testing.assert_array_equal(b['reused'],reused)
        assert ('grad_probes' in b)==reused.any()
        if reused.any():
            assert b['grad_probes'].shape==b['prox_probes'][reused].shape and np.isfinite(b['grad_probes']).all()
    if not shape:arrays.close()
    for name,body in p.tables(ds,root.name,blocks).items():
        assert (root/ds/name).read_text()==body,name
    print(ds,len(ids),len(blocks),cfg['selection'],'verified')


def verify(root):
    plan=json.loads((root/'plan.json').read_bytes())
    remote=json.loads((root/'remote.json').read_bytes())
    assert plan['study']==STUDY and plan['rid']==root.name
    assert plan['boot']==remote['boot'] and digest(root/'remote.patch')==remote['patch']
    assert digest(root/'setup.json')==plan['setup'] and json.loads((root/'setup.json').read_bytes())['status']=='passed'
    assert digest(root/'source.zip')==plan['source'] and digest(root/'phase.py')==digest(root.with_suffix('.py'))
    with ZipFile(root/'source.zip') as z:spec=json.loads(z.read('repair.json'))
    assert all(plan[k]==spec[k] for k in ('datasets','kinds','inputs'))
    end=json.loads((root/'exit.json').read_bytes())
    log=(root/'stdout.log').read_text().splitlines()
    assert end['code']==0 and log[-1].endswith(' WORKER_COMPLETE '+root.name)
    for ds in plan['datasets']:
        d=root/ds
        cfg=json.loads((d/'config.json').read_bytes())
        env=json.loads((d/'environment.txt').read_bytes())
        assert cfg['run_id']==root.name and cfg['dataset']==ds and cfg['states']==spec['weights']
        if not plan.get('cross'):
            assert cfg['step']=='.1/1.2' and cfg['rule']==RULE and cfg['readout']=='t0'
        assert cfg['policy']==dict(steps=8,start=80,tau=.1,retained=.95,probe_indices=[20,10,0])
        assert cfg['batch']==1 and cfg['noise']==cfg['seed']==0 and cfg['severity']==5
        assert all(plan[k]==cfg[k] for k in ('source','inputs','kinds','cutoff'))
        assert env['gpu']=='Tesla T4' and env['cuda']=='12.1' and env['boot']==plan['boot']
        assert ' '.join(env['argv']) in (d/'command.txt').read_text() and (d/'notes.md').stat().st_size
        assert set(p.stem for p in d.glob('*.npz'))==set(plan['kinds'])
        if plan.get('cross'):
            from . import cross_verify
            assert plan['check']
            cross_verify.blocks(root,plan,spec,cfg,log)
            continue
        if plan.get('check') and not plan.get('equal'):
            check_blocks(root,ds,spec,cfg,log)
            continue
        if not plan.get('stress') and not plan.get('equal'):assert cfg['gains']==dict(half=.5,double=2.)
        if ds=='shapenet':
            p=root.parent/'shape/train.npz'
            ref=json.loads((TRANSFER/'receipt_shapenet.json').read_bytes())
            assert digest(p)==plan['inputs']==spec['train']['sha256']
        else:
            ref=spec['parent']
            assert ref==json.loads((TRANSFER/'receipt_modelnet.json').read_bytes())
            p=root.parents[1]/pack.BASE.name/'unpacked'/(ds+'_dev.zip')
            assert digest(p)==json.loads((p.parent/(ds+'_receipt.json')).read_bytes())['archive_sha256']
        assert cfg['states']==ref['domains'][ds]['weights']
        if plan.get('equal'):
            from . import equal
            equal.verify(root,ds,plan,spec,cfg,log,p)
            continue
        if plan.get('stress'):
            from . import stress_verify
            stress_verify.check(root,ds,plan,spec,cfg,log,p)
            continue
        blocks={}
        with np.load(p) as data:
            idx=pilot(data['labels'],ds)
            ids=data['ids'][idx]
            y=data['labels'][idx]
            assert ids.tolist()==cfg['ids']==spec['selected'][ds]
            for k in cfg['kinds']:
                f=d/(k+'.npz')
                token=' BLOCK_READY '+ds+' '+k+' '+digest(f)
                assert sum(l.endswith(token) for l in log)==1
                with np.load(f) as saved:b=blocks[k]=dict(saved)
                t.validate(ds,k,b,ids,y)
                if ds!='shapenet':
                    src=Path(ref['domains'][ds]['path'])/f.name
                    assert digest(src)==ref['domains'][ds]['sha'][f.name]
                    with np.load(src) as base:
                        np.testing.assert_array_equal(base['ids'][idx],ids)
                        np.testing.assert_array_equal(base['labels'][idx],y)
                        np.testing.assert_array_equal(base['logits'][idx][:,[0,2,3]],b['logits'][:,:3])
                for j,pts in enumerate(data[k][idx]):
                    keep,partial,extra=spatial(pts)
                    assert b['removed'][j]==(~keep).sum() and b['partial'][j]==partial and b['length'][j]==len(pts)
                    assert b['graph_removed'][j]==(int((~component_keep(pts)).sum()) if not keep.all() else 0)
                    for m,v in extra.items():np.testing.assert_allclose(b[m][j],v,atol=1e-8)
        for f,body in t.tables(ds,root.name,blocks).items():
            assert (d/f).read_text()==body,f
        print(ds,len(ids),len(blocks),len(ids)*len(blocks)*len(t.ARMS),'verified')
    return plan,remote,end


def archive(root):
    plan,remote,end=verify(root)
    bundle=root.with_name(root.name+'_complete.zip')
    stamp=datetime.strptime(root.name.split('_')[0],'%Y%m%dT%H%M%SZ').strftime('%Y%m%d-%H%M%S')
    plan.update(local=str(bundle),bytes=bundle.stat().st_size,sha256=digest(bundle),
                drive='MyDrive/thesis/result/'+STUDY+'/'+root.name+'/'+bundle.name,
                phase=digest(root/'phase.py'),commit=remote['commit'],patch=remote['patch'],
                start=datetime.fromtimestamp(remote['started'],timezone.utc).isoformat(),
                end=datetime.fromtimestamp(end['finished'],timezone.utc).isoformat(),domains={})
    suffix='_check' if plan.get('check') else ''
    if plan.get('equal'):suffix='_equal'
    if plan.get('stress'):suffix='_stress'
    if plan.get('cross'):suffix='_cross_'+plan['cross']
    for ds in plan['datasets']:
        alias=dict(modelnet='modelnet40_c',scan='scanobjectnn_c',shapenet='shapenet_c' if plan.get('check') else 'shapenet_core_train')[ds]
        dst=Path('result')/alias/STUDY/(stamp+'_xyz'+(suffix or '_train'))
        dst.mkdir(parents=True)
        for p in [*(root/ds).iterdir(),*(f for f in root.iterdir() if f.is_file())]:
            assert p.is_file() and not p.is_symlink()
            shutil.copyfile(p,dst/p.name)
            assert digest(p)==digest(dst/p.name)
        cfg=json.loads((root/ds/'config.json').read_bytes())
        plan['domains'][ds]=dict(path=str(dst),ids=cfg['ids'],states=cfg['states'],sha={p.name:digest(p) for p in sorted((root/ds).iterdir())})
        for name in ('summary.csv','per_corruption.csv','paired.csv'):
            with (HERE/(ds+suffix+'_'+name)).open('xb') as f:f.write((dst/name).read_bytes())
    with (HERE/('receipt_'+plan['datasets'][0]+suffix+'.json')).open('x') as f:json.dump(plan,f,indent=2)
    print(plan['start'],plan['end'],plan['sha256'],plan['bytes'])


if __name__=='__main__':
    root=Path(sys.argv[1])
    if '--receive' in sys.argv:receive(root.parent,root.name,root.with_suffix('.log'))
    if '--archive' in sys.argv:archive(root)
    else:verify(root)
