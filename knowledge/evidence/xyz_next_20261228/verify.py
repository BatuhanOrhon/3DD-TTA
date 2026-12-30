"""Check the immutable L4 archive against the phase, boot, Drive copy and development keys."""
from importlib import import_module
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.retrieve import extract
from knowledge.evidence.xyz_l4_20261228.tables import tables
from knowledge.evidence.xyz_l4_20261228.verify import compare_csv
from .audit import BASE, CHECK, KINDS, ROOT, STRIDE, panel, sha

PREP=BASE.parent/ROOT.name


def verify_domain(root,ds,plan,log):
    target=root/ds
    cfg=json.loads((target/'config.json').read_bytes())
    methods=import_module('.'+plan['module'],__package__).methods(plan)
    assert cfg['methods']==list(methods) and cfg['batch']==1 and cfg['dataset']==ds
    assert cfg['states']==CHECK[ds]['states'] and cfg['prior']==CHECK[ds]['prior']
    for name in ('config.json','command.txt','environment.txt','notes.md','stdout.log'):
        assert (target/name).stat().st_size>0
    assert sha(target/'stdout.log')==sha(root/'stdout.log')
    assert sorted(f.stem for f in target.glob('*.npz'))==sorted(plan['kinds'][ds])
    blocks={}
    costs={m:[] for m in methods}
    sig={}
    with panel(ds) as store:
        ids=store['ids']
        pilot=np.isin(ids,CHECK[ds]['half_missing'])
        for kind in plan['kinds'][ds]:
            path=target/(kind+'.npz')
            sig[kind]=sha(path)
            assert sum(s.endswith(f" BLOCK_READY {ds} {kind} {sig[kind]}") for s in log)==1
            take={'all':np.ones(len(ids),bool),'pilot':pilot,'remaining':~pilot,
                  'parity':np.isin(ids,CHECK[ds]['parity'].get(kind,[]))}[plan['panel']]
            with np.load(path,allow_pickle=False) as z:
                assert tuple(z['methods'])==methods and z['dataset']==ds and z['condition']==kind
                np.testing.assert_array_equal(z['ids'],ids[take])
                np.testing.assert_array_equal(z['labels'],store['labels'][take])
                np.testing.assert_array_equal(z['keys'],ids[take]+KINDS.index(kind)*STRIDE[ds])
                assert z['logits'].shape==(sum(take),len(methods),40 if ds=='modelnet' else 15)
                assert np.isfinite(z['logits']).all() and (z['seconds']>=0).all() and (z['calls']>=0).all()
                for j,m in enumerate(methods):
                    costs[m].extend(zip(z['seconds'][:,j],z['calls'][:,j],z['peak_mib'][:,j]))
                blocks[kind]={k:z[k] for k in ('ids','labels','logits','methods')}
    for name,body in tables(root.name,ds,blocks).items():
        compare_csv((target/name).read_text(),body)
    for m,measurements in costs.items():
        elapsed,calls,peaks=np.asarray(measurements).T
        costs[m]=dict(seconds=float(elapsed.sum()),mean_ms=float(1000*elapsed.mean()),
                      p95_ms=float(1000*np.percentile(elapsed,95)),calls=int(calls.sum()),peak_mib=float(peaks.max()))
    print(ds,len(blocks),len(elapsed),sum(c['calls'] for c in costs.values()))
    return dict(n=len(elapsed),blocks=sig,costs=costs)


def verify(rid):
    launch=json.loads((PREP/(rid+'.launch.json')).read_bytes())
    plan=launch['plan']
    assert plan['rid']==rid and plan['boot']=='fca8d3a6-b169-491c-afd1-ef914b0cd93c'
    assert plan['session']=='tta-xyz-setup-l4-20261228-r2' and plan['endpoint']=='gpu-l4-s-ass1a1-27qcx1vn7839y'
    text=re.sub(r'\x1b\[[0-9;]*m','',(PREP/(rid+'.log')).read_text()).splitlines()
    [vm]=[l.split() for l in text if l.startswith('VM_ARCHIVE /content/'+rid+'_')]
    path=PREP/Path(vm[1]).name
    assert path.name in [rid+'_complete.zip',rid+'_partial.zip']
    assert path.stat().st_size==int(vm[2]) and sha(path)==vm[3]
    root=PREP/rid
    if not root.exists():
        if plan['module']=='diagnostic' and path.stat().st_size>280*1024**2:
            # Full raw tensor traces exceed the older joint classifier's 300 MiB limit.
            assert path.stat().st_size==418583847 and vm[3]=='bc2125b94911689eb01387dee6e2e33079516e416e120db814c263f322c70b59'
            with ZipFile(path) as z:
                assert 0<len(z.infolist())==len(set(z.namelist()))<256
                assert sum(m.file_size for m in z.infolist())<600*1024**2
                for m in z.infolist():
                    k=Path(m.filename)
                    assert not k.is_absolute() and '..' not in k.parts and chr(92) not in m.filename
                    assert not m.is_dir() and (m.external_attr>>16)&0o170000!=0o120000
                assert z.testzip() is None
                root.mkdir()
                for m in z.infolist():
                    dst=root/m.filename
                    dst.parent.mkdir(exist_ok=True,parents=True)
                    with dst.open('xb') as f:f.write(z.read(m))
        else:
            extract(path,root)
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
                      'setup','boot','endpoint','session','cli','cutoff','module','panel')})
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
