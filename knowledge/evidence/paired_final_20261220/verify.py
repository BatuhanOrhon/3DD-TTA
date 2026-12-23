"""Verify transferred archives offline against the frozen plan and original label order."""
import csv
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import protocol as p
else:
    import protocol as p

HERE=Path(__file__).resolve().parent
PREP=HERE.parents[2]/'result/preparation'/HERE.name


def check(z,limit):
    names=z.namelist()
    if len(set(names))!=len(names) or sum(i.file_size for i in z.infolist())>limit:
        raise ValueError('Duplicate or oversized ZIP')
    for i in z.infolist():
        k=Path(i.filename)
        if k.is_absolute() or '..' in k.parts or chr(92) in i.filename or i.external_attr>>16&0o170000==0o120000:
            raise ValueError('Unsafe ZIP path')
    if z.testzip() is not None:
        raise ValueError('Invalid CRC')


def labels(ds):
    a=(PREP/(ds+'_labels.npy')).read_bytes()
    assert p.sha(a)==json.loads((HERE/'assets.json').read_bytes())[ds]['label.npy']['sha256']
    return np.load(io.BytesIO(a),allow_pickle=False).reshape(-1)


def unpack(payload,ds,k,j,y,cfg,h):
    assert p.sha(payload)==h
    with ZipFile(io.BytesIO(payload)) as z:
        check(z,2_000_000)
    with np.load(io.BytesIO(payload),allow_pickle=False) as f:
        b=dict(f)
    p.validate(b,ds,k,j,y,cfg)
    assert str(b['boot']) and str(b['attempt'])
    return b


def verify(path,plan,ds,k,h):
    assert path.name==plan['run_id']+'_'+ds+'_'+k+'.zip' and p.sha(path.read_bytes())==h
    cfg=p.sha(p.dump(plan['frozen']))
    with ZipFile(path) as z:
        check(z,96_000_000)
        def doc(name):
            return json.loads(z.read(name))
        index=doc('index.json')
        assert (index['run'],index['dataset'],index['kind'],index['config'])==(plan['run_id'],ds,k,cfg)
        assert doc('config.json')==plan['frozen']
        recorded=doc('attempt.json')
        if recorded['attempt']!=plan['attempt']:
            key=recorded['attempt']
            assert key.startswith('r') and key[1:].isdigit() and 0<int(key[1:])<int(plan['attempt'][1:])
            previous=json.loads((PREP/('plan_'+key+'.json')).read_bytes())
            for field in ('run_id','out','frozen','sha','states','cutoff'):
                assert previous[field]==plan[field]
            plan=previous
        assert recorded==plan
        assert doc('environment.txt')['boot']==plan['boot']==doc('backend.json')['backend']['boot']
        setup=doc('setup.json')
        assert setup['status']=='passed'
        assert setup['gpu']==plan.get('gpu','NVIDIA L4')==doc('backend.json')['backend']['gpu']
        assert z.read('notes.md').decode()==plan['frozen']['notes']
        entry='/a100.py' if 'scheduler_sha' in plan else '/run.py'
        assert z.read('command.txt').decode().strip().endswith(entry)
        for name,expected in [('package.zip',plan['sha']),('science.zip',plan['frozen']['science'])]:
            data=z.read(name)
            assert p.sha(data)==expected
            with ZipFile(io.BytesIO(data)) as package:
                check(package,60_000_000)
        assert p.sha(z.read('launch.py'))==plan['launch_sha']
        starts=range(0,p.SETS[ds][0],p.BLOCK)
        assert set(index['blocks'])=={f'{i:04d}.npz' for i in starts}
        y=labels(ds)
        arrays=[unpack(z.read('blocks/'+name),ds,k,int(name[:-4]),y,cfg,digest)
                for name,digest in sorted(index['blocks'].items())]
        np.testing.assert_array_equal(np.concatenate([b['ids'] for b in arrays]),np.arange(len(y)))
        assert z.read('stdout.log')
        rows=p.report(arrays,ds,[k],plan['run_id'])
        for name in ('per_corruption.csv','summary.csv'):
            old=list(csv.DictReader(io.StringIO(z.read(name).decode())))
            assert len(rows)==len(old)
            for a,b in zip(rows,old):
                assert a.keys()==b.keys()
                for key,value in a.items():
                    if isinstance(value,(float,np.floating)):
                        np.testing.assert_allclose(value,float(b[key]),rtol=1e-10)
                    else:
                        assert str(value)==b[key]
        return arrays


if __name__=='__main__':
    path,attempt,ds,k,h=sys.argv[1:]
    plan=json.loads((PREP/('plan_'+attempt+'.json')).read_bytes())
    blocks=verify(Path(path),plan,ds,k,h)
    print('LOCAL_VERIFIED',ds,k,len(blocks),sum(len(b['ids']) for b in blocks))
