"""Verify a B1 archive and reproduce its tables with CPU NumPy, without loading checkpoints."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.dgcnn_gate_20261220.timing import METHODS, tables

HERE = Path(__file__).parent
PREV = HERE.parent/'scan_preserve_20261220'


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def check(z):
    names = z.namelist()
    if len(set(names)) != len(names) or sum(i.file_size for i in z.infolist()) > 400_000_000:
        raise ValueError('Duplicate or excessive archive')
    for entry in z.infolist():
        p = Path(entry.filename)
        if p.is_absolute() or '..' in p.parts or '\\' in entry.filename or entry.external_attr>>16 & 0o170000 == 0o120000:
            raise ValueError('Unsafe path')
    assert z.testzip() is None


def paired(rows):
    trials = [r['trials'] for r in rows]
    calls = np.array([r['conditional']['called'] for r in trials])
    timings = np.array([[t[m]['ms'] for m in METHODS] for t in trials])
    rng = np.random.default_rng(20261225)
    draw = rng.integers(16,size=(10000,16))
    sampled = timings.reshape(15,16,len(METHODS)).mean(axis=0)[draw].mean(axis=1)
    bounds = np.quantile(sampled[:,0:1]/sampled,[.025,.975],axis=0).T
    return dict(bootstrap_seed=20261225,draws=len(draw),unit='training object, all 15 corruptions together',
                speedup_95=dict(zip(METHODS,bounds.tolist())),
                faster=dict(zip(METHODS,(timings < timings[:,0:1]).sum(0).tolist())),
                source_correct=sum(r['trials']['conditional']['source']==r['label'] for r in rows),
                changes_from_terminal=sum(t['conditional']['pred']!=t['XYZ_t0']['pred'] for t in trials),
                lion_calls=int(calls.sum()),
                ms_by_call={str(c):float(timings[calls==c,-1].mean()) for c in (False,True) if (calls==c).any()})


def verify(path, digest):
    assert sha(path.read_bytes()) == digest
    with ZipFile(path) as z:
        check(z)
        read = z.read
        def doc(k):
            return json.loads(read(k))
        plan, config = doc('plan.json'), doc('config.json')
        env, setup = doc('environment.txt'), doc('setup.json')
        assert all(config[k] == v for k,v in plan.items())
        assert env['source'] == plan['source'] and env['root'] == plan['root']
        assert env['boot'] == plan['boot'] == config['backend']['boot']
        assert setup['gpu'] == config['backend']['gpu'] == 'NVIDIA L4'
        assert setup['status'] == 'passed' and setup['torch_cuda'] == config['backend']['cuda'] == '12.1'
        assert path.stem == plan['run_id'] and path.stem in read('command.txt').decode()
        assert read('command.txt').decode().strip().endswith(' '.join(config['backend']['command']))
        assert read('notes.md').decode() == plan['notes']
        assert sha(read('timing.py')) == plan['worker_sha']
        assert config['seed'] == 0 and config['batch'] == 1 and config['severity'] == 5
        assert config['methods'] == list(METHODS) and config['pm'] == [20,10,0] and config['extra_noise'] == 0
        logs = read('stdout.log').decode().splitlines()
        assert logs[-1] == 'B1_VERIFIED 256' and set(doc('warmup.json')) == set(METHODS)
        mn = 'modelnet' in plan
        panel = json.loads((HERE/'modelnet_sample.json' if mn else PREV/'sample.json').read_bytes())
        ref = json.loads((PREV/'cf_receipt.json').read_bytes())
        assert plan['source_bundle'] == ref['sha'] and plan['cf_zip'] == ref['sha256']
        assert plan['states'] == ref['states'] and config['model']=='dgcnn'
        assert plan['data'] == panel['archive']
        assets = {'science.zip':plan['source_bundle'],'sample.zip':plan['data']}
        if mn:
            assets['assets.zip'] = plan['asset_sha']
            assert plan['modelnet'] == panel and plan['train'] == panel['train_archive']
        else:
            assert plan['train'] == panel['train']
        for name, h in assets.items():
            b = read(name)
            assert sha(b) == h
            with ZipFile(io.BytesIO(b)) as bundle:
                check(bundle)
                if name == 'sample.zip':
                    assert set(bundle.namelist()) == set(panel['payloads'])
                    assert all(sha(bundle.read(k))==v for k,v in panel['payloads'].items())
                    ids, labels = (np.load(io.BytesIO(bundle.read(k+'.npy')),allow_pickle=False) for k in ('ids','labels'))
                if name == 'assets.zip':
                    man = json.loads(bundle.read('confirm_dgcnn.json'))
                    assert man == json.loads((HERE.parents[2]/'cfgs/confirm_dgcnn.json').read_bytes())
                    assert man['state'] == plan['model_state'] and all(sha(bundle.read(k))==v for k,v in man['files'].items())
        ix = list(range(16)) if mn else np.random.default_rng(20261222).choice(384,16,replace=False).tolist()
        assert ix == config['index'] and config['ids'] == ids[ix].tolist() and config['labels'] == labels[ix].tolist()
        kinds = config['conditions']
        assert kinds == panel['conditions'] and len(kinds) == 16
        rows = []
        for i,k in enumerate(kinds):
            part = doc(k+'.json')
            assert len(part)==16 and [r['label'] for r in part] == config['labels']
            assert [j for j,r in enumerate(part) if 'cf_repeat' in r] == [0]
            rows.extend(part)
            assert f'SEALED {k} {len(rows)}' in logs
        order = np.random.default_rng(20261223)
        for r in rows:
            assert list(r['trials']) == [METHODS[i] for i in order.permutation(len(METHODS))]
        reports = tables(rows,kinds,config['ids'],40 if mn else 15)
        for name, text in zip(('summary.csv','per_corruption.csv'),reports):
            assert text.encode() == read(name), name
        receipt = {k:plan[k] for k in ('run_id','session','boot','source','root','worker_sha','source_bundle','data','train','states')}
        receipt.update(sha256=digest,bytes=path.stat().st_size,entries=len(z.namelist()),local=str(path),
                       drive='MyDrive/thesis/result/dgcnn_gate_20261220/'+path.name,
                       launch_sha=sha(read('launch.py')),start=env['start'],gpu=setup['gpu'],cuda=setup['torch_cuda'],
                       dataset=config['dataset'],ids=config['ids'],observations=len(rows),methods=METHODS,
                       peak_mib=max(t['peak'] for r in rows for t in r['trials'].values())/2**20,
                       repeat_changed=[r['kind'] for r in rows[::16] if r['cf_repeat']['pred']!=r['trials']['CF30_native']['pred']],
                       corrupt=paired(rows[16:]))
        if mn:
            receipt.update(asset_sha=plan['asset_sha'],model_state=plan['model_state'])
        return ('modelnet' if mn else 'scan'), receipt, reports


if __name__ == '__main__':
    tag, receipt, reports = verify(Path(sys.argv[1]),sys.argv[2])
    for name, text in zip(('receipt.json','summary.csv','per_corruption.csv'),(json.dumps(receipt,indent=2)+'\n',*reports)):
        target = HERE/(tag+'_'+name)
        if target.exists():
            assert target.read_text() == text
        else:
            with target.open('x') as file:
                file.write(text)
    print(reports[0],receipt['repeat_changed'],receipt['corrupt'])
