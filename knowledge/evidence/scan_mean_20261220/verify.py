"""Validate raw Drive archive, recompute metrics from every block and check compact evidence."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


from knowledge.evidence.scan_mean_20261220 import analysis, study as s

FOLDER = Path(__file__).parent


def check(z):
    names = z.namelist()
    if len(set(names))!=len(names) or sum(i.file_size for i in z.infolist())>400_000_000:
        raise ValueError('Duplicate or excessive archive')
    for item in z.infolist():
        k = Path(item.filename)
        if k.is_absolute() or '..' in k.parts or item.external_attr>>16 & 0o170000 == 0o120000:
            raise ValueError('Unsafe archive')
    if z.testzip() is not None:
        raise ValueError('CRC mismatch')


def audit(path,record, *, tabulate=analysis.tables, recount=s.recount, extra=()):
    if path.name!=record['run_id']+'.zip' or s.g.report.file_sha(path)!=record['sha256']:
        raise ValueError('Archive identity')
    with ZipFile(path) as z, TemporaryDirectory() as tmp:
        check(z)
        read=z.read
        for name in 'command.txt config.json environment.txt stdout.log summary.csv per_corruption.csv notes.md'.split():
            assert read(name).strip()
        package=read('proof/science.zip')
        assert s.g.sha(package)==record['sha']
        assert s.g.sha(read('proof/launch_mean_'+record['launch_sha'][:14]+'.py'))==record['launch_sha']
        with ZipFile(io.BytesIO(package)) as code:
            check(code)
            spec=json.loads(code.read('package.json'))
            assert spec['base']==record['source'] and spec['run_id']==record['run_id']
            assert len(code.namelist())==1+len(spec['sources'])
            assert all(s.g.sha(code.read(k))==v for k,v in spec['sources'].items())
            for name in ('paths.py','study.py','run.py','sample.json','panel.py'):
                assert code.read('knowledge/evidence/'+FOLDER.name+'/'+name)==(FOLDER/name).read_bytes()
            if s.HERE != FOLDER:
                for name in ('run.py','panel.py','sample.json',*extra):
                    assert code.read('knowledge/evidence/'+s.DIR+'/'+name)==(s.HERE/name).read_bytes()
            assert code.read('lion_surface_pm.py')==(s.e.run.ROOT/'lion_surface_pm.py').read_bytes()
        inputs = Path(tmp)/'sample.zip'
        inputs.write_bytes(read('proof/sample.zip'))
        meta,data = s.inputs(inputs)
        result = recount(read,meta,data)
        cfg,scores,timings,_ = result
        assert cfg['package']==record['sha'] and cfg['boot']==record['boot'] and cfg['run_id']==record['run_id']
        setup=json.loads(read('proof/setup_'+cfg['boot']+'.json'))
        assert setup['status']=='passed' and setup['modelnet_corruption_arrays']==15
        env=json.loads(read('environment.txt'))
        local,=[v for k,v in env.items() if k.startswith('hardware_')]
        remote,=[v for k,v in env.items() if k.startswith('remote_')]
        assert remote['source_commit']==record['source'] and remote['package_sha']==record['sha']
        assert local['boot']==remote['boot']==cfg['boot'] and remote['runtime']==record['session']
        assert local['states']==cfg['states'] and local['chosen']==cfg['geometry_batch']
        assert remote['training_panel']==meta['archive'] and remote['h5']==meta['train']
        assert local['cuda']=='12.1' and local['gpu']==s.e.run.GPU
        assert read('command.txt').decode().strip().endswith(' '.join(local['command']))
        logs=read('stdout.log').decode().splitlines()
        assert logs[-1]=='PANEL_VERIFIED 192 '+cfg['run_id']
        assert [l.split()[1] for l in logs if l.startswith('SMOKE_PASSED ')]==['upsampling','rotation']
        events=[l.split()[3] for l in logs if l.startswith('SEALED ')]
        expected={j[-1] for j in s.jobs()}
        assert len(events)==len(expected)==192 and set(events)==expected
        assert set(n for n in z.namelist() if n.endswith('.npz'))==expected
        generated=s.reports(result,data['labels'])
        for name,blob in generated.items():
            assert s.g.checked(read,name)==blob
        tables=tabulate(result,meta,data)
        tables.update({k:v.replace(b'\r\n',b'\n') for k,v in generated.items()})
        receipt=dict(record,bytes=path.stat().st_size,entries=len(z.namelist()),drive='MyDrive/thesis/result/'+s.DIR+
                     '/archives/'+record['run_id']+'_'+record['sha256']+'.zip',local=str(path),
                     dataset=cfg['dataset'],data=cfg['data'],train=cfg['train'],root=remote['root_commit'],
                     start=remote['start_time'],gpu=local['gpu'],cuda=local['cuda'],torch=local['torch'],
                     states=cfg['states'],blocks=len(expected),objects=s.N,observations=s.N*16,
                     raw_logit_vectors=len(s.HEADS)*len(cfg['views'])*s.N*16,
                     seconds=sum(sec for t in timings.values() for sec,_ in t),
                     peak_mib=max(mem for t in timings.values() for _,mem in t),
                     profile=local['profile'],batch=local['chosen'],setup=s.g.sha(read('proof/setup_'+cfg['boot']+'.json')),
                     tables={n:s.g.sha(b) for n,b in tables.items()})
        return receipt,tables


def main():
    record=json.loads((FOLDER/'receipt.json').read_bytes())
    path=Path(record['local'])
    new,tables=audit(path,record)
    if new!=record or not all((FOLDER/k).read_bytes()==b for k,b in tables.items()):
        raise ValueError('Published evidence differs')
    print('ARCHIVE_RECOUNT_OK',record['sha256'])


if __name__=='__main__':
    main()
