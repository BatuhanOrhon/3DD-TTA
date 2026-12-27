"""Preserve the multi-domain run, index its raw files and publish only compact counts."""
import json,shutil,sys
from pathlib import Path
from datetime import datetime,timezone

from .verify import HERE,STUDY,digest,verify


def place(run,panel):
    verify(run,panel)
    z=run.with_name(run.name+'_complete.zip')
    data=json.loads((run/'plan.json').read_text())
    env=json.loads((run/'remote.json').read_text())
    status=json.loads((run/'exit.json').read_text())
    assert data['rid']==run.name
    key=datetime.strptime(run.name.split('_')[0],'%Y%m%dT%H%M%SZ').strftime('%Y%m%d-%H%M%S')
    data.update(bytes=z.stat().st_size,sha256=digest(z),local=str(z),
                drive='MyDrive/thesis/result/'+STUDY+'/'+run.name+'/'+z.name,
                phase=digest(run/'phase.py'),commit=env['commit'],patch=env['patch'],
                start=datetime.fromtimestamp(env['started'],timezone.utc).isoformat(),
                end=datetime.fromtimestamp(status['finished'],timezone.utc).isoformat(),domains={})
    suffix='_pca' if data.get('pca_check') else ''
    if data.get('pm'):suffix='_pm'
    for ds in data['datasets']:
        alias={'modelnet':'modelnet40_c','scan':'scanobjectnn_c','shapenet':'shapenet_c'}[ds]
        s=run/ds
        dst=Path('result')/alias/STUDY/(key+'_xyz_cf')
        dst.mkdir(parents=True,exist_ok=False)
        for f in [*s.iterdir(),*(run/n for n in ['stdout.log','plan.json','setup.json','phase.py','source.zip','exit.json','remote.json','remote.patch'])]:
            assert f.is_file() and not f.is_symlink()
            shutil.copyfile(f,dst/f.name)
            assert digest(dst/f.name)==digest(f)
        cfg=json.loads((s/'config.json').read_text())
        env_ds=json.loads((s/'environment.txt').read_text())
        data['domains'][ds]=dict(path=str(dst),methods=cfg['methods'],shape=[16,len(cfg['ids'])],
            weights=cfg['states'],batch=cfg['batch'],memory=env_ds['loaded_memory'],
            calibration=env_ds['head_calibration'],sha={p.name:digest(p) for p in sorted(s.iterdir())})
        for f in ('summary.csv','per_corruption.csv','paired.csv'):
            with (HERE/(ds+suffix+'_'+f)).open('xb') as out:
                out.write((s/f).read_bytes())
        print(dst)
    with (HERE/('receipt_'+data['datasets'][0]+suffix+'.json')).open('x') as file:
        json.dump(data,file,indent=2)
        file.write('\n')
    print(data['start'],data['end'],data['sha256'],data['bytes'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable validation')
    place(*map(Path,sys.argv[1:]))
