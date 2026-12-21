"""Transfer new sealed archives through the assigned CLI. Never start a kernel or retry an experiment."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
if __package__:
    from .verify import PREP, HERE, verify, p
else:
    from verify import PREP, HERE, verify, p


def get(session,source,dest,digest=None):
    def valid(path):
        if digest is not None and p.sha(path.read_bytes())!=digest:
            raise ValueError('Download hash mismatch '+source)
    if dest.exists():
        valid(dest)
        return
    dest.parent.mkdir(exist_ok=True,parents=True)
    for i in range(3):
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            path=Path(tmp)/dest.name
            try:
                r=subprocess.run(['colab','download','-s',session,source,str(path)],
                                 capture_output=True,timeout=240)
                if r.returncode or not path.is_file():
                    raise RuntimeError('CLI transfer failed '+source)
                valid(path)
                os.link(path,dest)
                return
            except (RuntimeError,subprocess.TimeoutExpired):
                if i==2:
                    raise
                time.sleep(15)


def collect(plan,ds,k,name,h,size=None):
    rid=plan['run_id']
    attempt=plan['attempt']
    assert ds in p.SETS and k in p.KINDS and name==rid+'_'+ds+'_'+k+'.zip'
    folder={'scan':'scanobjectnn_c','modelnet':'modelnet40_c'}[ds]
    dest=HERE.parents[2]/'result'/folder/HERE.name/name
    drive=PREP/'drive'/name
    remote=plan['out']+'/archives/'+name
    prior=size is None
    if prior:
        # A replacement VM only has the sealed Drive archive from the previous attempt.
        get(plan['session'],remote,dest,h)
        size=dest.stat().st_size
    else:
        get(plan['session'],remote,drive,h)
        get(plan['session'],'/content/'+rid+'_'+attempt+'/'+name,dest,h)
        assert dest.stat().st_size==drive.stat().st_size==int(size)
    blocks=verify(dest,plan,ds,k,h)
    receipt=dict(name=name,run=rid,dataset=ds,kind=k,sha256=h,bytes=int(size),
                 n=sum(len(b['ids']) for b in blocks),blocks=len(blocks),
                 local=str(dest.relative_to(HERE.parents[2])),drive=remote)
    file=PREP/(ds+'_'+k+'_verified.json')
    if prior and (not file.exists() or 'recovered' in json.loads(file.read_bytes())):
        receipt['recovered']='prior archive, no second VM copy'
    if not file.exists():
        with file.open('xb') as f:
            f.write(p.dump(receipt))
    assert json.loads(file.read_bytes())==receipt
    print('LOCAL_VERIFIED',ds,k,receipt['n'],h,flush=True)
    return blocks


def aggregate(plan,ds,parts):
    assert set(parts)==set(p.KINDS)
    folder=PREP/'recount'/ds
    folder.mkdir(parents=True,exist_ok=True)
    ordered=[b for k in p.KINDS for b in parts[k]]
    rows=sum([p.report(parts[k],ds,[k],plan['run_id']) for k in p.KINDS],[])
    assert len(ordered)==16*((p.SETS[ds][0]+p.BLOCK-1)//p.BLOCK)
    summary=p.report(ordered[len(parts['original']):],ds,p.KINDS[1:],plan['run_id'])+rows[:12]
    for name,values in [('summary',summary),('paired',p.contrasts(ordered,ds)),('per_corruption',rows)]:
        target=folder/(name+'.csv')
        data=p.csv_bytes(values)
        if not target.exists():
            with target.open('xb') as f:
                f.write(data)
        assert target.read_bytes()==data
        remote=PREP/'drive'/ds/target.name
        get(plan['session'],plan['out']+'/tables/'+ds+'/'+target.name,remote)
        import csv
        original=list(csv.DictReader(remote.read_text().splitlines()))
        assert len(original)==len(values)
        for expected,observed in zip(values,original):
            assert expected.keys()==observed.keys()
            for key,v in expected.items():
                if isinstance(v,(float,np.floating)):
                    np.testing.assert_allclose(float(observed[key]),v,rtol=1e-8,atol=1e-7)
                else:
                    assert str(v)==observed[key]
    print('DATASET_RECOUNT_VERIFIED',ds,len(ordered),flush=True)


def pending(log,rid,remote=''):
    blocks={}
    archives={}
    # CLI heartbeats inflate its byte length. An overlapping Drive snapshot can be newer and smaller.
    for line in (log+'\n'+remote).splitlines():
        fields=line.split()
        if not fields:
            continue
        if fields[0]=='BLOCK_VERIFIED' and len(fields)==9:
            blocks[tuple(fields[1:4])]=int(fields[4])
        if fields[0]=='ARCHIVE_VERIFIED' and len(fields)==6:
            archives[tuple(fields[1:3])]=fields[3:]
        if fields[0]=='PRIOR_ARCHIVE' and len(fields)==3:
            name,h=fields[1:]
            assert name.startswith(rid+'_') and name.endswith('.zip')
            ds,k=name[len(rid)+1:-4].split('_',1)
            archives[ds,k]=[name,h]
    return blocks,archives


def watch(attempt):
    assert attempt.isalnum()
    plan=json.loads((PREP/('plan_'+attempt+'.json')).read_bytes())
    file=PREP/('run_'+attempt+'.log')
    parts={ds:{} for ds in p.SETS}
    complete=set()
    latest=''
    backup_time=0
    progress=PREP/('progress_'+attempt+'.json')
    print('COLLECTOR_STARTED',os.getpid(),attempt,flush=True)
    while time.time()<plan['cutoff']+900:
        log=file.read_text(errors='replace')
        lost='RuntimeError: Connection was lost.' in log
        if (lost or time.time()-file.stat().st_mtime>270) and time.time()-backup_time>300:
            backup_time=int(time.time())
            snapshot=PREP/('remote_'+str(backup_time)+'.log')
            get(plan['session'],plan['out']+'/attempts/'+attempt+'/stdout.log',snapshot)
            latest=snapshot.read_text(errors='replace')
        blocks,archives=pending(log,plan['run_id'],latest)
        for (ds,k),info in archives.items():
            if k not in parts[ds]:
                parts[ds][k]=collect(plan,ds,k,*info)
        for ds in p.SETS:
            if len(parts[ds])==16 and ds not in complete and ('DATASET_VERIFIED '+ds+' ') in (log+latest):
                aggregate(plan,ds,parts[ds])
                complete.add(ds)
        record=dict(run=plan['run_id'],attempt=attempt,at=time.time(),verified_blocks=len(blocks),
                    inputs=sum(blocks.values()),total=48784,verified_archives=len(archives),
                    downloaded={ds:list(v) for ds,v in parts.items()},recount=sorted(complete))
        tmp=progress.with_suffix('.part')
        tmp.write_bytes(p.dump(record))
        tmp.replace(progress)
        if len(complete)==2 and ('FINAL_MATRIX_VERIFIED '+plan['run_id']+' 48784') in (log+latest):
            marker=PREP/('exit_'+attempt+'.json')
            get(plan['session'],plan['out']+'/attempts/'+attempt+'/exit.json',marker)
            result=json.loads(marker.read_bytes())
            assert result['ok'] and result['code']==0
            print('ALL_RECOUNTED',plan['run_id'],flush=True)
            return
        if 'PROCESS_EXIT ' in log and 'PROCESS_EXIT 0 True' not in log:
            raise RuntimeError('Remote computation failed. Retain partial results.')
        time.sleep(45)
    raise RuntimeError('Scheduled execution window ended')


if __name__=='__main__':
    with (PREP/'collector.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watch(sys.argv[1])
