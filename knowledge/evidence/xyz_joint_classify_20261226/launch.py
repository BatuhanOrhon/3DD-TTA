"""Colab CLI phase. Submit with an explicit immutable plan and the exact phase bytes."""
def launch(plan,phase):
    import hashlib,json,os,shutil,subprocess,time
    from pathlib import Path
    from zipfile import ZipFile

    def sha(data):
        return hashlib.sha256(data).hexdigest()

    def put(p,data):
        p.parent.mkdir(exist_ok=True,parents=True)
        with p.open('xb') as f:f.write(data)
        assert sha(p.read_bytes())==sha(data)

    def unpack(zpath,dst):
        with ZipFile(zpath) as z:
            assert len(set(z.namelist()))==len(z.namelist()) and sum(m.file_size for m in z.infolist())<400*1024**2
            for m in z.infolist():
                path=Path(m.filename)
                assert not path.is_absolute() and '..' not in path.parts and chr(92) not in m.filename
                assert (m.external_attr>>16)&0o170000!=0o120000
                put(dst/path,z.read(m))

    home=Path('/content')
    repo=home/'3DD-TTA'
    drive=home/'drive'
    rid=plan['rid']
    work=home/('work_'+rid)
    out=work/rid
    study=plan.get('study','xyz_joint_classify_20261226')
    repair=study=='xyz_repair_20261226'
    assert repair or study in ('xyz_joint_classify_20261226','xyz_transfer_20261226')
    transfer=repair or study=='xyz_transfer_20261226'
    backup=drive/'MyDrive/thesis/result'/study/rid
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot']
    assert drive.is_mount() and shutil.disk_usage(home).free>5*1024**3
    assert not work.exists() and not backup.exists() and time.time()<plan['cutoff']-600
    assert all((repo/'.colab_setup/native'/(k+'.complete')).is_file()
               for k in ('prepare','emd','chamfer','pointnet2','pvcnn-smoke'))
    receipt=(home/'cli_setup_verification.json').read_bytes()
    assert json.loads(receipt)['status']=='passed' and sha(receipt)==plan['setup']
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    out.mkdir(parents=True)
    put(out/'phase.py',phase.encode())
    put(out/'setup.json',receipt)
    put(out/'plan.json',json.dumps(plan,sort_keys=True).encode())
    put(backup/'phase.py',phase.encode())
    print('PHASE_STARTED',rid,sha(phase.encode()),flush=True)
    try:
        code=(home/plan['upload']).read_bytes()
        assert sha(code)==plan['source']
        put(out/'source.zip',code)
        unpack(out/'source.zip',work/'source')
        if plan['datasets']==['shapenet']:
            assert transfer and not plan['parts']
            if repair and not plan.get('check'):
                data=(home/('train_'+plan['inputs'][:16]+'.npz')).read_bytes()
                assert sha(data)==plan['inputs']
                put(work/'unpacked'/'train.npz',data)
            assert shutil.disk_usage(home).free>10*1024**3
        else:
            with (work/'inputs.zip').open('xb') as fp:
                for key,h in plan['parts']:
                    data=(home/key).read_bytes()
                    assert sha(data)==h
                    fp.write(data)
            assert sha((work/'inputs.zip').read_bytes())==plan['inputs']
            unpack(work/'inputs.zip',work/'unpacked')
        def git(*args):
            return subprocess.check_output(['git','-C',str(repo),*args])
        env=dict(PYTHONPATH=str(work/'source')+':'+str(repo),PYTHONNOUSERSITE='1',
                 OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
        cmd=['timeout',str(int(plan['cutoff']-time.time())),'conda','run','--no-capture-output','-n',
             '3dd_tta_env','python','-B','-u','-m','knowledge.evidence.'+study+'.worker',
             str(work/'unpacked'),str(out),'--source',plan['source'],'--cutoff',str(plan['cutoff']),
             *(['--inputs',plan['inputs']] if transfer else []),
             *(['--pca-check'] if plan.get('pca_check') else []),
             '--boot',plan['boot'],*(['--half'] if plan.get('half') else []),'--datasets',*plan['datasets']]
        assert int(cmd[1])>300
        patch=git('diff','--binary','HEAD')
        put(out/'remote.patch',patch)
        extra={name:sha((repo/name).read_bytes()) for name in git('ls-files','--others','--exclude-standard','--','*.py','*.cu','*.cpp','*.so').decode().splitlines() if (repo/name).is_file()}
        info=dict(boot=plan['boot'],started=time.time(),cmd=cmd,env=env,commit=git('rev-parse','HEAD').decode().strip(),
                  status=git('status','--short','--untracked-files=no').decode(),patch=sha(patch),extra=extra,
                  gpu=subprocess.check_output(['nvidia-smi'],text=True),
                  packages=json.loads(subprocess.check_output(['conda','run','-n','3dd_tta_env','python','-m','pip','list','--format=json'])))
        put(out/'remote.json',json.dumps(info,indent=2).encode())
        put(backup/'remote.json',(out/'remote.json').read_bytes())
        if transfer:
            put(backup/'source.zip',code)
            put(backup/'plan.json',(out/'plan.json').read_bytes())
        print('SOURCES_READY',rid,info['commit'],flush=True)
        with (out/'stdout.log').open('x') as log:
            proc=subprocess.Popen(cmd,cwd=work/'source',env=dict(os.environ,**env),stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line,end='',flush=True)
                if ' BLOCK_READY ' in line:
                    ds,k,h=line.split()[-3:]
                    block=(out/ds/(k+'.npz')).read_bytes()
                    assert sha(block)==h
                    put(backup/'blocks'/ds/(k+'.npz'),block)
                    if transfer and k=='original':
                        for item in ['config.json','environment.txt','command.txt','notes.md']:
                            put(backup/'blocks'/ds/item,(out/ds/item).read_bytes())
        rc=proc.wait()
        put(out/'exit.json',json.dumps(dict(code=rc,finished=time.time())).encode())
        assert rc==0 and (out/'stdout.log').read_text().splitlines()[-1].endswith(' WORKER_COMPLETE '+rid)
        for ds in plan['datasets']:
            assert len(list((out/ds).glob('*.npz')))==(len(plan['kinds']) if repair else 16)
            for k in ('summary.csv','per_corruption.csv','paired.csv','notes.md','command.txt','environment.txt','config.json'):
                assert (out/ds/k).stat().st_size>0
        status='complete'
    except BaseException:
        import traceback
        put(out/'failure.txt',traceback.format_exc().encode())
        status='partial'
        raise
    finally:
        zpath=home/(rid+'_'+status+'.zip')
        with ZipFile(zpath,'x') as z:
            for f in sorted(out.rglob('*')):
                if f.is_file():z.write(f,str(f.relative_to(out)))
        data=zpath.read_bytes()
        print('VM_ARCHIVE',zpath,len(data),sha(data),flush=True)
        put(backup/zpath.name,data)
        print('DRIVE_VERIFIED',backup/zpath.name,len(data),sha(data),flush=True)
    print('XYZ_JOINT_DONE_'+rid,flush=True)
