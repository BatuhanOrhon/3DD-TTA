"""One CLI cell per attempt. Keep the subprocess and its durable log independent of the transport."""
def launch(plan, package, launcher):
    import fcntl,hashlib,io,json,os,shutil,subprocess,sys,time
    from pathlib import Path
    from zipfile import ZipFile, ZIP_STORED
    def sha(b):
        return hashlib.sha256(b).hexdigest()
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(4<<20),b''):h.update(b)
        return h.hexdigest()
    def encoded(d):
        return json.dumps(d,sort_keys=True,allow_nan=False).encode()
    def put(path,b):
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb') as f:f.write(b)
        assert digest(path)==sha(b)
    def safe(z,key):
        assert not Path(key).is_absolute() and '..' not in Path(key).parts and chr(92) not in key
        assert (z.getinfo(key).external_attr>>16)&0o170000!=0o120000
        return z.read(key)

    home=Path('/content')
    drive=home/'drive'
    root=home/'3DD-TTA'
    cfg=plan['frozen']
    out=Path(plan['out'])
    attempt=plan['attempt']
    proof=out/'attempts'/attempt
    work=home/(plan['run_id']+'_'+attempt)
    source=work/'source'
    assert out==drive/'MyDrive/thesis/result/paired_final_20261220'/plan['run_id']
    limit=min(plan['cutoff'],plan.get('active_until',plan['cutoff']))
    assert drive.is_mount() and time.time()<limit-600 and shutil.disk_usage(home).free>5*1024**3
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot']
    assert not (work.exists() or proof.exists())
    assert sha(package)==plan['sha'] and sha(launcher.encode())==plan['launch_sha']
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()
    assert git('rev-parse','HEAD')==cfg['root']
    setup=home/'cli_setup_verification.json'
    a=json.loads(setup.read_bytes())
    gpu=plan.get('gpu','NVIDIA L4')
    assert a['status']=='passed' and a['gpu']==gpu and a['torch_cuda']=='12.1'
    assert subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()==[gpu]
    assert a['modelnet_corruption_arrays']==15 and {'FPS','KNN','EMD finite output','Chamfer identical input'}<=set(a['native_checks'])
    for n in ('prepare','emd','chamfer','pointnet2','pvcnn-smoke'):
        assert (root/'.colab_setup/native'/(n+'.complete')).is_file()
    lock=(home/'paired_final.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    work.mkdir()
    proof.mkdir(parents=True)
    print('ATTEMPT',str(work),time.time(),flush=True)
    if (out/'config.json').exists():
        assert (out/'config.json').read_bytes()==encoded(cfg)
    else:
        put(out/'config.json',encoded(cfg))
    with ZipFile(io.BytesIO(package)) as z:
        for k in z.namelist():
            assert Path(k).name==k
            put(work/k,safe(z,k))
    plan_bytes=encoded(plan)
    put(work/'attempt.json',plan_bytes)
    for key,blob in {'package.zip':package,'launch.py':launcher.encode(),'attempt.json':plan_bytes,
                     'setup.json':setup.read_bytes(),'config.json':encoded(cfg),'notes.md':cfg['notes'].encode()}.items():
        put(proof/key,blob)
    extra=out/'recovery.zip'
    if not extra.exists():
        old=home/'20261220T142000Z_scan_cf_b1/source'
        package0=home/('scan_mean_'+cfg['science']+'.zip')
        assert digest(package0)==cfg['science']
        recovery=work/'recovery.zip'
        with ZipFile(recovery,'x',ZIP_STORED) as z:
            z.write(package0,'science.zip')
            for k in ('model/curvenet.npz','model/dgcnn.npz','model/pointnext.npz','pilot.zip'):
                z.write(old/k,k)
            z.write(home/'mn_assets_85e3bfb9_dgcnn_20261220.zip','mn.zip')
            z.write(home/'mn_curvenet_1288beba_final20261220.pth','curve.pth')
        put(extra,recovery.read_bytes())
        put(extra.with_suffix('.sha256'),digest(extra).encode())
    assert digest(extra)==extra.with_suffix('.sha256').read_text()
    with ZipFile(extra) as z:
        base=safe(z,'science.zip')
        assert sha(base)==cfg['science']
        put(proof/'science.zip',base)
        with ZipFile(io.BytesIO(base)) as sci:
            spec=json.loads(sci.read('package.json'))
            assert len(sci.namelist())==len(spec['sources'])+1
            for k,h in spec['sources'].items():
                b=safe(sci,k)
                assert sha(b)==h
                if k=='knowledge/evidence/scan_preserve_20261220/run.py' and gpu!='NVIDIA L4':
                    # The archived context manager sets the device checked by initialize().
                    assert gpu in ('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB')
                    assert b.count(b"'NVIDIA L4'")==1
                    b=b.replace(b"'NVIDIA L4'",repr(gpu).encode())
                    print('DEVICE_BINDING',k,h,sha(b),gpu,flush=True)
                put(source/k,b)
        for k,v in json.loads((source/'assets.json').read_bytes()).items():
            key='pilot.zip' if k=='pilot' else 'model/'+k+'.npz'
            b=safe(z,key)
            assert sha(b)==v['sha256']
            put(source/key,b)
        mn=safe(z,'mn.zip')
        assert sha(mn)==cfg['mn_assets']
        with ZipFile(io.BytesIO(mn)) as m:
            for k in m.namelist():
                put(work/'modelnet'/k,safe(m,k))
        meta=json.loads((work/'assets.json').read_bytes())
        curve=meta['curve']
        put(work/'modelnet'/curve['config']['checkpoint'],safe(z,'curve.pth'))
        for k,h in curve['files'].items():
            assert digest(work/'modelnet'/k)==h
    print('SOURCES_AND_WEIGHTS_VERIFIED',flush=True)
    receipt=json.loads((source/'scan_input_delivery.json').read_bytes())
    assert receipt['sha256']==cfg['scan_input']==json.loads((source/'cfgs/lion_scan_surface_assets.json').read_bytes())['input_sha256']
    prior=home/'lion_scan_inputs.zip'
    if not prior.is_file():
        cache=drive/'MyDrive/thesis/result/scanobjectnn_c/cloudfixer_plain'/('inputs_'+cfg['scan_input'])
        tmp=work/'scan.part'
        with tmp.open('xb') as f:
            for name,expected in sorted(receipt['chunks'].items()):
                assert Path(name).name==name
                b=(cache/name).read_bytes()
                assert sha(b)==expected
                f.write(b)
        assert digest(tmp)==cfg['scan_input']
        tmp.rename(prior)
    assert digest(prior)==cfg['scan_input']
    with ZipFile(prior) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        manifest=z.read('manifest.json')
        assert sha(manifest)=='718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97'
        for k,v in json.loads(manifest)['files'].items():
            if k.startswith('openpoints/') or k=='pointnet2_batch_cuda.cpython-38-x86_64-linux-gnu.so':
                b=safe(z,k)
                assert sha(b)==v['sha256']
                put(source/k,b)
        for name,entry in meta['scan'].items():
            b=safe(z,'datasets/scanobjectnn_c/'+name)
            assert sha(b)==entry['sha256'] and len(b)==entry['bytes']
            put(work/'scan'/name,b)
    for name,entry in meta['modelnet'].items():
        b=(root/'data/modelnet40_c'/name).read_bytes()
        assert sha(b)==entry['sha256'] and len(b)==entry['bytes']
        put(work/'modelnet'/name,b)
    print('BENCHMARK_INPUTS_VERIFIED',len(meta['scan']),len(meta['modelnet']),flush=True)
    entry=work/'run.py'
    if 'scheduler_sha' in plan:
        assert sha(A100_SOURCE.encode())==plan['scheduler_sha']
        entry=work/'a100.py'
        put(entry,A100_SOURCE.encode())
        put(proof/'a100.py',A100_SOURCE.encode())
    params=dict(PYTHONPATH=str(source)+':'+str(root),SCAN_DEV_PANEL='repeat',PYTHONNOUSERSITE='1',
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    cmd=['timeout',str(int(limit-time.time())),'conda','run','--no-capture-output','-n',
         '3dd_tta_env','python','-B','-u',str(entry)]
    assert int(cmd[1])>300
    info=dict(boot=plan['boot'],start=time.time(),cli='0.8.1',source=plan['source'],root=git('rev-parse','HEAD'),
              status=git('status','--porcelain','--untracked-files=no'),params=params,
              patch_sha=sha(subprocess.check_output(['git','-C',str(root),'diff','HEAD'])),
              extra={k:digest(root/k) for k in git('ls-files','--others','--exclude-standard','--','*.py','*.cu','*.so','*.cpp').splitlines() if (root/k).is_file()},
              gpu=subprocess.check_output(['nvidia-smi'],text=True),recovery=digest(extra),
              packages=json.loads(subprocess.check_output(['conda','run','-n','3dd_tta_env','python','-m','pip','list','--format=json'])))
    put(proof/'environment.txt',encoded(info))
    put(proof/'command.txt',(' '.join(cmd)+'\n').encode())
    log=proof/'stdout.log'
    with log.open('xb',buffering=0) as f:
        child=subprocess.Popen(cmd,cwd=root,env=dict(os.environ,**params),stdout=f,stderr=subprocess.STDOUT,
                               start_new_session=True,pass_fds=(lock.fileno(),))
        put(proof/'pid.txt',str(child.pid).encode())
        print('CHILD',child.pid,flush=True)
        last='loading'
        recent=time.monotonic()
        with log.open('r',errors='replace') as read:
            while True:
                line=read.readline()
                if line:
                    print(line,end='',flush=True)
                    if line.startswith(('B1_WARM','BLOCK_VERIFIED','CONDITION_VERIFIED','ARCHIVE_VERIFIED','DATASET_VERIFIED','FINAL_MATRIX_VERIFIED')):
                        last=line.strip()
                elif child.poll() is not None:
                    for end in read:
                        print(end,end='',flush=True)
                    break
                else:
                    time.sleep(1)
                if time.monotonic()-recent>45:
                    print(time.strftime('%FT%TZ',time.gmtime()),last,flush=True)
                    recent=time.monotonic()
    rc=child.wait()
    ok=rc==0 and 'FINAL_MATRIX_VERIFIED '+plan['run_id']+' 48784' in log.read_text().splitlines()
    put(proof/'exit.json',encoded(dict(code=rc,ok=ok,end=time.time())))
    print('PROCESS_EXIT',rc,ok,flush=True)
    if not ok:
        with ZipFile(work/'partial.zip','x') as z:
            for q in proof.iterdir():
                if q.is_file():z.write(q,q.name)
        put(out/('partial_'+attempt+'.zip'),(work/'partial.zip').read_bytes())
        raise RuntimeError('Partial result preserved')
    print('FINISHED',plan['run_id'],flush=True)
