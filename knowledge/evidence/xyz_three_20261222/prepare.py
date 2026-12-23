"""Colab cell after the ten setup receipts. All assets are read-only after admission."""
def prepare(boot, cutoff, out, upload_sha):
    import fcntl, hashlib, io, json, os, shutil, subprocess, sys, time
    from pathlib import Path
    from zipfile import ZipFile

    home = Path('/content')
    drive = home/'drive'
    root = home/'3DD-TTA'
    cache = home/'xyz_three_assets'
    dest = Path(out)/'preparation'/boot
    def guard():
        assert time.time()<cutoff-600 and drive.is_mount()
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
        assert shutil.disk_usage(home).free>8*1024**3
    guard()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
    assert subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader']).splitlines()==[b'NVIDIA L4']
    setup=json.loads((home/'cli_setup_verification.json').read_bytes())
    assert (setup['status'],setup['gpu'],setup['torch_cuda'])==('passed','NVIDIA L4','12.1')
    assert setup['remote_commit']=='a458cd46bba1288a3f41302548bc777700cbc7d4'
    assert all((root/'.colab_setup/native'/(n+'.complete')).is_file() for n in ('prepare','emd','chamfer','pointnet2','pvcnn-smoke'))
    cache.mkdir(exist_ok=True)
    dest.mkdir(parents=True,exist_ok=True)
    lock=(cache/'prepare.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.chdir(root)
    def sha(b):
        return hashlib.sha256(b).hexdigest()
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(4<<20),b''):
                h.update(b)
        return h.hexdigest()
    def put(p,b,h):
        assert sha(b)==h and '..' not in p.parts
        p.parent.mkdir(exist_ok=True,parents=True)
        if not p.exists():
            with p.open('xb') as f:f.write(b)
        assert digest(p)==h
    def run(cmd,tag):
        guard()
        log=dest/(tag+'_'+str(time.time_ns())+'.log')
        print('START',tag,time.time(),flush=True)
        with log.open('xb') as f:
            child=subprocess.Popen(['timeout',str(int(cutoff-time.time())),*cmd],cwd=root,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            for line in child.stdout:
                f.write(line)
                if b'VERIFIED' in line or b' phase=' in line and b' elapsed=' in line:
                    print(line.decode(errors='replace').strip()[:220],flush=True)
            if child.wait()!=0:
                raise RuntimeError((tag,child.returncode,str(log)))
        print('END',tag,digest(log),flush=True)

    upload=home/('xyz_three_'+upload_sha+'.zip')
    assert digest(upload)==upload_sha
    with ZipFile(upload) as z:
        assert sorted(z.namelist())==['checkpoints/pointnext_modelnet40.pth','pointnext_modelnet_cfg.yaml','setup_cloudfixer_point2vec_colab.py']
        for k in z.namelist():
            b=z.read(k)
            put(cache/k,b,sha(b))
    assert digest(cache/'checkpoints/pointnext_modelnet40.pth')=='4c9c6deacc82235b864c6adfe3251c29bc4848038f03fc32402ba302f0b3ff97'
    assert digest(cache/'pointnext_modelnet_cfg.yaml')=='f57f91fd8b03016cb8b3fec63146cf25f0119603bb691a22c62e16569802b4f5'
    project=drive/'MyDrive/thesis/result'
    recovery=project/'paired_final_20261220/20261220T182000Z_paired_final/recovery.zip'
    assert digest(recovery)=='0b98d497ffc4564c0608a1555e11045a64b4d3999c1554dd51ece85762fcb0ce'
    with ZipFile(recovery) as z:
        science=z.read('science.zip')
    assert sha(science)=='52d7c4808f21c7e27f7bc723b8bc7b0743d4f9f743b66869f03389535ea6e1c7'
    with ZipFile(io.BytesIO(science)) as z:
        receipt=json.loads(z.read('scan_input_delivery.json'))
        spec=json.loads(z.read('cfgs/lion_scan_surface_assets.json'))
        assert z.read('scripts/setup_cloudfixer_point2vec_colab.py')==(cache/'setup_cloudfixer_point2vec_colab.py').read_bytes()
    h=receipt['sha256']
    assert h==spec['input_sha256']=='35509cfa7fa3750830991db5fca85a6eb9dc7b6d20073e5e87218bc9e43d81a4'
    prior=home/'lion_scan_inputs.zip'
    assert len(receipt['chunks'])==139
    whole=hashlib.sha256()
    part=cache/('inputs_'+str(time.time_ns())+'.part')
    with part.open('xb') as f:
        for i,(name,expected) in enumerate(sorted(receipt['chunks'].items())):
            guard()
            assert name=='inputs.zip.%04d'%i
            b=(project/'scanobjectnn_c/cloudfixer_plain'/('inputs_'+h)/name).read_bytes()
            assert sha(b)==expected,name
            whole.update(b)
            if not prior.exists():f.write(b)
            if i%16==0:print('SCAN_CHUNK',i+1,flush=True)
    assert whole.hexdigest()==h
    if not prior.exists():part.rename(prior)
    assert digest(prior)==h
    official=cache/'official'
    manifest=cache/'manifest.json'
    with ZipFile(prior) as z:
        put(manifest,z.read('manifest.json'),'718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97')
        m=json.loads(manifest.read_bytes())
        scan='checkpoints/'+m['point2vec_filename']
        for k in [scan,'checkpoints/scanobject_jt.pth','source_snapshot/cfgs/tta_scanobj.yaml']:
            put(cache/k,z.read(k),m['files'][k]['sha256'])
        arrays={Path(k).name:v for k,v in spec['files'].items() if k.startswith('data/scanobjectnn_c/')}
        assert len(arrays)==17
        for k,v in arrays.items():
            b=z.read('datasets/scanobjectnn_c/'+k)
            assert len(b)==v['bytes'] and sha(b)==v['sha256']
        b=z.read('official.zip')
        assert sha(b)==m['official_zip']['sha256']
        with ZipFile(io.BytesIO(b)) as o:
            for k,v in m['official_files'].items():
                assert not Path(k).is_absolute() and '..' not in Path(k).parts
                put(official/k,o.read(k),v)
    print('SCAN_INPUTS_ACCEPTED',139,h,len(arrays),flush=True)
    assert digest(root/'pointnet_ckpts/modelnet_jt.pth')=='507e0bbfc91b9293ef021b9078e86c0f333c04f408fa21e9c3320a83f53aec75'
    mn=cache/'checkpoints/point2vec_modelnet40.ckpt'
    if not mn.exists():
        tmp=cache/('p2v_'+str(time.time_ns())+'.download')
        run(['gdown','1ylLUND07tjdbp2z4JJoDAKLCZP5Sr1kM','-O',str(tmp)],'point2vec')
        assert digest(tmp)=='6c1d4884bdfdb3ad42db660ab0d2b1a97deb9fd56d07b438d3179208f7693b4d'
        tmp.rename(mn)
    assert digest(mn)=='6c1d4884bdfdb3ad42db660ab0d2b1a97deb9fd56d07b438d3179208f7693b4d'
    python=['conda','run','--no-capture-output','-n','3dd_tta_env','python','-B']
    run(python+['-m','pip','install','fvcore==0.1.5.post20221221','iopath==0.1.10','multimethod==1.9.1'],'openpoints')
    run(python+['-c',"import fvcore,iopath,multimethod,torch,numpy,scipy; assert (torch.__version__,numpy.__version__,scipy.__version__)==('2.1.2+cu121','1.21.2','1.8.0')"],'versions')
    receipt=home/'.cf_point2vec_setup/verified.complete'
    if not receipt.is_file():
        run([sys.executable,'-u',str(cache/'setup_cloudfixer_point2vec_colab.py'),'--accelerator','L4',
             '--official-root',str(official),'--manifest',str(manifest),'--classifier-checkpoint',str(cache/scan)],'supplement')
    meta=json.loads(receipt.read_bytes())
    assert meta['classifier_sha256']==m['classifier_sha256']
    put(dest/'supplement.json',receipt.read_bytes(),digest(receipt))
    native=cache/'native'
    native.mkdir(exist_ok=True)
    wheel=home/'KNN_CUDA-0.2-py3-none-any.whl'
    assert digest(wheel)=='809a43da2eed950c65ba15e355e8cdbf975b6a948dced1f02414f26aba586cd0'
    ext=cache/'chamfer_source'
    if not ext.exists():
        shutil.copytree(root/'extensions/chamfer_dist',ext,ignore=shutil.ignore_patterns('build','dist','*.so','*.egg-info','__pycache__'))
    cf=['conda','run','--no-capture-output','-n','cf_point2vec','python','-B']
    pip=cf+['-m','pip','install','--no-build-isolation','--no-deps','--target',str(native)]
    if not (native/'pointnet2_ops').exists():
        build=cache/'pointnet2_build'
        if not build.exists():
            shutil.copytree(root/'Pointnet2_PyTorch/pointnet2_ops_lib',build,
                            ignore=shutil.ignore_patterns('*.so','*.o','*.egg-info','build','dist','__pycache__'))
        run(pip+[str(build)],'fps')
    if not (native/'knn_cuda').exists():run(pip+[str(wheel)],'knn')
    if not list(native.glob('chamfer*.so')):run(pip+[str(ext)],'chamfer')
    if not (native/'matplotlib').exists():
        run(pip+['matplotlib==3.7.5','contourpy==1.2.1','cycler==0.12.1','fonttools==4.51.0','kiwisolver==1.4.5','pyparsing==3.1.2'],'mpl')
    smoke="""import os,sys,torch
sys.path[:0]=sys.argv[1:]
os.chdir(sys.argv[1])
import knn_cuda,chamfer
from classifier import pointMAE
from pointnet2_ops import pointnet2_utils as f
x=torch.rand(1,128,3,device='cuda')
idx=f.furthest_point_sample(x,64)
assert f.gather_operation(x.transpose(1,2).contiguous(),idx).shape==(1,3,64)
d,i=knn_cuda.KNN(k=32,transpose_mode=True)(x,x[:,:16].contiguous())
assert i.shape==(1,16,32) and torch.isfinite(d).all()
assert chamfer.forward(x,x)[0].abs().max().item()<1e-6
print('MAE_NATIVE_VERIFIED',flush=True)
"""
    run(cf+['-c',smoke,str(official),str(native)],'smoke')
    files={str(p.relative_to(cache)):digest(p) for p in cache.rglob('*') if p.is_file() and p.suffix in ('.py','.pth','.ckpt','.yaml','.json','.so','.cu','.cpp')}
    data=json.dumps(dict(boot=boot,upload=upload_sha,files=files),sort_keys=True).encode()
    put(cache/'ready.txt',data,sha(data))
    put(dest/'ready.txt',data,sha(data))
    print('THREE_ASSETS_VERIFIED',sha(data),flush=True)
