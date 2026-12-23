"""Build the reviewed Colab cell from the frozen paired runner and two-arm inference code."""
import ast
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from knowledge.evidence.xyz_three_20261222 import protocol as p

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'paired_final_20261220'
ROOT=HERE.parents[2]
PREP=ROOT/'result/preparation'/HERE.name
RUN='20261222T091900Z_xyz_three'
OUT='/content/drive/MyDrive/thesis/result/'+HERE.name+'/'+RUN
UPLOAD='41fe91a71f3c8f48f2c9a34b8928eeb9af5f834dcb58e04b2704ae1072d68433'
BASE={'launch.py':'3e929e64dbddcb48','run.py':'19d66188dcfe4f88','protocol.py':'ae1133beacca0dff',
      'collect.py':'33d7326a3957d698','verify.py':'62cdad1a39cbdaab'}


def prior(name):
    b=(OLD/name).read_bytes()
    assert p.sha(b).startswith(BASE[name])
    return b.decode()


def stage(attempt,pointnext):
    """Recreate the exact upload from the archived assets_v9 directory and paired labels."""
    assert attempt.isalnum()
    owner=json.loads((PREP/('setup_'+attempt)/'owner.json').read_bytes())
    def keep(name,b):
        target=PREP/name
        if not target.exists():
            with target.open('xb') as f:f.write(b)
        assert target.read_bytes()==b
    assets=json.loads((OLD/'assets.json').read_bytes())
    for ds in p.SETS:
        name=ds+'_labels.npy'
        b=(PREP.parent/OLD.name/name).read_bytes()
        assert p.sha(b)==assets[ds]['label.npy']['sha256']
        keep(name,b)
    data=io.BytesIO()
    with ZipFile(data,'w') as z:
        for name in ('checkpoints/pointnext_modelnet40.pth','pointnext_modelnet_cfg.yaml'):
            z.writestr(ZipInfo(name),(Path(pointnext)/name).read_bytes())
        script=ROOT/'scripts/setup_cloudfixer_point2vec_colab.py'
        z.writestr(ZipInfo(script.name),script.read_bytes())
    assert p.sha(data.getvalue())==UPLOAD
    keep('upload.zip',data.getvalue())
    params=(owner['boot'],owner['deadline_epoch'],OUT,UPLOAD)
    src=(HERE/'prepare.py').read_text()+'\nprepare('+','.join(map(repr,params))+')\n'
    compile(src,'prepare_'+attempt+'.py','exec')
    keep('prepare_'+attempt+'.py',src.encode())
    print('UPLOAD',UPLOAD,'PREPARE',p.sha(src.encode()))


def replace(src,start,end,new):
    assert src.count(start)==src.count(end)==1
    a,b=src.index(start),src.index(end)
    assert a<b
    return src[:a]+new+src[b:]


def launcher():
    src=prior('launch.py').replace("result/paired_final_20261220'","result/xyz_three_20261222'")
    src=replace(src,"    extra=out/","    with ZipFile(extra)", """    extra=drive/'MyDrive/thesis/result/paired_final_20261220/20261220T182000Z_paired_final/recovery.zip'
    assert digest(extra)==cfg['recovery']==extra.with_suffix('.sha256').read_text().strip()
    ready=home/'xyz_three_assets/ready.txt'
    assert digest(ready)==plan['ready']
    evidence=json.loads(ready.read_bytes())
    assert evidence['boot']==plan['boot'] and evidence['upload']==cfg['upload']
    for k,h in evidence['files'].items():
        assert not Path(k).is_absolute() and '..' not in Path(k).parts
        assert digest(ready.parent/k)==h
    put(proof/'ready.txt',ready.read_bytes())
""")
    src=replace(src,"        mn=safe(z,","    print('SOURCES_AND_WEIGHTS_VERIFIED'", """        meta=json.loads((work/'assets.json').read_bytes())
""")
    src=replace(src,"    entry=work/'run.py'","    params=dict(","    entry=work/'parallel.py'\n")
    assert 'result/xyz_three_20261222' in src and 'A100_SOURCE' not in src
    return src


def package():
    run=prior('run.py').replace('shape==(2,6)','shape==(3,2)').replace('allrows[:12]','allrows[:6]')
    run=run.replace("'launch.py','stdout.log'","'launch.py','ready.txt',ds+'_profile.json','stdout.log'")
    assert 'shape==(3,2)' in run and 'allrows[:6]' in run and 'profile.json' in run
    assets=json.loads((OLD/'assets.json').read_bytes())
    files={k:(HERE/k).read_bytes() for k in ('protocol.py','inference.py','parallel.py','author.py','prepare.py')}
    files.update({'run.py':run.encode(),'previous.py':prior('protocol.py').encode(),
                  'assets.json':p.dump({k:assets[k] for k in p.SETS})})
    data=io.BytesIO()
    with ZipFile(data,'w') as z:
        for name,b in sorted(files.items()):
            if name.endswith('.py'):
                ast.parse(b.decode(),feature_version=(3,8))
            z.writestr(ZipInfo(name),b,compress_type=ZIP_DEFLATED)
    return data.getvalue(),{k:p.sha(v) for k,v in files.items()}


def freeze(files):
    old=json.loads((HERE.parent/'dgcnn_gate_20261220/modelnet_receipt.json').read_bytes())
    submit=json.loads((ROOT/'cfgs/submit_full.json').read_bytes())
    prev=json.loads((HERE.parent/'cloudfixer_surface_four_20261128/recount.json').read_bytes())['runtime']
    author_states=dict(scan2='64f911b2ba938a961c3bed66cc09d5d0e52c5acaf955fe7b1d703677d7bb930d',
                       modelnet1=submit['author_pointmae'],modelnet2=submit['weights']['point2vec'])
    local_states=['fa16d1ff6ce236cd346aca49ef651ed14ae3c27f53395d509fcf26ea8bd562e1',prev['frozen_states']['pointnext']]
    return dict(run=RUN,conditions=p.KINDS,heads=p.HEADS,methods=p.METHODS,views=p.VIEWS,sets=p.SETS,
                primary='XYZ_PM',seed=0,keys='condition ordinal * object count + zero-based row',
                bootstrap=p.SEED+1,bootstrap_draws=10000,timing_seed=p.SEED,block=p.BLOCK,geometry_batch=1,
                timed={d:p.selection(d) for d in p.SETS},severity=5,clean_severity=0,
                n_steps=8,k_start=80,pose=50,pm=[20,10,0],scd_tau=.1,retained=.95,
                posterior='mu_z, conditional mu_h',noise='zeros',use_ema=False,
                root=old['root'],science=old['source_bundle'],states=old['states'],inputs=files,
                scan_input=json.loads((ROOT/'cfgs/lion_scan_surface_assets.json').read_bytes())['input_sha256'],
                mn_mae=submit['checkpoint'],local_states=local_states,author_states=author_states,upload=UPLOAD,
                recovery='0b98d497ffc4564c0608a1555e11045a64b4d3999c1554dd51ece85762fcb0ce',
                notes='Two new methods only. All 15 s5 corruptions and separate clean. Same matched frame, '
                      'one object per forward. CPU draws [20,10,0] of 501 keyed by original row and condition. '
                      'Terminal and aligned readings use the same final seed. Query G only on disagreement. '
                      'Conditional keeps source only on G confirmation. Timed replays include inter-process '
                      'transfer where required. Prior benchmark access. Historical CF30 and D are descriptive.')


def delivery():
    # Use the original archive reader and collector with this run's paths and six rows per condition.
    verify=prior('verify.py').replace("HERE=Path(__file__).resolve().parent","HERE=Path("+repr(str(HERE))+")")
    verify=verify.replace("HERE/'assets.json'","HERE.parent/'paired_final_20261220/assets.json'")
    verify=replace(verify,"        entry='/a100.py'","        assert z.read('command.txt')",
                   """        entry='/parallel.py'
        assert p.sha(z.read('ready.txt'))==plan['ready']
        assert doc(ds+'_profile.json')['chosen']>=1
""")
    collect=prior('collect.py').replace('rows[:12]','rows[:6]')
    for name,text in [('collect.py',collect),('verify.py',verify),('previous.py',prior('protocol.py')),
                      ('protocol.py',(HERE/'protocol.py').read_text())]:
        path=PREP/name
        compile(text,name,'exec')
        if not path.exists():
            with path.open('x') as f:f.write(text)
        assert path.read_text()==text


def build(attempt,ready):
    assert attempt.isalnum() and len(ready)==64 and int(ready,16)
    directory=PREP/('setup_'+attempt)
    owner=json.loads((directory/'owner.json').read_bytes())
    vm=json.loads((directory/'vm.json').read_bytes())
    assert vm['boot']==owner['boot'] and vm['gpu'].startswith('NVIDIA L4,')
    assert json.loads((directory/'canonical_verified.json').read_bytes())['status']=='passed'
    assert p.sha((PREP/'upload.zip').read_bytes())==UPLOAD
    payload,hashes=package()
    src=launcher()
    ast.parse(src)
    cfg=freeze(hashes)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    plan=dict(run_id=RUN,attempt=attempt,frozen=cfg,session=owner['session'],endpoint=owner['endpoint'],
              cutoff=owner['deadline_epoch'],out=OUT,boot=owner['boot'],source=commit,states=cfg['states'],
              sha=p.sha(payload),launch_sha=p.sha(src.encode()),ready=ready)
    cell=("def execute_three():\n    import base64\n    ns={}\n    launcher="+repr(src)+
          "\n    exec(compile(launcher,'launch.py','exec'),ns)\n    ns['launch']("+repr(plan)+
          ",base64.b64decode("+repr(base64.b64encode(payload))+"),launcher)\nexecute_three()\n")
    compile(cell,'exec_'+attempt+'.py','exec')
    delivery()
    for name,data in [('plan_'+attempt+'.json',p.dump(plan)),('exec_'+attempt+'.py',cell.encode())]:
        with (PREP/name).open('xb') as f:f.write(data)
    print('SOURCE',commit,'CFG',p.sha(p.dump(cfg)),'PACKAGE',plan['sha'],'LAUNCH',plan['launch_sha'],'CELL',p.sha(cell.encode()))


if __name__=='__main__':
    build(*sys.argv[1:])
