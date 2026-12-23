"""Package the audited paired evaluation with one DGCNN head and the new controls."""
import ast
import base64
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from ..xyz_three_20261222.build import prior, replace, OLD
from . import protocol as p

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREP = ROOT/'result/preparation'/HERE.name
RUN = '20261223T095700Z_cf9_components'
OUT = '/content/drive/MyDrive/thesis/result/'+HERE.name+'/'+RUN
RECOVERY = '0b98d497ffc4564c0608a1555e11045a64b4d3999c1554dd51ece85762fcb0ce'


def launcher():
    src = prior('launch.py').replace("result/paired_final_20261220'",f"result/{HERE.name}'")
    src = replace(src,"    extra=out/","    with ZipFile(extra)", """    extra=drive/'MyDrive/thesis/result/paired_final_20261220/20261220T182000Z_paired_final/recovery.zip'
    assert digest(extra)==cfg['recovery']==extra.with_suffix('.sha256').read_text().strip()
""")
    return replace(src,"    entry=work/'run.py'","    params=dict(","    entry=work/'parallel.py'\n")


def package():
    base = (OLD/'inference.py').read_bytes()
    parallel = (HERE.parent/'xyz_three_20261222/parallel.py').read_bytes()
    assert p.sha(base).startswith('841cd2b508947373') and p.sha(parallel).startswith('83d93fdb60d5d444')
    base = base.decode().split('def noisy(')[0].replace('from protocol import','from previous import')
    parallel = parallel.decode().replace(",\n                   peak_author=env.ask()['peak']","")
    assert 'env.ask' not in parallel
    run = prior('run.py').replace('allrows[:12]','allrows[:len(p.METHODS)]')
    run = run.replace("'launch.py','stdout.log'","'launch.py',ds+'_profile.json','stdout.log'")
    run = replace(run,'        row=model.example','        print(\'B1_WARM',"""        row=model.example(env,ds,k,x[:1],y[:1],key,True,verify=True)
        torch.cuda.synchronize()
        assert row['ms'].shape==(len(p.METHODS),) and np.isfinite(row['logits']).all()
""")
    run = run.replace('Exercise both classifiers, the 2048-point input and the two priors','Check original XYZ equivalence and all ten decisions')
    files = {k:(HERE/k).read_bytes() for k in ('protocol.py','geometry.py','inference.py')}
    files.update({'base.py':base.encode(),'parallel.py':parallel.encode(),'run.py':run.encode(),
                  'previous.py':prior('protocol.py').encode(),'assets.json':(OLD/'assets.json').read_bytes()})
    data = io.BytesIO()
    with ZipFile(data,'w') as z:
        for name,b in sorted(files.items()):
            if name.endswith('.py'):
                ast.parse(b.decode(),feature_version=(3,8))
            z.writestr(ZipInfo(name),b,compress_type=ZIP_DEFLATED)
    return data.getvalue(),{k:p.sha(v) for k,v in files.items()}


def freeze(files):
    old = json.loads((HERE.parent/'dgcnn_gate_20261220/modelnet_receipt.json').read_bytes())
    return dict(run=RUN,conditions=p.KINDS,heads=p.HEADS,methods=p.METHODS,views=p.VIEWS,sets=p.SETS,
                primary='XYZ_PM - CF9',seed=0,keys='condition ordinal * dataset length + original row',
                bootstrap=p.SEED+1,bootstrap_draws=10000,timing_seed=p.SEED,block=p.BLOCK,geometry_batch=1,
                timed={d:p.selection(d) for d in p.SETS},severity=5,clean_severity=0,
                n_steps=8,k_start=80,pose=50,pm=[20,10,0],scd_tau=.1,retained=.95,gradient_step=p.STEP,
                noise='zeros',cf_votes=1,updates=[9,30],clean_margin_pp=1.0,recovery=RECOVERY,
                root=old['root'],science=old['source_bundle'],states=old['states'],inputs=files,
                scan_input=json.loads((ROOT/'cfgs/lion_scan_surface_assets.json').read_bytes())['input_sha256'],
                mn_assets=old['asset_sha'],mn_dgcnn=old['model_state'],
                notes='Same DGCNN by dataset. All 15 s5 corruptions and separate clean. Single-vote native CF9 and CF30. '
                      'Aligned input, zero terminal, probability mean, no pose, no surface veto, observed PCA, '
                      'no correction and fixed-step gradient. Independent synchronized B1 replays. Prior test access.')


def delivery():
    verify = prior('verify.py').replace("HERE=Path(__file__).resolve().parent","HERE=Path("+repr(str(HERE))+")")
    verify = verify.replace("HERE/'assets.json'","HERE.parent/'paired_final_20261220/assets.json'")
    verify = replace(verify,"        entry='/a100.py'","        assert z.read('command.txt')",
                     "        entry='/parallel.py'\n        assert doc(ds+'_profile.json')['chosen']>=1\n")
    collect = prior('collect.py').replace('rows[:12]','rows[:len(p.METHODS)]')
    return {'collect.py':collect,'verify.py':verify,'previous.py':prior('protocol.py'),
            'protocol.py':(HERE/'protocol.py').read_text()}


def build(attempt):
    assert attempt.startswith('r') and attempt[1:].isdigit()
    directory = PREP/('setup_'+attempt)
    owner = json.loads((directory/'owner.json').read_bytes())
    vm = json.loads((directory/'vm.json').read_bytes())
    setup = json.loads((directory/'canonical_verified.json').read_bytes())
    assert vm['boot']==owner['boot'] and vm['gpu'].startswith('NVIDIA L4,')
    assert setup['status']=='passed' and setup['gpu']=='NVIDIA L4'
    payload,hashes = package()
    src = launcher()
    ast.parse(src)
    cfg = freeze(hashes)
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    plan = dict(run_id=RUN,attempt=attempt,frozen=cfg,session=owner['session'],endpoint=owner['endpoint'],
                cutoff=owner['deadline_epoch'],out=OUT,boot=owner['boot'],source=commit,states=cfg['states'],
                sha=p.sha(payload),launch_sha=p.sha(src.encode()))
    cell = ("def execute_cf9():\n    import base64\n    ns={}\n    launcher="+repr(src)+
            "\n    exec(compile(launcher,'launch.py','exec'),ns)\n    ns['launch']("+repr(plan)+
            ",base64.b64decode("+repr(base64.b64encode(payload))+"),launcher)\nexecute_cf9()\n")
    compile(cell,'exec_'+attempt+'.py','exec')
    files = {name:txt.encode() for name,txt in delivery().items()}
    for ds in p.SETS:
        name = ds+'_labels.npy'
        b = (PREP.parent/OLD.name/name).read_bytes()
        assert p.sha(b)==json.loads((OLD/'assets.json').read_bytes())[ds]['label.npy']['sha256']
        files[name] = b
    for name,b in files.items():
        dest = PREP/name
        if not dest.exists():
            with dest.open('xb') as f:
                f.write(b)
        assert dest.read_bytes()==b
    for name,b in [('plan_'+attempt+'.json',p.dump(plan)),('exec_'+attempt+'.py',cell.encode())]:
        with (PREP/name).open('xb') as f:
            f.write(b)
    print('SOURCE',commit,'CFG',p.sha(p.dump(cfg)),'PACKAGE',plan['sha'],'LAUNCH',plan['launch_sha'],'CELL',p.sha(cell.encode()))


if __name__=='__main__':
    build(*sys.argv[1:])
