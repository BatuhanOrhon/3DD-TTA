"""Build a reviewable Colab CLI cell. Does not contact Colab."""
import ast
import base64
import datetime
import io
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import protocol as p

HERE=Path(__file__).parent.resolve()
ROOT=HERE.parents[2]
RUN='20261220T182000Z_paired_final'
PREP=ROOT/'result/preparation'/HERE.name


def build(attempt,boot,session,endpoint):
    assert attempt.isalnum()
    old=json.loads((HERE.parent/'dgcnn_gate_20261220/modelnet_receipt.json').read_bytes())
    note=('All objects, 15 corruptions at severity 5 plus separate clean. DGCNN primary, CurveNet replication. '
          'Primary contrast conditional minus native single-vote 30-step CloudFixer. Frozen weights by dataset. '
          'B1, paired geometry between classifiers. D is the stochastic matched XYZ control. '
          'Zero XYZ PM and terminal share geometry. The conditional branch calls LION G when aligned source '
          'and terminal disagree and keeps source only when G agrees. Same per-object key for all methods. '
          'Independent end-to-end timed replays on 16 prespecified objects per dataset for all conditions. '
          'Prior benchmark access disclosed. No tuning on these results.')
    files=['protocol.py','inference.py','run.py','assets.json']
    cfg=dict(run=RUN,conditions=p.KINDS,heads=p.HEADS,methods=p.METHODS,views=p.VIEWS,sets=p.SETS,
             primary=p.PRIMARY,seed=0,keys='condition ordinal * dataset length + original zero-based row',
             bootstrap=p.SEED+1,bootstrap_draws=10000,timing_seed=p.SEED,block=p.BLOCK,geometry_batch=1,
             timed={d:p.selection(d) for d in p.SETS},severity=5,clean_severity=0,cf_votes=1,updates=30,
             n_steps=8,k_start=80,pose=50,pm=[20,10,0],scd_tau=.1,posterior='mu_z, conditional mu_h',
             no_extra_noise=['XYZ_PM','XYZ_t0','conditional'],use_ema=False,clean_margin_pp=1.0,
             root=old['root'],science=old['source_bundle'],mn_assets=old['asset_sha'],
             scan_input=json.loads((ROOT/'cfgs/lion_scan_surface_assets.json').read_bytes())['input_sha256'],
             states=old['states'],mn_dgcnn=old['model_state'],notes=note,
             inputs={f:p.sha((HERE/f).read_bytes()) for f in files})
    b=io.BytesIO()
    with ZipFile(b,'w') as z:
        for name in files:
            data=(HERE/name).read_bytes()
            if name.endswith('.py'):
                ast.parse(data.decode(),feature_version=(3,8))
            z.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED)
    launcher=(HERE/'launch.py').read_text()
    if endpoint.startswith('gpu-a100-'):
        scheduler=(HERE/'a100.py').read_text()
        ast.parse(scheduler,feature_version=(3,8))
        launcher+='\nA100_SOURCE='+repr(scheduler)+'\n'
    ast.parse(launcher,feature_version=(3,8))
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    plan=dict(run_id=RUN,attempt=attempt,frozen=cfg,session=session,endpoint=endpoint,
              cutoff=int(datetime.datetime.fromisoformat('2026-12-23T18:30:00+00:00').timestamp()),
              out='/content/drive/MyDrive/thesis/result/'+HERE.name+'/'+RUN,
              boot=boot,source=commit,states=old['states'],sha=p.sha(b.getvalue()),launch_sha=p.sha(launcher.encode()))
    if endpoint.startswith('gpu-a100-'):
        folder=PREP/('setup_'+attempt)
        owner=json.loads((folder/'owner.json').read_bytes())
        vm=json.loads((folder/'vm.json').read_bytes())
        assert (owner['session'],owner['endpoint'],owner['boot'],vm['boot'])==(session,endpoint,boot,boot)
        plan.update(gpu=vm['gpu'].split(',')[0],active_until=min(owner['deadline_epoch'],plan['cutoff']))
        plan['scheduler_sha']=p.sha(scheduler.encode())
        assert plan['gpu'] in ('NVIDIA A100-SXM4-40GB','NVIDIA A100-SXM4-80GB')
        prior=json.loads((PREP/'plan_r1.json').read_bytes())
        for key in ('run_id','out','frozen','sha','states','cutoff'):
            assert p.dump(plan[key])==p.dump(prior[key]),key
    cell=("def execute_paired():\n    import base64\n    ns={}\n    launcher="+repr(launcher)+
          "\n    exec(compile(launcher,'launch.py','exec'),ns)\n    ns['launch']("+repr(plan)+
          ",base64.b64decode("+repr(base64.b64encode(b.getvalue()))+"),launcher)\nexecute_paired()\n")
    compile(cell,'exec_'+attempt+'.py','exec')
    PREP.mkdir(parents=True,exist_ok=True)
    for name,data in [('plan_'+attempt+'.json',p.dump(plan)),('exec_'+attempt+'.py',cell.encode())]:
        with (PREP/name).open('xb') as f:
            f.write(data)
    print('SOURCE',commit,'CFG',p.sha(p.dump(cfg)),'PACKAGE',plan['sha'],'LAUNCH',plan['launch_sha'],'CELL',p.sha(cell.encode()))


if __name__=='__main__':
    build(*sys.argv[1:])
