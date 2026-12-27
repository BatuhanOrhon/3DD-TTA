"""Freeze the Colab cell with a fresh UTC ID. The operator submits it via colab exec."""
import argparse,datetime,hashlib,json,subprocess
from pathlib import Path

def build(folder,rid,spec,datasets):
    transfer=spec.get('study') in ('xyz_transfer_20261226','xyz_repair_20261226')
    setup=folder/('setup_r2' if transfer else 'setup_r1')
    owner=json.loads((setup/'owner.json').read_bytes())
    assert owner['session']==('tta-xyz-joint-t4-20261226-r2' if transfer else 'tta-xyz-joint-l4-20261226-r1')
    assert all((folder/(name+'.uploaded')).read_text()==h for name,h in
               [*spec['parts'],(spec['upload'],spec['source'])])
    rc=(setup/'canonical_verified.json').read_bytes()
    assert json.loads(rc)['status']=='passed'
    plan=dict(spec,**owner,rid=rid,cutoff=owner['deadline_epoch'],setup=hashlib.sha256(rc).hexdigest(),
              datasets=datasets,half=bool(spec.get('half')),cli='0.8.1',base=('cebe21ac532d7288115d9a572d9e87ef41e6712a' if transfer else '0d495cb7b56f470e443c64bb3d54ed1ae80c2e11'),
              local_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    body=Path(__file__).with_name('launch.py').read_text()
    # Pass the executed bytes to the archiver without relying on notebook history.
    prefix=f"_joint_plan={plan!r}\n_joint_body={body!r}\n"
    suffix="""_joint_bytes="_joint_plan="+repr(_joint_plan)+"\\n_joint_body="+repr(_joint_body)+"\\n_joint_tail="+repr(_joint_tail)+"\\n"+_joint_tail
_joint_ns={}
exec(compile(_joint_body,'launch.py','exec'),_joint_ns)
_joint_ns['launch'](_joint_plan,_joint_bytes)
"""
    phase=prefix+f"_joint_tail={suffix!r}\n"+suffix
    compile(phase,'phase.py','exec')
    path=folder/(rid+'.py')
    with path.open('x') as f:f.write(phase)
    print(rid,hashlib.sha256(phase.encode()).hexdigest(),path)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--half',action='store_true')
    ap.add_argument('folder',type=Path)
    ap.add_argument('datasets',nargs='+',choices=['modelnet','scan'])
    args=ap.parse_args()
    assert len(set(args.datasets))==len(args.datasets)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    spec=json.loads((args.folder/('transfer_half.json' if args.half else 'transfer.json')).read_bytes())
    assert args.half==bool(spec.get('half'))
    build(args.folder,stamp+('_xyz_half' if args.half else '_xyz_joint'),spec,args.datasets)
