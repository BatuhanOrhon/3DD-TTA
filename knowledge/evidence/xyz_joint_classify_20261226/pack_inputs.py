from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import json,sys
from zipfile import ZipInfo

r=Path('result/preparation/xyz_joint_classify_20261226')
w=Path.cwd().parent
data=r.parent/'xyz_joint_20261226'
previous=Path('knowledge/evidence/xyz_joint_20261226')
def sha(b):return sha256(b).hexdigest()
def checked(b,expected):
    assert sha(b)==expected
    return b
pilot=w/'scan-development-20261219/result/preparation/scan_development_20261219/pilot_science_l4.zip'
scan=w/'transfer-validity-20261219/result/preparation/scan_gsd_source_20261219/tensors'
mn=w/'dgcnn-gate-20261220/result/preparation/dgcnn_gate_20261220/mn_assets.zip'
prior=w/'cloudfixer-scan-20261128/result/preparation/cloudfixer_scan_20261128/inputs.zip'
assert sha(pilot.read_bytes())=='3917b4f012b9cfc636b89bfd7db459e4a9b5e6265c0f92297c9bafda3a10a56e'
target=Path(sys.argv[1])
times=json.loads(Path(__file__).with_name('input_times.json').read_bytes())
with ZipFile(target,'x') as out:
    def put(f,content):
        out.writestr(ZipInfo(f,tuple(times[f])),content,compress_type=ZIP_DEFLATED,compresslevel=1)
    for ds in ['modelnet','scan']:
        for k in ('split','receipt'):
            fn=f'{ds}_{k}.json'
            put(fn,(previous/fn).read_bytes())
        ref=json.loads((previous/f'{ds}_receipt.json').read_bytes())
        put(ref['archive'],checked((data/ref['archive']).read_bytes(),ref['archive_sha256']))
    with ZipFile(mn) as z:
        src=Path('cfgs/confirm_dgcnn.json').read_bytes()
        assert json.loads(z.read('confirm_dgcnn.json'))==json.loads(src)
        put('mn/confirm_dgcnn.json',src)
        for f,h in json.loads(src)['files'].items():
            put('mn/'+f,checked(z.read(f),h))
    with ZipFile(pilot) as z:
        for f in z.namelist():
            if f.startswith('official/') and f.endswith('.py') or f in ('dgcnn/pytorch/model.py','model/weights.json'):
                put(f,z.read(f))
        put('model/dgcnn.npz',checked((scan/'dgcnn.npz').read_bytes(),json.loads(z.read('model/weights.json'))['dgcnn']['dgcnn']))
    with ZipFile(prior) as z:
        meta=checked(z.read('manifest.json'),'718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97')
        put('manifest.json',meta)
        f='checkpoints/diffusion_model_transformer_modelnet40.npy'
        put(f,checked(z.read(f),json.loads(meta)['files'][f]['sha256']))
assert sha(target.read_bytes())=='60c5f4bd501a5be026a3d20e81eab8aaf4a32506cd88d3872c42d44a6221cb44'
