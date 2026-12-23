"""Frozen CloudFixer classifiers in their original Python 3.10 environment. No adaptation."""
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace


def serve():
    wire = os.fdopen(os.dup(1),'w',buffering=1)
    os.dup2(2,1)
    def send(v):
        print(json.dumps(v,allow_nan=False),file=wire,flush=True)
    import numpy as np
    import torch
    from scripts import setup_cloudfixer_point2vec_colab as setup
    from scripts.eval_multibackbone_source import state_hash
    from scripts.run_cloudfixer_point2vec import load_head, model_hash
    from scripts.cloudfixer_surface_four_runtime import load_pointmae

    root=Path('/content/xyz_three_assets')
    official=root/'official'
    cfg=json.loads((Path(__file__).parent/'attempt.json').read_bytes())['frozen']
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='NVIDIA L4'
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    env=setup.runtime_identity(setup.SCAN_CHECKPOINT)
    os.chdir(official)
    sys.path[:0]=[str(official),str(root/'native')]
    from utils import misc,pc_utils
    from pointnet2_ops import pointnet2_utils
    assert setup.sha(Path(misc.__file__))=='96cf425d6f147d7cf9c6462faddf8b72ce19a804c6544902e9014f992db83409'
    misc.pointnet2_utils=pointnet2_utils
    probe=torch.arange(384,dtype=torch.float32,device='cuda').view(1,128,3)
    ix=pointnet2_utils.furthest_point_sample(probe,32)
    assert torch.equal(misc.fps(probe,32),probe[0,ix.long()])
    meta=root/'manifest.json'
    scan=root/'checkpoints'/json.loads(meta.read_bytes())['point2vec_filename']
    point=root/'checkpoints/point2vec_modelnet40.ckpt'
    mae=Path('/content/3DD-TTA/pointnet_ckpts/modelnet_jt.pth')
    setup.check_inputs(official,meta,scan)
    assert setup.sha(point)==setup.CHECKPOINT and setup.sha(mae)==cfg['mn_mae']
    models={'scan2':setup.load_scan_head(scan),'modelnet2':load_head(point,{'state_keys':180}),
            'modelnet1':load_pointmae(SimpleNamespace(official_root=official,classifier=mae))}
    def frozen():
        assert all(not m.training and all(not p.requires_grad for p in m.parameters()) for m in models.values())
        states={k:(model_hash(m) if k=='modelnet1' else state_hash(m)) for k,m in models.items()}
        assert states==cfg['author_states'],states
        return states
    send(dict(states=frozen(),runtime=env))
    checked=set()
    with torch.no_grad():
        while True:
            line=sys.stdin.buffer.readline()
            if not line:break
            key,n,seeds=json.loads(line)
            if key=='guard':
                send(dict(states=frozen(),frames=sorted(checked),peak=torch.cuda.max_memory_allocated()))
                continue
            assert n in range(1,2049) and len(seeds) in (1,3)
            buf=sys.stdin.buffer.read(n*12*len(seeds))
            x=torch.from_numpy(np.frombuffer(buf,np.float32).copy().reshape(len(seeds),n,3)).cuda()
            model=models[key]
            result=[]
            for seed,q in zip(seeds,x.split(1)):
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                # Both author forwards implement +pi/2. Feed the inverse of the shared readout frame.
                raw=pc_utils.rotate_shape_tensor(q,'x',-np.pi/2)
                if key not in checked:
                    first=model.group_divider if key=='modelnet1' else model.tokenizer
                    seen=[]
                    hook=first.register_forward_pre_hook(lambda m,args:seen.append(args[0].detach().clone()))
                    try:
                        v=model(raw)
                    finally:
                        hook.remove()
                    assert len(seen)==1
                    torch.testing.assert_close(seen[0],q,atol=3e-5,rtol=3e-5)
                    checked.add(key)
                    print('AUTHOR_FRAME_VERIFIED',key,n,flush=True)
                else:
                    v=model(raw)
                assert v.shape==(1,15 if key=='scan2' else 40)
                result.append(v[0])
            send(torch.stack(result).cpu().tolist())
    frozen()


if __name__=='__main__':
    serve()
