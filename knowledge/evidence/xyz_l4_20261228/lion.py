"""Transfer only the fixed amplitudes. Keep the archived N8 latent protocol and fourth channel."""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_channels_20261228 import worker as channels
from scripts.diagnose_decoded_spectral import apply_backend_policy
from .tables import KINDS, tables

model=channels.lion
ARMS=('zero','half','full')


def settings():
    cfg=channels.settings()
    del cfg['excluded']
    cfg['scales']={k:cfg['scales'][k] for k in ARMS}
    return cfg


def check(b,ds,k,ids,y):
    channels.pilot.check(b,ds,k,ids,y,ARMS,budgets=8)
    n=len(ids)
    assert b['norms'].shape==(n,3,2) and (b['norms'][:,2]>0).all()
    np.testing.assert_array_equal(b['executed'],np.tile([24,3,3],(n,1)))
    np.testing.assert_allclose(b['norms'],b['norms'][:,2:3]*np.array([[0.,1.],[.5,1.],[1.,1.]]),rtol=2e-5)
    hashes=b['shared_sha256']
    assert hashes.shape==(n,6) and len(set(hashes[:,1]))==n
    assert all(len(h)==64 and int(h,16)>0 for h in hashes.ravel())
    assert (b['encode_seconds']>0).all() and (b['seconds']>b['encode_seconds'][:,None]).all()


@torch.no_grad()
def run():
    folder,out=map(Path,sys.argv[1:])
    p=json.loads((out/'plan.json').read_bytes())
    def guard():
        if time.time()>=p['cutoff']:
            raise TimeoutError('LION deadline')
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot']
        assert Path('/content/drive').is_mount()
    guard()
    assert __debug__ and torch.cuda.device_count()==1 and torch.cuda.get_device_name()=='NVIDIA L4'
    assert p['rid']==out.name and p['mode']=='lion' and p['severity'] in (1,3)
    assert p['inputs']==model.digest(folder.parent/'inputs.zip')==model.x.INPUT
    assert p['source']==model.digest(out/'source.zip') and p['datasets']==['modelnet','scan']
    assert torch.version.cuda=='12.1' and channels.METHODS==ARMS
    info=dict(boot=p['boot'],gpu='NVIDIA L4',cuda=torch.version.cuda,backend=apply_backend_policy('controlled'),
              python=sys.version,torch=str(torch.__version__),numpy=np.__version__,argv=sys.argv)
    model.seed_inference(20261227)
    model.show('LOADING_LION')
    env=model.load(folder)
    info['loaded_memory']=torch.cuda.mem_get_info()
    model.show('LION_READY',model.STATES,info['loaded_memory'])
    for ds in p['datasets']:
        d=out/ds
        d.mkdir()
        base,_,stride=model.inputs(folder,ds,False)
        ids,y=base['ids'],base['labels']
        extra=folder/p['extra'][ds]['name']
        assert model.digest(extra)==p['extra'][ds]['sha']
        panel=np.load(extra,allow_pickle=False)
        assert tuple(panel.files[2:])==KINDS and len(ids)==120
        for name in ('original','ids','labels'):
            np.testing.assert_array_equal(base[name],panel[name])
        base.close()
        cfg=dict(run_id=out.name,stage='lion',dataset=ds,inputs=p['inputs'],source=p['source'],severity=p['severity'],
                 stride=stride,ids=ids.tolist(),seed=20261227,keys='id + stride * condition index',methods=ARMS,
                 study=settings(),kinds=KINDS,extra=p['extra'],alpha_bar=float(env[2]),rule=None,batch=1,bootstrap_seed=20261227)
        (d/'config.json').write_text(json.dumps(cfg,indent=2))
        (d/'command.txt').write_text(' '.join([sys.executable,*sys.argv])+'\n')
        (d/'notes.md').write_text('Training development. Matched N8. Shared encoding included in each B1 time. Warm-up excluded.')
        key=int(ids[0])+stride*KINDS.index('upsampling')
        warm=channels.predict(env,ds,panel['upsampling'][0],key,guard)
        free,total=torch.cuda.mem_get_info()
        assert warm['executed']==[24,3,3] and free>.2*total and np.isfinite(warm['logits']).all()
        info['warmup']=dict(free=free,total=total,key=key,peak_mib=max(warm['peak_mib']),seconds=warm['seconds'],
                            executed=warm['executed'],hashes=warm['shared_sha256'])
        model.show('WARM',ds,free,total,warm['seconds'])
        (d/'environment.txt').write_text(json.dumps(info,indent=2))
        blocks={}
        for k in p['kinds'][ds]:
            keys=ids+stride*KINDS.index(k)
            raw=panel[k]
            assert raw.dtype==np.float32 and np.isfinite(raw).all()
            rows=[]
            start=model.stamp()
            for pos,(pts,key) in enumerate(zip(raw,keys),1):
                guard()
                rows.append(channels.predict(env,ds,pts,int(key),guard))
                if pos==1 or pos%8==0:
                    model.show(ds,k,pos,len(ids),round(model.stamp()-start,2))
            b=blocks[k]=dict(dataset=ds,condition=k,ids=ids,labels=y,keys=keys,methods=ARMS,elapsed=model.stamp()-start,
                removed=np.zeros(len(ids),int),filter_sec=0.,angle=np.zeros((len(ids),3)),
                **{f:np.stack([r[f] for r in rows]) for f in rows[0]})
            check(b,ds,k,ids,y)
            file=d/(k+'.npz')
            with file.open('xb') as f:
                np.savez_compressed(f,**b)
            model.show('BLOCK_READY',ds,k,model.digest(file))
        panel.close()
        model.validate_models(env[0],env[3])
        for name,body in tables(out.name,ds,blocks).items():
            (d/name).write_text(body)
        model.show('DOMAIN_READY',ds)
    model.show('WORKER_COMPLETE',out.name)


if __name__=='__main__':
    with patch.object(channels,'METHODS',ARMS):
        run()
