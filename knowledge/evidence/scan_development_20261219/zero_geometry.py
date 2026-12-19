"""Check zero-draw geometry on the first 60 scans. Numerical targets never enter the sampler."""
from pathlib import Path
import sys
import json
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from knowledge.evidence.scan_development_20261219 import pilot as v
from prior_probe import chamfer


def distance(a, b):
    return float((a.double()-b.double()).square().sum(-1).mean().sqrt())


@torch.no_grad()
def evaluate(root, weights, terminal=False):
    prior, item, _ = v.p.read_assets(root/'official',weights,'cpu')
    y, raw = v.read_inputs(root/'pilot.zip')
    t = torch.full((1,1),80/500,dtype=torch.float32)
    gamma = prior.gamma(t)
    alpha = prior.alpha(gamma,target_tensor=t)
    sigma = prior.sigma(gamma,target_tensor=t)
    rows = []
    for j,ident in enumerate(v.IDS):
        for kind in ('original','uniform','gaussian','impulse'):
            ds = v.SimpleNamespace(pc_list=raw[kind], label_list=y, corruption=kind, rotate=True,
                jitter=False, random_rotation=False, subsample=2048)
            a, label, mask, idx = item(ds,j)
            x = torch.as_tensor(a,dtype=torch.float32)[None]
            if x.shape!=(1,1024,3) or label!=y[j] or not np.array_equal(idx,np.arange(1024)) or not np.all(mask):
                raise ValueError('Input alignment failed')
            if kind=='original':
                target = x
            pred = prior.phi(alpha*x,t,torch.ones_like(x[...,:1]))
            first = (alpha*x-sigma*pred)/alpha
            torch.testing.assert_close(first,x-(sigma/alpha)*pred,atol=1e-6,rtol=1e-6)
            if terminal or j==0:
                with v.p.deterministic_proximal():
                    trace,on,off,accepted = v.trajectory(prior,x,torch.ones(x.shape[:2],dtype=torch.bool),
                        torch.arange(1024)[None],torch.zeros_like(x))
                torch.testing.assert_close(first,trace[0],atol=1e-6,rtol=1e-6)
            if terminal:
                for name,cloud in [('input',x),('pre80',first),('post80',trace[1]),('t0',on[-1:]),('off_t0',off[-1:])]:
                    a,b = target[0],cloud[0]
                    def sphere(t):
                        t = t-t.mean(0)
                        return t/t.norm(dim=1).max()
                    u,w = sphere(a),sphere(b)
                    rows.append(dict(id=int(ident),condition=kind,view=name,accepted=int(accepted),
                        rms=distance(a,b),cd=chamfer(a.numpy(),b.numpy()),unit_rms=distance(u,w),
                        unit_cd=chamfer(u.numpy(),w.numpy())))
                continue
            src, before, after = (a[0].numpy() for a in (target,x,first))
            rows.append(dict(id=int(ident),condition=kind,alpha=float(alpha.item()),sigma=float(sigma.item()),
                displacement=distance(x,first),before=distance(x,target),after=distance(first,target),
                cd_before=chamfer(src,before),cd_after=chamfer(src,after)))
        if terminal and (j+1)%10==0:
            print('Scans',j+1,flush=True)
    if v.p.model_hash(prior)!=v.p.AUTHOR_STATES['prior'] or len(rows)!=(1200 if terminal else 240):
        raise ValueError('Changed model or wrong count')
    return v.g.csv_bytes(rows).replace(b'\r\n',b'\n')


if __name__=='__main__':
    terminal = sys.argv[-1]=='--terminal'
    pilot, weights, dest = map(Path,sys.argv[1:-1] if terminal else sys.argv[1:])
    receipt = json.loads(Path(__file__).with_name('receipt.json').read_bytes())
    if (v.g.report.file_sha(pilot)!=receipt['sha256'] or v.g.report.file_sha(weights)!=v.g.scan.ASSETS['input_sha256']
            or v.PANEL!='pilot'):
        raise ValueError('Wrong pilot or weight archive')
    with TemporaryDirectory() as tmp, ZipFile(pilot) as z:
        root = Path(tmp)
        for f in ('pilot.zip','science.zip'):
            (root/f).write_bytes(z.read('proof/'+f))
        if v.g.report.file_sha(root/'science.zip')!=receipt['package']:
            raise ValueError('Wrong source')
        with ZipFile(root/'science.zip') as source:
            for name in source.namelist():
                if not name.startswith('official/'):
                    continue
                if '..' in Path(name).parts or (source.getinfo(name).external_attr>>16)&0o170000==0o120000:
                    raise ValueError('Unsafe ZIP member')
                source.extract(name,root)
        data = evaluate(root,weights,terminal)
        with dest.open('xb') as f:
            f.write(data)
