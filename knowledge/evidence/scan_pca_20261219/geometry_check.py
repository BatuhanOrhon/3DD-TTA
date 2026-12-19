"""Zero-start CPU cross-check of rigid-pose errors. No classifier is loaded."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from cloudfixer_diffusion import correct
from knowledge.evidence.scan_pca_20261219 import panel as p
from knowledge.evidence.scan_pca_20261219.report import correction_target


@torch.no_grad()
def compare(assets, y, raw):
    prior,item,_ = assets
    t = torch.tensor([[80/500]],dtype=torch.float32)
    gamma = prior.gamma(t)
    alpha = prior.alpha(gamma, target_tensor=t)
    sigma = prior.sigma(gamma, target_tensor=t)
    rows = []
    for j,ident in enumerate(p.IDS):
        x,valid,idx,_ = p.input_cloud(item,raw['rotation'],y,j,'rotation',0,'cpu')
        with p.v.p.deterministic_proximal():
            q = (alpha*x - sigma*prior.phi(alpha*x,t,torch.ones_like(x[...,:1]))) / alpha
            scd = correct(q,x,valid,tau=p.v.POLICY['tau'],retained=p.v.POLICY['retained'],index=80)
            proposals = []
            for arm,cloud in zip(p.ARMS[:3],(x,q,scd)):
                pose = p.v.p.OutputPose(x,valid,idx,p.v.p.SURFACE_ARM)
                pose.update(50,cloud,x)
                proposals.append((arm,pose.pose.numpy(),pose.updates[0]['reason']))
            if j == 0:
                _, info = p.trajectory(prior,x,valid,idx,torch.zeros_like(x))
                np.testing.assert_array_equal(info['rotation'][:3],np.stack([a[1] for a in proposals]))
                np.testing.assert_allclose(info['clouds'][2:4],torch.cat([q,scd]).numpy(),atol=1e-6)
        clean = p.input_cloud(item,raw['original'],y,j,'original',0,'cpu')[0]
        target = correction_target(x.numpy(),clean.numpy())[0]
        for arm,delta,reason in proposals:
            rows.append(dict(h5_row=ident,arm=arm,reason=reason,applied_deg=p.degrees(delta.astype(float)),
                             before_deg=p.degrees(target),after_deg=p.degrees(target.T @ delta)))
        if (j+1)%20 == 0:
            print('VERIFIED',j+1,flush=True)
    if p.v.p.model_hash(prior) != p.REF['state_sha256'][0]:
        raise ValueError('Prior changed')
    return p.g.csv_bytes(rows).replace(b'\r\n',b'\n')


def run(archive, weights):
    p.require_repeat()
    if p.g.report.file_sha(archive)!=p.REF['sha256'] or p.g.report.file_sha(weights)!=p.g.scan.ASSETS['input_sha256']:
        raise ValueError('Unexpected inputs')
    with TemporaryDirectory() as tmp, ZipFile(archive) as z:
        root = Path(tmp)
        for name in ('pilot.zip','science.zip'):
            (root/name).write_bytes(z.read('proof/'+name))
        if p.g.report.file_sha(root/'science.zip') != p.REF['package']:
            raise ValueError('Unexpected code')
        with ZipFile(root/'science.zip') as src:
            for name in src.namelist():
                if name.startswith('official/'):
                    if '..' in Path(name).parts or (src.getinfo(name).external_attr>>16)&0o170000==0o120000:
                        raise ValueError('Unsafe path')
                    src.extract(name,root)
        return compare(p.v.p.read_assets(root/'official',weights,'cpu'),*p.v.read_inputs(root/'pilot.zip'))


if __name__=='__main__':
    source,prior,out = map(Path,sys.argv[1:])
    result = run(source,prior)
    with out.open('xb') as f:
        f.write(result)
