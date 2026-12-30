"""Capture real pilot steps on CPU. Time the two matchers on the same frozen inputs."""
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import torch
from knowledge.evidence.xyz_next_20261228 import rotation as rot
from knowledge.evidence.xyz_next_20261228.audit import BASE, CHECK, KINDS, STRIDE, csv_text, panel, spatial


def capture(prior, y, mask, index):
    scd, pose = [], []
    trimmed, chamfer = rot.x.diffusion.trimmed_neighbors, rot.rigid.chamfer

    def match(q, ref, m, keep):
        scd.append((q, ref, m, keep))
        return trimmed(q, ref, m, keep)

    def register(a, b):
        pose.append((a.detach(), b.detach()))
        return chamfer(a, b)

    with patch.object(rot.x.diffusion, 'trimmed_neighbors', match), patch.object(rot.rigid, 'chamfer', register):
        result, meta = rot.run(prior, y, mask, index, 'incremental')
    assert len(scd) == len(pose) == 8 and meta['total_calls'] == 9
    assert torch.equal(result, rot.run(prior, y, mask, index, 'incremental')[0])
    return list(zip(scd, pose, strict=True))


def replay(steps):
    def scd():
        for (q, ref, mask, keep), _ in steps:
            pairs = rot.x.diffusion.trimmed_neighbors(q, ref, mask, keep)
            rot.x.gradient(q, ref, *pairs, .1)

    def pose():
        for _, (a,b) in steps:
            x = a.detach().requires_grad_()
            rot.rigid.chamfer(x,b).backward()

    def shared():
        for (q, ref, mask, keep), (a,b) in steps:
            pairs = rot.x.diffusion.trimmed_neighbors(q, ref, mask, keep)
            rot.x.gradient(q, ref, *pairs, .1)
            x = a.detach().requires_grad_()
            # Alternative mask-aware rotation objective, using the same retained pairs.
            f,r,k,l = (v[0] for v in pairs)
            loss = (x[f[k]]-b[k]).square().sum(1).mean()+(x[l]-b[r[l]]).square().sum(1).mean()
            loss.backward()

    discrepancies=0
    errors=[]
    for (q, ref, mask, keep), (a,b) in steps:
        assert torch.equal(q[0], b)
        errors.append(float((ref[0]-a).abs().max()))
        f,r,_,_=rot.x.diffusion.trimmed_neighbors(q, ref, mask, keep)
        d=torch.cdist(a,b,compute_mode='donot_use_mm_for_euclid_dist')
        discrepancies+=int((f[0]!=d.argmin(0)).sum()+(r[0]!=d.argmin(1)).sum())
    assert max(errors)<1.e-4
    times={k:[] for k in ('scd','pose','shared')}
    rng=np.random.default_rng(20261230)
    with rot.x.source.deterministic_proximal():
        for rep in range(10):
            for fn in rng.permutation([scd,pose,shared]):
                start=perf_counter_ns()
                fn()
                ms=(perf_counter_ns()-start)/1.e6
                if rep:
                    times[fn.__name__].append(ms)
    return dict(max_ref_diff=max(errors),different_indices=discrepancies,
                **{name+'_ms':np.median(raw) for name,raw in times.items()})


def main(out):
    torch.set_num_threads(2)
    torch.manual_seed(20261226)
    prior,reader,*_=rot.x.load(BASE/'unpacked','cpu')
    rows=[]
    for ds in ('modelnet','scan'):
        uid=CHECK[ds]['half_missing'][0]
        with panel(ds) as data:
            i,=np.flatnonzero(data['ids']==uid)
            for kind in ('original','rotation','upsampling','lidar'):
                key=uid+STRIDE[ds]*KINDS.index(kind)
                raw=data[kind][i]
                y,m,idx=rot.x.read_input(raw[spatial(raw)[0]],0,kind,key,reader,'cpu')
                steps=capture(prior,y,m,idx)
                row=dict(dataset=ds,kind=kind,id=uid,key=key,points=y.shape[1],valid=int(m.sum()),**replay(steps))
                print(row,flush=True)
                rows.append(row)
    with out.open('x') as stream:
        stream.write(csv_text(rows))


if __name__=='__main__':
    assert __debug__
    main(Path(sys.argv[1]))
