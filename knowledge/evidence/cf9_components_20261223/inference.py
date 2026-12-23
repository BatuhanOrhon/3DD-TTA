"""One DGCNN. Reuse only identical untimed paths. Time independent complete replays."""
import time
from types import SimpleNamespace

import numpy as np
import torch

from base import load, latency, classifier, paths, s, fps
from geometry import xyz, shared_paths
import protocol as p


def example(env,ds,k,raw,y,key,timed,verify=False):
    assets = env.assets[0]
    pilot = paths.p.a.v
    fn,wrapped,opt = env.cf
    assert opt.n_update==30
    short = fn,wrapped,SimpleNamespace(**dict(vars(opt),n_update=9))

    def read(q,native=False):
        if not native:
            q = latency.align(q,raw.shape[1],env.unit)
        if ds=='scan':
            out = env.scan[0](q.transpose(1,2).contiguous())
        else:
            pos,features = classifier.preprocess(q.contiguous(),env.cfgs[0],fps)
            out = env.mn[0](pos,features=features)
        a = out.cpu().numpy()
        assert a.shape==(len(q),p.SETS[ds][1]) and np.isfinite(a).all()
        return a

    def one(m):
        if m=='aligned':
            return read(torch.from_numpy(raw).cuda())
        return read(latency.cloudfixer(assets,short if m=='CF9' else env.cf,raw,y,k,0,key),True)

    def generate(arm,plain=None):
        return xyz(assets,raw,y,k,key,arm,pilot.POLICY,pilot.p.deterministic_proximal,plain)

    views = [one(m) for m in p.METHODS[:3]]
    paths3 = shared_paths(generate)
    if verify:
        ref,moved = paths.p.xyz_path(assets,raw,y,k,0,key)
        torch.testing.assert_close(paths3[0][0],ref,atol=0,rtol=0)
        assert moved==(paths3[0][1]>0)
        for name,(qs,angle) in zip(p.ARMS,paths3):
            separate,event = generate(name)
            torch.testing.assert_close(separate,qs,atol=0,rtol=0)
            assert event['applied_degrees']==angle
    for m in p.ARMS[3:]:
        q,info = generate(m,paths3[1][0] if m=='observed' else None)
        if verify and m=='observed':
            torch.testing.assert_close(q,generate(m)[0],atol=0,rtol=0)
        paths3.append((q,info['applied_degrees']))
    views.append(read(paths3[0][0][-1:]))
    views.extend(read(q) for q,_ in paths3)
    logits = np.concatenate(views)
    angles = np.array([a for _,a in paths3])
    row = dict(logits=logits,pred=p.decisions(logits),poses=angles,call=angles>0)
    if timed:
        ms = np.empty(len(p.METHODS))
        standalone = np.empty(len(ms),int)
        for j in np.random.default_rng(p.SEED+key).permutation(len(ms)):
            m = p.METHODS[j]
            torch.cuda.synchronize()
            start = time.perf_counter()
            if j<3:
                pred = one(m).argmax()
            elif j==3:
                pred = read(generate('XYZ_PM')[0][-1:]).argmax()
            else:
                pred = p.pm(read(generate(m)[0]))
            torch.cuda.synchronize()
            ms[j] = 1000*(time.perf_counter()-start)
            standalone[j] = pred
        row.update(ms=ms,standalone=standalone)
    return row


def compute(env,ds,k,data,labels,ix,config,guard):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    keys = ix+p.KINDS.index(k)*p.SETS[ds][0]
    timed = np.isin(ix,p.selection(ds))
    rows = []
    for i,key,t in zip(ix,keys,timed):
        guard()
        rows.append(example(env,ds,k,data[i:i+1],labels[i:i+1],int(key),t))
    torch.cuda.synchronize()
    b = dict(dataset=ds,kind=k,ids=ix,labels=labels[ix],keys=keys,timed=timed,config=config,
             seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    for name in ('logits','pred','poses','call'):
        b[name] = np.stack([row[name] for row in rows])
    for name,dtype in [('ms',float),('standalone',int)]:
        b[name] = np.asarray([r[name] for r in rows if name in r],dtype=dtype).reshape(-1,len(p.METHODS))
    return b
