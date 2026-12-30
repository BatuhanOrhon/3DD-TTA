"""CF30 diagnostics only. Five executions on the same 26 fixed rows. Timing includes instrumentation."""
from hashlib import sha256
import json
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w
from .cf_trace import capture, compare


def methods(plan):
    return ('plain','first','second','full','cross')


def archive(traces):
    """Keep exact raw steps once per identical array, with a field map and pairwise differences."""
    extra, mapping, checks = {}, {}, {}
    for name, trace in traces.items():
        mapping[name]={}
        for key,value in trace.items():
            a=value.numpy()
            h=sha256(a.tobytes()).hexdigest()
            mapping[name][key]=(h,str(a.dtype),a.shape)
            if h not in extra:
                extra[h]=a.reshape(-1).view(np.uint8)
    for name,a,b in [('observer','plain','first'),('repeat','first','second'),
                     ('prefix','second','full'),('order','full','cross')]:
        rows=compare(traces[a],{k:traces[b][k] for k in traces[a]})
        checks[name]=[(r['field'],r['max_abs']) for r in rows]
        if name!='observer':
            assert len(traces[a])==len(traces[b])
            assert all(not d for f,d in checks[name] if f.endswith(('/t','/eps')))
    extra['trace']=json.dumps(dict(mapping=mapping,checks=checks),separators=(',',':'))
    return extra


@torch.no_grad()
def measure(env,cf,ds,kind,raw,key,guard,plan,context):
    keep=w.spatial(raw)[0]
    traces={}
    seconds,peak,calls,angles,xyz=[],[],[],[],[]
    classify=w.x.classify
    function,model=cf
    for name in methods(plan):
        guard()
        mode=name if name in ('full','cross') else None
        arms=w.ARMS[mode] if mode else ('cf_filtered',)
        pending=[]
        def observe(args,wrapped,y,mask,idx):
            assert not pending and wrapped is model
            if name=='plain':
                data=dict(y=y.cpu(),mask=mask[...,0].bool().cpu(),idx=idx.cpu(),
                          cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(y.device))
                cloud=function(args,wrapped,y,mask,idx).detach()
                data['final']=cloud.cpu()
            else:
                cloud,data=capture(function,wrapped,vars(args),y,mask[...,0].bool(),idx)
            pending.append(data)
            return cloud

        def head(state,d,points):
            logits=classify(state,d,points)
            if pending:
                data=pending.pop()
                data.update(classifier_input=points.cpu(),logits=torch.from_numpy(logits),
                            cpu_end=torch.get_rng_state(),cuda_end=torch.cuda.get_rng_state(points.device))
                traces[name]=data
            return logits

        torch.cuda.synchronize()
        start=monotonic()
        with patch.object(w.x,'classify',head):
            result=w.row(env,(observe,model),ds,kind,raw,keep,key,arms,guard)
        torch.cuda.synchronize()
        seconds.append(monotonic()-start)
        peak.append(float(result['peak_mib'].max()))
        calls.append(int(result['calls'].sum()))
        assert not pending and calls[-1]==(39*(1+int(not keep.all())) if mode=='full' else 66 if mode=='cross' else 30)
        np.testing.assert_array_equal(traces[name]['logits'][0].numpy(),result['logits'][arms.index('cf_filtered')])
        if mode:
            i=arms.index('xyz_filtered')
            xyz.append(result['logits'][i])
            angles.append(float(result['angle'][i]))
    return dict(logits=np.stack([t['logits'][0].numpy() for t in traces.values()]),
                seconds=seconds,calls=calls,peak_mib=peak,angle=angles,xyz_logits=np.stack(xyz),
                extra=dict(keep=keep,**archive(traces)))
