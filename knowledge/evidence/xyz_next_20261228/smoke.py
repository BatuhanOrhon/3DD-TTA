"""Host-only portability check on two preselected development clouds. No accuracy estimates."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from knowledge.evidence.xyz_l4_20261228 import worker as w
from .audit import BASE, CHECK, KINDS, STRIDE, csv_text, digest, panel, save
from .cf_trace import capture, compare
from .filters import selections, validate_reader
from .masks import OFFICIAL


@torch.no_grad()
def host_cf(env, cf, ds, points, kind, key, *, trace):
    function, model = cf
    opts = w.repair.sh.CF_OPTIONS
    y, mask, index = w.x.read_input(points,0,kind,key,env[1],'cpu')
    validate_reader(y[0].numpy(), mask[0].numpy(), index[0].numpy())
    torch.manual_seed(key)
    with patch.object(model,'forward',wraps=model.forward) as forward:
        if trace:
            cloud, data = capture(function,model,opts,y,mask,index)
        else:
            cloud = function(SimpleNamespace(**opts),model,y,mask[...,None].float(),index).detach()
            data = dict(final=cloud)
        assert forward.call_count==30
    unit = env[2]['scale_to_unit_cube_torch']
    frame = env[2]['rotate_shape_tensor'](unit(cloud),'x',np.pi/2)
    classifier_input = w.x.aligned(env,ds,frame)
    assert classifier_input.shape == (1,1024 if ds=='modelnet' else len(points),3)
    logits = w.x.classify(env,ds,classifier_input)
    assert np.isfinite(logits).all()
    data.update(classifier_input=classifier_input,logits=torch.from_numpy(logits),end_rng=torch.get_rng_state())
    return data


@torch.no_grad()
def smoke() -> None:
    torch.set_num_threads(2)
    env = w.x.load(BASE/'unpacked', 'cpu')
    cf = w.repair.transfer.load_cf(OFFICIAL, env[0].model)
    results = []
    kind = 'background'
    for ds in ('modelnet','scan'):
        uid = CHECK[ds]['parity'][kind][0]
        key = uid + KINDS.index(kind)*STRIDE[ds]
        with panel(ds) as f:
            i, = np.flatnonzero(f['ids']==uid)
            raw = f[kind][i]
        for name, keep, _ in selections(raw):
            points = raw[keep]
            xyz = w.pose.predict(env,ds,points,kind,key,lambda:None,'cpu')
            assert xyz['calls']==[9] and np.isfinite(xyz['logits']).all()
            traces = []
            for attempt in range(3 if name=='gate8' else 1):
                result = host_cf(env,cf,ds,points,kind,key,trace=bool(attempt))
                if attempt:
                    for field in baseline:
                        assert torch.equal(result[field],baseline[field])
                    result.pop('end_rng')
                    traces.append(result)
                else:
                    baseline = result
            if traces:
                rows = compare(*traces)
                assert not any(r['max_abs'] or r['first_sha256']!=r['second_sha256'] for r in rows)
            results.append(dict(dataset=ds, id=uid, key=key, filter=name, kept=len(points),
                                original_indices=digest(np.flatnonzero(keep).astype('<i4').tobytes()),
                                xyz_calls=xyz['calls'][0],cf_calls=30, trace_repeats=len(traces),
                                fields=len(rows) if traces else 0, max_abs=0 if traces else ''))
            print(results[-1], flush=True)
    save('host.csv', csv_text(results))


if __name__ == '__main__':
    assert __debug__
    smoke()
