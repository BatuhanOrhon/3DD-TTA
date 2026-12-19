"""Prepare tensor-only checkpoints from the public GSDTTA v1.0.0 release."""
from pathlib import Path
from hashlib import sha256
import io
import json
import sys
import tarfile
from zipfile import ZipFile
import numpy as np
import torch

RELEASE = '707791d293ffe35658d6310cf5956972be1918abde264e572b8c275158377b8c'
INPUTS = '35509cfa7fa3750830991db5fca85a6eb9dc7b6d20073e5e87218bc9e43d81a4'


def prepare(archive: Path, inputs: Path, out: Path) -> None:
    for path, digest in ((archive, RELEASE), (inputs, INPUTS)):
        with path.open('rb') as f:
            h = sha256()
            for chunk in iter(lambda: f.read(4 << 20), b''):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError('Archive changed ' + path.name)
    out.mkdir(exist_ok=False)
    records = {}
    old_names = dict(dgcnn='svwa_dgcnn_scanobjectnn.pth', curvenet='3deformrs_curvenet_scanobjectnn_better.t7',
                     pointnext='pointnext_scanobjectnn.pth')
    allow = [(np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), np.dtype, type(np.dtype('float64'))]
    with tarfile.open(archive) as t, ZipFile(inputs) as z:
        for name, previous in old_names.items():
            key = 'cor_exp/scanobjectnn/' + name + '/model_best_test.pth'
            info = t.getmember(key)
            if not info.isfile() or info.size > 60_000_000:
                raise ValueError(key)
            data = t.extractfile(info).read()
            with torch.serialization.safe_globals(allow):
                ck = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
            weights = {k.removeprefix('model.'): x for k, x in ck['model_state'].items()}
            assert len(weights) == len(ck['model_state']) and all(torch.isfinite(v).all() for v in weights.values())
            raw = z.read('checkpoints/' + previous)
            obj = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
            prev = obj.get('base_model', obj.get('model', obj))
            old = {k.removeprefix('module.').replace('linear3_.', 'linear3.'): x for k, x in prev.items()}
            assert len(old) == len(prev) and set(weights) == set(old)
            delta = [k for k, v in old.items() if v.shape != weights[k].shape]
            records[name] = dict(source_sha256=sha256(data).hexdigest(), local_sha256=sha256(raw).hexdigest(),
                                 epoch=ck['epoch'], test_perf=float(ck['test_perf']['acc']),
                                 entries=len(weights), shape_mismatch=delta,
                                 identical=sum(torch.equal(v, old[k]) for k, v in weights.items()))
            # Store raw arrays, including BN counters, for safe loading on the older Colab runtime.
            for tag, state in [(name, weights), ('local_' + name, old)]:
                dest = out / (tag + '.npz')
                np.savez(dest, **{k: v.numpy() for k, v in state.items()})
                records[name][tag] = sha256(dest.read_bytes()).hexdigest()
    (out/'weights.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
