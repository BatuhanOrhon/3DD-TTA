"""Run the released plain CloudFixer on the sealed PointDA inputs in two frames."""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

BASE = Path('/content/pointda_scale_20261202')
OFFICIAL = BASE / 'official'
RUN = 'pointda-plain-cf-20261202-seed2'
ROOT = Path('/content/drive/MyDrive/thesis/result')
OUT = ROOT / 'pointda_plain_cf_20261202' / RUN
CORRECTED = ROOT / 'pointda_native_scale_20261202/pointda-scale-20261202-seed2.zip'
T50_SHA = '198825fc657773ad78caf5aa2d972ff6162514ce641c2a20d4f6f294f0f90006'
RELEASE_SHA = '95cdeaae8fc83b95f969f369a08ecb12abd28f20cbbcbec43d0531b835b3e93a'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def install(path, data):
    if path.exists():
        assert path.read_bytes() == data, path
        return
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_bytes(data)
    assert temp.read_bytes() == data
    os.replace(temp, path)

def main(direction, deadline):
    assert direction in ('modelnet','shapenet')
    assert Path('/content/drive').is_mount() and 'A100' in torch.cuda.get_device_name()
    assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == '203c9453-794f-4054-852f-a8f050579c14'
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    src = Path('/content/pointda_scale_worker.zip').read_bytes()
    assert sha(src) == RELEASE_SHA
    with ZipFile(io.BytesIO(src)) as release:
        for name in release.namelist():
            assert (BASE/name).read_bytes() == release.read(name), name
    corrected = CORRECTED.read_bytes()
    assert sha(corrected) == T50_SHA
    sys.path.insert(0,str(BASE))
    mod = importlib.util.spec_from_file_location('t50scale', BASE/'worker.py')
    ref = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(ref)
    with ZipFile(io.BytesIO(corrected)) as archive:
        prior_config = json.loads(archive.read('config.json'))
        manifest, arrays, refs, states, _ = ref.read_reference(archive.read('reference.zip'))
    sys.path.insert(0,str(OFFICIAL))
    os.chdir(OFFICIAL)
    import adapt
    from scripts.run_cloudfixer_point2vec import CF_OPTIONS, model_hash
    assert Path(adapt.__file__).resolve() == OFFICIAL/'adapt.py'
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2)
    head, prior = ref.models(direction, manifest, Path('/content/pointda_native_scale_inputs/weights'), states[direction])
    network = torch.nn.DataParallel(prior)
    options = SimpleNamespace(**CF_OPTIONS)
    config = json.loads((OUT/'config.json').read_bytes())
    assert config['run_id'] == RUN and config['worker_sha256'] == sha(Path(__file__).read_bytes())
    assert config['options'] == CF_OPTIONS and config['checkpoint_states'] == prior_config['checkpoint_states']
    mem, total = torch.cuda.mem_get_info()
    assert mem > 6*2**30
    print('CF_READY',direction,torch.__version__,torch.cuda.get_device_name(),mem,total,flush=True)
    agreement = 0
    count = len(manifest['rows'])
    for first in range(0,count,32):
        path = OUT / f'{direction}_{first:04d}.npz'
        seal = Path(str(path)+'.sha256')
        ids = np.arange(first,min(first+32,count))
        labels = np.array([manifest['rows'][i]['label'] for i in ids])
        hashes = np.array([manifest['rows'][i]['input_sha256'] for i in ids])
        if not seal.exists():
            source, native, standardized = [], [], []
            start = time.monotonic()
            for i in ids:
                if time.time() >= deadline:
                    raise TimeoutError('PointDA plain CloudFixer time limit')
                x, mask, ind = [torch.as_tensor(v[i:i+1], device='cuda') for v in arrays]
                mask = mask.unsqueeze(-1).to(x.dtype)
                frm, center, scale = ref.prepare_frames(x)
                torch.testing.assert_close(frm*scale+center,x,atol=2e-6,rtol=2e-6)
                with torch.no_grad():
                    source.append(head(x)[0].cpu().numpy())
                for normalized, scores in ((False,native),(True,standardized)):
                    torch.manual_seed(2*100003+int(i))
                    fixed = adapt.cloudfixer(options,network,frm if normalized else x,mask,ind).detach()
                    assert torch.isfinite(fixed).all()
                    if normalized:
                        assert torch.equal(cpu_end,torch.get_rng_state()) and torch.equal(gpu_end,torch.cuda.get_rng_state())
                    else:
                        cpu_end,gpu_end = torch.get_rng_state(),torch.cuda.get_rng_state()
                    with torch.no_grad():
                        logits = head((fixed*scale+center).contiguous() if normalized else fixed)
                    scores.append(logits[0].cpu().numpy())
                if i==0:
                    print('CF_FIRST_OBJECT',direction,int(labels[0]),float(time.monotonic()-start),flush=True)
            buf = io.BytesIO()
            np.savez_compressed(buf, ids=ids,labels=labels,input_sha256=hashes,source=source,
                                cf_native=native,cf_std=standardized)
            install(path,buf.getvalue())
            install(seal,(sha(buf.getvalue())+'\n').encode())
        raw = path.read_bytes()
        assert sha(raw)==seal.read_text().strip()
        with np.load(io.BytesIO(raw),allow_pickle=False) as b:
            for k,v in (('ids',ids),('labels',labels),('input_sha256',hashes)):
                assert np.array_equal(b[k],v), (path,k)
            for k in ('cf_native','cf_std','source'):
                assert b[k].shape==(len(ids),10) and b[k].dtype==np.float32 and np.isfinite(b[k]).all()
            agreement += (b['source'].argmax(1)==refs[direction]['source'][ids].argmax(1)).sum()
            print('CF_BLOCK',direction,first,len(ids),agreement,torch.cuda.max_memory_allocated(),flush=True)
    assert agreement >= .99*count, (direction,agreement)
    assert [model_hash(m) for m in (head,prior)]==states[direction]
    print('CF_COMPLETE',direction,count,agreement,flush=True)

if __name__ == '__main__':
    main(sys.argv[1],float(sys.argv[2]))
