"""Locked PointDA sensitivity panel; split CPU geometry / MPS denoising, B1, common draws."""
import argparse
import csv
import hashlib
import inspect
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from cloudfixer_diffusion import verify_gamma
from cloudfixer_rotation import rotation_policy, SURFACE_ARM
from scripts.run_pointda10_scannet_t50 import digest, input_hash
from archive_audit import POINTDA, checked

SELECTION_SEED = 20261202
ARMS = ('raw', 'center', 'scale', 'center_scale')


def read_archived(z, direction, labels, rows):
    pred = {stage: np.full(len(labels), -1) for stage in ('source', 'baseline')}
    for receipt in (name for name in z.namelist() if name.startswith('raw/unit_')):
        r = json.loads(z.read(receipt))
        stage = r['unit']['stage']
        if r['unit']['direction'] != direction:
            continue
        ids = np.array(r['unit']['ids'])
        with np.load(io.BytesIO(checked(z.read('raw/' + r['payload']), r['sha256']))) as obj:
            assert np.array_equal(obj['ids'], ids) and np.array_equal(obj['labels'], labels[ids])
            assert obj['input_sha256'].tolist() == [rows[i]['input_sha256'] for i in ids]
            v = torch.tensor(obj['logits'], dtype=torch.float64)
            v = v.softmax(-1).mean(1) if stage == 'baseline' else v
            assert np.all(pred[stage][ids] == -1)
            pred[stage][ids] = v.argmax(-1).numpy()
    assert all(np.all(v >= 0) for v in pred.values())
    return pred


class LocalSampler:
    """Same official phi and coefficients. Only the denoiser is moved to MPS."""
    def __init__(self, model):
        self.model = model
        self.T = model.T
        self.gamma = model.gamma.to('cpu')
        self.alpha, self.sigma = model.alpha, model.sigma

    def phi(self, x, t, mask):
        return self.model.phi(x.to('mps'), t.to('mps'), mask.to('mps')).cpu()


@torch.no_grad()
def run(args):
    torch.set_num_threads(4)
    sys.path.insert(0, str(args.official.resolve()))
    from classifier import models
    from diffusion.build_model import get_model
    assert torch.backends.mps.is_available() and digest(args.archive) == POINTDA
    ids_seed = np.random.default_rng(SELECTION_SEED)
    with ZipFile(args.archive) as archive:
        cfg = json.loads(archive.read('config.json'))
        m = json.loads(checked(archive.read('raw/test_manifest.json'), cfg['test_sha256']))
        for name, fingerprint in m['official_files'].items():
            assert digest(args.official / name) == fingerprint
        for name in ('cloudfixer_diffusion.py', 'cloudfixer_rotation.py', 'pointcloud_proximal.py',
                     'scripts/run_cloudfixer_point2vec.py'):
            assert digest(ROOT / name) == cfg['source_files'][name]
        helper = 'knowledge/evidence/cloudfixer_rotation_refocus_20261122/frame_check.py'
        assert digest(ROOT / helper) == '7b660cc5989040af9ad3010ea8198a63999fb5e5e0a62552b89cc763a0c5d4e9'
        rows = m['rows']
        labels = np.array([r['label'] for r in rows])
        ids = np.array([int(i) for label in range(10) for i in
                        ids_seed.choice(np.flatnonzero(labels == label), size=4, replace=False)])
        assert len(np.unique(ids)) == 40
        with np.load(io.BytesIO(checked(archive.read('raw/inputs.npz'), m['inputs_sha256']))) as obj:
            arrays = [obj[k] for k in ('xyz', 'mask', 'indices')]
        archived = {d:read_archived(archive, d, labels, rows) for d in ('modelnet','shapenet')}
    # The official DGCNN hard-codes a CUDA index tensor. Preserve its calculation on CPU.
    raw = inspect.getsource(models.get_graph_feature)
    assert raw.count("torch.device('cuda')")==1
    exec(compile(raw.replace("torch.device('cuda')", 'x.device'), '<cpu-device-only>', 'exec'), vars(models))
    cols = ('direction','id','label','source','archive_source','archive_raw','native_size','centroid_norm',
            'arm','pm','t20','t10','t0','true_probability','displacement_over_native_size','pose_accepted','noise_sha256')
    with args.output.open('x') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(cols)
        for d in ('modelnet','shapenet'):
            head = models.DGCNNWrapper('scannet', 10).eval().requires_grad_(False)
            prior = get_model(SimpleNamespace(model='transformer', probabilistic_model='diffusion',
                diffusion_steps=500, diffusion_noise_schedule='polynomial_2', diffusion_noise_precision=1e-5,
                diffusion_loss_type='l2'), torch.device('cpu')).eval().requires_grad_(False)
            expected_gamma = prior.gamma.gamma.detach().clone()
            for name, component in ((f'dgcnn_{d}_best_test.pth', head),(f'diffusion_model_transformer_{d}.npy', prior)):
                assert digest(args.weights/name)==m['source']['files'][name]['sha256']
                state = torch.load(args.weights/name, map_location='cpu', weights_only=True)
                component.load_state_dict(state.get('model_state',state), strict=True)
            verify_gamma(prior.gamma.gamma, expected_gamma)
            sampler = LocalSampler(prior.to('mps'))
            for i in ids:
                x, mask, ind = [torch.from_numpy(array[i:i+1]) for array in arrays]
                assert input_hash(*(array[i] for array in arrays)) == rows[i]['input_sha256']
                source_logits = head(x)
                centroid = x.mean(1, keepdim=True)
                scale = (x-centroid).square().mean().sqrt()
                seed = 2*100003 + int(i)
                noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
                noise_sha = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
                for arm in ARMS:
                    offset = centroid if 'center' in arm else 0
                    radius = scale if 'scale' in arm else 1
                    transformed = (x-offset)/radius
                    def classify(probe):
                        return head((probe*radius + offset).contiguous())
                    torch.testing.assert_close(transformed * radius + offset, x, atol=2e-6, rtol=2e-6)
                    # Reset CPU generator to the very same state for each full production policy call.
                    torch.manual_seed(seed)
                    result = rotation_policy(sampler, classify, transformed, mask, ind, SURFACE_ARM)
                    probs = result.logits[0].double().softmax(-1).mean(0)
                    assert result.diagnostics['denoiser_calls']==9 and result.diagnostics['classifier_calls']==3
                    delta = result.clouds[0,-1] * radius + offset - x[0]
                    out.writerow([d,i,labels[i],source_logits.argmax().item(),archived[d]['source'][i],archived[d]['baseline'][i],
                        scale.item(),centroid.norm().item(),arm,probs.argmax().item(),*result.logits[0].argmax(-1).tolist(),
                        probs[labels[i]].item(),delta.square().sum(-1).mean().sqrt().item()/scale.item(),
                        int(result.diagnostics['updates'][0]['reason']=='accepted'),noise_sha])
                f.flush()
                print('PROGRESS',d,int(i),flush=True)
            del sampler, prior, head, state
            torch.mps.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('official','archive','weights','output'):
        p.add_argument('--'+key,required=True,type=Path)
    run(p.parse_args())
