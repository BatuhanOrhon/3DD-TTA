"""Seed-2, B1 Point2Vec geometries on the frozen r34 ModelNet40-C runtime."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np


HISTORICAL_MANIFEST_SHA = 'be2fa5aa47414af425d5196497d6d50925f35883076355c20d5181f25cd59f79'
FROZEN_STATES = {
    'prior': 'b06cec8f25456e182c469304d9bfac98ea673db693fe3f92e7a3ed2251aa5574',
    'point2vec': 'a08ca898b3880a038170dff38ff516e921ef76b7490a32e704a860f927b22887',
}
SEED = 2


@dataclass(frozen=True)
class Geometry:
    steps: int
    pose_index: int
    tau: float
    start: int = 80
    retained: float = .95


GEOMETRIES = {
    'baseline': Geometry(8, 50, .1),
    'only_steps': Geometry(6, 53, .1),
    'joint_tau0p20_ret0p95_t40': Geometry(8, 40, .2),
    'joint_tau0p20_ret0p95_t60': Geometry(8, 60, .2),
}


def readout_predictions(logits) -> dict:
    """Calculate class argmax over three native probes, ordered oldest to terminal."""
    values = np.asarray(logits, dtype=np.float64)
    if values.shape[-2:] != (3, 40) or not np.isfinite(values).all():
        raise ValueError('Expected finite Point2Vec logits with final shape (3,40)')
    centered = values - values.max(axis=-1, keepdims=True)
    def probabilities(temperature):
        mass = np.exp(centered / temperature)
        return mass / mass.sum(axis=-1, keepdims=True)
    equal = probabilities(1.)
    weighted = probabilities(.75)
    return {
        'late3': equal.mean(axis=-2).argmax(axis=-1),
        'late3_w9_1_0_T0p75': (9 * weighted[..., 0, :] + weighted[..., 1, :]).argmax(axis=-1),
    }


@dataclass(frozen=True)
class PreparedObject:
    condition: str
    id: int
    label: int
    rng: int
    xyz: Any
    mask: Any
    indices: Any
    input_sha256: str


def _tensor_hash(*tensors):
    digest = sha256()
    for value in tensors:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _trajectory(model, head, obj, config):
    import torch
    from cloudfixer_diffusion import grid, sample
    from cloudfixer_rotation import OutputPose, SURFACE_ARM
    from scripts.run_cloudfixer_point2vec import deterministic_proximal

    x = obj.xyz
    devices = [x.device.index] if x.is_cuda else []
    schedule = grid(steps=config.steps, start=config.start)
    probes = schedule[-3:]
    if config.pose_index not in schedule[:-1]:
        raise ValueError('PCA trigger must be a registered nonterminal native index')
    with torch.no_grad(), torch.random.fork_rng(devices=devices), deterministic_proximal():
        torch.manual_seed(obj.rng)
        noise = torch.randn_like(x)
        seeds = torch.randint(2**31, (501,), device='cpu').tolist()
        pose = OutputPose(x, obj.mask, obj.indices, SURFACE_ARM)

        def apply_pose(index, clean, reference):
            if index != config.pose_index:
                return None
            # The frozen update uses its index solely as an admission gate and diagnostic label.
            # Its PCA and normal scores consume the *actual* native clean estimate at this call.
            change = pose.update(50, clean, reference)
            pose.updates[-1]['index'] = index
            return change

        clouds, meta = sample(model, x, obj.mask, noise, steps=config.steps, start=config.start,
                              tau=config.tau, retained=config.retained, probe_indices=probes,
                              output_rotation=apply_pose)
        if (meta['denoiser_calls'] != config.steps + 1 or meta['candidate_indices'] != probes
                or len(pose.updates) != 1):
            raise ValueError('Unexpected denoiser, native probe or pose schedule')
        scores = []
        for index, cloud in zip(probes, clouds.unbind(1)):
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(seeds[index])
                if x.is_cuda:
                    torch.cuda.manual_seed(seeds[index])
                score = head(cloud.contiguous())
                if score.shape != (1, 40) or score.dtype != torch.float32:
                    raise ValueError('Expected one 40-class float32 Point2Vec prediction')
                scores.append(score[0])
        return torch.stack(scores), clouds[0], pose.updates[0], probes


class Point2VecCandidateRuntime:
    """Load the exact archived Point2Vec/XYZ overlay, official preprocessing and frozen states."""
    def __init__(self, args):
        manifest_path = Path(args.manifest).resolve()
        manifest = manifest_path.read_bytes()
        if sha256(manifest).hexdigest() != HISTORICAL_MANIFEST_SHA:
            raise ValueError('Unexpected r34 Point2Vec source manifest')
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise ValueError('Export the registered CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA startup')
        spec = json.loads(manifest)
        historical = manifest_path.parent
        sys.path.insert(0, str(historical))
        from scripts import run_cloudfixer_rotation as legacy
        from scripts import run_cloudfixer_point2vec, run_cloudfixer_transfer, setup_cloudfixer_point2vec_colab
        for module in (legacy, run_cloudfixer_point2vec, run_cloudfixer_transfer, setup_cloudfixer_point2vec_colab):
            if Path(module.__file__).resolve().parents[1] != historical:
                raise ValueError('Start with the r34 manifest directory first on PYTHONPATH: '+module.__name__)
        for path, expected in spec['overlay_files'].items():
            if path.endswith('.py'):
                module = sys.modules.get(path[:-3].replace('/', '.'))
                if module is not None and sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
                    raise ValueError('Preloaded module differs from the registered r34 overlay: '+path)
        self._legacy = legacy
        self._timed = run_cloudfixer_point2vec.timed
        self.adapt, self.options, self.model, self.head, self.labels, env = legacy.init_runtime(args, spec)
        if ((env['torch'], env['cuda'], env['numpy']) != ('2.1.2+cu121', '12.1', '1.24.4')
                or env['cudnn'] != dict(enabled=True, deterministic=False, benchmark=False, allow_tf32=True)
                or env['tf32'] or list(env['model_hashes']) != list(FROZEN_STATES.values())
                or env['gamma']['mode'] != 'author_ema_0.9999_fixed_point'):
            raise ValueError('Loaded Point2Vec/prior state or numeric runtime differs from the full reference')
        self.class_order = spec['classifier']['class_order']
        self.identity = dict(seed=SEED, manifest_sha256=HISTORICAL_MANIFEST_SHA,
                             classifier_sha256=spec['classifier_sha256'], diffusion_sha256=spec['diffusion_sha256'],
                             class_order=self.class_order, dataset_files=spec['dataset_files'],
                             frozen_states=FROZEN_STATES.copy(), environment=env)
        self.condition = self.dataset = None
        self.verify_frozen()

    def verify_frozen(self) -> dict:
        models = {'prior': self.model, 'point2vec': self.head}
        states = {name: self._legacy.model_hash(model) for name, model in models.items()}
        training = any(layer.training for model in models.values() for layer in model.modules())
        gradients = any(p.requires_grad for model in models.values() for p in model.parameters())
        if states != FROZEN_STATES or training or gradients:
            raise ValueError('Frozen Point2Vec/prior states or evaluation mode changed')
        return states

    def prepare(self, condition: str, original_id: int) -> PreparedObject:
        if ('data_'+condition+'_5.npy' not in self.identity['dataset_files']
                or isinstance(original_id, bool) or not isinstance(original_id, (int, np.integer))
                or not 0 <= original_id < len(self.labels)):
            raise ValueError('Unknown severity-5 condition or original object ID')
        if self.condition != condition:
            self.dataset = self._legacy.dataset_for(self.adapt, self.options, condition, self.labels, self.class_order)
            self.condition = condition
        ident = int(original_id)
        label = int(self.labels[ident])
        state = np.random.get_state()
        try:
            rng, xyz, mask, indices = self._legacy.item(self.dataset, ident, SEED, label)
        finally:
            np.random.set_state(state)
        return PreparedObject(condition, ident, label, rng, xyz, mask, indices, _tensor_hash(xyz, mask, indices))

    def predict_one(self, prepared: PreparedObject, candidate: str) -> dict:
        """Synchronized B1 inference; dataset preparation, host hashes and offline PM are outside timing."""
        if candidate not in GEOMETRIES:
            raise ValueError('Unregistered Point2Vec geometry: '+str(candidate))
        result, seconds, peak = self._timed(lambda: _trajectory(self.model, self.head, prepared, GEOMETRIES[candidate]))
        scores, clouds, update, probes = result
        logits = scores.cpu().numpy()
        if not np.isfinite(logits).all():
            raise ValueError('Nonfinite Point2Vec logits')
        return dict(id=prepared.id, label=prepared.label, rng=prepared.rng, logits=logits,
                    probe_indices=np.asarray(probes, dtype=np.int64), seconds=seconds, peak_mib=peak,
                    pose=np.asarray(update['pose'], dtype=np.float32), reason=update['reason'],
                    accepted=update['reason']=='accepted', angle_degrees=update['applied_degrees'],
                    input_sha256=prepared.input_sha256, trajectory_sha256=_tensor_hash(clouds))
