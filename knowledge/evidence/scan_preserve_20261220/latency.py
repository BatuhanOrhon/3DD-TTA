"""Single-object timings. The comparison uses the same CurveNet and the same raw scans."""
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import time

import numpy as np
import torch

from knowledge.evidence.scan_mean_20261220 import paths, study as s
from knowledge.evidence.scan_preserve_20261220.run import preserve

METHODS = ('CF30', 'CF30_native', 'XYZ_t0', 'XYZ_PM', 'LION_G', 'full', 'lazy')
SEED = 20261222


@contextmanager
def singleton_curve(model, inputs):
    """Use the project's two CurveNet axis fixes only for single-object timing."""
    from scripts.cloudfixer_surface_four_runtime import CURVE_B1_EDITS, repaired_curve_forward
    reference = [model(inputs[:n]) for n in (2, 4)]
    receipts = {}
    with ExitStack() as undo:
        for layer in model.modules():
            cls = type(layer)
            if cls.__name__ in CURVE_B1_EDITS:
                forward, receipt = repaired_curve_forward(cls.forward, cls.__name__)
                undo.enter_context(patch.object(layer, 'forward', forward.__get__(layer)))
                receipts[cls.__name__] = receipt
        if receipts.keys() != CURVE_B1_EDITS.keys():
            raise ValueError('CurveNet singleton repair incomplete')
        for n, expected in zip((2, 4), reference):
            torch.testing.assert_close(model(inputs[:n]), expected, atol=0, rtol=0)
        if model(inputs[:1]).shape != (1, 15):
            raise ValueError('Invalid CurveNet B1 output')
        print('CURVE_B1_VERIFIED', receipts, flush=True)
        yield


def order():
    rng = np.random.default_rng(SEED)
    rows = rng.choice(s.N, 16, replace=False)
    for kind in s.KINDS:
        for row in rows:
            yield kind, int(row), rng.permutation(len(METHODS)).tolist()


def align(x, n, normalize):
    from pointnet2_ops.pointnet2_utils import furthest_point_sample
    return paths.p.match(x, n, normalize, furthest_point_sample)[0]


def cloudfixer(xyz, cf, raw, labels, kind, j, key):
    _, reader, ops = xyz
    item = SimpleNamespace(pc_list=raw, label_list=labels, corruption=kind, rotate=True,
                           jitter=False, random_rotation=False, subsample=2048)
    np.random.seed(int(key))
    points, label, mask, index = reader(item, j)
    if label != labels[j]:
        raise ValueError('CloudFixer row mismatch')
    x = torch.as_tensor(points, dtype=torch.float32, device='cuda')[None]
    valid = torch.as_tensor(mask, device='cuda').reshape(1, -1, 1)
    idx = torch.as_tensor(index, device='cuda').reshape(1, -1)
    torch.manual_seed(int(key))
    fn, wrapped, options = cf
    with torch.enable_grad():
        fixed = fn(options, wrapped, x, valid, idx).detach()
    return ops['rotate_shape_tensor'](ops['scale_to_unit_cube_torch'](fixed), 'x', np.pi/2)


@torch.no_grad()
def lion_g(assets, raw, key):
    # Only the G trajectory is needed. Omit both VAE-only ablations and the no-PCA run.
    from legacy_trajectory import _rng_state
    from lion_surface_pm import sample_surface
    from scripts.run_lion_guidance_speed import pm_readout
    _, lion, ops = assets
    vae = lion.vae
    x, observed, invert = paths.prepare_input(raw, [key], ops)
    z, h = paths.encode(vae, x, [key], None)

    def decode(local, shape):
        return vae.decoder(None, beta=None, context=local.flatten(1), style=shape.flatten(1))

    def readout(local, shape, terminal):
        return pm_readout(local, shape, terminal, decode, lambda q:q.flatten(1), [vae, lion.priors])

    state = dict(shape_latent=z, local_latent=h, noise=torch.zeros_like(h), rng_after_prepare=_rng_state())
    views, _ = sample_surface(lion, state, observed, decode, readout, num_classes=2048*3, use_pose=True)
    return torch.cat([invert(q) for q in views.reshape(1, 3, 2048, 3).unbind(1)])


@torch.no_grad()
def decision(method, assets, cf, model, raw, labels, kind, key):
    xyz = assets[0]
    unit = xyz[2]['scale_to_unit_cube_torch']
    n = raw.shape[1]

    def classify(q, native=False):
        if not native:
            q = align(q, n, unit)
        scores = model(unit(q).transpose(1, 2).contiguous()).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite timing logits')
        return int(s.g.probabilities(scores).mean(0).argmax())

    def lion():
        return classify(lion_g(assets, raw, key))

    if method in ('CF30', 'CF30_native'):
        return classify(cloudfixer(xyz, cf, raw, labels, kind, 0, key), method == 'CF30_native'), False, None
    if method == 'LION_G':
        return lion(), True, None
    views, _ = paths.p.xyz_path(xyz, raw, labels, kind, 0, key)
    if method == 'XYZ_PM':
        return classify(views), False, None
    terminal = classify(views[-1:])
    if method == 'XYZ_t0':
        return terminal, False, None
    if method not in ('lazy', 'full'):
        raise ValueError(method)
    source = classify(torch.from_numpy(raw).cuda())
    if method == 'lazy' and source == terminal:
        return terminal, False, source
    return int(preserve(source, lion(), terminal)), True, source


def validate_trial(pred, called, source):
    if set(pred) != set(METHODS) or set(called) != set(METHODS):
        raise ValueError('Incomplete latency trial')
    if set(source) != {'full', 'lazy'} or source['full'] != source['lazy'] or not 0 <= source['lazy'] < 15:
        raise ValueError('Source decision changed')
    expected = int(preserve(source['full'], pred['LION_G'], pred['XYZ_t0']))
    if (pred['full'] != expected or pred['lazy'] != expected
            or called['lazy'] != (source['full'] != pred['XYZ_t0'])):
        raise ValueError('Conditional decision differs')
    if any(called[k] != (k in ('full', 'LION_G')) for k in METHODS if k != 'lazy'):
        raise ValueError('Incorrect LION call accounting')


def benchmark(assets, cf, model, data, boot, cutoff):
    records = []
    for i, (kind, j, permutation) in enumerate(order()):
        s.e.run.guard(boot, cutoff)
        key = int(data['ids'][j]) + s.KINDS.index(kind)*2309
        args = (assets, cf, model, data[kind][j:j+1], data['labels'][j:j+1], kind, key)
        if i % 16 == 0:
            for method in METHODS:
                decision(method, *args)
        pred, called, sources = {}, {}, {}
        for rank, index in enumerate(permutation):
            name = METHODS[index]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            label, used, src = decision(name, *args)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - start) * 1000
            pred[name], called[name] = label, used
            if src is not None:
                sources[name] = src
            records.append(dict(kind=kind, row=int(data['ids'][j]), method=name, position=rank,
                                prediction=label, source=src, lion=used, ms=ms, peak=torch.cuda.max_memory_allocated()))
        validate_trial(pred, called, sources)
        if i % 16 == 15:
            print('TIMED', kind, i+1, flush=True)
    return records
