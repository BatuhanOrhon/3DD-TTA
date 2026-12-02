"""Measure input support and conditional outcomes from the two accepted Scan archives."""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from scripts import report_scan_t50 as scan
from scripts.run_pointda10_scannet_t50 import input_hash

POINTDA = 'd3a85e90710c93e2a9d9a6f754da3feab2cbeb00205d8edd476a68321b147c85'
T50 = '1450012b5c76bf9d9739670fe89d519c9cbbc0deb00b7155af34452abfd0e25b'
SCAN_INPUTS = '718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97'


def checked(raw, digest):
    assert hashlib.sha256(raw).hexdigest() == digest
    return raw


def quantiles(v):
    return dict(zip(('min', 'p25', 'median', 'p75', 'max'), np.quantile(v, [0, .25, .5, .75, 1]).tolist()))


def pointda(path, weights):
    assert scan.file_sha(path) == POINTDA
    with ZipFile(path) as z:
        cfg = json.loads(z.read('config.json'))
        m = json.loads(checked(z.read('raw/test_manifest.json'), cfg['test_sha256']))
        packed = checked(z.read('raw/inputs.npz'), m['inputs_sha256'])
        with np.load(io.BytesIO(packed), allow_pickle=False) as a:
            xyz, mask, ind = [a[k] for k in ('xyz', 'mask', 'indices')]
        rows = m['rows']
        n = len(rows)
        labels = np.array([row['label'] for row in rows])
        assert xyz.shape == (n, 1024, 3) and n == 1769
        for i, row in enumerate(rows):
            assert row['id'] == i and input_hash(xyz[i], mask[i], ind[i]) == row['input_sha256']
        # The network sees all 1024 points, including conditional repetition. Remove translation
        # only in the size statistic, so that a faraway object is not called a large object.
        arr = xyz.astype(np.float64)
        size = np.sqrt(((arr - arr.mean(1, keepdims=True))**2).mean(axis=(1, 2)))
        centroids = np.linalg.norm(arr.mean(1), axis=1)
        scores = {}
        seen = {}
        for name in z.namelist():
            if not name.startswith('raw/unit_'):
                continue
            ref = json.loads(z.read(name))
            unit = ref['unit']
            key = (unit['direction'], unit['stage'])
            ids = np.array(unit['ids'])
            with np.load(io.BytesIO(checked(z.read('raw/' + ref['payload']), ref['sha256'])), allow_pickle=False) as b:
                assert np.array_equal(b['labels'], labels[ids]) and np.array_equal(b['ids'], ids)
                assert b['input_sha256'].tolist() == [rows[i]['input_sha256'] for i in ids]
                logits = b['logits'].astype(np.float64)
            if unit['stage'] == 'baseline':
                prob = np.exp(logits-logits.max(-1, keepdims=True))
                preds = (prob / prob.sum(-1, keepdims=True)).mean(1).argmax(-1)
            else:
                preds = logits.argmax(-1)
            if key not in scores:
                scores[key], seen[key] = np.zeros(n, dtype=int), np.zeros(n, dtype=bool)
            assert not seen[key][ids].any()
            scores[key][ids] = preds
            seen[key][ids] = True
        assert all(v.all() for v in seen.values())
        directions = sorted(set(k[0] for k in scores))
        quartiles = np.zeros(n, dtype=int)
        for label in np.unique(labels):
            ids = np.flatnonzero(labels == label)
            for index, group in enumerate(np.array_split(ids[np.argsort(size[ids], kind='stable')], 4)):
                quartiles[group] = index
        direction_results = {}
        for d in directions:
            name = 'diffusion_model_transformer_' + d + '.npy'
            weight_path = weights / name
            assert scan.file_sha(weight_path) == m['source']['files'][name]['sha256']
            gamma = torch.load(weight_path, map_location='cpu', mmap=True, weights_only=True)['gamma.gamma']
            # sigma(gamma) / alpha(gamma) = exp(gamma / 2), direct-to-input noise amplitude.
            amplitude = float(np.exp(float(gamma[cfg['protocol']['start']]) / 2))
            source, pm = scores[d, 'source'], scores[d, 'baseline']
            def count(group):
                return dict(n=int(group.sum()), source_correct=int((source[group]==labels[group]).sum()),
                            pm_correct=int((pm[group]==labels[group]).sum()), pm_plant=int((pm[group]==7).sum()),
                            source_plant=int((source[group]==7).sum()))
            direction_results[d] = dict(t80_sigma_over_alpha=amplitude, t80_noise_over_centered_size=quantiles(amplitude/size),
                noise_std_exceeds_shape_std=int((amplitude > size).sum()), by_within_class_size_quartile=[
                    count(quartiles==i) for i in range(4)], padded=count(mask.sum(1)<1024), full=count(mask.sum(1)==1024))
        return dict(archive=POINTDA, sha_of_inputs=m['inputs_sha256'], centered_coordinate_rms=quantiles(size),
                    centroid_distance=quantiles(centroids), directions=direction_results)


def scanobject(path, inputs):
    assert scan.file_sha(path)==T50
    table = {}
    groups = {}
    with ZipFile(path) as z, ZipFile(inputs) as source:
        manifest = json.loads(checked(source.read('manifest.json'), SCAN_INPUTS))
        labels = scan.labels_from(z.read('label.npy'))
        baseline = np.frombuffer(checked(z.read(scan.CF_PRED), scan.CF_PRED_SHA), dtype=np.uint8)
        cf = baseline.reshape(len(scan.HEADS), len(scan.CORRUPTIONS), scan.N)
        for ci, condition in enumerate(scan.CORRUPTIONS):
            name = f'datasets/scanobjectnn_c/data_{condition}_5.npy'
            x = np.load(io.BytesIO(checked(source.read(name), manifest['files'][name]['sha256'])))
            assert x.shape[0] == scan.N and x.shape[-1] == 3
            count = x.shape[1]
            scans_duplicates = condition in ('lidar', 'occlusion', 'density_inc')
            group = ('mask_branch' if scans_duplicates else
                     'fixed_1024_no_mask_branch' if count==1024 else 'other_N_no_mask_branch')
            measures = groups.setdefault(group, {'conditions': [], 'heads': {}})
            measures['conditions'].append(condition)
            row = table[condition] = dict(input_points=count, duplicate_mask_branch=scans_duplicates,
                                          loader_fps_or_padding=False, heads={})
            # The loader only runs FPS above 2048 valid points and padding when subsample < 2048.
            assert count <= 2048
            for hi, head in enumerate(scan.HEADS):
                pm = np.empty(scan.N, dtype=int)
                for ids in scan.blocks(scan.BLOCK):
                    key = f'store/{head}_{condition}_{ids[0]:04d}.npz'
                    raw, _ = scan.checked_object(z.read, key)
                    with np.load(io.BytesIO(raw), allow_pickle=False) as b:
                        scan.check_ids(b, ids, labels, key)
                        logits = scan.checked_logits(b, 'logits', len(ids), key)
                        pm[ids] = scan.probabilities_and_terminal(logits)[0]
                a, b = cf[hi,ci] == labels, pm == labels
                observed = dict(n=scan.N, cf_correct=int(a.sum()), pm_correct=int(b.sum()),
                                cf_only=int((a & ~b).sum()), pm_only=int((~a & b).sum()))
                row['heads'][head] = observed
                h = measures['heads'].setdefault(head, {k:0 for k in observed})
                for k,v in observed.items():
                    h[k] += v
    for v in groups.values():
        v['total'] = {k:sum(h[k] for h in v['heads'].values()) for k in ('n','cf_correct','pm_correct','cf_only','pm_only')}
    return dict(archive=T50, input_manifest=SCAN_INPUTS, groups=groups, by_condition=table)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('pointda', 'weights', 't50', 'scan_inputs'):
        p.add_argument('--'+arg.replace('_','-'), required=True, type=Path)
    args = p.parse_args()
    rows = dict(pointda=pointda(args.pointda,args.weights), scanobject=scanobject(args.t50,args.scan_inputs))
    print(json.dumps(rows, indent=2))
