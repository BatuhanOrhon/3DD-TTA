"""Recount the L4 panels, retaining signs, seeds and corruptions together by object."""
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.axis_gate_replay import prefer_wide, verified_choices
from scripts.publication_protocol import SEEDS, degrees
from cloudfixer_store import sha


def pairs(rows, methods, draws):
    scores = {m: np.stack([d[m] for d in rows]) for m in methods}
    result = {}
    for m in methods:
        diff = scores[m].astype(int) - scores['D']
        effect = diff.mean(0) * 100
        lo, hi = np.quantile(effect[draws].mean(1), [.025, .975])
        result[m] = [int(scores[m].sum()), int((diff > 0).sum()), int((diff < 0).sum()),
                     *[round(v, 4) for v in (effect.mean(), lo, hi)]]
    return result


def compare(archives):
    plan = json.loads((HERE/'plan.json').read_bytes())
    draws = np.random.default_rng(20261215).integers(64, size=(10000, 64))
    seen, panels = {}, {}
    if not __debug__ or not archives:
        raise ValueError('Provide the verified panel archives with Python assertions enabled')
    for path in sorted(archives, key=lambda p: (p.parent.name, p.name)):
        cfg, data, inputs = verified_choices(path)
        head, panel = cfg.get('head', 'pose'), cfg['panel']
        ref = json.loads((HERE/'archive_index.json').read_bytes())[cfg['run_id']]
        assert ref['sha256'] == sha(path.read_bytes()) and ref['source'] == cfg['source_sha256']
        assert head == ref['head'] and ref['blocks'] * cfg['block'] == len(inputs) * len(cfg['ids'])
        assert plan['ids'] == cfg['ids'] and cfg['confirmation']
        assert cfg['dataset'].items() <= plan['input_digests'].items()
        for key, row in inputs.items():
            for a, b in zip(row, seen.setdefault(key, row)):
                np.testing.assert_array_equal(a, b)
        conditions = cfg['conditions']
        if panel == 'signed':
            groups = {name[:-4]: [name, name[:-4]+'_neg'] for name in conditions[::2]}
        elif panel == 'timing':
            groups = {'timing3': conditions}
        else:
            groups = {'all15': conditions[1:], 'rotation': ['rotation_5'],
                      'other14': [c for c in conditions[1:] if c != 'rotation_5']}
        methods = ['D', 'axis', 'move60', 'gate60', 'F', 'A', 'B', 'CF', 'terminal3',
                   *[m for m in ('short','cf9','cf10') if m in cfg['cf']]]
        report = {}
        for name, conds in groups.items():
            rows = [data[c, seed] for c in conds for seed in SEEDS]
            report[name] = dict(n=len(rows)*64, vs_D=pairs(rows, methods, draws))
        timings, geometry = {}, {}
        with ZipFile(path) as z:
            for c in conditions:
                ms, peak = [], []
                if panel == 'signed':
                    group = c.rsplit('_', 1)[0]
                    stats = geometry.setdefault(group, {m: [] for m in ('D','gate60','move60','axis')})
                for seed in SEEDS:
                    for i in range(0, 64, cfg['block']):
                        with np.load(io.BytesIO(z.read(f'{c}_s{seed}_b{i:03d}.npz')), allow_pickle=False) as block:
                            ms.append(block['ms'])
                            peak.append(block['peak_mib'])
                            if panel == 'signed':
                                poses, distances = block['pose'], block['residual_nn']
                                angles = degrees(block['transform'][:,None] @ poses)
                                wide = cfg['arms'].index('move60')
                                default = cfg['arms'].index('D')
                                pick = np.where(prefer_wide(poses[:,wide]), wide, default)
                                for method in stats:
                                    arm = pick if method == 'axis' else cfg['arms'].index(method)
                                    idx = (np.arange(len(poses)), arm)
                                    stats[method].extend(zip(angles[idx], distances[idx]))
                values = np.vstack([np.percentile(np.concatenate(ms), [50, 95], axis=0),
                                    np.concatenate(peak).max(0)])
                timings[c] = dict(zip(cfg['timings'], values.T.round(2).tolist()))
        for group, stats in geometry.items():
            assert all(len(pairs) == report[group]['n'] for pairs in stats.values())
            report[group]['mean_deg_and_relative_nn'] = {
                m: np.mean(pairs, axis=0, dtype=float).round(6).tolist() for m, pairs in stats.items()}
        assert cfg['run_id'] not in panels
        panels[cfg['run_id']] = dict(sha256=ref['sha256'], groups=report, timings=timings)
    return dict(vs_D_fields=['correct', 'fixes', 'breaks', 'difference_pp', 'lo95', 'hi95'],
                timing_fields=['median_ms', 'p95_ms', 'peak_MiB'], panels=panels)


if __name__ == '__main__':
    result = compare(list(map(Path, sys.argv[1:])))
    print(json.dumps(result, indent=2, allow_nan=False))
