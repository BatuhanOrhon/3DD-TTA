"""Emit the registered joint geometry and probability-mean grid as JSON."""
from functools import reduce
from hashlib import sha256
from itertools import dropwhile, product
import json
from math import gcd

from scripts.analyze_surface_grid_weights import weight_grid
from scripts.prepare_surface_grid import ROOT, make_manifest


def pm_policies():
    # Keys are primitive integer ratios on the suffix of the five native probes.
    windows = {(1, 1, 1): 'late3', (1, 1): 'late2', (1, 1, 1, 1): 'late4',
               (1, 1, 2): 'late3_terminal2', (1, 1, 1, 1, 1): 'late5'}
    for weights in weight_grid():
        suffix = tuple(dropwhile(lambda w: w == 0, weights))
        divisor = reduce(gcd, suffix, 0)
        ratio = tuple(w // divisor for w in suffix)
        windows.setdefault(ratio, 'late3_w' + '_'.join(map(str, weights)))

    policies = {}
    for temperature, tag in ((1.0, ''), (0.75, '_T0p75'), (1.5, '_T1p5')):
        for weights, name in windows.items():
            if temperature != 1.0 and sum(w > 0 for w in weights) == 1:
                continue
            policies[name + tag] = dict(temperature=temperature, weights=list(weights))
    return policies


def make_joint_manifest():
    grid = make_manifest()
    v1 = (ROOT / 'cfgs/surface_grid_20261129.json').read_bytes()
    digest = sha256(v1).hexdigest()
    if digest != '8e20cf691eccc21f0189ae1c183cab27575d564ad6aedcf32940a89a25c8a230' or grid != json.loads(v1):
        raise ValueError('Registered v1 manifest differs from its published bytes or generator')
    grid['parent_manifest_sha256'] = digest
    baseline = grid['candidates'][0]['config']
    configs = [row['config'] for row in grid['candidates']]
    for tau, retained, pose in product((0.05, 0.1, 0.2), (0.90, 0.95, 0.98), (40, 50, 60)):
        config = dict(baseline, tau=tau, retained=retained, pose_index=pose)
        if config not in configs:
            name = f'joint_tau{tau:.2f}_ret{retained:.2f}_t{pose}'.replace('.', 'p')
            grid['candidates'].append(dict(id=name, config=config))
            configs.append(config)
    grid['pm_policies'] = pm_policies()
    grid['readouts'] = list(grid['pm_policies'])
    return grid


if __name__ == '__main__':
    print(json.dumps(make_joint_manifest(), indent=2, allow_nan=False))
