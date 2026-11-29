from collections import Counter
from fractions import Fraction
from functools import reduce
from hashlib import sha256
from itertools import product
import json
import math

from scripts.prepare_surface_grid import ROOT


def test_joint_preserves_registered_v1_and_adds_the_full_controlled_grid():
    from scripts.prepare_surface_grid_joint import make_joint_manifest
    from scripts.surface_grid_geometry import GridConfig, native_probes
    from cloudfixer_diffusion import grid

    v1_bytes = (ROOT / 'cfgs/surface_grid_20261129.json').read_bytes()
    v1 = json.loads(v1_bytes)
    joint = make_joint_manifest()
    assert sha256(v1_bytes).hexdigest() == joint['parent_manifest_sha256'] == (
        '8e20cf691eccc21f0189ae1c183cab27575d564ad6aedcf32940a89a25c8a230')
    for key in v1.keys() - {'candidates', 'readouts'}:
        assert joint[key] == v1[key]
    assert joint['candidates'][:32] == v1['candidates']
    assert len(joint['candidates']) == len({c['id'] for c in joint['candidates']}) == 54
    configs = [c['config'] for c in joint['candidates']]
    assert len({tuple(sorted(c.items())) for c in configs}) == len(configs)
    varying = ('tau', 'retained', 'pose_index')
    fixed = {k:v for k,v in configs[0].items() if k not in varying}
    controlled = [tuple(c[k] for k in varying) for c in configs if all(c[k] == v for k,v in fixed.items())]
    assert len(controlled) == 27
    assert set(controlled) == set(product((.05,.1,.2), (.9,.95,.98), (40,50,60)))
    for c in configs:
        native = grid(steps=c['steps'], start=c['start'])
        assert c['pose_index'] in native[:-1]
        assert native_probes(GridConfig(**c)) == tuple(native[-5:])
    raw = (json.dumps(joint, indent=2, allow_nan=False) + '\n').encode()
    assert raw == (ROOT / 'cfgs/surface_grid_joint_20261129.json').read_bytes()


def test_pm_grid_covers_the_simplex_windows_temperatures_and_tie_order_exactly_once():
    from scripts.prepare_surface_grid_joint import make_joint_manifest

    joint = make_joint_manifest()
    names, policies = joint['readouts'], joint['pm_policies']
    assert names == list(policies)
    assert names[:5] == ['late3', 'late2', 'late4', 'late3_terminal2', 'late5']
    assert [policies[n]['weights'] for n in names[:5]] == [[1,1,1], [1,1], [1,1,1,1], [1,1,2], [1,1,1,1,1]]
    temps = [policies[n]['temperature'] for n in names]
    assert temps == [1.] * 70 + [.75] * 67 + [1.5] * 67
    assert len(names) == 204 and len(names) * len(joint['candidates']) == 11016

    def specification(weights, temperature):
        # Pad every suffix to the same five native positions, preserving which probe a zero precedes.
        full = [0] * (5-len(weights)) + list(weights)
        return tuple(Fraction(w, sum(full)) for w in full), temperature if sum(w > 0 for w in full) > 1 else 1.

    combinations = [(a,b,10-a-b) for a in range(11) for b in range(11-a)]
    weights = combinations + [[1,1,1], [1,1], [1,1,1,1], [1,1,2], [1,1,1,1,1]]
    expected = {specification(w,t) for w in weights for t in (.75,1.,1.5)}
    actual = []
    for rule in policies.values():
        w, t = rule['weights'], rule['temperature']
        assert 1 <= len(w) <= 5 and w[0] > 0 and all(type(x) is int and x >= 0 for x in w)
        assert reduce(math.gcd, w, 0) == 1
        actual.append(specification(w,t))
    assert Counter(actual) == Counter({key:1 for key in expected})
