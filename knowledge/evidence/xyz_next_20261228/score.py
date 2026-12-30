"""Offline 3A. Predictions are read only after verifying the signed geometry decisions."""
import csv
import json

import numpy as np

from knowledge.evidence.xyz_l4_20261228.audit import score
from .audit import KINDS, OLD, PILOT, PREP, ROOT, RUNS, STRIDE, csv_text, panel, save, sha

RID = RUNS['cross']
GROUPS = {kind: [i] for i, kind in enumerate(KINDS)}
GROUPS['all15'] = list(range(1,16))
GROUPS['no_rotation'] = [i for i in GROUPS['all15'] if KINDS[i] != 'rotation']
GROUPS['no_background'] = [i for i in GROUPS['all15'] if KINDS[i] != 'background']


def decisions() -> tuple:
    config = json.loads((ROOT/'frozen.json').read_bytes())
    path = ROOT/'decisions.csv'
    assert config['run'] == RID and config['decision_sha256'] == sha(path)
    assert config['script_sha256'] == sha(ROOT/'freeze.py')
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == config['rows'] == 3840
    assert sum(r['amplitude'] == '0.5' for r in rows) == config['half']
    for r in rows:
        use_half = bool(r['H']) and float(r['H']) > config['threshold']
        assert float(r['amplitude']) == (.5 if use_half else 0.)
    return config, rows


def read_hits(ds: str, rows: list) -> tuple:
    hashes = json.loads((OLD/(RID+'.json')).read_bytes())['domains'][ds]['hashes']
    zero, half, choose = [], [], []
    with panel(ds) as data:
        ids, labels = data['ids'], data['labels']
        for j, kind in enumerate(KINDS):
            matched = [r for r in rows if r['dataset'] == ds and r['condition'] == kind]
            path = PREP/RID/ds/(kind+'.npz')
            assert sha(path) == hashes[kind]
            with np.load(path, allow_pickle=False) as b:
                assert str(b['dataset']) == ds and str(b['condition']) == kind
                for field, expected in [('ids', ids), ('labels', labels), ('keys', ids+j*STRIDE[ds])]:
                    np.testing.assert_array_equal(b[field], expected)
                for name, expected in [('id', ids), ('key', b['keys']), ('kept', data[kind].shape[1]-b['removed'])]:
                    np.testing.assert_array_equal([int(r[name]) for r in matched], expected)
                choose.append([r['amplitude'] == '0.5' for r in matched])
                zero.append(score(b, 'xyz_filtered').argmax(-1) == labels)
                half.append(score(b, 'half_pose').argmax(-1) == labels)
    return ids, np.stack(zero, 1), np.stack(half, 1), np.stack(choose, 1)


def shuffles(policy: np.ndarray, seed: int, n: int) -> tuple:
    """Return per-condition hit assignment masks. Profiles move intact, rows move individually."""
    rng = np.random.default_rng(seed)
    profiles = rng.permuted(np.broadcast_to(np.arange(len(policy)), (n, len(policy))), axis=1)
    inputs = rng.permuted(np.broadcast_to(policy.ravel(), (n, policy.size)), axis=1)
    return policy[profiles], inputs.reshape(n, *policy.shape)


def select(zero: np.ndarray, half: np.ndarray, choice: np.ndarray) -> np.ndarray:
    return np.where(choice, half, zero)


def evaluate() -> None:
    assert __debug__
    cfg, rows = decisions()
    seed, n = cfg['seed'], cfg['repetitions']
    inputs = {ds: read_hits(ds, rows) for ds in PILOT}
    with (OLD/(RID+'_pairs.csv')).open() as f:
        old = {(r['dataset'],r['panel'],r['group']):r for r in csv.DictReader(f)
               if r['method']=='half_pose' and r['control']=='xyz_filtered'}
    fixed, random, bound = [], [], []
    for part in ('pilot','remainder','development'):
        panels = {}
        for ds, (ids, *arrays) in inputs.items():
            pilot = np.isin(ids, PILOT[ds])
            which = {'pilot':pilot,'remainder':~pilot,'development':slice(None)}[part]
            panels[ds] = [a[which] for a in arrays]
        pooled = np.concatenate([a[2] for a in panels.values()])
        _, global_rows = shuffles(pooled, seed, n)
        offset = 0
        for ds, (zero, half, choose) in panels.items():
            count = len(zero)
            hit = select(zero, half, choose)
            for control, path in [(False,zero),(True,half)]:
                np.testing.assert_array_equal(select(zero, half, np.full_like(choose, control)), path)
            bootstrap = np.random.default_rng(seed).multinomial(count, np.full(count,1/count), size=n)/count
            profiles, local_rows = shuffles(choose, seed, n)
            strategies = [('profile', profiles, choose.mean(0)),
                          ('domain_rows', local_rows, np.full(16,choose.mean())),
                          ('all_rows', global_rows[:,offset:offset+count], np.full(16,pooled.mean()))]
            offset += count
            for group, cols in GROUPS.items():
                z, h, a = (v[:,cols] for v in (zero,half,hit))
                first = old[ds,part,group]
                assert (h.sum(),z.sum(),(h & ~z).sum(),(z & ~h).sum()) == tuple(
                    int(first[k]) for k in ('hits','baseline_hits','gain','loss'))
                base = dict(dataset=ds, panel=part, group=group, objects=count, n=a.size,
                            half_selections=choose[:,cols].sum(), correct=a.sum(), pct=100*a.mean())
                for name, control in [('zero',z),('half',h)]:
                    delta = a.astype(int) - control
                    lo, hi = np.percentile(bootstrap @ (100*delta.mean(1)), [2.5,97.5])
                    fixed.append(dict(**base, control=name, control_correct=control.sum(), gain=(delta>0).sum(),
                                      loss=(delta<0).sum(), diff_pp=100*delta.mean(), lo=lo, hi=hi))
                for name, draws, prob in strategies:
                    expected = z + (h.astype(int)-z)*prob[cols]
                    lo, hi = np.percentile(bootstrap @ (100*(a-expected).mean(1)), [2.5,97.5])
                    simulated = select(z, h, draws[:,:,cols]).mean((1,2))*100
                    q025, q975 = np.percentile(simulated, [2.5,97.5])
                    random.append(dict(**base, shuffle=name, expected_pct=100*expected.mean(),
                                       diff_pp=100*(a-expected).mean(), lo=lo, hi=hi,
                                       permutation_pct=simulated.mean(), p025=q025, p975=q975))
                if group == 'all15':
                    bound.append(dict(dataset=ds,panel=part,n=z.size,zero=z.sum(),half=h.sum(),
                                      recovered=(h & ~z).sum(),lost=(z & ~h).sum(),oracle=(z | h).sum()))
                    print(ds, part, base['half_selections'], a.sum(), z.sum(), h.sum(),
                          [round(r['expected_pct'],3) for r in random[-3:]])
    save('paired.csv', csv_text(fixed))
    save('shuffle.csv', csv_text(random))
    save('oracle.csv', csv_text(bound))


if __name__ == '__main__':
    evaluate()
