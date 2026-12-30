"""Verify the pilot against the training manifests. Only pair previous scores on the matched L4."""
import csv
import json
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.verify import verify as verify_old
from .report import ARMS, CONTROLS, KINDS, tables, validate

OLD = {'20261226T095535Z_xyz_joint': '1760c3d3a046ee9be22a41199304661d41c2a4baa4c2c0ee86a85423025ead52',
       '20261226T104509Z_xyz_half': 'd428ce4669534e7454062f2e56387d56c6c2f92b62c0943d9e505f6376a3c945'}
REFERENCE = 'ab0d17bd02913c165973b51db9a96570fdfe2a96971e7de154e404b83f93aba3'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def score_check(out, stats):
    for name, text in stats.items():
        actual = list(csv.DictReader((out/name).read_text().splitlines()))
        rows = list(csv.DictReader(text.splitlines()))
        assert len(actual) == len(rows)
        for a, b in zip(actual, rows):
            assert a.keys() == b.keys()
            for key in a:
                if a[key] != b[key]:
                    assert abs(float(a[key])-float(b[key])) < 1e-8


def join_controls(old, ds, parts, cfg, env):
    controls = []
    assert env['gpu'] == 'NVIDIA L4' and env['cuda'] == '12.1'
    for rid, checksum in OLD.items():
        assert digest(old/(rid+'_complete.zip')) == checksum
        verify_old(old/rid, old/'unpacked', ds)
        d = old/rid/ds
        base, info = read(d/'config.json'), read(d/'environment.txt')
        for field in ('policy', 'inputs', 'states', 'prior', 'geometry_batch', 'batch', 'draw', 'seed',
                      'stride', 'ids', 'device', 'kinds', 'severity', 'guidance', 'readout'):
            assert base[field] == cfg[field], field
        for field in ('gpu', 'torch', 'numpy', 'backend', 'cuda'):
            assert info[field] == env[field], field
        controls.append(d)
    for k, b in parts.items():
        with np.load(controls[0]/(k+'.npz')) as a, np.load(controls[1]/(k+'.npz')) as h:
            for field in ('keys', 'labels', 'ids', 'condition', 'dataset'):
                assert np.array_equal(b[field], a[field]) and np.array_equal(b[field], h[field])
            np.testing.assert_array_equal(a['logits'][:, 0], h['logits'][:, 0])
            assert a['methods'][4] == 'D' and h['methods'][1] == 'G' and a['methods'][1] == 'A'
            b['logits'] = np.concatenate([b['logits'], a['logits'][:, 4:5], h['logits'][:, 1:2],
                                          a['logits'][:, 1:2], a['logits'][:, :1]], axis=1)
            b['methods'] = ARMS+CONTROLS+('source',)


def inspect(root, old, ds, partial=False):
    out = root/ds
    cfg, env = read(out/'config.json'), read(out/'environment.txt')
    assert cfg['dataset'] == ds and cfg['run_id'] == root.name and cfg['stage'] == 'pilot'
    assert cfg['device'] == env['device'] and ' '.join(env['argv']) in (out/'command.txt').read_text()
    assert cfg['source'] == digest(root/'source.zip') and cfg['reference'] == REFERENCE
    with ZipFile(root/'source.zip') as z:
        assert z.testzip() is None
        reference = z.read('knowledge/evidence/xyz_pairs_20261227/reference.json')
        assert sha256(reference).hexdigest() == REFERENCE
    ref = json.loads(reference)
    assert cfg['prior'] == ref['prior'] and cfg['inputs'] == ref['inputs']
    np.testing.assert_allclose(cfg['ratio'], ref['ratio'], rtol=1e-6)
    assert cfg['policy'] == dict(steps=8, start=80, tau=.1, retained=.95, probe_indices=[20, 10, 0])
    assert cfg['readout'] == 't0' and cfg['guidance'] == 'gradient .1 / 1.2' and cfg['severity'] == 5
    assert cfg['kinds'] == list(KINDS) and cfg['geometry_batch'] == 1 and cfg['seed'] == 20261226
    split = read(Path(__file__).resolve().parents[1]/'xyz_joint_20261226'/(ds+'_split.json'))
    path = old/'unpacked'/(ds+'_dev.zip')
    assert digest(path) == ref[ds]['panel'] and cfg['stride'] == split['source_size']
    assert not set(ref[ds]['ids']).intersection(split['development']+split['reserved'])
    cpu = env['device'] == 'cpu'
    if not cpu:
        assert env['device'] == 'cuda' and env['gpu'] in ('NVIDIA L4', 'Tesla T4') and env['cuda'] == '12.1'
        assert any(row['ok'] and row['batch'] == cfg['batch'] for row in env['head_calibration'])
    archived = not cpu and env['gpu'] == 'NVIDIA L4'
    arms = ARMS if archived else ARMS+CONTROLS
    assert tuple(cfg['methods']) == arms
    take = np.arange(120)
    if cpu:
        take = np.sort(np.random.default_rng([20261227, cfg['stride']]).choice(take, 3, replace=False))
    with np.load(path) as panel:
        assert panel['ids'].tolist() == split['development']
        ids, y = panel['ids'][take], panel['labels'][take]
    assert cfg['ids'] == ids.tolist()
    log = (root/'stdout.log').read_text().splitlines()
    parts = {}
    for k in KINDS:
        path = out/(k+'.npz')
        marker = ' BLOCK_READY '+ds+' '+k+' '
        ready = [line.split()[-1] for line in log if marker in line]
        if partial and not ready:
            continue
        assert ready == [digest(path)]
        with np.load(path, allow_pickle=False) as data:
            b = dict(data)
        validate(b, ids, y, ds, k, arms)
        assert b['elapsed'] > 0 and (b['peak_mib'] == -1 if cpu else b['peak_mib'] > 0)
        parts[k] = b
    if not partial:
        assert {p.stem for p in out.glob('*.npz')} == set(KINDS)
        assert log[-1].endswith(' WORKER_COMPLETE '+root.name)
        assert (out/'notes.md').stat().st_size and any(s.endswith(' DOMAIN_READY '+ds) for s in log)
        assert (int((root/'exit.txt').read_text()) if cpu else read(root/'exit.json')['code']) == 0
        score_check(out, tables(root.name, ds, parts))
        if archived:
            join_controls(old, ds, parts, cfg, env)
    print(ds, len(parts), 'verified blocks', len(ids)*len(parts)*len(arms), 'new decisions',
          sum(int(b['calls'].sum()) for b in parts.values()), 'denoiser calls')
    return parts


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable validation')
    root, old = map(Path, sys.argv[1:3])
    partial = sys.argv[3] == '--partial'
    for ds in ('modelnet', 'scan'):
        parts = inspect(root, old, ds, partial)
        if not partial:
            for name, text in tables(root.name, ds, parts).items():
                target = Path(sys.argv[3])/(ds+'_'+name)
                if target.exists():
                    assert target.read_text() == text
                else:
                    with target.open('x') as f:
                        f.write(text)
