"""Recheck the selection, scored trajectories and same-budget CSVs on a fresh download."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226.inference import INPUT, STATES, source
from knowledge.evidence.xyz_joint_classify_20261226.worker import inputs
from knowledge.evidence.xyz_pairs_20261227.verify import digest, read, score_check
from .direction import GRIDS, METHODS
from .report import KINDS, selection, tables, validate

HERE = Path(__file__).resolve().parent
PACKAGE = 'ffce8083858bd3102442b2e5a54e6803baa01447dee37d4c4059658d10d0a830'


def inspect(root, old, ds, partial=False):
    out = root/ds
    cfg, env = read(out/'config.json'), read(out/'environment.txt')
    assert cfg['dataset'] == ds and cfg['run_id'] == root.name and cfg['stage'] == 'pilot'
    assert cfg['device'] == env['device'] == 'cuda' and env['gpu'] == 'Tesla T4' and env['cuda'] == '12.1'
    assert cfg['source'] == digest(root/'source.zip') == PACKAGE
    with ZipFile(root/'source.zip') as f:
        assert f.testzip() is None
        assert f.read('knowledge/evidence/xyz_direction_20261227/ids.json') == (HERE/'ids.json').read_bytes()
    assert cfg['seed'] == 20261226 and cfg['bootstrap_seed'] == cfg['selection_seed'] == 20261227
    assert cfg['states'] == STATES and cfg['prior'] == source.AUTHOR_STATES['prior'] and cfg['inputs'] == INPUT
    assert cfg['grids'] == {str(k):v for k,v in GRIDS.items()} and cfg['inversion'] == [0,40,80]
    assert cfg['reference'] == 'fixed input' and cfg['weight'] == .5 and cfg['retained'] == .95
    assert cfg['readout'] == 't0' and cfg['guidance'] == 'gradient .1 / 1.2' and cfg['severity'] == 5
    assert cfg['geometry_batch'] == cfg['batch'] == 1 and env['head_calibration'][0]['ok']
    assert cfg['kinds'] == list(KINDS) and cfg['methods'] == list(METHODS)
    assert ' '.join(env['argv']) in (out/'command.txt').read_text()
    panel, _, stride = inputs(old/'unpacked', ds, False)
    with panel:
        take = selection(panel['labels'],stride)
        ids, labels = panel['ids'][take], panel['labels'][take]
    assert cfg['ids'] == ids.tolist() == read(HERE/'ids.json')[ds] and cfg['stride'] == stride
    log = (root/'stdout.log').read_text().splitlines()
    parts = {}
    for k in KINDS:
        path = out/(k+'.npz')
        token = ' BLOCK_READY '+ds+' '+k+' '
        stamps = [r.split()[-1] for r in log if token in r]
        if partial and not stamps:
            continue
        assert stamps == [digest(path)]
        with np.load(path, allow_pickle=False) as f:
            b = parts[k] = dict(f)
        validate(b, ds, k, ids, labels)
    if not partial:
        assert {f.stem for f in out.glob('*.npz')} == set(KINDS)
        assert read(root/'exit.json')['code'] == 0 and log[-1].endswith(' WORKER_COMPLETE '+root.name)
        assert any(s.endswith(' DOMAIN_READY '+ds) for s in log)
        assert (out/'notes.md').stat().st_size and (out/'stdout.log').read_bytes() == (root/'stdout.log').read_bytes()
        assert cfg['cutoff'] == read(root/'plan.json')['cutoff']
        assert env['boot'] == read(root/'plan.json')['boot']
        score_check(out, tables(root.name,ds,parts))
    print(ds,len(parts),'blocks',len(parts)*len(ids)*len(METHODS),'decisions',
          sum(int(b['calls'].sum()) for b in parts.values()),'calls')
    return parts


def verify(root, old, dest):
    plan = read(root/'plan.json')
    assert plan['study'] == HERE.name and plan['inputs'] == INPUT and plan['source'] == PACKAGE
    assert digest(root/'setup.json') == plan['setup'] and read(root/'setup.json')['status']=='passed'
    assert plan['rid'] == root.name and read(root/'remote.json')['patch'] == digest(root/'remote.patch')
    assert plan['datasets'] == ['modelnet','scan']
    for ds in plan['datasets']:
        parts = inspect(root, old, ds)
        for k,content in tables(root.name, ds, parts).items():
            path = dest/(ds+'_'+k)
            if path.exists():
                assert path.read_text() == content
            else:
                with path.open('x') as f:
                    f.write(content)
        z = np.stack([b['logits'] for b in parts.values()])
        hit = z.argmax(-1) == parts['original']['labels'][None,:,None]
        with (dest/(ds+'_paired.csv')).open() as f:
            for row in csv.DictReader(f):
                if row['group'] != 'all15':
                    continue
                i, j = [METHODS.index(row[k]) for k in ('method','control')]
                assert row['method'][-1] == row['control'][-1]
                a,b = hit[1:,:,i],hit[1:,:,j]
                gain, loss = (a & ~b).sum(), (~a & b).sum()
                assert (gain,loss) == (int(row['gain']),int(row['loss']))
                assert abs((gain-loss)*100/a.size-float(row['diff_pp'])) < 1e-8
        print(ds,'same state in exact arithmetic, top-1 disagreements',
              int((z[:,:,0].argmax(-1)!=z[:,:,3].argmax(-1)).sum()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for name in ('root','old','dest'):
        ap.add_argument(name,type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError('Enable validation')
    verify(args.root, args.old, args.dest)
