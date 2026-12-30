"""Verify development inputs and L4 metadata without loading any logits."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.xyz_l4_20261228.audit import BASE, ROOT as OLD, digest
from knowledge.evidence.xyz_l4_20261228.ledger import ledger
from knowledge.evidence.xyz_l4_20261228.tables import KINDS, csv_text
from knowledge.evidence.xyz_l4_20261228.verify import CHECK, MODES, PREP, sha
from knowledge.evidence.xyz_repair_20261226.rules import RULE, spatial

ROOT = Path(__file__).resolve().parent
RUNS = dict(parity='20261228T064735Z_xyz_parity5', full='20261228T065208Z_xyz_full5',
            shape='20261228T093714Z_xyz_shape5', cross='20261228T105251Z_xyz_cross5')
PILOT = json.loads((OLD.parent/'xyz_direction_20261227/ids.json').read_bytes())
STRIDE = dict(modelnet=9840, scan=2309, shapenet=100000)


def save(name: str, body: str) -> None:
    path = ROOT / name
    if path.exists():
        if path.read_bytes() != body.encode():
            raise ValueError(f'Evidence differs at {path}')
    else:
        with path.open('x') as f:
            f.write(body)


def panel(ds: str) -> np.lib.npyio.NpzFile:
    if ds == 'shapenet':
        spec = json.loads((OLD/(RUNS['shape']+'.json')).read_bytes())['extra'][ds]
        path, expected = PREP/spec['name'], spec['sha']
    else:
        spec = json.loads((OLD.parent/'xyz_joint_20261226'/(ds+'_receipt.json')).read_bytes())
        path, expected = BASE/'unpacked'/(ds+'_dev.zip'), spec['archive_sha256']
    if sha(path) != expected:
        raise ValueError(f'Changed input {path}')
    return np.load(path, allow_pickle=False)


def parity_ids(ids: np.ndarray, changed: np.ndarray, kind: str) -> list:
    selected = []
    for flag in (False, True):
        group = ids[changed == flag]
        if len(group) and (flag or kind in ('original', 'rotation', 'background', 'upsampling')):
            selected.extend(np.unique(group[[0, -1]]).tolist())
    return sorted(selected)


def audit() -> None:
    assert __debug__
    runs = ledger()
    assert len(runs) == 12 and sum(r['blocks'] for r in runs) == 291
    assert csv_text(runs) == (OLD/'runs.csv').read_text()
    seen = []
    for ds, stride in STRIDE.items():
        with panel(ds) as data:
            ids, labels = data['ids'], data['labels']
            assert len(np.unique(ids)) == len(ids) == (32 if ds == 'shapenet' else 120)
            assert tuple(data.files[2:]) == KINDS and labels.shape == ids.shape
            if ds in PILOT:
                assert PILOT[ds] == CHECK[ds]['half_missing'] and np.isin(PILOT[ds], ids).all()
            modes = ('shape',) if ds == 'shapenet' else ('full', 'cross', 'parity')
            removed = {}
            for j, kind in enumerate(KINDS):
                raw = data[kind]
                keep = np.stack([spatial(x)[0] for x in raw])
                removed[kind] = (~keep).sum(1)
                if ds in PILOT:
                    assert digest(keep.tobytes()) == CHECK[ds]['masks'][kind]
                    sample = parity_ids(ids, removed[kind] > 0, kind)
                    assert sample == CHECK[ds]['parity'].get(kind, [])
                    for i in np.flatnonzero(np.isin(ids, sample)):
                        seen.append(dict(dataset=ds, condition=kind, id=ids[i], key=ids[i]+j*stride,
                                         removed=removed[kind][i], raw_sha256=digest(raw[i].tobytes()),
                                         mask_sha256=digest(keep[i].tobytes())))
            for mode in modes:
                rid = RUNS[mode]
                meta = json.loads((OLD/(rid+'.json')).read_bytes())
                hashes = meta['domains'][ds]['hashes']
                assert set(hashes) == (set(CHECK[ds]['parity']) if mode == 'parity' else set(KINDS))
                with ZipFile(PREP/meta['archive']) as archive:
                    assert len(set(archive.namelist())) == len(archive.namelist())
                    assert digest(archive.read('source.zip')) == meta['source'] == sha(PREP/rid/'source.zip')
                    cfg = json.loads(archive.read(ds+'/config.json'))
                    assert cfg == json.loads((PREP/rid/ds/'config.json').read_bytes())
                    assert cfg['run_id'] == rid and cfg['seed'] == 20261226 and cfg['severity'] == 5
                    assert cfg['ids'] == ids.tolist() and cfg['stride'] == stride and cfg['rule'] == RULE
                    assert cfg['grid'] == [60,52,45,38,30,22,15,8,0] and cfg['readout'] == 't0'
                    assert cfg['batch'] == 1 and cfg['cf']['n_update'] == 30 and cfg['cf']['vote'] == 1
                    if ds in PILOT:
                        for field in ('inputs', 'states', 'prior'):
                            assert cfg[field] == CHECK[ds][field]
                    for kind, expected in hashes.items():
                        file = ds+'/'+kind+'.npz'
                        assert digest(archive.read(file)) == expected
                        take = np.isin(ids, CHECK[ds]['parity'][kind]) if mode == 'parity' else slice(None)
                        with np.load(PREP/rid/file, allow_pickle=False) as block:
                            assert str(block['dataset']) == ds and str(block['condition']) == kind
                            assert tuple(block['methods']) == MODES[mode] == tuple(cfg['methods'])
                            for field, values in dict(ids=ids, labels=labels, keys=ids+stride*KINDS.index(kind),
                                                      removed=removed[kind]).items():
                                np.testing.assert_array_equal(block[field], values[take])
                print(ds, rid, len(hashes), 'blocks matched')
    assert [sum(r['dataset'] == ds for r in seen) for ds in PILOT] == [12, 14]
    assert len({(r['dataset'], r['key']) for r in seen}) == 26
    save('parity.csv', csv_text(seen))
    print('12 archives, 291 blocks, 12 + 14 parity inputs')
    with (OLD/(RUNS['cross']+'_pairs.csv')).open() as f:
        for row in csv.DictReader(f):
            if (row['panel'], row['group'], row['method'], row['control']) == (
                    'remainder', 'all15', 'half_pose', 'xyz_filtered'):
                print(row['dataset'], 'archived half vs zero', row['gain'], row['loss'], row['hits'], row['baseline_hits'])


if __name__ == '__main__':
    audit()
