"""Build a paired, train-only XYZ development panel. Keep validation inputs sealed."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import h5py
import numpy as np
import open3d as o3d
import scipy

from knowledge.evidence.dgcnn_gate_20261220 import modelnet_train as mn
from knowledge.evidence.scan_mean_20261220.panel import KINDS
from scripts import prepare_scan_development as dev
from scripts.prepare_scan_completion import cameras

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261226
SIZE = 120
SOURCES = {
    'modelnet': ['dgcnn_gate_20261220/modelnet_sample.json'],
    'scan': ['scan_development_20261219/' + name + 'development.json'
             for name in ('', 'repeat/', 'deformation/')] +
            ['scan_mean_20261220/sample.json', 'scan_preserve_20261220/sample.json']
}


def excluded(dataset: str) -> np.ndarray:
    past = []
    for filename in SOURCES[dataset]:
        sample = json.loads((ROOT / filename).read_bytes())
        if dataset == 'modelnet':
            assert sample['train_archive'] == mn.ARCHIVE
        else:
            assert sample['train'] == dev.TRAIN
        past.extend(sample['ids'])
    assert len(set(past)) == len(past) == (16 if dataset == 'modelnet' else 1008)
    return np.array(past)


def choose(dataset: str, y: np.ndarray, prior: np.ndarray, foreground: np.ndarray | None) -> tuple:
    """Draw both halves once per stratum, keeping old development IDs out of both."""
    classes = 40 if dataset == 'modelnet' else 15
    quarters = 1 if foreground is None else 4
    count = SIZE // (classes * quarters)
    rng = np.random.default_rng([SEED, classes])
    strata = []
    for c in range(classes):
        ids = np.flatnonzero(y == c)
        if foreground is not None:
            ids = ids[np.argsort(foreground[ids], kind='stable')]
        for group in np.array_split(ids, quarters):
            available = group[~np.isin(group, prior)]
            if len(available) < 2 * count:
                raise ValueError(f'Not enough unused {dataset} objects for class {c}')
            strata.append(rng.choice(available, 2 * count, replace=False))
    a, b = (np.sort(v.ravel()) for v in np.split(np.stack(strata), 2, axis=1))
    assert len(np.unique(np.r_[prior, a, b])) == len(prior) + 2 * SIZE
    for ids in (a, b):
        assert np.array_equal(np.bincount(y[ids]), np.full(classes, SIZE // classes))
    return a, b


def build(dataset: str, source: Path, dest: Path) -> None:
    if not __debug__:
        raise RuntimeError('Enable validation assertions')
    if dataset == 'modelnet':
        x, y, names, _ = mn.training(source)
        foreground, digest = None, mn.ARCHIVE
    else:
        x, y = dev.read_h5(source, dev.TRAIN, 2309)
        with h5py.File(source) as h:
            foreground = (h['mask'][:] >= 0).mean(1)
        digest = dev.TRAIN
    old = excluded(dataset)
    ids, reserve = choose(dataset, y, old, foreground)
    manifest = dict(dataset=dataset, source_sha256=digest, source_size=len(y), seed=SEED,
                    excluded=len(old), excluded_manifests=SOURCES[dataset], development=ids.tolist(),
                    reserved=reserve.tolist(), generation_seed=dev.SEED, generator=dev.GEN,
                    pygem=dev.PYGEM, conditions=KINDS, severity=5, numpy=np.__version__,
                    h5py=h5py.__version__, scipy=scipy.__version__, open3d=o3d.__version__)
    if dataset == 'modelnet':
        manifest['development_names'] = [names[i] for i in ids]
        manifest['reserved_names'] = [names[i] for i in reserve]
    dest.mkdir(exist_ok=True, parents=True)
    frozen = dest / f'{dataset}_split.json'
    if frozen.exists():
        assert json.loads(frozen.read_bytes()) == json.loads(json.dumps(manifest))
    else:
        with frozen.open('x') as f:
            json.dump(manifest, f, indent=2)
            f.write('\n')
    output = dest / f'{dataset}_dev.zip'
    if output.exists():
        raise FileExistsError(output)
    arrays = dict(ids=ids, labels=y[ids], **dict(dev.clouds(x, ids)))
    deform = dict(dev.clouds(x, ids, deformation=True))
    np.testing.assert_array_equal(deform.pop('original'), arrays['original'])
    arrays.update(deform)
    arrays.update(cameras(x, ids, o3d))
    assert tuple(arrays)[2:] == KINDS
    hashes = {}
    temp = output.with_suffix('.partial')
    with ZipFile(temp, 'x') as z:
        for key, a in arrays.items():
            if key in KINDS:
                n = 768 if key == 'lidar' else dev.SIZES.get(key, 1024)
                assert a.shape == (SIZE, n, 3) and a.dtype == np.float32
                assert np.isfinite(a).all() and (np.ptp(a, axis=1).max(axis=1) > 0).all()
            data = BytesIO()
            np.save(data, a, allow_pickle=False)
            name = key + '.npy'
            hashes[name] = dev.sha(data.getvalue())
            z.writestr(ZipInfo(name), data.getvalue(), compress_type=ZIP_DEFLATED)
    with ZipFile(temp) as z:
        assert z.testzip() is None and z.namelist() == list(hashes)
        assert all(dev.sha(z.read(k)) == v for k, v in hashes.items())
    temp.rename(output)
    receipt = dict(dataset=dataset, archive=output.name, bytes=output.stat().st_size,
                   archive_sha256=dev.sha(output.read_bytes()), split_sha256=dev.sha(frozen.read_bytes()),
                   payloads=hashes, inputs=SIZE * len(KINDS))
    with (dest / f'{dataset}_receipt.json').open('x') as f:
        json.dump(receipt, f, indent=2)
        f.write('\n')
    print(dataset, receipt['archive_sha256'], receipt['inputs'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=SOURCES)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    build(args.dataset, args.source, args.dest)
