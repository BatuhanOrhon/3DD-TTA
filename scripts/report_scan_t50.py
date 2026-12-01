"""Package and independently recount the complete seed-0 Scan t50 five-head experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research_artifacts import CORRUPTIONS

HEADS = ('point2vec', 'pointmae', 'dgcnn', 'curvenet', 'pointnext')
N, BLOCK = 581, 32
RUN = '20261201_scan_t50_five_seed0'
LABEL_SHA = 'e54a388693c681ddc7e668827719f8145ae6301d6179e8a504930667677bcbc3'
CF_ARCHIVE_SHA = '844858ba5d0be41ae11d8f8f05f65e0c7d6f0247db60ea3cb08497f8203e895c'
CF_PRED_SHA = '26329e02afca2f8f0d9985cbe0ff146846ae663081659072cbf9172886b36303'
CF_PRED = 'plain_cf_predictions.bin'
DOCUMENTS = ('command.txt', 'config.json', 'environment.txt', 'stdout.log', 'notes.md')
DATASET_FILES_SHA = 'e4d1609b3073189cbc212c99567b24ebb270e7c709e23d8c2b0c560f68df28d6'
CHECKPOINTS_SHA = 'a189fca8e454f517f2ea317e7690ca529e01cde8941d9a35696149038b9a8647'
WORKER_DOCS = ('config.json', 'runtime_geometry.json', 'runtime_heads.json', 'profile.complete.json',
               'geometry.complete.json', 'head_smoke.complete.json', 'heads.complete.json', *(f'profile_{c}.json' for c in CORRUPTIONS))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with path.open('rb') as src:
        h = hashlib.sha256()
        for chunk in iter(lambda: src.read(4 << 20), b''):
            h.update(chunk)
        return h.hexdigest()


def labels_from(raw):
    require(sha(raw) == LABEL_SHA, 'Wrong main_split label.npy SHA-256')
    labels = np.load(io.BytesIO(raw), allow_pickle=False)
    require(labels.shape == (N,) and labels.dtype.kind in 'iu' and
            set(labels.tolist()) == set(range(15)), 'Invalid Scan label array')
    return labels


def blocks(size):
    for start in range(0, N, size):
        yield np.arange(start, min(N, start + size))


def check_ids(record, ids, labels, key):
    for name, expected in (('ids', ids), ('labels', labels[ids])):
        arr = record[name]
        require(arr.dtype.kind in 'iu' and np.array_equal(arr, expected), key + ': wrong ' + name)


def checked_logits(record, field, n, key):
    x = record[field]
    require(x.shape == (n, 3, 15) and x.dtype == np.float32 and np.isfinite(x).all(),
            key + ': invalid logits')
    return x


def reference(archive, labels_path, output):
    """Rebuild the portable 5 x 15 x 581 uint8 prediction array from the accepted CF archive."""
    require(file_sha(archive) == CF_ARCHIVE_SHA, 'Wrong historical CloudFixer ZIP')
    labels = labels_from(labels_path.read_bytes())
    table = ROOT / 'knowledge/evidence/cloudfixer_scan_20261128/per_corruption_and_clean.csv'
    with table.open() as f:
        counts = {(r['backbone'], r['corruption']): int(r['correct']) for r in csv.DictReader(f)
                  if r['method'] == 'cloudfixer_plain' and r['corruption'] != 'original'}
    result = np.empty((len(HEADS), len(CORRUPTIONS), N), dtype=np.uint8)
    with ZipFile(archive) as z:
        require(json.loads(z.read('config.json'))['methods'][-1] == 'cloudfixer_plain', 'Wrong CF readout')
        for hi, head in enumerate(HEADS):
            for ci, kind in enumerate(CORRUPTIONS):
                for ids in blocks(4):
                    prefix = 'geo' if head == 'point2vec' else head
                    key = f'{prefix}_{kind}_{ids[0]:04d}'
                    receipt = json.loads(z.read(key + '.json'))
                    raw = z.read('data_' + receipt['sha256'] + '.npz')
                    require(sha(raw) == receipt['sha256'] and receipt['key'] == key, 'Wrong CF block ' + key)
                    with np.load(io.BytesIO(raw), allow_pickle=False) as b:
                        check_ids(b, ids, labels, key)
                        result[hi, ci, ids] = checked_logits(b, head, len(ids), key)[:, -1].argmax(1)
                require(int((result[hi, ci] == labels).sum()) == counts[head, kind],
                        f'Historical CF count mismatch for {head}/{kind}')
    raw = result.tobytes()
    require(sha(raw) == CF_PRED_SHA, 'Unexpected historical prediction SHA-256')
    if output.exists():
        require(output.read_bytes() == raw, 'Different reference already exists')
    else:
        with output.open('xb') as f:
            f.write(raw)


def checked_object(read, name):
    raw = read(name)
    proof = read(name + '.sha256')
    fields = proof.decode('ascii').split()
    require(fields and fields[0] == sha(raw), 'SHA-256 mismatch for ' + name)
    return raw, proof


def check_common(b, ids, labels, head, kind, bindings):
    key = f'{head}_{kind}_{ids[0]:04d}'
    require(len(b.files) == len(set(b.files)), key + ': duplicate NPZ member')
    check_ids(b, ids, labels, key)
    require(np.array_equal(b['probe_indices'], [20, 10, 0]), key + ': wrong readout order')
    for field, expected in dict(head=head, condition=kind, **bindings).items():
        value = b[field]
        require(value.shape == () and value.item() == expected, key + ': wrong ' + field)
    return checked_logits(b, 'logits', len(ids), key)


def measured(b, field, n):
    arr = b[field]
    require(arr.shape == (n,) and arr.dtype.kind in 'fiu' and
            np.isfinite(arr).all() and (arr >= 0).all(), 'Invalid ' + field)
    return arr.astype(np.float64)


def probabilities_and_terminal(logits):
    x = logits.astype(np.float64)
    exp = np.exp(x - x.max(axis=2, keepdims=True))
    pm = (exp / exp.sum(axis=2, keepdims=True)).mean(axis=1)
    return pm.argmax(axis=1), logits[:, -1].argmax(axis=1)


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode('utf-8')


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def geometry_record(raw, ids, labels, kind, bindings, points):
    with np.load(io.BytesIO(raw), allow_pickle=False) as b:
        logits = check_common(b, ids, labels, 'geometry', kind, bindings)
        clouds = b['clouds']
        require(clouds.shape == (len(ids), 3, points, 3) and clouds.dtype == np.float32 and
                np.isfinite(clouds).all(), 'Invalid shared geometry for ' + kind)
        return dict(sha256=sha(raw), logits_sha256=sha(logits.tobytes()),
                    geometry_ms=measured(b, 'geometry_ms', len(ids)).sum().item(),
                    model_ms=measured(b, 'model_ms', len(ids)).sum().item(),
                    peak_mib=measured(b, 'peak_mib', len(ids)).max().item())


def binding(shas, kind, phase):
    return dict(config_sha256=shas['config.json'], profile_sha256=shas[f'profile_{kind}.json'],
                runtime_sha256=shas[f'runtime_{phase}.json'])


def geometry_key(kind, ids):
    return f'geometry_{kind}_{ids[0]:04d}.npz'


def map_sha(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())


def protocol(read):
    documents = {name: checked_object(read, 'store/' + name)[0] for name in WORKER_DOCS}
    shas = {name: sha(raw) for name, raw in documents.items()}
    doc = {name: json.loads(raw) for name, raw in documents.items()}
    cfg = doc['config.json']
    expected = dict(dataset='scanobjectnn_c', split='main_split', seed=0, severity=5, objects=N,
                    heads=list(HEADS), corruptions=list(CORRUPTIONS), block_size=BLOCK,
                    method='pose_pca_surface_t50', steps=8, start=80, tau=.1, retained=.95,
                    denoiser_calls=9, probe_indices=[20, 10, 0],
                    input_manifest_sha256='718b2bfae66d1e8176f85a610b56c47f67b052bc2b71085a269c9f461b661e97')
    for field, value in expected.items():
        require(cfg[field] == value, 'Wrong run protocol: ' + field)
    require(map_sha(cfg['dataset_files']) == DATASET_FILES_SHA and
            map_sha(cfg['checkpoint_sha256']) == CHECKPOINTS_SHA, 'Wrong Scan inputs or checkpoints')
    for phase in ('geometry', 'heads'):
        run = doc[f'runtime_{phase}.json']
        require('A100' in run['gpu'] and run['config_sha256'] == shas['config.json'], 'Wrong ' + phase + ' runtime')
        require(doc[phase + '.complete.json'] == {'config_sha256': shas['config.json'],
                'runtime_sha256': shas[f'runtime_{phase}.json']}, 'Invalid ' + phase + ' completion')
    smoke = doc['head_smoke.complete.json']
    require(smoke['config_sha256'] == shas['config.json'] and
            smoke['runtime_sha256'] == shas['runtime_heads.json'] and
            smoke['geometry_runtime_sha256'] == shas['runtime_geometry.json'], 'Invalid head smoke provenance')
    profile = doc['profile.complete.json']
    require(profile['config_sha256'] == shas['config.json'] and profile['runtime_sha256'] ==
            shas['runtime_geometry.json'], 'Invalid calibration provenance')
    for kind in CORRUPTIONS:
        path = 'profile_' + kind + '.json'
        trials = doc[path]
        passed = {r['size'] for r in trials['trials'] if r['equivalent'] and r['headroom']}
        calibration = smoke['calibrations'][kind]
        smoke_bytes, _ = checked_object(read, 'store/smoke_' + kind + '.npz')
        require(trials['condition'] == kind and trials['config_sha256'] == shas['config.json'] and
                trials['runtime_sha256'] == shas['runtime_geometry.json'] and
                trials['batch_size'] in (1, 2, 4) and {1, trials['batch_size']} <= passed and
                trials['independent_b1_ids'] == [0, 1] and
                shas[path] == profile['profiles'][kind] == calibration['profile_sha256'] and
                trials['smoke_sha256'] == calibration['smoke_sha256'] == sha(smoke_bytes) and
                all(calibration['heads'][h]['exact_b1_replay'] is True for h in HEADS[1:]),
                'Invalid smoke/calibration for ' + kind)
    return cfg, shas


def block_inventory():
    return {f'{head}_{kind}_{ids[0]:04d}.npz'
            for kind in CORRUPTIONS for ids in blocks(BLOCK) for head in ('geometry', *HEADS)} | {
                f'smoke_{kind}.npz' for kind in CORRUPTIONS}


def reports(read):
    """Only raw model files, their receipts, the geometry ledger and pinned references enter counts."""
    labels = labels_from(read('label.npy'))
    raw = read(CF_PRED)
    require(sha(raw) == CF_PRED_SHA, 'Wrong historical CF predictions')
    cf = np.frombuffer(raw, dtype=np.uint8).reshape(len(HEADS), len(CORRUPTIONS), N)
    _, shas = protocol(read)
    geometry = json.loads(read('geometry.json'))
    require(set(geometry) == {geometry_key(c, ids) for c in CORRUPTIONS for ids in blocks(BLOCK)},
            'Incomplete geometry ledger')
    per, summaries = [], []
    for hi, head in enumerate(HEADS):
        for ci, kind in enumerate(CORRUPTIONS):
            predicted = np.empty((2, N), dtype=np.uint8)
            geometry_ms = model_ms = peak_mib = 0.0
            for ids in blocks(BLOCK):
                geom_key = geometry_key(kind, ids)
                rec = geometry[geom_key]
                geom_proof = read('store/' + geom_key + '.sha256').decode('ascii').split()
                require(geom_proof and geom_proof[0] == rec['sha256'], 'Wrong geometry receipt for ' + geom_key)
                phase = 'geometry' if head == 'point2vec' else 'heads'
                bound = binding(shas, kind, phase)
                bound['geometry_sha256'] = rec['sha256']
                if phase == 'heads':
                    bound['head_smoke_sha256'] = shas['head_smoke.complete.json']
                key = f'{head}_{kind}_{ids[0]:04d}.npz'
                raw, _ = checked_object(read, 'store/' + key)
                with np.load(io.BytesIO(raw), allow_pickle=False) as b:
                    logits = check_common(b, ids, labels, head, kind, bound)
                    batch_ms = measured(b, 'model_ms', len(ids)).sum().item()
                    batch_peak = measured(b, 'peak_mib', len(ids)).max().item()
                    if head == 'point2vec':
                        require(sha(logits.tobytes()) == rec['logits_sha256'] and
                                batch_ms == rec['model_ms'] and batch_peak == rec['peak_mib'],
                                key + ': geometry readout differs')
                    predicted[:, ids] = probabilities_and_terminal(logits)
                    model_ms += batch_ms
                    peak_mib = max(peak_mib, batch_peak, rec['peak_mib'])
                geometry_ms += rec['geometry_ms']
            cf_ok = cf[hi, ci] == labels
            for method, scores in zip(('pose_pca_surface_t50_pm', 'pose_pca_surface_t50_t0'), predicted):
                ok = scores == labels
                per.append(dict(run_id=RUN, dataset='scanobjectnn_c', severity=5, seed=0,
                                backbone=head, method=method, corruption=kind, n_examples=N,
                                n_correct=int(ok.sum()), accuracy=float(ok.mean()),
                                cf_correct=int(cf_ok.sum()), corrected_vs_cf=int((ok & ~cf_ok).sum()),
                                broken_vs_cf=int((~ok & cf_ok).sum()),
                                delta_pp_vs_cf=100 * (int(ok.sum()) - int(cf_ok.sum())) / N,
                                geometry_seconds=geometry_ms / 1000, model_seconds=model_ms / 1000,
                                runtime_seconds=(geometry_ms + model_ms) / 1000,
                                peak_gpu_memory_mb=peak_mib, status='complete'))
        for method in ('pose_pca_surface_t50_pm', 'pose_pca_surface_t50_t0'):
            rows = [r for r in per if r['backbone'] == head and r['method'] == method]
            total = sum(r['n_examples'] for r in rows)
            right = sum(r['n_correct'] for r in rows)
            cf_right = sum(r['cf_correct'] for r in rows)
            summaries.append(dict(run_id=RUN, dataset='scanobjectnn_c', severity=5, seed=0,
                                  backbone=head, method=method, n_corruptions=len(rows),
                                  total_examples=total, total_correct=right, micro_accuracy=right/total,
                                  macro_accuracy=sum(r['accuracy'] for r in rows)/len(rows),
                                  cf_correct=cf_right, corrected_vs_cf=sum(r['corrected_vs_cf'] for r in rows),
                                  broken_vs_cf=sum(r['broken_vs_cf'] for r in rows),
                                  delta_pp_vs_cf=100*(right - cf_right)/total,
                                  total_runtime_seconds=sum(r['runtime_seconds'] for r in rows),
                                  status='complete'))
    return {'summary.csv': csv_bytes(summaries), 'per_corruption.csv': csv_bytes(per)}


def check_metadata(read, names):
    require(set(DOCUMENTS) <= names and any(n.startswith('source/') for n in names),
            'Missing run documents or source snapshot')
    for name in DOCUMENTS:
        require(read(name).strip(), 'Empty ' + name)
    require(json.loads(read('config.json')).get('run_id') == RUN, 'Unexpected metadata run ID')


def verify(archive, expected=None):
    if expected:
        require(file_sha(archive) == expected, 'Whole archive SHA-256 mismatch')
    with ZipFile(archive) as z:
        names = set(z.namelist())
        require(len(names) == len(z.namelist()), 'Duplicate ZIP member')
        for name in names:
            path = PurePosixPath(name)
            require(str(path) == name and not path.is_absolute() and '..' not in path.parts and
                    '\\' not in name and not name.endswith('/'), 'Invalid ZIP member ' + name)
        check_metadata(z.read, names)
        blocks_expected = block_inventory()
        archived = ({k for k in blocks_expected if not k.startswith('geometry_')} |
                    {k + '.sha256' for k in blocks_expected} | set(WORKER_DOCS) |
                    {k + '.sha256' for k in WORKER_DOCS})
        require({k[6:] for k in names if k.startswith('store/')} == archived, 'Unexpected store inventory in ZIP')
        manifest = json.loads(z.read('manifest.json'))
        require(set(manifest) == names - {'manifest.json'}, 'Incomplete archive manifest')
        for name, digest in manifest.items():
            require(sha(z.read(name)) == digest, 'Archive member SHA-256 mismatch for ' + name)
        for name, actual in reports(z.read).items():
            require(actual == z.read(name), 'Raw-logit recount disagrees with ' + name)


def pack(store, labels, archive, metadata, cf_predictions):
    metadata_paths = {p.relative_to(metadata).as_posix(): p for p in metadata.rglob('*') if p.is_file()}
    check_metadata(lambda n: metadata_paths[n].read_bytes(), metadata_paths.keys())
    archive.parent.mkdir(parents=True, exist_ok=True)
    require(not archive.exists(), 'Output archive already exists')
    expected = block_inventory()
    require({p.name for p in store.glob('*.npz')} == expected and
            {p.name for p in store.glob('*.npz.sha256')} == {n + '.sha256' for n in expected},
            'Unexpected worker block inventory')
    with tempfile.TemporaryDirectory(dir=archive.parent) as scratch:
        partial = Path(scratch) / 'result.zip'
        with ZipFile(partial, 'w', compression=ZIP_DEFLATED) as z:
            hashes = {}

            def write(name, raw):
                require(name != 'manifest.json' and name not in hashes, 'Duplicate archive path ' + name)
                z.writestr(name, raw)
                hashes[name] = sha(raw)

            for name, path in sorted(metadata_paths.items()):
                require(not path.is_symlink(), 'Unexpected metadata symlink ' + name)
                write(name, path.read_bytes())
            write('label.npy', labels.read_bytes())
            write(CF_PRED, cf_predictions.read_bytes())
            labels_array = labels_from(z.read('label.npy'))
            geometry = {}
            read = lambda name: (store / name).read_bytes()
            for name in WORKER_DOCS:
                content, proof = checked_object(read, name)
                write('store/' + name, content)
                write('store/' + name + '.sha256', proof)
            for kind in CORRUPTIONS:
                key = f'smoke_{kind}.npz'
                raw, proof = checked_object(read, key)
                write('store/' + key, raw)
                write('store/' + key + '.sha256', proof)
            cfg, shas = protocol(z.read)
            for kind in CORRUPTIONS:
                points = cfg['dataset_files'][f'data_{kind}_5.npy']['shape'][1]
                for ids in blocks(BLOCK):
                    geom_key = geometry_key(kind, ids)
                    raw, proof = checked_object(read, geom_key)
                    geometry[geom_key] = geometry_record(
                        raw, ids, labels_array, kind, binding(shas, kind, 'geometry'), points)
                    write('store/' + geom_key + '.sha256', proof)
                    for head in HEADS:
                        key = f'{head}_{kind}_{ids[0]:04d}.npz'
                        raw, proof = checked_object(read, key)
                        write('store/' + key, raw)
                        write('store/' + key + '.sha256', proof)
            write('geometry.json', json_bytes(geometry))
            for name, raw in reports(z.read).items():
                write(name, raw)
            z.writestr('manifest.json', json_bytes(hashes))
        verify(partial)
        os.link(partial, archive)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='mode', required=True)
    build = commands.add_parser('pack')
    for name in ('store', 'labels', 'archive', 'metadata', 'cf-predictions'):
        build.add_argument('--' + name, type=Path, required=True)
    check = commands.add_parser('verify')
    check.add_argument('--archive', type=Path, required=True)
    check.add_argument('--sha256')
    prior = commands.add_parser('reference')
    for name in ('archive', 'labels', 'output'):
        prior.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    if args.mode == 'reference':
        reference(args.archive, args.labels, args.output)
        print(CF_PRED_SHA, args.output)
    else:
        if args.mode == 'pack':
            pack(args.store, args.labels, args.archive, args.metadata, args.cf_predictions)
        else:
            verify(args.archive, args.sha256)
        print('VERIFIED', file_sha(args.archive), args.archive)


if __name__ == '__main__':
    main()
