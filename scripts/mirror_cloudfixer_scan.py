"""Independently seal ScanObjectNN-C blocks from Drive on the host before the next block."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cloudfixer_store import MountStore, sha
from scripts import run_cloudfixer_scan as scan


def seal(mirror, key, receipt, data, ids, labels, head, point_count):
    meta = json.loads(receipt)
    if (meta.get('key') != key or len(data) != meta['bytes'] or sha(data) != meta['sha256']):
        raise ValueError('Invalid Drive receipt: ' + key)
    with np.load(io.BytesIO(data), allow_pickle=False) as record:
        if str(record['checkpoint_key']) != key or str(record['producer_boot']) != meta['producer_boot']:
            raise ValueError('Foreign Drive payload: ' + key)
        scan.validate_result(key, record, ids, labels, (head,), point_count)
    mirror.put('data_' + meta['sha256'] + '.npz', data)
    mirror.put(key + '.json', receipt)
    return meta['sha256']


def restore(mirror, remote_names, fetch, upload):
    """Restore missing files from a sealed host copy, with payloads before receipts."""
    sealed = {}
    names = [f.name for f in mirror.folder.iterdir() if f.is_file() and not f.name.startswith('.')]
    for key in sorted(names, key=lambda k: not k.startswith('data_')):
        if key == 'run_delivery.json':
            continue
        raw = mirror.get(key)
        if key.startswith('data_') and key != 'data_' + sha(raw) + '.npz':
            raise ValueError('Corrupt host copy: ' + key)
        if key not in ('config.json','profile.json') and key.endswith('.json') and not key.startswith('runtime_'):
            receipt = json.loads(raw)
            blob = mirror.get('data_'+receipt['sha256']+'.npz')
            if (receipt.get('key')+'.json' != key or len(blob) != receipt['bytes'] or sha(blob) != receipt['sha256']):
                raise ValueError('Corrupt host receipt: ' + key)
            sealed[receipt['key']] = receipt['sha256']
        if key in remote_names:
            continue
        upload(key, raw)
        if fetch(key) != raw:
            raise ValueError('Failed to restore Drive file: ' + key)
    return sealed


def ready_digest(operator, phase, key, wait=8):
    """Read the producer's latest announcement. Drive remains authoritative."""
    until = time.monotonic() + wait
    prefix = ('CHECKPOINT_READY ' + key + ' ').encode()
    while True:
        log = max(operator.glob(phase + '_*_attempt*.log'),
                  key=lambda path: path.stat().st_mtime_ns, default=None)
        if log is None:
            return None
        with log.open('rb') as source:
            source.seek(max(0, log.stat().st_size - 16384))
            for line in reversed(source.readlines()):
                if line.startswith(prefix):
                    digest = line[len(prefix):].strip()
                    if re.fullmatch(rb'[a-f0-9]{64}', digest):
                        return digest.decode('ascii')
        if time.monotonic() >= until:
            return None
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--operator', type=Path, required=True)
    parser.add_argument('--mirror', type=Path, required=True)
    parser.add_argument('--stream', action='store_true', help='Use the installed Colab CLI kernel transport')
    args = parser.parse_args()
    operator = args.operator.resolve()
    delivery = (operator/'delivery.json').read_bytes()
    meta = json.loads(delivery)
    run = meta['run_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run):
        raise ValueError('Invalid run ID')
    session = (operator/'owned_session').read_text().strip()
    endpoint = (operator/'endpoint').read_text().strip()
    deadline = float((operator/'campaign_deadline').read_text())
    remote = '/content/drive/MyDrive/thesis/result/scanobjectnn_c/cloudfixer_plain/' + run
    ack_root = '/content/cloudfixer_scan_20261128/host_ack/' + run
    mirror = MountStore(args.mirror.resolve()/run)
    lock = (mirror.folder.parent/(run+'.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def check_session():
        if time.time() >= deadline:
            raise TimeoutError('Campaign time limit')
        inventory = subprocess.check_output(['colab','sessions'], text=True, timeout=45)
        if f'[{session}] {endpoint} ' not in inventory:
            raise RuntimeError('Recorded Colab assignment is absent')

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as prefetch:
        local = Path(tmp)/'transfer'
        def command(*parts):
            return subprocess.run(['colab',parts[0],'-s',session,*parts[1:]],
                                  capture_output=True, text=True, timeout=150)

        def wait_for(operation):
            while True:
                try:
                    result = operation()
                    if result.returncode == 0:
                        return result
                except subprocess.TimeoutExpired:
                    pass
                check_session()
                time.sleep(2)

        def fetch(key):
            wait_for(lambda: command('download', remote+'/'+key, str(local)))
            return local.read_bytes()

        def fetch_announced(digest):
            target = Path(tmp) / 'announced'
            try:
                result = command('download', remote + '/data_' + digest + '.npz', str(target))
            except subprocess.TimeoutExpired:
                return None
            return target.read_bytes() if result.returncode == 0 else None

        def send(path, raw):
            local.write_bytes(raw)
            wait_for(lambda: command('upload', str(local), path))

        check_session()
        stable = fetch('run_delivery.json')
        if stable != delivery:
            raise ValueError('Wrong Drive delivery')
        mirror.put('run_delivery.json', stable)
        names = set(wait_for(lambda: command('ls', remote)).stdout.splitlines())
        sealed = restore(mirror, names, fetch, lambda key, data: send(remote+'/'+key, data))
        send(ack_root+'/restored.json', json.dumps(sealed).encode())
        send(ack_root+'/ready', sha(delivery).encode())
        for name in ('config.json','profile.json'):
            mirror.put(name, fetch(name))
        config = json.loads(mirror.get('config.json'))
        if config['checkpoint_schema'] != 2 or config['dataset'] != 'scanobjectnn_c':
            raise ValueError('Wrong Drive configuration')
        with zipfile.ZipFile(operator/'science.zip') as source:
            if sha(source.read('scripts/run_cloudfixer_scan.py')) != config['runner_sha256']:
                raise ValueError('Mirror source mismatch')
        batch = scan.validated_batch(mirror)
        with zipfile.ZipFile(operator/'inputs.zip') as archive:
            spec_raw = archive.read('manifest.json')
            if sha(spec_raw) != config['manifest_sha256']:
                raise ValueError('Mirror input manifest mismatch')
            spec = json.loads(spec_raw)
            folder = 'datasets/scanobjectnn_c/'
            raw = archive.read(folder+'label.npy')
            if sha(raw) != spec['files'][folder+'label.npy']['sha256']:
                raise ValueError('Mirror label mismatch')
            labels = np.load(io.BytesIO(raw), allow_pickle=False)
            points = {}
            for kind in scan.KINDS:
                file = 'data_original.npy' if kind == 'original' else f'data_{kind}_5.npy'
                with archive.open(folder+file) as stream:
                    if np.lib.format.read_magic(stream) != (1, 0):
                        raise ValueError('Unexpected NPY version')
                    shape, _, _ = np.lib.format.read_array_header_1_0(stream)
                    if shape[0] != scan.N or shape[2:] != (3,):
                        raise ValueError('Unexpected point cloud shape')
                    points[kind] = shape[1]

        def remaining():
            for heads in (scan.HEADS[:1], scan.HEADS[1:]):
                for kind, ids in scan.blocks(batch):
                    for head in heads:
                        prefix = 'geo' if head == 'point2vec' else head
                        key = f'{prefix}_{kind}_{ids[0]:04d}'
                        if key not in sealed:
                            yield key, ids, head, kind

        def verify(item, receipt, data):
            key, ids, head, kind = item
            info = json.loads(receipt)
            boot = info['producer_boot']
            if not re.fullmatch(r'[0-9a-f-]{36}', boot):
                raise ValueError('Invalid producing VM identity')
            phase = 'geometry' if head == 'point2vec' else 'heads'
            runtime_key = 'runtime_'+boot+'_'+phase+'.json'
            if not (mirror.folder/runtime_key).is_file():
                runtime = fetch(runtime_key)
                version = json.loads(runtime)
                if version['boot'] != boot or version['phase'] != phase:
                    raise ValueError('Mismatched producing VM identity')
                mirror.put(runtime_key, runtime)
            digest = seal(mirror, key, receipt, data, ids, labels, head,
                          points[kind] if head == 'point2vec' else None)
            sealed[key] = digest
            print('HOST_VERIFIED', len(sealed), key, digest, flush=True)
            return digest

        if args.stream:
            from scripts.stream_cloudfixer_scan import receive, ReadbackDisconnected
            for attempt in range(3):
                try:
                    receive(session, endpoint, remote, ack_root, sha(delivery), deadline,
                            remaining(), verify)
                    break
                except ReadbackDisconnected as exc:
                    print('READBACK_CONNECTION_RETRY', attempt+1, str(exc), flush=True)
                    check_session()
                    # A block may have been sealed just before its acknowledgement was lost.
                    send(ack_root+'/restored.json', json.dumps(sealed).encode())

        for item in remaining():
            key, _, head, _ = item
            phase = 'geometry' if head == 'point2vec' else 'heads'
            hint = ready_digest(operator, phase, key)
            pending = prefetch.submit(fetch_announced, hint) if hint else None
            receipt = fetch(key+'.json')
            info = json.loads(receipt)
            if info.get('key') != key or not re.fullmatch(r'[a-f0-9]{64}',info['sha256']):
                raise ValueError('Unexpected receipt: '+key)
            data = pending.result() if pending is not None and hint == info['sha256'] else None
            if data is None:
                data = fetch('data_'+info['sha256']+'.npz')
            digest = verify(item, receipt, data)
            send(ack_root+'/'+key+'_'+digest+'.ok', digest.encode())
        print('ALL_SCAN_BLOCKS_MIRRORED', len(sealed), flush=True)


if __name__ == '__main__':
    main()
