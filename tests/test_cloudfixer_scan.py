import json

import numpy as np
import pytest

from cloudfixer_store import MountStore, canonical
from scripts import run_cloudfixer_scan as scan
from scripts import mirror_cloudfixer_scan as mirror_tool


def test_single_scan_curvenet_readout_counts_one_object_and_preserves_scores():
    torch = pytest.importorskip("torch")
    config = {"dataset": "scanobjectnn_c", "backbone": "curvenet"}
    points = torch.arange(42, dtype=torch.float32).reshape(2, 7, 3)

    def head(x, features):
        assert features is None and len(x) == 2
        return x.reshape(2, -1)[:, :15]

    def fps(x, count):
        return x

    pair = scan.source_readout(head, points, config, fps)
    single = scan.source_readout(head, points[:1], config, fps)
    torch.testing.assert_close(single, pair[:1])


@pytest.mark.parametrize('separate_heads', [False, True])
def test_recount_all_heads_uses_original_ids_excludes_clean_and_rejects_corrupt_blocks(tmp_path, separate_heads):
    store = MountStore(tmp_path)
    labels = np.arange(scan.N) % 15
    batch = 256
    store.put('profile.json', canonical({'batch': batch}))
    for kind, ids in scan.blocks(batch):
        expected = (labels[ids] + (kind == 'original')) % 15
        scores = np.eye(15, dtype=np.float32)[expected]
        scores = np.repeat(scores[:, None], 3, axis=1)
        suffix = f'{kind}_{ids[0]:04d}'
        other = [(h+'_', (h,)) for h in scan.HEADS[1:]] if separate_heads else [('heads_', scan.HEADS[1:])]
        for prefix, heads in [('geo_', scan.HEADS[:1]), *other]:
            scan.publish(store, prefix + suffix, ids=ids, labels=labels[ids], **dict.fromkeys(heads,scores))
    scan.report(store, labels)
    import csv
    from io import StringIO
    table = list(csv.DictReader(StringIO(store.get('summary.csv').decode())))
    assert len(table) == 15
    assert all((int(r['correct']),int(r['total'])) == (8715,8715) for r in table)
    clean = [r for r in csv.DictReader(StringIO(store.get('per_corruption.csv').decode())) if r['corruption']=='original']
    assert len(clean) == 15 and all(int(r['correct'])==0 for r in clean)
    receipt = json.loads(store.get('geo_original_0000.json'))
    (tmp_path / ('data_' + receipt['sha256'] + '.npz')).write_bytes(b'damaged')
    with pytest.raises(ValueError, match='Damaged block'):
        scan.report(store, labels)


def test_resume_after_vm_loss_preserves_accepted_heads_and_replays_only_unfinished_block(tmp_path):
    original = MountStore(tmp_path/'drive')
    mirror = MountStore(tmp_path/'host')
    original.put('profile.json', canonical({'batch': 2, 'rows': [{'batch': 2, 'headroom': True}]}))
    mirror.put('profile.json', original.get('profile.json'))
    labels = np.array([1, 2])
    ids = np.arange(len(labels))
    calls = []

    def evaluate(head):
        calls.append(head)
        row = dict(ids=ids, labels=labels)
        row[head] = np.zeros((2, 3, 15))
        if head == 'point2vec':
            row.update(frame=np.zeros((2, 4, 3)), repaired=np.ones((2, 4, 3)))
        return row

    def run(store, head):
        prefix = 'geo' if head == 'point2vec' else head
        key = prefix+'_original_0000'
        count = 4 if head == 'point2vec' else None
        scan.checkpoint(store,key,ids,labels,(head,),lambda: evaluate(head),count)
        receipt = store.get(key+'.json')
        blob = store.get('data_'+json.loads(receipt)['sha256']+'.npz')
        mirror_tool.seal(mirror,key,receipt,blob,ids,labels,head,count)

    for h in scan.HEADS[:2]:
        run(original, h)
    put = original.put
    def interrupt(key, data):
        if key == 'dgcnn_original_0000.json':
            raise ConnectionError('Lost before receipt')
        put(key, data)
    original.put = interrupt
    with pytest.raises(ConnectionError):
        run(original, 'dgcnn')
    recovered = MountStore(tmp_path/'remounted')
    (mirror.folder/'.pending_crash').write_bytes(b'incomplete')
    mirror_tool.restore(mirror,set(),recovered.get,recovered.put)
    assert scan.validated_batch(recovered) == 2
    for h in scan.HEADS:
        run(recovered, h)
    assert calls == ['point2vec','pointmae','dgcnn','dgcnn','curvenet','pointnext']
    for h in scan.HEADS:
        run(recovered, h)
    assert len(calls) == 6
    key = 'pointmae_original_0000'
    receipt = recovered.get(key+'.json')
    with pytest.raises(ValueError, match='receipt'):
        mirror_tool.seal(mirror,key,receipt,b'damaged',ids,labels,'pointmae',None)
    with pytest.raises(ValueError, match='receipt'):
        mirror_tool.seal(mirror,'pointmae_rotation_0000',receipt,b'damaged',ids,labels,'pointmae',None)


def test_worker_waits_for_independent_host_confirmation(tmp_path, monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from cloudfixer_store import sha

    drive = MountStore(tmp_path/'drive')
    host = MountStore(tmp_path/'host')
    ack = tmp_path/'ack'
    ack.mkdir()
    (ack/'restored.json').write_text('{}')
    monkeypatch.setenv('SCAN_HOST_ACK_DIR', str(ack))
    monkeypatch.setenv('SCAN_DEADLINE', str(time.time()+10))
    committed = threading.Event()
    original_put = drive.put
    key = 'pointmae_original_0000'

    def write(name, raw):
        original_put(name, raw)
        if name == key+'.json':
            committed.set()
    monkeypatch.setattr(drive, 'put', write)
    ids = np.arange(2)
    labels = np.array([0, 1])
    row = {'ids': ids, 'labels': labels, 'pointmae': np.ones((2, 3, 15))}
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(scan.checkpoint, drive,key,ids,labels,('pointmae',),lambda: row)
        assert committed.wait(3) and not pending.done()
        receipt = drive.get(key+'.json')
        digest = json.loads(receipt)['sha256']
        blob = drive.get('data_'+digest+'.npz')
        assert mirror_tool.seal(host,key,receipt,blob,ids,labels,'pointmae',None) == digest
        assert sha(host.get('data_'+digest+'.npz')) == digest
        (ack/(key+'_'+digest+'.ok')).write_text(digest)
        np.testing.assert_equal(pending.result(timeout=3)['ids'],ids)

    (ack/(key+'_'+digest+'.ok')).unlink()
    (ack/'restored.json').write_text(json.dumps({key: digest}))
    scan.checkpoint(drive,key,ids,labels,('pointmae',),lambda: pytest.fail('replayed verified work'))
    (ack/'restored.json').write_text(json.dumps({key: '0'*64}))
    with pytest.raises(ValueError,match='verified host copy'):
        scan.checkpoint(drive,key,ids,labels,('pointmae',),lambda: pytest.fail('replayed divergent work'))


@pytest.mark.parametrize('transport', ['files', 'stream', 'fallback'])
def test_mirror_command_restores_sealed_run_on_replacement_vm(tmp_path, monkeypatch, transport):
    import io
    import subprocess
    import sys
    import time
    import zipfile
    from pathlib import Path
    from cloudfixer_store import sha

    operator = tmp_path/'operator'
    operator.mkdir()
    boot = '11111111-1111-1111-1111-111111111111'
    session, endpoint = 'test-scan', 'test-endpoint'
    run = 'five-head-test'
    delivery = canonical({'run_id':run})
    for name, content in {'owned_session':session, 'endpoint':endpoint, 'campaign_deadline':str(time.time()+20)}.items():
        (operator/name).write_text(content)
    (operator/'delivery.json').write_bytes(delivery)
    drive = MountStore(tmp_path/'remote')
    drive.put('run_delivery.json',delivery)
    labels = np.array([3, 7])
    def npy(data):
        buf = io.BytesIO()
        np.save(buf, data)
        return buf.getvalue()
    label_file = npy(labels)
    spec = canonical({'files':{'datasets/scanobjectnn_c/label.npy':{'sha256':sha(label_file)}}})
    with zipfile.ZipFile(operator/'inputs.zip','w') as z:
        z.writestr('manifest.json',spec)
        z.writestr('datasets/scanobjectnn_c/label.npy',label_file)
        z.writestr('datasets/scanobjectnn_c/data_original.npy',npy(np.zeros((2,4,3))))
    with zipfile.ZipFile(operator/'science.zip','w') as z:
        z.writestr('scripts/run_cloudfixer_scan.py',b'source')
    drive.put('config.json',canonical(dict(dataset='scanobjectnn_c',checkpoint_schema=2,manifest_sha256=sha(spec),runner_sha256=sha(b'source'))))
    drive.put('profile.json',canonical(dict(batch=2,rows=[dict(batch=2,headroom=True)])))
    monkeypatch.setenv('SCAN_PRODUCER_BOOT',boot)
    monkeypatch.setattr(scan,'N',2)
    monkeypatch.setattr(scan,'KINDS',('original',))
    for phase in ('geometry','heads'):
        drive.put('runtime_'+boot+'_'+phase+'.json',canonical(dict(boot=boot,phase=phase)))
    for head in scan.HEADS:
        prefix = 'geo' if head=='point2vec' else head
        row = {'ids':np.arange(2),'labels':labels,head:np.zeros((2,3,15))}
        if prefix=='geo':
            row.update(frame=np.zeros((2,4,3)),repaired=np.ones((2,4,3)))
        scan.publish(drive,prefix+'_original_0000',**row)
        key = prefix + '_original_0000'
        digest = json.loads(drive.get(key + '.json'))['sha256']
        phase = 'geometry' if prefix == 'geo' else 'heads'
        with (operator / (phase + '_test_attempt1.log')).open('a') as log:
            log.write(f'CHECKPOINT_READY {key} {digest}\n')
    assert mirror_tool.ready_digest(operator, 'geometry', 'geo_original_0000') == json.loads(
        drive.get('geo_original_0000.json'))['sha256']
    assert mirror_tool.ready_digest(operator, 'geometry', 'missing', wait=0) is None
    # A stale announcement must fall back to the actual Drive receipt.
    with (operator / 'heads_test_attempt1.log').open('a') as log:
        other = json.loads(drive.get('geo_original_0000.json'))['sha256']
        log.write(f'CHECKPOINT_READY dgcnn_original_0000 {other}\n')

    expected = {f.name:f.read_bytes() for f in drive.folder.iterdir()}
    acks = {}
    def cli(cmd, **kwargs):
        op, paths = cmd[1], cmd[4:]
        if op=='ls':
            out = '\n'.join(p.name for p in drive.folder.iterdir())
        elif op=='download':
            src,dest = paths
            Path(dest).write_bytes(drive.get(Path(src).name))
            out = ''
        else:
            assert op=='upload'
            src,dest = paths
            if '/host_ack/' in dest:
                acks[Path(dest).name]=Path(src).read_bytes()
            else:
                drive.put(Path(dest).name,Path(src).read_bytes())
            out = ''
        return subprocess.CompletedProcess(cmd,0,out,'')
    monkeypatch.setattr(subprocess,'run',cli)
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**kw:f'[{session}] {endpoint} | Hardware: L4')
    argv = ['mirror','--operator',str(operator),'--mirror',str(tmp_path/'host')]
    if transport != 'files':
        from scripts import stream_cloudfixer_scan as stream
        attempts = []
        def receive(session_name, endpoint_name, remote, ack_root, delivery_hash, deadline, items, verify):
            assert session_name == session and endpoint_name == endpoint and delivery_hash == sha(delivery)
            attempts.append(True)
            if transport == 'fallback':
                raise stream.ReadbackDisconnected('test dropped connection')
            for item in items:
                receipt = drive.get(item[0]+'.json')
                digest = json.loads(receipt)['sha256']
                blob = drive.get('data_'+digest+'.npz')
                assert verify(item, receipt, blob) == digest
                if len(attempts) == 1:
                    raise stream.ReadbackDisconnected('lost after host seal')
                acks[item[0]+'_'+digest+'.ok'] = digest.encode()
        monkeypatch.setattr(stream, 'receive', receive)
        argv.append('--stream')
    monkeypatch.setattr(sys,'argv',argv)
    mirror_tool.main()
    confirmed = set(json.loads(acks['restored.json']))
    confirmed.update(k.rsplit('_', 1)[0] for k in acks if k.endswith('.ok'))
    assert confirmed == {('geo' if h == 'point2vec' else h)+'_original_0000' for h in scan.HEADS}
    for f in drive.folder.iterdir():
        if f.name!='run_delivery.json':
            f.unlink()
    acks.clear()
    mirror_tool.main()
    assert len(json.loads(acks['restored.json']))==5
    assert {f.name:f.read_bytes() for f in drive.folder.iterdir()}==expected


def test_stream_reads_exact_drive_bytes_and_waits_for_host_durability(tmp_path):
    import base64
    import time
    from cloudfixer_store import sha
    from scripts.stream_cloudfixer_scan import serve

    drive, host = MountStore(tmp_path/'drive'), MountStore(tmp_path/'host')
    acks = tmp_path/'acks'
    acks.mkdir()
    delivery = canonical({'run_id':'scan-stream-test'})
    drive.put('run_delivery.json', delivery)
    (acks/'ready').write_text(sha(delivery))
    ids, labels = np.arange(2), np.array([3, 7])
    key, head = 'pointmae_original_0000', 'pointmae'
    scan.publish(drive, key, ids=ids, labels=labels, pointmae=np.zeros((2,3,15)))
    receipt = drive.get(key+'.json')
    digest = json.loads(receipt)['sha256']
    ack = acks/(key+'_'+digest+'.ok')
    def answer(message):
        if message == 'SCAN_READY '+sha(delivery):
            return key
        marker, receipt64, blob64 = message.split()
        assert marker == 'SCAN_BLOCK' and not ack.exists()
        assert base64.b64decode(receipt64, validate=True) == receipt
        blob = base64.b64decode(blob64, validate=True)
        assert blob == drive.get('data_'+digest+'.npz')
        assert mirror_tool.seal(host,key,receipt,blob,ids,labels,head,None) == digest
        return digest+' END'
    def disconnect(message):
        if message.startswith('SCAN_READY '):
            return key
        raise ConnectionError('lost before host reply')
    with pytest.raises(ConnectionError):
        serve(str(drive.folder),str(acks),sha(delivery),time.time()+10,disconnect)
    assert not ack.exists()
    def reject(message):
        return key if message.startswith('SCAN_READY ') else 'incorrect END'
    with pytest.raises(ValueError,match='rejected'):
        serve(str(drive.folder),str(acks),sha(delivery),time.time()+10,reject)
    assert not ack.exists()
    serve(str(drive.folder),str(acks),sha(delivery),time.time()+10,answer)
    assert ack.read_text()==digest and host.get(key+'.json')==receipt


@pytest.mark.parametrize('fault', ['socket', 'invalid_block'])
def test_stream_reconnects_only_on_transport_failures(monkeypatch, fault):
    import sys
    import time
    from types import SimpleNamespace
    from scripts import stream_cloudfixer_scan as stream

    captured = []
    def send(_):
        if fault == 'socket':
            raise OSError('simulated socket drop')
    class Runtime:
        kernel_id = 'verifier'
        kernel_client = SimpleNamespace(_manager=SimpleNamespace(client=SimpleNamespace(input=send)))
        def __init__(self, *args):
            pass
        def execute_code(self, code, allow_stdin, stdin_hook, timeout):
            stdin_hook({'content':{'prompt':'SCAN_READY delivery'}})
            stdin_hook({'content':{'prompt':'SCAN_BLOCK e30= eA=='}})
        def stop(self, shutdown_kernel=False):
            captured.append(shutdown_kernel)
    session = SimpleNamespace(endpoint='owned',url='url',token='unused',kernel_id='science')
    monkeypatch.setitem(sys.modules,'colab_cli.common',
                        SimpleNamespace(state=SimpleNamespace(get_session=lambda _:session)))
    monkeypatch.setitem(sys.modules,'colab_cli.runtime',SimpleNamespace(ColabRuntime=Runtime))
    def reject(*_):
        raise ValueError('invalid scientific payload')
    expected = stream.ReadbackDisconnected if fault == 'socket' else ValueError
    with pytest.raises(expected):
        stream.receive('session','owned','drive','ack','delivery',time.time()+10,
                       iter([('geo_original_0000',)]),reject)
    assert captured == [True]
