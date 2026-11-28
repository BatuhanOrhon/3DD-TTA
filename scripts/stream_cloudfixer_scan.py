"""Transport sealed Drive files through a separate Colab CLI connection on the same VM."""

import base64
import inspect
import time


class ReadbackDisconnected(Exception):
    pass


def serve(root_name, ack_name, delivery_hash, deadline, ask=input):
    import base64
    import hashlib
    import json
    import os
    from pathlib import Path
    import re
    import time
    import uuid

    root, acks = Path(root_name), Path(ack_name)
    if (hashlib.sha256((root / 'run_delivery.json').read_bytes()).hexdigest() != delivery_hash
            or (acks / 'ready').read_text().strip() != delivery_hash):
        raise ValueError('Readback delivery mismatch')
    key = ask('SCAN_READY ' + delivery_hash)
    while key != 'END':
        if not re.fullmatch(r'[a-z0-9_]{1,128}', key):
            raise ValueError('Invalid readback key')
        path = root / (key + '.json')
        while not path.is_file():
            if time.time() >= deadline:
                raise TimeoutError('Drive receipt deadline')
            time.sleep(.1)
        if not 0 < path.stat().st_size <= 4096:
            raise ValueError('Invalid receipt size')
        receipt = path.read_bytes()
        info = json.loads(receipt)
        digest = info['sha256']
        if (info['key'] != key or not re.fullmatch(r'[a-f0-9]{64}', digest)
                or not 0 < info['bytes'] <= 100_000_000):
            raise ValueError('Invalid Drive receipt')
        blob = root / ('data_' + digest + '.npz')
        if blob.stat().st_size != info['bytes']:
            raise ValueError('Invalid Drive payload size')
        encode = base64.b64encode
        packet = (b'SCAN_BLOCK ' + encode(receipt) + b' ' + encode(blob.read_bytes())).decode('ascii')
        accepted, next_key = ask(packet).split()
        if accepted != digest:
            raise ValueError('Host rejected the Drive block')
        target = acks / (key + '_' + digest + '.ok')
        temp = acks / ('.stream_' + uuid.uuid4().hex)
        try:
            temp.write_text(digest)
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
        key = next_key
    print('SCAN_STREAM_FINISHED', flush=True)


def receive(session_name, endpoint, root, acks, delivery_hash, deadline, items, verify):
    from colab_cli.common import state
    from colab_cli.runtime import ColabRuntime

    session = state.get_session(session_name)
    if session.endpoint != endpoint:
        raise ValueError('Unexpected Colab assignment')
    runtime = ColabRuntime(session.url, session.token)
    current = None
    verification_error = None
    separate = False
    try:
        client = runtime.kernel_client
        separate = bool(session.kernel_id and runtime.kernel_id and session.kernel_id != runtime.kernel_id)
        if not separate:
            raise ReadbackDisconnected('Separate verifier kernel unavailable')
        def answer(msg):
            nonlocal current, verification_error
            try:
                prompt = msg['content']['prompt']
                if prompt == 'SCAN_READY ' + delivery_hash and current is None:
                    reply = ''
                elif current is not None and prompt.startswith('SCAN_BLOCK '):
                    _, receipt, data = prompt.split(' ')
                    digest = verify(current, base64.b64decode(receipt, validate=True),
                                    base64.b64decode(data, validate=True))
                    reply = digest + ' '
                else:
                    raise ValueError('Unexpected Colab readback message')
                current = next(items, None)
                key = current[0] if current is not None else 'END'
            except Exception as exc:
                verification_error = exc
                raise
            client._manager.client.input(reply + key)
        code = (inspect.getsource(serve) + "\nfrom pathlib import Path\n"
                + "assert Path('/content/drive').is_mount()\n"
                + f'serve({root!r}, {acks!r}, {delivery_hash!r}, {deadline!r})')
        outputs = runtime.execute_code(code, allow_stdin=True, stdin_hook=answer,
                                       timeout=max(1, deadline - time.time()))
        if any(o.get('output_type') == 'error' for o in outputs):
            raise ValueError('Verifier kernel reported a Drive readback error')
        if not any('SCAN_STREAM_FINISHED' in o.get('text', '') for o in outputs):
            raise ReadbackDisconnected('Missing verifier completion message')
    except Exception as exc:
        if verification_error is not None:
            raise verification_error
        if isinstance(exc, ValueError):
            raise
        reason = 'Connection was lost' if 'Connection was lost' in str(exc) else type(exc).__name__
        raise ReadbackDisconnected(reason) from None
    finally:
        runtime.stop(shutdown_kernel=separate)
