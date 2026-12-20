"""Verify both SCD archives and compare independent workers on the same A100."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.scan_adapt_20261220 import audit
from . import scd

HERE = Path(__file__).parent


def differences(first,second):
    before,after = [scd.voxel.part(row,i) for row,i in (first,second)]
    info,changes = audit.repeated(before,after)
    (x,i),(y,j) = first,second
    np.testing.assert_array_equal(x['trace'][:,i,:,6:],y['trace'][:,j,:,6:])
    info['pm_changes'] = {h:sum(r['changed'] for r in changes if r['head']==h
                          and r['arm'] in ('lion0','lion1','lion2')) for h in audit.e.a.v.HEADS}
    info['max_abs_logit'] = float(np.abs(before['logits']-after['logits']).max())
    info['exact'] = all(np.array_equal(before[k],after[k]) for k in ('trace','accepted','metrics','logits'))
    return info


def compare(root):
    rows,configs,pids = [],[],[]
    for folder in (HERE,HERE/'repeat'):
        audit.replay(root,scd,folder=folder)
        receipt = json.loads((folder/'receipt.json').read_bytes())
        with audit.archive(root,receipt) as z:
            cfg = json.loads(z.read('config.json'))
            with ZipFile(io.BytesIO(z.read('proof/science.zip'))) as bundle:
                package = json.loads(bundle.read('package.json'))
                if any(audit.e.g.sha(bundle.read(k))!=v for k,v in package['sources'].items()):
                    raise ValueError('Source mismatch')
            if package.pop('run_id')!=cfg.pop('run_id') or cfg.pop('package')!=receipt['sha']:
                raise ValueError('Different job')
            configs.append((cfg,package))
            pids.append(int(next(s.split()[1] for s in z.read('stdout.log').decode().splitlines()
                                 if s.startswith('READY '))))
            with np.load(io.BytesIO(z.read(cfg['only_block'])),allow_pickle=False) as block:
                rows.append(dict(block))
    if configs[0]!=configs[1] or pids[0]==pids[1]:
        raise ValueError('Expected separate workers with the same settings and sources')
    a,b = rows
    out = dict(workers=pids,first=differences((a,2),(a,3)),second=differences((b,2),(b,3)),
               controlled_across=differences((a,2),(b,2)),native_across=differences((a,0),(b,0)))
    out['all_controlled_equal'] = all(out[k]['exact'] for k in ('first','second','controlled_across'))
    return (json.dumps(out,indent=2)+'\n').encode()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    report = compare(parser.parse_args().root)
    if report!=(HERE/'processes.json').read_bytes():
        raise ValueError('Different cross-process comparison')
    print('CONTROLLED_PASSES_EQUAL',json.loads(report)['all_controlled_equal'])
