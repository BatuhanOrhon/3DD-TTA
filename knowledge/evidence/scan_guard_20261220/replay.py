"""Check the training-only local bound experiment without loading models or a GPU."""
import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from knowledge.evidence.scan_pca_20261219.replay import archive
from . import evaluate as e, analysis

HERE = Path(__file__).parent


def recount(main, previous, failed, legacy):
    with TemporaryDirectory() as folder:
        for panel in ('pilot','completion','repeat'):
            key = 'pilot.zip' if panel=='repeat' else 'training_'+panel+'.zip'
            (Path(folder)/(panel+'.zip')).write_bytes(main.read('proof/'+key))
        data = e.a.inputs(Path(folder))
    result = e.recount(main.read,data,previous.read)
    cfg,scores,_,_,costs = result
    outputs = e.reports(result,data)
    for key,blob in outputs.items():
        if e.g.checked(main.read,key)!=blob:
            raise ValueError('Archive summary differs from logits')
    outputs.update(analysis.paired(result,data))
    outputs['historical_l4.csv'] = analysis.historical(legacy)
    if (sum(map(len,costs.values()))!=56 or len(scores)!=22*3*12
            or cfg['boot']!=e.REFERENCE['boot']):
        raise ValueError('Unexpected coverage')
    with np.load(io.BytesIO(e.g.checked(failed.read,'repeat_rotation_00.npz')),allow_pickle=False) as first, \
            np.load(io.BytesIO(e.g.checked(main.read,'repeat_rotation_00.npz')),allow_pickle=False) as fixed:
        for k in ('ids','keys','labels','raw_sha','producer_boot'):
            np.testing.assert_array_equal(first[k],fixed[k])
        for key in ('source','zero'):
            for x,y in zip(first['logits'],fixed['logits']):
                np.testing.assert_array_equal(e.a.decisions(x)[key],e.a.decisions(y)[key])
        np.testing.assert_array_equal(first['accepted'][:,0],fixed['accepted'][:,0])
        if np.array_equal(first['logits'][:,1:3],fixed['logits'][:,1:3]):
            raise ValueError('Expected the recorded normalization mismatch')
    return {k:b.replace(b'\r\n',b'\n') for k,b in outputs.items()},costs


def replay(root,legacy):
    e.p.require_repeat()
    receipt,failed = [json.loads((HERE/name).read_bytes()) for name in ('receipt.json','failed.json')]
    with archive(root,receipt) as main, archive(root,e.REFERENCE) as prior, archive(root,failed) as first:
        outputs,_ = recount(main,prior,first,legacy)
        for name,blob in outputs.items():
            if (HERE/name).read_bytes()!=blob:
                raise ValueError('Different evidence for '+name)
            print('MATCH',name)
    print('SCAN_GUARD_REPLAY_VERIFIED')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('.'))
    cli.add_argument('--legacy',type=Path)
    args = cli.parse_args()
    replay(args.root,args.legacy or args.root)
