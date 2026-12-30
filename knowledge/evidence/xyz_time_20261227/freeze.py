"""Seal the CPU fit, decisions and one matched permutation before GPU scoring."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from .selector import choose, NAMES, TIMES
from .train import KINDS, HERE, ROOT, digest


def freeze(root, dest):
    cfg = json.loads((root/'config.json').read_bytes())
    assert cfg['source']==json.loads((HERE/'source_receipt.json').read_bytes())['sha256']
    assert cfg['target']==digest(HERE/'target.json') and cfg['times']==list(TIMES)
    assert cfg['names']==list(NAMES) and cfg['threshold']==.5 and cfg['none']==80
    assert all(digest(root/k)==v for k,v in cfg['outputs'].items())
    assert all(digest(HERE/k)==v for k,v in cfg['files'].items())
    log = root.with_suffix('.log')
    assert log.read_text().splitlines()[-1].endswith(' '+digest(root/'config.json'))
    arc = root.with_suffix('.zip')
    with ZipFile(arc,'x',compression=ZIP_DEFLATED) as z:
        for f in sorted(root.iterdir()):
            z.write(f,f.name)
        z.write(log,'stdout.log')
        for k in cfg['files']:
            z.write(HERE/k,'source/'+k)
    with ZipFile(arc) as z:
        assert z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in root.iterdir())
    policy = dict(kinds=KINDS,names=NAMES,times=TIMES,fit=digest(arc),file=str(arc))
    for ds in ('modelnet','scan'):
        with np.load(root/(ds+'_policy.npz'),allow_pickle=False) as a:
            ids = json.loads((ROOT/'xyz_direction_20261227/ids.json').read_bytes())[ds]
            assert a['ids'].tolist()==ids and tuple(a['kinds'])==KINDS and tuple(a['names'])==NAMES
            assert tuple(a['times'])==TIMES and (a['seconds']>0).all()
            idx,missing = choose(a['probabilities'])
            np.testing.assert_array_equal(idx,a['chosen'])
            np.testing.assert_array_equal(missing,a['missing'])
            np.testing.assert_array_equal(idx[np.arange(len(KINDS))[:,None],a['order']],a['shuffled'])
            assert (np.sort(a['order'],axis=1)==np.arange(len(ids))).all()
            policy[ds]=dict(ids=ids,chosen=idx.tolist(),missing=missing.astype(int).tolist(),order=a['order'].tolist())
    with (dest/'policy.json').open('x') as f:
        json.dump(policy,f,separators=(',',':'))
        f.write('\n')
    for k in ('config.json','audit.csv','histogram.csv'):
        with (dest/('fit_'+k)).open('xb') as f:
            f.write((root/k).read_bytes())
    print('FROZEN',arc,policy['fit'],digest(dest/'policy.json'))


if __name__=='__main__':
    freeze(*map(Path,sys.argv[1:]))
