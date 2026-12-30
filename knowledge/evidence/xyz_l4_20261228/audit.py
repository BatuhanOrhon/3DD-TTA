"""Reproduce the fixed masks from raw data before selecting any L4 examples."""
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from knowledge.evidence.xyz_joint_classify_20261226.report import KINDS
from knowledge.evidence.xyz_repair_20261226.rules import spatial, RULE
from knowledge.evidence.xyz_session_20261227.filter_margin import archive
from knowledge.evidence.xyz_transfer_20261226.verify import inputs

ROOT = Path(__file__).resolve().parent
BASE = Path('result/preparation/xyz_joint_classify_20261226')
FILES = ('xyz_pose52_20261228/t4/receipt.json', 'xyz_repair_20261226/receipt_modelnet_equal.json',
         'xyz_transfer_20261226/receipt_modelnet.json', 'xyz_time_20261227/t4/receipt.json',
         'xyz_short_20261227/t4/receipt.json')


def block(z, ds, k):
    with np.load(BytesIO(z.read(ds+'/'+k+'.npz')), allow_pickle=False) as f:
        return dict(f)


def score(b, m):
    z = b['logits'][:, list(b['methods']).index(m)]
    assert np.isfinite(z).all()
    return z


def digest(data):
    return sha256(data).hexdigest()


def audit(ds, archives, pack):
    ref = ROOT.parent/'xyz_joint_20261226'
    raw = pack.read(ds+'_dev.zip')
    for item in ('split','receipt'):
        name = ds+'_'+item+'.json'
        assert pack.read(name)==(ref/name).read_bytes()
    receipt = json.loads(pack.read(ds+'_receipt.json'))
    assert digest(raw)==receipt['archive_sha256'] and len(raw)==receipt['bytes']
    with ZipFile(BytesIO(raw)) as z:
        assert z.testzip() is None and {k:digest(z.read(k)) for k in z.namelist()}==receipt['payloads']
    cfg = [json.loads(z.read(ds+'/config.json')) for z in archives]
    pose, eq, transfer, early, late = cfg
    ids,y = inputs(ds,BASE/'unpacked',transfer,None)
    assert eq['rule']==RULE and eq['states']==transfer['states'] and eq['cf']['n_update']==30
    assert pose['states']==early['states']==late['states']==transfer['frozen_heads']
    assert pose['prior']==early['prior']==late['prior']==eq['states'][0]
    assert pose['seed']==early['seed']==late['seed']==20261226
    assert 'half_60' not in early['methods'] and 'half_60' in late['methods']
    stride = 9840 if ds=='modelnet' else 2309
    for c in cfg:
        assert c['inputs']==pose['inputs'] and tuple(c['kinds'])==KINDS and c['severity']==5 and c['stride']==stride
    assert pose['ids']==eq['ids']==transfer['ids']==ids.tolist()
    assert sorted(early['ids']+late['ids'])==ids.tolist()
    checks, masks, counts = {}, {}, {}
    with np.load(BytesIO(raw)) as panel:
        for j,k in enumerate(KINDS):
            rows = [block(z,ds,k) for z in archives]
            for c,b in zip(cfg,rows):
                ix=np.searchsorted(ids,c['ids'])
                for key,v in [('ids',ids),('labels',y),('keys',ids+j*stride)]:
                    np.testing.assert_array_equal(b[key],v[ix])
                assert str(b['condition'])==k and str(b['dataset'])==ds
                assert list(b['methods'])==c['methods']
            for m in ('CF30','aligned'):
                np.testing.assert_array_equal(score(rows[1],m),score(rows[2],m))
            keep=np.stack([spatial(q)[0] for q in panel[k]])
            change=~keep.all(1)
            np.testing.assert_array_equal(change,rows[1]['changed'])
            np.testing.assert_array_equal(score(rows[1],'cf_filtered')[~change],score(rows[2],'CF30')[~change])
            masks[k]=digest(keep.tobytes())
            counts[k]=int(change.sum())
            # First and last training ID in each nonempty stratum, independent of scores.
            if k in ('original','rotation','background','upsampling') or change.any():
                sample=[]
                for flag in (False, True):
                    group=ids[change==flag]
                    if len(group) and (flag or k in ('original','rotation','background','upsampling')):
                        sample.extend(np.unique(group[[0,-1]]).tolist())
                checks[k]=sorted(sample)
    assert counts['original']==0 and sum(counts.values())=={'modelnet':92,'scan':123}[ds]
    return dict(masks=masks,counts=counts,parity=checks,half_missing=early['ids'],prior=pose['prior'],
                states=pose['states'],batch_cf_raw=transfer['batch'],inputs=pose['inputs'])


if __name__=='__main__':
    assert __debug__
    with ExitStack() as stack:
        archives=[stack.enter_context(archive(f)) for f in FILES]
        pack=stack.enter_context(ZipFile(BASE/'inputs.zip'))
        assert pack.testzip() is None and all(z.testzip() is None for z in archives)
        result={ds:audit(ds,archives,pack) for ds in ('modelnet','scan')}
        assert digest((BASE/'inputs.zip').read_bytes())==result['modelnet']['inputs']==result['scan']['inputs']
        print(json.dumps(result,indent=2))
