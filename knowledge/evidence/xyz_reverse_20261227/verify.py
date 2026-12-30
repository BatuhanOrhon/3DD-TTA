"""Recount complementary rows and join existing no-pose nine-call and CF outputs."""
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

from knowledge.evidence.xyz_time_20261227.verify import check_pilot,digest,read
from knowledge.evidence.xyz_pose_20261227.verify import ARCHIVE,EXTERNAL
from . import worker as w

FIXED = 'a8ecc194763c115c344f4f71aed7e4893c530f3d55e9608a65cde1e787f06e5a'
NAMES = ('zero9','half9','full9',*EXTERNAL)


def join(parts,ds,fixed,transfer):
    combined = {}
    with ZipFile(fixed.with_name(fixed.name+'_complete.zip')) as z1, ZipFile(transfer.with_name(transfer.name+'_complete.zip')) as z2:
        for archive in (z1,z2):
            cfg = json.loads(archive.read(ds+'/config.json'))
            assert cfg['prior']==w.x.source.AUTHOR_STATES['prior'] and cfg['inputs']==w.x.INPUT
            assert json.loads(archive.read(ds+'/environment.txt'))['gpu']=='Tesla T4'
        for k,b in parts.items():
            name = ds+'/'+k+'.npz'
            assert (fixed/name).read_bytes()==z1.read(name) and (transfer/name).read_bytes()==z2.read(name)
            with np.load(fixed/name,allow_pickle=False) as a,np.load(transfer/name,allow_pickle=False) as c:
                take = np.searchsorted(a['ids'],b['ids'])
                assert tuple(a['methods'][4:])==('zero','half','full')
                assert tuple(c['methods'][:3])==EXTERNAL and c['methods'][-1]=='noPCA'
                for v in (a,c):
                    for field in ('ids','keys','labels'):
                        np.testing.assert_array_equal(v[field][take],b[field])
                np.testing.assert_array_equal(a['logits'][take,4].argmax(-1),c['logits'][take,-1].argmax(-1))
                logits = np.concatenate((b['logits'],a['logits'][take,4:],c['logits'][take,:3]),axis=1)
                combined[k] = dict(b,methods=(*b['methods'],*NAMES),logits=logits)
    return combined


def run(root,old,dest,fixed,transfer):
    assert digest(fixed.with_name(fixed.name+'_complete.zip'))==FIXED
    assert digest(transfer.with_name(transfer.name+'_complete.zip'))==ARCHIVE
    data,receipt = check_pilot(root,old,dest,w)
    receipt.update(fixed=FIXED,external=ARCHIVE)
    for ds,parts in data.items():
        combined = join(parts,ds,fixed,transfer)
        scores = w.pilot.contrasts(root.name,ds,combined,{'away10':NAMES,'damped10':NAMES})
        for k,v in scores.items():
            out = dest/(ds+'_previous_'+k)
            with out.open('x') as f:f.write(v)
            receipt['domains'][ds]['csv'][out.name]=digest(out)
        hit = np.stack([b['logits'].argmax(-1)==b['labels'][:,None] for b in combined.values()])[1:]
        methods = combined['original']['methods']
        assert hit.shape==(15,80 if ds=='modelnet' else 105,len(methods))
        for label in ('','previous_'):
            for row in csv.DictReader((dest/(ds+'_'+label+'paired.csv')).read_text().splitlines()):
                if row['group']!='all15':continue
                a,b = (hit[:,:,methods.index(row[k])] for k in ('method','control'))
                assert int(row['gain'])==(a&~b).sum() and int(row['loss'])==(b&~a).sum()
                assert abs(float(row['diff_pp'])-(a.sum()-b.sum())*100/a.size)<1e-8
        print(ds,methods,100*hit.mean((0,1)))
    with (dest/'receipt.json').open('x') as f:
        json.dump(receipt,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
