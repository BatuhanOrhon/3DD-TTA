"""Compare one new t60 pose arm to t60 pose-off, t80 pose and archived CF controls."""
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.xyz_pose_20261227.verify import ARCHIVE, EXTERNAL, check_pilot, digest, csv_text
from . import worker as w


def external(ds,parts,transfer):
    arc = transfer.with_name(transfer.name+'_complete.zip')
    assert digest(arc)==ARCHIVE
    linked = w.paired_blocks(ds,parts)
    with ZipFile(arc) as z:
        cfg = json.loads(z.read(ds+'/config.json'))
        assert cfg['inputs']==w.x.INPUT and cfg['prior']==w.x.source.AUTHOR_STATES['prior']
        assert cfg['noise']==0 and cfg['readout']=='t0' and cfg['guidance']=='gradient .1 / 1.2'
        assert cfg['severity']==5 and cfg['cf']['vote']==1 and cfg['cf']['rotation']==.02
        assert json.loads(z.read(ds+'/environment.txt'))['gpu']=='Tesla T4'
        for k,b in linked.items():
            file = ds+'/'+k+'.npz'
            assert z.read(file)==(transfer/file).read_bytes()
            with np.load(transfer/file,allow_pickle=False) as a:
                assert tuple(a['methods'])==(*EXTERNAL,'F','observed','noPCA')
                for tag in ('ids','labels','keys'):
                    np.testing.assert_array_equal(a[tag],b[tag])
                b['methods'] = (*b['methods'],*EXTERNAL,'surface50_t80','off80')
                b['logits'] = np.concatenate((b['logits'],a['logits'][:,[0,1,2,3,5]]),axis=1)
    return linked


def run(root,old,dest,transfer):
    data,rec = check_pilot(root,old,dest,w)
    rec['external'] = ARCHIVE
    rows = []
    for ds,parts in data.items():
        linked = external(ds,parts,transfer)
        results = w.pilot.paired(root.name,ds,linked)
        for name,content in results.items():
            out = dest/(ds+'_external_'+name)
            with out.open('x') as f:
                f.write(content)
            rec['domains'][ds]['csv'][out.name] = digest(out)
        for group,keys in [('original',['original']),('all15',w.KINDS[1:]),('rotation',['rotation']),
                           ('other14',[k for k in w.KINDS[1:] if k!='rotation'])]:
            angles = np.concatenate([linked[k]['angle'][:,0] for k in keys])
            z = np.concatenate([linked[k]['logits'] for k in keys])
            pred = z.argmax(-1)
            hit = pred==np.concatenate([linked[k]['labels'] for k in keys])[:,None]
            moved = angles>0
            same = pred[:,0]==pred[:,1]
            assert same[~moved].all()
            rows.append(dict(dataset=ds,group=group,n=len(angles),accepted=int(moved.sum()),
                mean_angle_accepted=float(angles[moved].mean()) if moved.any() else '',
                changed_top1=int((~same).sum()),rejected_top1_mismatch=int((~same & ~moved).sum()),
                max_rejected_logit_delta=float(np.abs(z[~moved,0]-z[~moved,1]).max(initial=0))))
            names = linked['original']['methods']
            for r in csv.DictReader(results['paired.csv'].splitlines()):
                if r['group']!=group:continue
                a,b=hit[:,0],hit[:,names.index(r['control'])]
                assert int(r['gain'])==(a&~b).sum() and int(r['loss'])==(b&~a).sum()
                assert abs(float(r['diff_pp'])-(a.sum()-b.sum())*100/a.size)<1e-8
            if group=='all15':
                print(ds,names,100*hit.mean(0),rows[-1])
    with (dest/'motion.csv').open('x') as f:
        f.write(csv_text(rows))
    rec['motion'] = digest(dest/'motion.csv')
    with (dest/'receipt.json').open('x') as f:
        json.dump(rec,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
