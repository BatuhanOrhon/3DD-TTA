"""Recount replication and test the two previously used ratios with identical B1 heads."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from knowledge.evidence.xyz_reverse_20261227.verify import join,FIXED,ARCHIVE,NAMES
from knowledge.evidence.xyz_time_20261227.verify import check_pilot, digest, csv_text
from . import worker as w
from .explore import TIME


def audit(root,fixed,first):
    assert digest(first.with_name(first.name+'_complete.zip'))==TIME
    rows=[]
    for line in (root/'stdout.log').read_text().splitlines():
        if ' RATIO_CONTROL ' not in line: continue
        row=json.loads(line.split(' RATIO_CONTROL ')[1])
        ds,k,i=row['dataset'],row['kind'],row['train_id']
        assert (k,i) in w.AUDIT[ds]
        z=np.asarray(row.pop('logits'),dtype=np.float32)
        with np.load(fixed/ds/(k+'.npz'),allow_pickle=False) as a,np.load(first/ds/(k+'.npz'),allow_pickle=False) as b:
            j,h=list(a['ids']).index(i),list(b['ids']).index(i)
            assert a['keys'][j]==b['keys'][h]
            old,new=a['logits'][j,0],b['logits'][h,12]
            rows.append(dict(row,older=int(old.argmax()),newer=int(new.argmax()),old_ratio_B1=int(z[0].argmax()),
                device_ratio_B1=int(z[1].argmax()),max_old_diff=float(np.abs(z[0]-old).max()),
                max_new_diff=float(np.abs(z[1]-new).max()),max_ratio_diff=float(np.abs(z[0]-z[1]).max())))
    assert len(rows)==len({(r['dataset'],r['kind'],r['train_id']) for r in rows})==5
    return rows


def run(root,old,dest,fixed,transfer,first):
    assert digest(fixed.with_name(fixed.name+'_complete.zip'))==FIXED
    assert digest(transfer.with_name(transfer.name+'_complete.zip'))==ARCHIVE
    data,rec=check_pilot(root,old,dest,w)
    rec.update(fixed=FIXED,external=ARCHIVE,discovery=TIME,parity_calls=90)
    rows=audit(root,fixed,first)
    with (dest/'parity.csv').open('x') as f:f.write(csv_text(rows))
    for ds,parts in data.items():
        merged=join(parts,ds,fixed,transfer)
        assert tuple(merged['original']['methods'])==(*w.METHODS,*NAMES)
        spec={m:NAMES for m in w.METHODS}
        scores=w.pilot.contrasts(root.name,ds,merged,spec)
        for k,v in scores.items():
            p=dest/(ds+'_previous_'+k)
            with p.open('x') as f:f.write(v)
            rec['domains'][ds]['csv'][p.name]=digest(p)
        hit=np.stack([b['logits'].argmax(-1)==b['labels'][:,None] for b in merged.values()])[1:]
        names=merged['original']['methods']
        assert hit.shape==(15,80 if ds=='modelnet' else 105,len(names))
        for p in (dest/(ds+'_paired.csv'),dest/(ds+'_previous_paired.csv')):
            for r in csv.DictReader(p.read_text().splitlines()):
                if r['group']=='all15':
                    a,b=(hit[:,:,names.index(r[k])] for k in ('method','control'))
                    assert int(r['gain'])==(a&~b).sum() and int(r['loss'])==(b&~a).sum()
                    assert abs(float(r['diff_pp'])-(a.sum()-b.sum())*100/a.size)<1e-8
        print(ds,names,100*hit.mean((0,1)))
    with (dest/'receipt.json').open('x') as f:
        json.dump(rec,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
