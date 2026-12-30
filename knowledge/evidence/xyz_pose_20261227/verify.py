"""Audit the B1 pose trial, archive correspondence, and alignment measurements."""
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np

from knowledge.evidence.xyz_time_20261227.verify import check_pilot, digest, read, csv_text
from . import worker as w

ARCHIVE = '3592870f2f119715a1238036e37903870a448ef91648ac0dd343d9c1c4d3b0a4'
EXTERNAL = ('aligned','CF9','CF30')


def linked(root,ds,parts):
    arc = root.with_name(root.name+'_complete.zip')
    assert digest(arc)==ARCHIVE
    with ZipFile(arc) as z, ZipFile(root/'source.zip') as code:
        assert z.read('source.zip')==(root/'source.zip').read_bytes()
        for name in ('knowledge/evidence/xyz_joint_classify_20261226/inference.py','cloudfixer_diffusion.py',
                     'cloudfixer_rotation.py','knowledge/evidence/cf9_components_20261223/geometry.py'):
            assert code.read(name)==Path(name).read_bytes()
        cfg = json.loads(z.read(ds+'/config.json'))
        assert cfg['inputs']==w.x.INPUT and cfg['prior']==w.x.source.AUTHOR_STATES['prior']
        assert cfg['policy']==w.POLICY and cfg['noise']==0 and cfg['readout']=='t0'
        assert cfg['guidance']=='gradient .1 / 1.2' and cfg['severity']==5
        assert cfg['cf']['vote']==1 and cfg['cf']['rotation']==.02
        assert json.loads(z.read(ds+'/environment.txt'))['gpu']=='Tesla T4'
        join,diff = {},[]
        for k,b in parts.items():
            path = root/ds/(k+'.npz')
            assert z.read(ds+'/'+k+'.npz')==path.read_bytes()
            with np.load(path,allow_pickle=False) as a:
                assert tuple(a['methods'])==(*EXTERNAL,'F','observed','noPCA')
                take = np.searchsorted(a['ids'],b['ids'])
                for tag in ('ids','keys','labels'):
                    np.testing.assert_array_equal(a[tag][take],b[tag])
                np.testing.assert_array_equal(a['moved'][take,0],b['moved'][:,2])
                za = a['logits'][take]
                diff.append(za[:,[5,3]].argmax(-1)!=b['logits'][:,[0,2]].argmax(-1))
                join[k] = dict(b,methods=(*w.METHODS,*EXTERNAL),logits=np.concatenate((b['logits'],za[:,:3]),axis=1))
    return join,np.stack(diff).sum((0,1)).tolist()


def movement(ds,parts):
    rows = []
    for group,keys in dict(original=['original'],all15=w.KINDS[1:],rotation=['rotation'],
                           other14=[k for k in w.KINDS[1:] if k!='rotation']).items():
        moved,rot,spent = [np.concatenate([parts[k][key] for k in keys]) for key in ('moved','rotations','pose_seconds')]
        angles = w.degrees(rot.astype(float))
        for i,m in enumerate(w.METHODS):
            use = moved[:,i]
            values = angles[use,i]
            rows.append(dict(dataset=ds,group=group,method=m,n=len(use),moves=int(use.sum()),
                coverage_pct=100*use.mean(),mean_angle=float(angles[:,i].mean()),
                median_if_moved=np.median(values) if len(values) else '',p95_if_moved=np.percentile(values,95) if len(values) else '',
                inner_steps=w.STEPS[i],pose_ms=spent[:,i].mean()*1000))
    return rows


def known(ds,b):
    rows = []
    for j,a in enumerate(w.ANGLES):
        for i,m in enumerate(w.METHODS):
            actual = b['recovery'][:,j,i]
            base = b['recovery'][:,j,0]
            rows.append(dict(dataset=ds,angle=a,method=m,n=len(actual),mean_error_deg=actual[:,0].mean(),
                median_error_deg=np.median(actual[:,0]),improved=int((actual[:,0]<base[:,0]-1e-4).sum()),
                worsened=int((actual[:,0]>base[:,0]+1e-4).sum()),mean_symmetric_cd=actual[:,1].mean(),
                delta_cd=(actual[:,1]-base[:,1]).mean()))
    return rows


def run(root,old,dest,transfer):
    data,receipt = check_pilot(root,old,dest,w)
    receipt.update(external=ARCHIVE,external_methods=EXTERNAL)
    move,geometry = [],[]
    for ds,parts in data.items():
        extended,diff = linked(transfer,ds,parts)
        joined = w.pilot.contrasts(root.name,ds,extended,{m:EXTERNAL for m in w.METHODS})
        sub = receipt['domains'][ds]
        sub['external_disagreements_off_surface']=diff
        sub['extra_denoiser_calls_known_angles']=len(w.ANGLES)*9*len(sub['ids'])
        move.extend(movement(ds,parts))
        geometry.extend(known(ds,parts['original']))
        print(ds,'archived off and surface disagreement',diff)
        for name in ('summary.csv','paired.csv','per_corruption.csv'):
            path=dest/(ds+'_external_'+name)
            with path.open('x') as f:f.write(joined[name])
            sub['csv'][path.name]=digest(path)
        labels = parts['original']['labels']
        hit = np.stack([b['logits'].argmax(-1)==labels[:,None] for b in extended.values()])[1:]
        methods = extended['original']['methods']
        for file in (dest/(ds+'_paired.csv'),dest/(ds+'_external_paired.csv')):
            for row in csv.DictReader(file.read_text().splitlines()):
                if row['group']=='all15':
                    a,b = (hit[:,:,methods.index(row[k])] for k in ('method','control'))
                    assert int(row['gain'])==(a&~b).sum() and int(row['loss'])==(b&~a).sum()
                    assert abs(float(row['diff_pp'])-(a.sum()-b.sum())*100/a.size)<1e-8
    for key,rows in [('movement',move),('recovery',geometry)]:
        path = dest/(key+'.csv')
        with path.open('x') as f:f.write(csv_text(rows))
        receipt[key]=digest(path)
    with (dest/'receipt.json').open('x') as f:
        json.dump(receipt,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
