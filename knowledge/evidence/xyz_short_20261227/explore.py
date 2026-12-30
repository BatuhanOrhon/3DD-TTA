"""Post-hoc, within the 55 direction/time rows. Never treat these as a replication."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from knowledge.evidence.xyz_time_20261227 import worker as w
from knowledge.evidence.xyz_time_20261227.pilot import contrasts
from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text
from knowledge.evidence.xyz_reverse_20261227.verify import FIXED, ARCHIVE
from knowledge.evidence.xyz_pairs_20261227.pairs import geometry, coefficients, mix
from knowledge.evidence.xyz_joint_classify_20261226.worker import inputs, digest
from knowledge.evidence.xyz_joint_classify_20261226.inference import read_input,source
import torch

TIME = 'f25a00efc21cfc5e4db5cdc2b4aaece84cda76214a477932c9def56163da60a5'


def run(root, fixed, ref, folder, dest):
    for p,h in ((root,TIME),(fixed,FIXED),(ref,ARCHIVE)):
        assert digest(p.with_name(p.name+'_complete.zip'))==h
    reader=source.official_item(folder/'official')
    sensitivity=[]
    subgroup=[]
    for ds in ('modelnet','scan'):
        panel,_,_=inputs(folder,ds,False)
        parts={}
        old=json.loads((fixed/ds/'config.json').read_bytes())
        for k in w.KINDS:
            with np.load(root/ds/(k+'.npz'),allow_pickle=False) as a:
                parts[k]=dict(a)
        view,_=w.gather(ds,parts)
        chosen,missing,_=w.policy(ds,parts['original']['ids'])
        for j,k in enumerate(w.KINDS):
            b=parts[k]
            with np.load(fixed/ds/(k+'.npz'),allow_pickle=False) as a, np.load(ref/ds/(k+'.npz'),allow_pickle=False) as c:
                idx=np.searchsorted(a['ids'],b['ids'])
                for key in ('ids','labels','keys'):
                    np.testing.assert_array_equal(a[key][idx],b[key])
                    np.testing.assert_array_equal(c[key][idx],b[key])
                assert list(c['methods'][:3])==['aligned','CF9','CF30']
                assert list(a['methods'][4:])==['zero','half','full']
                for oldcol,newcol in ((4,7),(6,2)):
                    np.testing.assert_array_equal(a['logits'][idx,oldcol].argmax(-1),b['logits'][:,newcol].argmax(-1))
                y0=a['logits'][idx,0].argmax(-1)
                y1=b['logits'][:,12].argmax(-1)
                for i in np.flatnonzero(y0!=y1):
                    key=int(b['keys'][i])
                    cloud,mask,_=read_input(panel[k][idx[i]],0,k,key,reader,'cpu')
                    n,p,e=geometry(cloud[0].numpy(),mask[0].numpy())
                    draws=torch.randn(cloud.shape,generator=torch.Generator().manual_seed(key))[0].double().numpy()
                    variants=[]
                    for ratio in (w.REFERENCE_DATA['ratio'],old['ratio']):
                        _,rho=coefficients(w.REFERENCE_DATA[ds]['table'][str(n)],e,ratio)
                        if not variants:
                            np.testing.assert_allclose(rho,a['diagnostics'][idx[i],9:12],atol=1e-10)
                        variants.append(mix(draws,p,*rho[:2]).astype('f'))
                    delta=np.abs(variants[0]-variants[1])
                    sensitivity.append(dict(dataset=ds,kind=k,train_id=b['ids'][i],label=b['labels'][i],
                        older=y0[i],newer=y1[i],reference_ratio=w.REFERENCE_DATA['ratio'],device_ratio=old['ratio'],
                        changed_noise_coordinates=int((delta>0).sum()),max_abs_noise_delta=delta.max()))
                view[k]['methods']=(*view[k]['methods'],'half_80','aligned','CF9','CF30')
                view[k]['logits']=np.concatenate((view[k]['logits'],a['logits'][idx,5:6],c['logits'][idx,:3]),axis=1)
        panel.close()
        controls=('zero_80','zero_40','full_80','half_80','CF9','CF30')
        cmp=contrasts(root.name,ds,view,{'zero_60':controls,'full_40':controls,'full_selected':('full_120','full_40','CF30')})
        rows=list(csv.DictReader(cmp['paired.csv'].splitlines()))
        with (dest/(ds+'_explore.csv')).open('x') as f:
            f.write(csv_text([dict(row,analysis='post-hoc') for row in rows]))
        names=view['original']['methods']
        hit=np.stack([b['logits'].argmax(-1)==b['labels'][:,None] for b in view.values()])[1:]
        for group,sel in [('all',np.ones_like(missing[1:,:,0])),('none',missing[1:,:,0]),('cross',~missing[1:,:,0])]:
            for m in ('full_selected','full_first','full_40','full_80','zero_60','zero_80','half_80','CF9','CF30'):
                a=hit[:,:,names.index(m)][sel]
                subgroup.append(dict(dataset=ds,group=group,method=m,n=len(a),correct=int(a.sum()),accuracy_pct=100*a.mean()))
        for r in rows:
            if r['group']=='all15' and r['method']=='zero_60':
                print(ds,r['control'],r['gain'],r['loss'],*[round(float(r[q]),2) for q in ('diff_pp','lo','hi')])
    for name,rows in [('fallback',subgroup),('pair_parity',sensitivity)]:
        with (dest/(name+'.csv')).open('x') as f:f.write(csv_text(rows))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
