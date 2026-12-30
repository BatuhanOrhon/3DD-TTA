"""Check the SCD reference mask against unfiltered rows and summarize actual movement and cost."""
import csv
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from .audit import KINDS, ROOT, csv_text, panel, save, sha
from .filters import selections
from .masks import readers, x
from .scd import MAIN, PROTECT
from .verify import PREP


def neighbors(cloud, full, keep, direct):
    # Measure the eighth distance in raw coordinates, before the two normalizations diverge.
    reference=full&keep
    indices=np.flatnonzero(keep)[direct]
    selected=cloud[reference]
    assert len(selected)>=9 and len(indices)>=9
    before,after=[cKDTree(data).query(selected,9)[0][:,-1] for data in (cloud[full],selected)]
    assert np.all(after>=before)
    return len(selected),int((after>before).sum()),int(np.array_equal(indices,np.flatnonzero(reference)))


def report(rid, adaptive):
    run, control = [json.loads((ROOT/(r+'.json')).read_bytes()) for r in (rid,adaptive)]
    assert run['mode']=='protect' and control['module']=='adaptive'
    for r in (run,control):
        assert r['status']=='complete' and r['panel']=='pilot' and r['boot']==run['boot']
    reader=readers()[0]
    arms=MAIN+PROTECT
    movement,paired,reference=[],[],[]
    for ds,domain in run['domains'].items():
        folder=PREP/rid/ds
        parts=[]
        with panel(ds) as data:
            for kind in KINDS:
                f=folder/(kind+'.npz')
                g=PREP/adaptive/ds/f.name
                assert sha(f)==domain['blocks'][kind] and sha(g)==control['domains'][ds]['blocks'][kind]
                with np.load(f,allow_pickle=False) as z,np.load(g,allow_pickle=False) as a:
                    assert tuple(z['methods'])==arms and (z['calls']==9).all()
                    np.testing.assert_array_equal(z['keys'],a['keys'])
                    np.testing.assert_array_equal(z['logits'][:,arms.index('estimate')],a['logits'][:,list(a['methods']).index('t60')])
                    assert (z['backward']==[8 if m=='latent_grad' else 0 for m in arms]).all()
                    assert (z['step_rms'][:,0]==0).all() and (z['cumulative_max'][:,0]==0).all()
                    raw=data[kind]
                    points,kept=z['points'],z['retained']
                    checks=[]
                    for j,(uid,key) in enumerate(zip(z['ids'],z['keys'],strict=True)):
                        i,=np.flatnonzero(data['ids']==uid)
                        cloud=raw[i]
                        counts={}
                        for name,keep,_ in selections(cloud):
                            _,mask,_=x.read_input(cloud[keep],0,kind,int(key),reader,'cpu')
                            counts[name]=(keep.sum(),int(mask.sum()))
                            if name=='plain':
                                full=mask[0].numpy()
                            if name=='sor2':
                                ref=(len(cloud),int((full&keep).sum()))
                                checks.append(neighbors(cloud,full,keep,mask[0].numpy()))
                        expected=[counts['gate8']]*len(MAIN)+[counts['plain'],counts['sor2'],ref]
                        np.testing.assert_array_equal(np.column_stack((points[j],kept[j])),expected)
                    n,larger,same=np.sum(checks,axis=0)
                    reference.append(dict(dataset=ds,condition=kind,clouds=len(checks),same_order=same,
                                          kept=n,larger_radius=larger))
                    parts.append(tuple(z[k] for k in ('step_rms','cumulative_max','backward','filter_sec','points','retained')))
        steps,shift,back,filters,length,valid=map(np.concatenate,zip(*parts))
        assert np.isfinite(steps).all() and np.isfinite(shift).all() and (valid>=9).all()
        for j,m in enumerate(arms):
            movement.append(dict(dataset=ds,method=m,n=len(steps),backward=back[:,j].sum(),
                filter_s=filters[:,j].sum(),points=length[:,j].sum(),valid=valid[:,j].sum(),
                mean_step_rms=steps[:,j].mean(),max_cumulative=shift[:,j].max(),
                mean_final_max=shift[:,j,-1].mean(),**domain['costs'][m]))
        with (folder/'paired.csv').open() as stream:
            paired.extend(r for r in csv.DictReader(stream) if r['group'] in ('all15','original','no_background'))
        print(ds,len(steps),'inputs,',back.sum(),'backward passes')
    save(rid+'_scd.csv',csv_text(movement))
    save(rid+'_paired.csv',csv_text(paired))
    save(rid+'_reference.csv',csv_text(reference))


if __name__=='__main__':
    assert __debug__
    report(*sys.argv[1:])
