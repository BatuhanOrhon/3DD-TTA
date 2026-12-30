"""Compare pose interventions, separating independent known rotations from classification."""
import json
import sys

import numpy as np

from .audit import KINDS, csv_text, save, sha
from .pose_study import ANGLES, GATES, GROUPS, methods, rot
from .verify import PREP, ROOT


def report(rid):
    receipt=json.loads((ROOT/(rid+'.json')).read_bytes())
    assert receipt['status']=='complete' and receipt['module']=='pose_study'
    arms=methods(receipt)
    summary,known,gates=[],[],[]
    for ds,domain in receipt['domains'].items():
        values=[]
        for k in KINDS:
            f=PREP/rid/ds/(k+'.npz')
            assert sha(f)==domain['blocks'][k]
            with np.load(f,allow_pickle=False) as b:
                assert tuple(b['methods'])==arms
                n=len(b['ids'])
                assert (b['calls']==[9]*7+[39]*3+[0]+[30]*4+[9]*5).all()
                matrices=b['matrices']
                np.testing.assert_allclose(np.linalg.det(matrices),1,atol=1e-5)
                deg=rot.rigid.degrees(matrices.astype('d'))
                a=b['applied']
                pred=b['logits']
                hits=(pred.argmax(-1)==b['labels'][:,None]).astype(int)
                for gate,proposal in GATES.items():
                    j,t=arms.index(gate),arms.index(proposal)
                    ref=np.where(a[:,j],t,0)
                    np.testing.assert_array_equal(pred[:,j],pred[np.arange(n),ref])
                    assert not (a[:,j]&~a[:,t]).any()
                np.testing.assert_array_equal(pred[:,0],pred[:,arms.index('terminal_off')])
                if k=='original':
                    rec=b['recovery']
                    assert rec.shape==(n,len(ANGLES),len(arms),8) and np.isfinite(rec).all()
                    for j,(angle,noise) in enumerate(ANGLES):
                        q=rec[:,j,0,4:7]
                        np.testing.assert_allclose(rec[:,j,0,0],angle,atol=1e-4)
                        for i,arm in enumerate(arms):
                            x=rec[:,j,i]
                            known.append(dict(dataset=ds,angle=angle,sigma=noise,arm=arm,n=n,
                                  med_deg=np.median(x[:,0]),p75_deg=np.percentile(x[:,0],75),
                                  improved=int((x[:,0]<angle-1e-5).sum()),active=int(x[:,2].sum()),
                                  med_cd=np.median(x[:,1]),mean_cd=x[:,1].mean(),target_deg=np.median(x[:,7]),
                                  identity_best=int((q.argmin(1)==0).sum()),decreasing=int((np.diff(q,axis=1)<0).all(1).sum()),
                                  cd_start=np.median(q[:,0]),cd_half=np.median(q[:,1]),cd_end=np.median(q[:,2])))
                values.append((hits,deg,a,b['cd52'],b['target_deg'],b['delta_rms']))
        groups={'rotation':['rotation'],'no_rotation':[k for k in KINDS[1:] if k!='rotation'],
                'all15':KINDS[1:],'original':['original']}
        result={}
        for label,kinds in groups.items():
            hit,degrees,active,loss,target,rms=[np.concatenate(v,axis=0) for v in
                zip(*(values[KINDS.index(k)] for k in kinds))]
            result[label]=hit.mean(0)
            for j,arm in enumerate(arms):
                selected=active[:,j]
                gain=loss[:,0]-loss[:,j]
                summary.append(dict(dataset=ds,group=label,arm=arm,n=len(hit),correct=hit[:,j].sum(),
                    active=selected.sum(),mean_deg=degrees[:,j].mean(),p75_deg=np.percentile(degrees[:,j],75),
                    mean_target_deg=target.mean(),mean_delta_rms=rms.mean(),mean_gain_cd52=gain.mean(),
                    improved_cd52=int((gain>0).sum()),worse_cd52=int((gain<0).sum())))
            for gate,proposal in GATES.items():
                i,j=arms.index(proposal),arms.index(gate)
                veto=active[:,i]&~active[:,j]
                diff=hit[:,i]-hit[:,0]
                gates.append(dict(dataset=ds,group=label,arm=gate,proposed=active[:,i].sum(),
                       accepted=active[:,j].sum(),rejected=veto.sum(),missed=int((veto&(diff>0)).sum()),
                       protected=int((veto&(diff<0)).sum()),deg_before=degrees[:,i].mean(),deg_after=degrees[:,j].mean()))
        wins=np.ones(len(arms),bool)
        for base in (arms.index('off'),arms.index('surface')):
            wins &= result['all15']>result['all15'][base]
            for k in ('no_rotation','original'):
                wins &= result[k]>=result[k][base]-.010000000001
        eligible=GROUPS['R0']+GROUPS['R1']+GROUPS['R4']+GROUPS['R5']
        print(ds,[arm for i,arm in enumerate(arms) if wins[i] and arm in eligible])
    for name,rows in [('pose',summary),('known',known),('gates',gates)]:
        save(rid+'_'+name+'.csv',csv_text(rows))


if __name__=='__main__':
    assert __debug__
    report(sys.argv[1])
