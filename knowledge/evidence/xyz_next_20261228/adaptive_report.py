"""Object-paired fixed and adaptive comparisons, conditional on the registered calibration."""
import json
import sys

import numpy as np

from . import adaptive as a
from .audit import KINDS, csv_text, save, sha
from .score import shuffles
from .verify import PREP,ROOT

DISCRETE={'T':('t60','t40'),'T7':('t60','t40n7'),'N':('t60','n4')}
RIVALS={'T':('t60','t40','t60n9','t40n9'),'T7':('t60','t40','t40n7','t60n7'),
        'N':('t60','n4','merged'),'amplitude':('t60','half','full','shuffled','energy')}


def comparisons(ds,hit,cost,calls):
    n=len(hit['t60'])
    rng=np.random.default_rng(20261227)
    draws=rng.multinomial(n,np.full(n,1/n),size=10000)/n
    for test,baselines in RIVALS.items():
        if test not in hit:continue
        expected={}
        if test in DISCRETE:
            left,right=DISCRETE[test]
            choice=cost[test]['choice']
            np.testing.assert_array_equal(hit[test],np.where(choice,hit[right],hit[left]))
            profiles,rows=shuffles(choice,20261227,10000)
            for name,p,sim in [('profile',choice.mean(0),profiles),('row',choice.mean(),rows)]:
                expectation=(1-p)*hit[left]+p*hit[right]
                means=np.where(sim,hit[right],hit[left])[:,:,1:].mean((1,2))
                expected[name]=expectation,np.percentile(100*means,[2.5,97.5])
            if test=='T':
                for fixed in ('t40','t60'):
                    expected['budget_'+fixed]=((1-choice.mean())*hit[fixed]+choice.mean()*hit[fixed+'n9'],['',''])
        for base in (*baselines,*expected):
            reference,interval=expected[base] if base in expected else (hit[base],['',''])
            for group,cols in [('all15',slice(1,None)),('original',slice(0,1))]+[(name,slice(i,i+1)) for i,name in enumerate(KINDS[1:],1)]:
                x=hit[test][:,cols]
                y=reference[:,cols]
                delta=x-y
                lo,hi=np.percentile(100*(draws@delta.mean(1)),[2.5,97.5])
                both=(group=='all15' and base in expected)
                yield dict(dataset=ds,group=group,policy=test,control=base,n=x.size,correct=x.sum(),
                           reference=y.sum(),diff_pp=100*delta.mean(),lo=lo,hi=hi,
                           gain='' if base in expected else int((delta>0).sum()),
                           loss='' if base in expected else int((delta<0).sum()),
                           calls=calls[test][:,cols].mean(),p025=interval[0] if both else '',
                           p975=interval[1] if both else '',relative_speedup_pct='' if base in expected else
                           100*(1-cost[test]['seconds'][:,cols].sum()/cost[base]['seconds'][:,cols].sum()))


def report(rid):
    rec=json.loads((ROOT/(rid+'.json')).read_bytes())
    assert rec['module']=='adaptive' and rec['status']=='complete'
    results,calib,actions,timing=[],[],[],[]
    for ds,domain in rec['domains'].items():
        base=PREP/rid/ds
        cfg=json.loads((base/'config.json').read_bytes())['extra']
        v=[np.array(cfg['samples'][k]).transpose(1,0,2) for k in ('modelnet','scan')]
        try:
            knots=a.calibration(*v)
        except ValueError:
            assert not cfg['calibrated'] and not cfg['policies']
            knots=None
        if knots is not None:
            np.testing.assert_array_equal(knots,cfg['knots'])
        for name,values in zip(cfg['stress'],np.array(cfg['nuisance'][ds]).T):
            calib.append(dict(dataset=ds,stress=name,n=len(values),median=np.median(values),
                              T60='' if knots is None else int((values>=knots[1:].mean()).sum()),
                              N8='' if knots is None else int((values>=knots[:2].mean()).sum())))
        names=tuple(a.FIXED)+tuple(cfg['policies'])
        items=[]
        for k in KINDS:
            file=base/(k+'.npz')
            assert sha(file)==domain['blocks'][k]
            with np.load(file,allow_pickle=False) as b:
                def join(x):
                    return np.concatenate([b[x],b['adaptive_'+x]],axis=1) if cfg['policies'] else b[x]
                action=join('action')
                grids=join('grid')
                hits=(join('logits').argmax(-1)==b['labels'][:,None]).astype(int)
                call,seconds,shared,peaks=map(join,('calls','seconds','shared','peak_mib'))
                assert np.isfinite(seconds).all() and (seconds>0).all() and np.isfinite(join('logits')).all()
                items.append((action,hits,call,seconds,peaks))
                for i,key in enumerate(b['keys']):
                    for j,name in enumerate(names):
                        t,n,amp=action[i,j]
                        grid=a.schedule(int(t),int(n))
                        np.testing.assert_array_equal(grids[i,j],[*grid,*([-1]*(10-len(grid)))])
                        assert call[i,j]==n+1+int(name in ('T','N','T7','amplitude') and not shared[i,j])
                        if name in cfg['policies']:
                            actions.append(dict(dataset=ds,condition=k,key=key,H=b['H'][i],V=b['V'][i],policy=name,
                                    T=int(t),N=int(n),amplitude=amp,grid='/'.join(map(str,grid)),calls=call[i,j],
                                    shared=int(shared[i,j]),seconds=seconds[i,j],correct=hits[i,j]))
        action,hits,calls,times,peaks=(np.stack(t,axis=1) for t in zip(*items))
        active,cost,budget={},{},{}
        for j,name in enumerate(names):
            active[name]=hits[:,:,j]
            budget[name]=calls[:,:,j]
            x=times[:,:,j]
            cost[name]=dict(seconds=x)
            if name in DISCRETE:
                cost[name]['choice']=action[:,:,j,1]==4 if name=='N' else action[:,:,j,0]==40
            timing.append(dict(dataset=ds,arm=name,n=x.size,seconds=x.sum(),mean_ms=1000*x.mean(),
                       p95_ms=1000*np.percentile(x,95),peak_mib=peaks[:,:,j].max(),calls=budget[name].sum()))
        results.extend(comparisons(ds,active,cost,budget))
        print(ds,cfg.get('knots'),np.median(np.array(cfg['samples'][ds])[:,2],axis=0))
    for name,rows in [('calibration',calib),('actions',actions),('adaptive',results),('timing',timing)]:
        if rows:save(rid+'_'+name+'.csv',csv_text(rows))


if __name__=='__main__':
    assert __debug__
    report(sys.argv[1])
