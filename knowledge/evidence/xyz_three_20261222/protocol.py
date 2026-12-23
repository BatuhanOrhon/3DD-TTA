"""Zero-start two-arm comparison, with the same object order and timing panel as paired_final."""
import numpy as np
if __package__:
    from ..paired_final_20261220.protocol import KINDS, SETS, BLOCK, SEED, TIMED, selection, sha, dump, csv_bytes
else:
    from previous import KINDS, SETS, BLOCK, SEED, TIMED, selection, sha, dump, csv_bytes

HEADS = ('pointnext','pointmae','point2vec')
METHODS = ('XYZ_PM','conditional')
VIEWS = ('aligned','XYZ20','XYZ10','XYZ0','terminal','G20','G10','G0')


def pm(scores):
    x = scores.astype(np.float64)
    p = np.exp(x-x.max(-1,keepdims=True))
    return (p/p.sum(-1,keepdims=True)).mean(-2).argmax(-1)


def decisions(scores):
    src, t = scores[...,0,:].argmax(-1), scores[...,4,:].argmax(-1)
    call = src != t
    keep = call & (src == pm(scores[...,5:8,:]))
    return np.stack((pm(scores[...,1:4,:]),np.where(keep,src,t)),-1),call


def validate(b,ds,k,start,labels,config):
    n,c = SETS[ds]
    ids = np.arange(start,min(start+BLOCK,n))
    t = np.isin(ids,selection(ds))
    for key,expected in dict(ids=ids,labels=labels[ids],kind=k,dataset=ds,config=config,
                             timed=t,keys=KINDS.index(k)*n+ids).items():
        np.testing.assert_array_equal(b[key],expected)
    a = b['logits']
    if a.shape != (len(ids),3,len(VIEWS),c) or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError('Invalid classifier scores')
    pred,call = decisions(a)
    np.testing.assert_array_equal(pred,b['pred'])
    np.testing.assert_array_equal(call,b['call'])
    g = a[...,5:8,:]
    if (g[~call]!=0).any() or (g[call]==0).all(-1).any():
        raise ValueError('Missing or unsolicited LION scores')
    ms, check = b['ms'],b['standalone']
    if ms.shape!=(t.sum(),3,2) or not ((ms>0)&np.isfinite(ms)).all():
        raise ValueError('Invalid B1 times')
    if check.shape!=ms.shape or check.dtype.kind not in 'iu' or ((check<0)|(check>=c)).any():
        raise ValueError('Invalid standalone decisions')
    if (b['standalone_calls'].shape!=(t.sum(),3) or b['poses'].shape!=(len(ids),) or
            not 0<float(b['seconds'])<np.inf or not 0<int(b['peak'])):
        raise ValueError('Invalid diagnostics')


def report(blocks,ds,kinds,run):
    def stack(k):
        return np.concatenate([b[k] for b in blocks])
    y,pred,ms,t = map(stack,('labels','pred','ms','timed'))
    ok = pred == y[:,None,None]
    assert len(y)==len(kinds)*SETS[ds][0] and len(ms)==len(kinds)*TIMED
    rows=[]
    for i,h in enumerate(HEADS):
        for j,m in enumerate(METHODS):
            hit,base,times = ok[:,i,j],ok[:,i,0],ms[:,i,j]
            rows.append(dict(run_id=run,dataset=ds,head=h,method=m,seed=0,
                group=kinds[0] if len(kinds)==1 else 'all15',n=len(y),correct=int(hit.sum()),
                accuracy_pct=100*hit.mean(),fixes_pm=int((hit&~base).sum()),losses_pm=int((base&~hit).sum()),
                calls=int(stack('call')[:,i].sum()) if j else 0,b1_n=len(times),
                mean_ms=times.mean(),p95_ms=np.quantile(times,.95),
                timing_changed=int((stack('standalone')[:,i,j]!=pred[t,i,j]).sum()),
                branch_changed=int((stack('standalone_calls')[:,i]!=stack('call')[t,i]).sum()) if j else 0))
    return rows


def contrasts(blocks,ds):
    n = SETS[ds][0]
    hit = np.concatenate([b['pred']==b['labels'][:,None,None] for b in blocks]).reshape(16,n,3,2)
    w = np.random.default_rng(SEED+1).multinomial(n,np.full(n,1/n),10000)/n
    rows=[]
    for tag,x in [('clean',hit[:1]),('all15',hit[1:])]:
        delta = 100*np.diff(x.mean(0),axis=-1)[...,0]
        limits = np.quantile(w@delta,[.025,.975],axis=0)
        for i,h in enumerate(HEADS):
            rows.append(dict(dataset=ds,group=tag,head=h,method=METHODS[1],base=METHODS[0],
                             pp=delta[:,i].mean(),lo=limits[0,i],hi=limits[1,i]))
    return rows
