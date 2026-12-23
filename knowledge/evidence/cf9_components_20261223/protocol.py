"""DGCNN, seed 0. The timing panel and object keys are fixed by the earlier study."""
import numpy as np

if __package__:
    from ..paired_final_20261220.protocol import KINDS, SETS, SEED, TIMED, selection, sha, dump, csv_bytes
else:
    from previous import KINDS, SETS, SEED, TIMED, selection, sha, dump, csv_bytes

HEADS = ('dgcnn',)
ARMS = ('XYZ_PM','no_pose','ungated','observed','no_scd','gradient')
METHODS = ('aligned','CF9','CF30','XYZ_t0') + ARMS
VIEWS = METHODS[:4] + tuple(m+str(t) for m in ARMS for t in (20,10,0))
BLOCK = 32
STEP = .1 / 1.2


def pm(a):
    a = a.astype(np.float64)
    p = np.exp(a-a.max(-1,keepdims=True))
    return (p/p.sum(-1,keepdims=True)).mean(-2).argmax(-1)


def decisions(scores):
    grouped = scores[...,4:,:].reshape(scores.shape[:-2]+(len(ARMS),3,scores.shape[-1]))
    return np.concatenate([scores[...,:4,:].argmax(-1),pm(grouped)],-1)


def validate(b,ds,k,start,labels,config):
    n,c = SETS[ds]
    ix = np.arange(start,min(n,start+BLOCK))
    timed = np.isin(ix,selection(ds))
    for key,value in dict(dataset=ds,kind=k,ids=ix,labels=labels[ix],config=config,timed=timed,
                          keys=KINDS.index(k)*n+ix).items():
        np.testing.assert_array_equal(b[key],value)
    z = b['logits']
    assert z.shape==(len(ix),len(VIEWS),c) and z.dtype==np.float32 and np.isfinite(z).all()
    np.testing.assert_array_equal(b['pred'],decisions(z))
    angle = b['poses']
    assert angle.shape==(len(ix),len(ARMS)) and np.all((angle>=0)&(angle<=30.001))
    assert np.all(angle[:,1]==0) and np.all((angle[:,0]==0)|(angle[:,0]==angle[:,2]))
    np.testing.assert_array_equal(b['call'],angle>0)
    assert b['ms'].shape==b['standalone'].shape==(timed.sum(),len(METHODS))
    assert np.all((b['ms']>0)&np.isfinite(b['ms'])) and np.all((b['standalone']>=0)&(b['standalone']<c))
    assert 0<float(b['seconds'])<np.inf and int(b['peak'])>0


def report(blocks,ds,kinds,run):
    def stack(name):
        return np.concatenate([b[name] for b in blocks])
    y,pred,ms = stack('labels'),stack('pred'),stack('ms')
    moved,angles = stack('call'),stack('poses')
    assert len(y)==len(kinds)*SETS[ds][0] and len(ms)==len(kinds)*TIMED
    ok = pred==y[:,None]
    delta = stack('standalone')!=pred[stack('timed')]
    rows = []
    for j,method in enumerate(METHODS):
        match = j-4 if j>=4 else (0 if j==3 else None)
        hit = ok[:,j]
        t = ms[:,j]
        rows.append(dict(run_id=run,dataset=ds,head='dgcnn',method=method,seed=0,
            group=kinds[0] if len(kinds)==1 else 'all15',n=len(y),correct=int(hit.sum()),
            accuracy_pct=100*hit.mean(),fixes_pm=int((hit&~ok[:,4]).sum()),losses_pm=int((~hit&ok[:,4]).sum()),
            denoiser_calls=(0,9,30)[j] if j<3 else 9,class_views=1 if j<4 else 3,
            pca_rotations=int(moved[:,match].sum()) if match is not None else 0,
            pca_degrees_per_input=float(angles[:,match].mean()) if match is not None else 0.,
            b1_n=len(t),mean_ms=t.mean(),median_ms=np.median(t),p95_ms=np.quantile(t,.95),
            cf9_time_ratio=ms[:,1].mean()/t.mean(),timing_changed=int(delta[:,j].sum())))
    return rows


def contrasts(blocks,ds):
    n = SETS[ds][0]
    ok = np.concatenate([b['pred']==b['labels'][:,None] for b in blocks]).reshape(16,n,len(METHODS))
    w = np.random.default_rng(SEED+1).multinomial(n,np.full(n,1/n),10000)/n
    rows = []
    for tag,x in [('clean',ok[:1]),('all15',ok[1:])]:
        means = x.mean(0)
        for j,k in [(4,i) for i in range(len(METHODS)) if i!=4]+[(6,5),(1,2),(9,8)]:
            delta = 100*(means[:,j]-means[:,k])
            lo,hi = np.quantile(w@delta,[.025,.975])
            rows.append(dict(dataset=ds,group=tag,head='dgcnn',method=METHODS[j],base=METHODS[k],
                             pp=delta.mean(),lo=lo,hi=hi))
    return rows
