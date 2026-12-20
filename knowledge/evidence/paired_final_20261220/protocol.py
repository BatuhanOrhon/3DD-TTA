"""Frozen primary analysis. No GPU required for replay."""
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np

KINDS = ('original','uniform','gaussian','impulse','upsampling','background','rotation','shear',
         'cutout','density','density_inc','distortion','distortion_rbf','distortion_rbf_inv','occlusion','lidar')
SETS = {'scan':(581,15),'modelnet':(2468,40)}
HEADS = ('dgcnn','curvenet')
METHODS = ('source','CF30','D','XYZ_PM','XYZ_t0','conditional')
VIEWS = ('source','aligned','CF30','D20','D10','D0','XYZ20','XYZ10','XYZ0','terminal','G20','G10','G0')
BLOCK = 32
TIMED = 16
SEED = 20261226
PRIMARY = 'conditional'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def dump(d):
    return json.dumps(d,sort_keys=True,allow_nan=False,ensure_ascii=False).encode()


def selection(ds):
    return np.random.default_rng(SEED).choice(SETS[ds][0],TIMED,replace=False).tolist()


def decisions(scores):
    """Last axis is the class. Average probabilities, never logits."""
    def pm(part):
        a = part.astype(np.float64)
        p = np.exp(a-a.max(-1,keepdims=True))
        return (p/p.sum(-1,keepdims=True)).mean(-2).argmax(-1)
    raw,src,cf,t = (scores[...,i,:].argmax(-1) for i in (0,1,2,9))
    g = pm(scores[...,10:13,:])
    return np.stack([raw,cf,pm(scores[...,3:6,:]),pm(scores[...,6:9,:]),t,
                     np.where(src==g,src,t)],-1), src!=t


def validate(b,ds,k,start,labels,config):
    n,c = SETS[ds]
    ix=np.arange(start,min(start+BLOCK,n))
    size=len(ix)
    timed=np.isin(ix,selection(ds))
    expected={'ids':ix,'labels':labels[ix],'kind':k,'dataset':ds,'timed':timed,
              'config':config,'keys':KINDS.index(k)*n+ix}
    for key,v in expected.items():
        np.testing.assert_array_equal(b[key],v)
    a=b['logits']
    if a.shape!=(size,2,len(VIEWS),c) or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError('Logits')
    pred,call=decisions(a)
    np.testing.assert_array_equal(pred,b['pred'])
    np.testing.assert_array_equal(call,b['call'])
    if np.any(a[...,10:13,:][~call]!=0) or np.any((a[...,10:13,:][call]==0).all(-1)):
        raise ValueError('Missing or unsolicited LION scores')
    if not np.all((b['ms']>0)&np.isfinite(b['ms'])) or b['ms'].shape!=(timed.sum(),2,len(METHODS)):
        raise ValueError('Independent B1 times')
    check=b['standalone']
    if check.shape!=b['ms'].shape or np.any((check<0)|(check>=c)):
        raise ValueError('Standalone scores')
    if (b['standalone_calls'].shape!=(timed.sum(),2) or b['poses'].shape!=(size,2) or
            not 0<float(b['seconds'])<np.inf or not 0<int(b['peak'])):
        raise ValueError('Invalid diagnostics')


def report(blocks,ds,kinds,run):
    rows=[]
    def stack(key):
        return np.concatenate([b[key] for b in blocks])
    y,pred=stack('labels'),stack('pred')
    ok=pred==y[:,None,None]
    times=stack('ms')
    tmask=stack('timed')
    assert len(y)==len(kinds)*SETS[ds][0] and len(times)==len(kinds)*TIMED
    for i,h in enumerate(HEADS):
        for j,m in enumerate(METHODS):
            hit=ok[:,i,j]
            base=ok[:,i,1]
            t=times[:,i,j]
            rows.append(dict(run_id=run,dataset=ds,head=h,method=m,seed=0,
                group=kinds[0] if len(kinds)==1 else 'all15',n=len(y),correct=int(hit.sum()),
                accuracy_pct=100*hit.mean(),fixes_cf=int((hit&~base).sum()),losses_cf=int((base&~hit).sum()),
                calls=int(stack('call')[:,i].sum()) if m==PRIMARY else 0,
                b1_n=len(t),mean_ms=t.mean(),p95_ms=np.quantile(t,.95),
                speedup=times[:,i,1].mean()/t.mean(),
                timing_changed=int((stack('standalone')[:,i,j]!=pred[tmask,i,j]).sum())))
    return rows


def csv_bytes(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def contrasts(blocks,ds):
    """Pair all corruption conditions of an object in each resample."""
    n,_=SETS[ds]
    ok=np.concatenate([b['pred']==b['labels'][:,None,None] for b in blocks]).reshape(16,n,2,6)
    w=np.random.default_rng(SEED+1).multinomial(n,np.full(n,1/n),10000)/n
    rows=[]
    for tag,x in [('clean',ok[:1]),('all15',ok[1:])]:
        for i,h in enumerate(HEADS):
            means=x[:,:,i].mean(0)
            for j,k in [(2,1),(3,1),(4,1),(5,1),(5,0),(3,2),(4,3),(5,4),(5,3)]:
                delta=100*(means[:,j]-means[:,k])
                lo,hi=np.quantile(w@delta,[.025,.975])
                rows.append(dict(dataset=ds,group=tag,head=h,method=METHODS[j],base=METHODS[k],
                                 pp=delta.mean(),lo=lo,hi=hi))
    return rows
