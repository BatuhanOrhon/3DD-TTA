"""Object-paired Scan estimates. A and D average accuracies, never votes or logits."""
import numpy as np

from knowledge.evidence.scan_mean_20261220 import study as s

METHODS = {
    'source':('aligned',), 'interp':('interp',), 'XYZ':('xyz',),
    'A':('A0','A1','A2'), 'B':('B',), 'C':('C',),
    'D':('draw0','draw1','draw2'), 'E':('no_pose_0',), 'F':('mean_0',), 'G':('mean',),
    'D_terminal':('draw0_0','draw1_0','draw2_0'), 'E_pm':('no_pose',), 'XYZ_terminal':('xyz_0',)}
PAIRS = (('G','D'),('B','A'),('C','B'),('F','E'),('G','F'),('G','B'),('D','A'),('G','C'),
         ('E','B'),('A','interp'),('B','interp'),('XYZ','source'),('D','D_terminal'),
         ('G','E_pm'),('G','XYZ'),('B','XYZ'),('A','XYZ'),('D','XYZ'),
         *((k,'source') for k in 'ABCDEFG'))
NOISE = ('uniform','gaussian','impulse','upsampling')
GROUPS = dict(all15=s.KINDS[1:],noise4=NOISE,other11=tuple(k for k in s.KINDS[1:] if k not in NOISE),
              other14=tuple(k for k in s.KINDS[1:] if k!='rotation'))
GROUPS.update({k:(k,) for k in s.KINDS})


def weights(meta,t,repeats=10000):
    mass = np.array([r['population'] for r in meta['strata']],float)
    mass /= mass.sum()
    sizes = np.bincount(t,minlength=len(mass))
    if (sizes<=0).any() or len(sizes)!=len(mass):
        raise ValueError('Missing stratum')
    point = mass[t]/sizes[t]
    rng = np.random.default_rng(20261220)
    boot = np.zeros((repeats,len(t)))
    for j,(n,w) in enumerate(zip(sizes,mass)):
        ids = np.flatnonzero(t==j)
        boot[:,ids] = rng.multinomial(n,np.full(n,1/n),size=repeats)*w/n
    return point,boot


CAMERAS = ([98,294,1805], dict(lidar=[376,1169,1239],occlusion=[1167]))


def sensitivity(data,ok,cameras=CAMERAS):
    warnings, expected = cameras
    rows = []
    for k in ('occlusion','lidar'):
        sparse = [int(i) for i,q in zip(data['ids'],data[k]) if len(np.unique(q,axis=0))<64]
        if sparse!=expected[k]:
            raise ValueError('Camera diagnostics changed')
        j = s.KINDS.index(k)
        for group,ids in [('poisson',warnings),('sparse',sparse),('either',warnings+sparse)]:
            keep = ~np.isin(data['ids'],ids)
            for m,a in ok.items():
                rows.append(dict(kind=k,exclude=group,method=m,n=int(keep.sum()),
                                 raw_pct=100*a[j].mean(),remaining_pct=100*a[j,keep].mean()))
    return rows


def tables(result,meta,data, *, methods=METHODS, pairs=PAIRS, cameras=CAMERAS):
    cfg,scores,_,poses = result
    y = data['labels']
    w,boot = weights(meta,data['strata'])
    equal = 1/(15*np.bincount(y)[y])
    estimates,contrasts,classes,angles,checks = [],[],[],[],[]
    for k,accepted in poses.items():
        for arm,flag in zip(s.paths.POSES,accepted):
            angles.append(dict(kind=k,arm=arm,n=len(y),accepted=int(flag.sum())))
    for head in s.HEADS:
        ok = {key:np.stack([scores[head,m]==y for m in names]).mean(0) for key,names in methods.items()}
        source=ok['source']
        for r in sensitivity(data,ok,cameras):
            checks.append(dict(head=head,**r))
        for cls,name in enumerate(meta['balance']['classes']):
            mask = y==cls
            for key,a in ok.items():
                v = a[1:,mask].mean(0)
                classes.append(dict(head=head,cls=name,method=key,n=int(mask.sum()),raw_pct=v.mean()*100,
                                    standardized_pct=np.average(v,weights=w[mask])*100))
        for group,names in GROUPS.items():
            idx = [s.KINDS.index(k) for k in names]
            per_object = {}
            for key,a in ok.items():
                part = a[idx]
                acc = per_object[key] = part.mean(0)
                losses = (source[idx]*(1-part)).sum()
                fixes = ((1-source[idx])*part).sum()
                np.testing.assert_allclose(fixes-losses,part.sum()-source[idx].sum(),atol=1.e-9)
                estimates.append(dict(head=head,group=group,method=key,decisions=part.size,
                    avg_correct=part.sum(),avg_losses=losses,avg_fixes=fixes,raw_pct=acc.mean()*100,
                    standardized_pct=acc@w*100,class_balanced_pct=acc@equal*100))
            diffs=np.stack([per_object[m]-per_object[base] for m,base in pairs])
            intervals = np.quantile((boot@diffs.T)*100,[.025,.975],axis=0)
            for (m,base),diff,(lo,hi) in zip(pairs,diffs,intervals.T):
                contrasts.append(dict(head=head,group=group,method=m,base=base,raw_pp=diff.mean()*100,
                    pp=diff@w*100,lo=lo,hi=hi,class_balanced_pp=diff@equal*100))
    return {f'{key}.csv':s.g.csv_bytes(value).replace(b'\r\n',b'\n') for key,value in [
        ('estimates',estimates),('paired',contrasts),('classes',classes),('poses',angles),('cameras',checks)]}
