"""Aggregate only locally verified pilot archives and resample objects with their complete profiles."""
from pathlib import Path
import json
import sys

import numpy as np

from .decisions import ROOT,save,csv_text,KINDS,x,readers,spatial,panel
from .extend import paired_rotation,degrees

GROUPS={'all15':list(range(1,16)),'rotation':[KINDS.index('rotation')],
        'other14':[j for j,k in enumerate(KINDS) if j and k!='rotation'],'clean':[0],
        'including_clean':list(range(16))}
PREP=ROOT.parents[2]/'result/preparation'/ROOT.name


def rotation_error(ds,ids,keys,matrices):
    reader=readers()[0]
    angles=[]
    with panel(ds) as p:
        a,b=p['original'],p['rotation']
        for uid,key in zip(ids,keys):
            i,=np.flatnonzero(p['ids']==uid)
            keep=spatial(b[i])[0]
            def prep(raw):
                return x.read_input(raw[i][keep],0,'rotation',int(key),reader,'cpu')[0][0].double().numpy()
            r,_=paired_rotation(prep(a),prep(b))
            angles.append(r)
    return degrees(np.stack(angles)[:,None]@matrices.astype('d'))


def domain(archive,receipt,ds,summary,paired,detail):
    from .decisions import sha
    mode=receipt['mode']
    data={}
    for j,k in enumerate(KINDS):
        file=archive/ds/(k+'.npz')
        assert sha(file)==receipt['domains'][ds]['blocks'][k]
        with np.load(file,allow_pickle=False) as z:
            if j==0:
                names=list(z['methods'])
                y=z['labels']
                ids=z['ids']
            assert names==list(z['methods']) and np.array_equal(y,z['labels']) and np.array_equal(ids,z['ids'])
            for col in z:
                if col[0].isdigit() or col in ('dataset','condition','load_s','methods','labels','ids','elapsed'):
                    continue
                data.setdefault(col,[]).append(z[col])
    data={k:np.stack(v,axis=1) for k,v in data.items()}
    predicted=data['logits'].argmax(3)
    hit=(predicted==y[:,None,None]).astype(float)
    assert hit.shape==(len(y),16,len(names))
    weights=np.random.default_rng(20261227).multinomial(len(y),np.full(len(y),1/len(y)),size=10000)/len(y)
    def field(k,name):
        return data[k][:,:,names.index(name)]
    score={name:hit[:,:,j] for j,name in enumerate(names)}
    rivals=[]
    metadata=json.loads((archive/ds/'config.json').read_bytes())['extra']
    info=detail[ds]={}
    def shuffled(name,mask,a,b):
        score[name]=score[a]+mask.mean(0)*(score[b]-score[a])
    if mode=='direction':
        flag=field('counts','hybrid')==8
        assert not data['comparison'][:,:,0].any()
        assert np.array_equal(score['hybrid'],np.where(flag,score['incremental'],score['surface']))
        score['no_pca']=np.where(flag,score['incremental'],score['off'])
        shuffled('shuffle',flag,'surface','incremental')
        residual=rotation_error(ds,ids,data['keys'][:,KINDS.index('rotation')],data['matrices'][:,KINDS.index('rotation')])
        info['profile']=[r for r in metadata['profiles'] if r['ds']==ds]
        for name in names:
            if name not in ('off','surface'):
                rivals.extend([(name,'surface'),(name,'incremental')] if name!='incremental' else [(name,'surface')])
        rivals.extend([('hybrid','no_pca'),('hybrid','shuffle'),('gate15','hybrid'),('gate20','hybrid'),
                       ('axis_fast','axis'),('normal','axis')])
    elif mode=='budget':
        assert metadata['calibrated']==[False,True] and metadata['scale16']
        info.update(threshold=metadata['threshold'],knots=metadata['knots'])
        for arm in ('adaptive','adaptive_merged'):
            short='short_merged' if arm.endswith('merged') else 'short'
            use=field('calls',arm)==7
            assert np.array_equal(score[arm],np.where(use,score[short],score['fixed60']))
            shuffled('shuffle_'+arm,use,'fixed60',short)
            rivals.extend([(arm,v) for v in ('fixed60',short,'shuffle_'+arm)])
        for arm in ('time','amount','joint'):
            cfg=field('settings',arm)
            candidates=['fixed60','fixed40','half60','half40']
            masks=[(cfg[:,:,0]==t)&(cfg[:,:,1]==a) for a in (0,.5) for t in (60,40)]
            assert np.all(np.stack(masks).sum(0)==1)
            assert np.array_equal(score[arm],sum(mask*score[k] for mask,k in zip(masks,candidates)))
            score['shuffle_'+arm]=sum(mask.mean(0)*score[k] for mask,k in zip(masks,candidates))
            rivals.extend((arm,k) for k in candidates+['shuffle_'+arm])
        rivals.extend([('short','fixed60'),('short_merged','fixed60'),('adaptive_merged','adaptive')])
    else:
        assert mode=='factors'
        assert np.all(data['calls']==30)
        times=data['times']
        assert np.array_equal(times[:,:,:3],times[:,:,3:6]) and np.array_equal(times[:,:,0],times[:,:,6])
        assert np.all(times[:,:,1]==metadata['fixed'])
        assert np.all(data['used_eps'][:,:,[0,1,2,6]]==data['raw_eps'][:,:,None])
        assert np.all(data['used_eps'][:,:,3:6]==data['used_eps'][:,:,3:4])
        info.update(fixed=metadata['fixed'],rms=metadata['rms'],
                    repeat_flips=int((predicted[:,:,0]!=predicted[:,:,-1]).sum()))
        rivals=[(k,'iid_new') for k in names[1:]]
        rivals.extend([('constant_same','constant_new'),('stratified_same','stratified_new'),
                       ('constant_same','iid_same'),('stratified_same','iid_same')])
        for suffix in ('new','same'):
            score['fixed_times_'+suffix]=(score['constant_'+suffix]+score['stratified_'+suffix])/2
        score['new_avg']=hit[:,:,:3].mean(2)
        score['same_avg']=hit[:,:,3:6].mean(2)
        rivals.extend([('same_avg','new_avg'),('fixed_times_new','iid_new'),('fixed_times_same','iid_same')])
    for group,subset in GROUPS.items():
        info[group]={}
        for j,name in enumerate(names):
            correct=score[name][:,subset]
            sec=field('seconds',name)[:,subset]*1000
            summary.append(dict(ds=ds,group=group,arm=name,n=sec.size,correct=int(correct.sum()),percent=correct.mean()*100,
                                mean_ms=sec.mean(),p95_ms=np.percentile(sec,95),calls=field('calls',name)[:,subset].mean(),
                                peak_mib=field('peak_mib',name)[:,subset].max()))
            if mode=='direction':
                err=data['comparison'][:,subset,1]
                d=field('matrices',name)[:,subset].astype('d')
                cfg=field('counts',name)[:,subset]
                row=info[group][name]=dict(mean_degrees=float(degrees(d).mean()),active=int((cfg>0).sum()),
                                     accepted=float(cfg.mean()),extended=int((cfg==9).sum()))
                if group=='rotation':
                    row.update(mean_residual=float(residual[:,j].mean()),median_residual=float(np.median(residual[:,j])),
                               worse=int((residual[:,j]>residual[:,0]+1.e-5).sum()))
                if name=='shared':
                    row.update(changed=int(np.any(err>0,axis=2).sum()),max_abs=err.max((0,1)).tolist(),
                               class_diff=int((predicted[:,subset,j]!=predicted[:,subset,names.index('incremental')]).sum()))
                if name=='hybrid':
                    row['r5']=int(flag[:,subset].sum())
            if mode=='budget' and name in ('adaptive','time','amount','joint'):
                config=field('settings',name)[:,subset]
                info[group][name]=dict(short=int((field('calls',name)[:,subset]==7).sum()),
                    t40=int((config[:,:,0]==40).sum()),half=int((config[:,:,1]==.5).sum()))
        for a,b in rivals:
            if a==b:
                continue
            delta=score[a][:,subset]-score[b][:,subset]
            lo,hi=np.percentile(100*(weights@delta.mean(1)),[2.5,97.5])
            row=dict(ds=ds,group=group,arm=a,reference=b,n=delta.size,pp=100*delta.mean(),low=lo,high=hi,
                     gains=int((delta>0).sum()) if a in names and b in names+['no_pca'] else '',
                     losses=int((delta<0).sum()) if a in names and b in names+['no_pca'] else '',
                     pct_time='',ms_lo='',ms_hi='')
            if a in names and b in names:
                right=field('seconds',b)[:,subset]
                shift=field('seconds',a)[:,subset]-right
                limits=np.percentile(1000*(weights@shift.mean(1)),[2.5,97.5])
                row.update(pct_time=100*shift.mean()/right.mean(),ms_lo=limits[0],ms_hi=limits[1])
            paired.append(row)


def report(rid):
    receipt=json.loads((ROOT/(rid+'.json')).read_bytes())
    assert receipt['rid']==rid and receipt['status']=='complete' and receipt['panel']=='pilot' and receipt['drive']
    archive=PREP/rid
    detail,summary,paired={ 'rid':rid },[],[]
    for ds in ('modelnet','scan'):
        domain(archive,receipt,ds,summary,paired,detail)
    util=np.loadtxt(archive/'utilization.csv',delimiter=',',usecols=(1,2,3),ndmin=2)
    detail.update(duration=receipt['finished']-receipt['started'],gpu_samples=len(util),
                  avg_utilization=float(util[:,0].mean()),median_utilization=float(np.median(util[:,0])),
                  peak_mib=float(util[:,1].max()),min_free_mib=float(util[:,2].min()))
    save(rid+'_live.csv',csv_text(summary))
    save(rid+'_paired.csv',csv_text(paired))
    save(rid+'_detail.json',json.dumps(detail,indent=2)+'\n')
    for row in summary:
        if row['group']=='all15':
            print(row['ds'],row['arm'],row['correct'],round(row['mean_ms'],2),round(row['calls'],2))


if __name__=='__main__':
    report(sys.argv[1])
