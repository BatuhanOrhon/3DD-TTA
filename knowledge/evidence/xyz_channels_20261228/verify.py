"""Validate predictions and compute an object-paired interaction between the noise scales."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text
from knowledge.evidence.xyz_session_20261227.pool import combine, load, read
from knowledge.evidence.xyz_pairs_20261227.verify import score_check
from . import worker as w

lion = w.lion


def interactions(ds, hit):
    # The bootstrap keeps the two contrasts, all conditions and all four arms paired.
    assert hit.shape==(16,80 if ds=='modelnet' else 105,5)
    z, _, f, z0, f0 = np.moveaxis(hit.astype(int),-1,0)
    n = hit.shape[1]
    draws = np.random.default_rng(20261227).multinomial(n,np.full(n,1/n),size=10000)/n
    rot = w.KINDS.index('rotation')
    rows = []
    for group,idx in (('original',[0]), ('rotation',[rot]), ('other14',[i for i in range(1,16) if i!=rot]),
                      ('all15',list(range(1,16)))):
        a = 100*(z-f)[idx].mean(0)
        b = 100*(z0-f0)[idx].mean(0)
        lo,hi = np.percentile(draws @ (a-b),[2.5,97.5])
        rows.append(dict(dataset=ds,group=group,objects=n,zero_minus_full_4_on=a.mean(),
                         zero_minus_full_4_off=b.mean(),interaction_pp=(a-b).mean(),lo=lo,hi=hi))
    return rows


def audit_warmup(root,first,ds):
    warm = read(root/ds/'environment.txt')['warmup']
    assert warm['executed']==[40,5,5] and warm['free']>.2*warm['total'] and warm['kind']=='upsampling'
    with np.load(first/ds/'upsampling.npz',allow_pickle=False) as base:
        assert warm['id']==base['ids'][0] and warm['key']==base['keys'][0]
        assert tuple(base['methods'][:3])==w.METHODS[:3]
        z = np.array(warm['logits'][:3],dtype='f')
        old = base['logits'][0,:3]
        match = base['shared_sha256'][0,:6]==warm['hashes']
        assert match[2] and match[5] and np.isfinite(z).all()
        return dict(id=warm['id'],same_latents_and_noise=match.tolist(),
                    same_top1=(old.argmax(1)==z.argmax(1)).tolist(),
                    max_abs_logit_change=float(np.abs(old-z).max()))


def run(root,old,dest,first):
    rec = read(root.with_suffix('.receipt.json'))
    assert rec['rid']==root.name and rec['study']=='xyz_channels_20261228'
    assert rec['sha256']==lion.digest(root.with_name(rec['archive']))
    assert rec['source']==lion.digest(root/'source.zip') and rec['setup']==lion.digest(root/'setup.json')
    assert rec['inputs']==lion.x.INPUT and read(root/'exit.json')['code']==0
    assert rec['execution_status']=='complete' and read(root/'setup.json')['status']=='passed'
    rec.update(methods=w.METHODS,coverage='training development complement',study_config=w.settings(),
               discovery=first.name,domains={})
    log = (root/'stdout.log').read_text().splitlines()
    assert log[-1].endswith(' WORKER_COMPLETE '+root.name)
    extra = []
    for ds in ('modelnet','scan'):
        d = root/ds
        cfg,dev = read(d/'config.json'),read(d/'environment.txt')
        assert cfg['study']==w.settings() and cfg['seed']=='identity + stride * condition ordinal'
        assert cfg['severity']==5 and cfg['batch']==1 and cfg['bootstrap_seed']==20261227
        assert cfg['inputs']==rec['inputs'] and cfg['source']==rec['source'] and cfg['cutoff']==rec['cutoff']
        assert cfg['run_id']==root.name and cfg['dataset']==ds and tuple(cfg['kinds'])==w.KINDS
        assert tuple(cfg['methods'])==w.METHODS and abs(cfg['alpha_bar']-np.prod(1-np.linspace(.0001,.02,1000)[:71]))<1e-6
        assert dev['gpu']=='Tesla T4' and dev['cuda']=='12.1' and dev['boot']==rec['boot']
        assert ' '.join(dev['argv']) in (d/'command.txt').read_text()
        p,_,stride = lion.inputs(old/'unpacked',ds,False)
        with p:
            take = w.select(p,stride,ds)
            ids,labels = p['ids'][take],p['labels'][take]
            assert ids.tolist()==cfg['ids'] and cfg['stride']==stride
            all_ids = p['ids']
        discovery = load('lion',first,ds,w.METHODS[:3])
        warm = audit_warmup(root,first,ds)
        parts,combined = {},{}
        assert {p.stem for p in d.glob('*.npz')}==set(w.KINDS)
        for k in w.KINDS:
            file = d/(k+'.npz')
            stamp = ' BLOCK_READY '+ds+' '+k+' '+lion.digest(file)
            assert sum(s.endswith(stamp) for s in log)==1
            with np.load(file,allow_pickle=False) as a:
                b = parts[k] = dict(a)
            w.validate(b,ds,k,ids,labels)
            pooled = combine(discovery[k],dict(b,logits=b['logits'][:,:3]))
            np.testing.assert_array_equal(pooled['ids'],all_ids)
            combined[k] = dict(pooled,methods=w.METHODS[:3])
        results = w.pilot.contrasts(root.name,ds,parts,w.CONTROLS)
        score_check(d,results)
        pooled = w.pilot.contrasts('pooled_lion_development',ds,combined,{'zero':('full','half'),'half':('full',)})
        results.update({'pooled_'+k:v for k,v in pooled.items()})
        def stack(key):
            return np.stack([parts[k][key] for k in w.KINDS])
        hit = stack('logits').argmax(-1)==labels[None,:,None]
        extra.extend(interactions(ds,hit))
        for row in csv.DictReader(results['paired.csv'].splitlines()):
            if row['group']=='all15':
                a,b = (hit[1:,:,w.METHODS.index(row[k])] for k in ('method','control'))
                assert int(row['gain'])==(a&~b).sum() and int(row['loss'])==(b&~a).sum()
                assert abs(float(row['diff_pp'])-(a.sum()-b.sum())*100/a.size)<1e-8
        for key,body in results.items():
            with (dest/(ds+'_'+key)).open('x') as f:
                f.write(body)
        ms = stack('seconds')*1000
        rec['domains'][ds] = dict(ids=ids.tolist(),decisions=ms.size,blocks=len(parts),warmup_check=warm,
            warmup=dev['warmup'],free_total_bytes=dev['loaded_memory'],batch=1,
            peak_mib=stack('peak_mib').max((0,1)).tolist(),B1_ms=ms.mean((0,1)).tolist(),
            B1_median_ms=np.median(ms,axis=(0,1)).tolist(),encode_ms=float(1000*stack('encode_seconds').mean()),
            actual_prior_decoder_head=stack('executed').sum((0,1)).tolist(),
            csv={k:lion.digest(dest/(ds+'_'+k)) for k in results})
        print(ds,ms.size,stack('executed').sum((0,1)),100*hit[1:].mean((0,1)),warm)
    with (dest/'interaction.csv').open('x') as f:
        f.write(csv_text(extra))
    rec['interaction']=lion.digest(dest/'interaction.csv')
    with (dest/'receipt.json').open('x') as f:
        json.dump(rec,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
