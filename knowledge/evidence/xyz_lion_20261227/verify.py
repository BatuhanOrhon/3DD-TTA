"""Check latent transfer against immutable training, calibration and model identities."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

from knowledge.evidence.xyz_pairs_20261227.verify import read, score_check
from . import worker as w


def verify(root,old,dest):
    rec=read(root.with_suffix('.receipt.json'))
    plan=read(root/'plan.json')
    assert w.digest(root.with_name(rec['archive']))==rec['sha256']
    assert w.digest(root/'source.zip')==plan['source']==rec['source']
    assert rec['rid']==plan['rid']==root.name and rec['inputs']==w.x.INPUT
    assert rec['study']=='xyz_lion_20261227' and plan['datasets']==['modelnet','scan']
    assert w.digest(root/'setup.json')==plan['setup'] and read(root/'setup.json')['status']=='passed'
    assert read(root/'remote.json')['patch']==w.digest(root/'remote.patch')
    assert w.digest(w.REF)==w.REFERENCE
    log=(root/'stdout.log').read_text().splitlines()
    assert read(root/'exit.json')['code']==0 and log[-1].endswith(' WORKER_COMPLETE '+root.name)
    rec.update(methods=w.METHODS,coverage='training development',domains={})
    for ds in plan['datasets']:
        d=root/ds
        cfg,dev=read(d/'config.json'),read(d/'environment.txt')
        assert cfg['device']==dev['device']=='cuda' and dev['gpu']=='Tesla T4' and dev['cuda']=='12.1'
        assert cfg['inputs']==w.x.INPUT and cfg['source']==plan['source'] and cfg['cutoff']==plan['cutoff']
        assert cfg['checkpoint']==w.WEIGHTS and cfg['config']==w.YAML and cfg['states']==w.STATES and not cfg['ema']
        assert cfg['heads']==w.x.STATES and cfg['batch']==1 and cfg['severity']==5 and cfg['bootstrap_seed']==20261227
        assert cfg['times']==w.TIMES and cfg['steps']==8 and abs(cfg['alpha_bar']-np.prod(1-np.linspace(.0001,.02,1000)[:71]))<1e-6
        assert cfg['readout']=='terminal' and not cfg['pm'] and cfg['style']=='fixed'
        assert cfg['scd']=='cheap' and cfg['retained']==.95 and cfg['tau']==.1
        assert cfg['calibration_input']==w.CAL and cfg['calibration_seed']==27030000
        assert tuple(cfg['kinds'])==w.KINDS and tuple(cfg['methods'])==w.METHODS
        assert dev['boot']==plan['boot'] and ' '.join(dev['argv']) in (d/'command.txt').read_text()
        assert cfg['run_id']==root.name and cfg['dataset']==ds and dev['warmup']['executed']==[73,9,9]
        assert (d/'stdout.log').read_bytes()==(root/'stdout.log').read_bytes()
        panel,_,stride=w.inputs(old/'unpacked',ds,False)
        ref=cfg['calibration']
        assert ref['ids']==read(w.REF)[ds]['ids'] and len(set(ref['ids']))==120
        cal=np.array(ref['rows'])
        assert cal.shape==(120,4) and (cal[:,0]>0).all() and np.isfinite(cal).all()
        np.testing.assert_allclose(cal[:,1:].mean(0),ref['moments'],rtol=1e-10)
        with panel:
            assert not set(ref['ids']).intersection(panel['ids'])
            ids=np.array(read(w.DISCOVERY)[ds])
            take=np.searchsorted(panel['ids'],ids)
            np.testing.assert_array_equal(panel['ids'][take],ids)
            labels=panel['labels'][take]
        assert cfg['stride']==stride and ids.tolist()==cfg['ids']
        parts={}
        assert {p.stem for p in d.glob('*.npz')}==set(w.KINDS)
        for k in w.KINDS:
            f=d/(k+'.npz')
            stamp=' BLOCK_READY '+ds+' '+k+' '+w.digest(f)
            assert sum(l.endswith(stamp) for l in log)==1
            with np.load(f,allow_pickle=False) as a:
                b=parts[k]=dict(a)
            w.validate(b,ds,k,ids,labels)
            q=b['diagnostics']
            ratio=cfg['alpha_bar']/(1-cfg['alpha_bar'])
            np.testing.assert_allclose(q[:,5:8],1+ratio*(ref['moments']-q[:,2:5]),rtol=2e-5,atol=1e-5)
        results=w.tables(root.name,ds,parts)
        score_check(d,results)
        for name,content in results.items():
            out=dest/(ds+'_'+name)
            if out.exists():assert out.read_text()==content
            else:
                with out.open('x') as f:f.write(content)
        def stack(k):
            return np.stack([b[k] for b in parts.values()])
        hit=stack('logits').argmax(-1)[1:]==labels[None,:,None]
        for row in csv.DictReader(results['paired.csv'].splitlines()):
            if row['group']=='all15':
                a,b=(hit[:,:,w.METHODS.index(row[k])] for k in ('method','control'))
                assert int(row['gain'])==(a&~b).sum() and int(row['loss'])==(b&~a).sum()
                assert abs(float(row['diff_pp'])-(a.sum()-b.sum())*100/a.size)<1e-8
        times=stack('seconds')*1000
        diag=stack('diagnostics')[1:]
        rec['domains'][ds]=dict(ids=ids.tolist(),calibration_ids=ref['ids'],calibration_mean=ref['moments'],
            calibration_seconds=ref['seconds'],latent_states=w.STATES,head=w.x.STATES[ds],alpha_bar=cfg['alpha_bar'],
            batch=1,peak_mib=stack('peak_mib').max((0,1)).tolist(),warmup=dev['warmup'],free_total_bytes=dev['loaded_memory'],
            decisions=times.size,B1_ms=times.mean((0,1)).tolist(),B1_median_ms=np.median(times,axis=(0,1)).tolist(),
            common_ms=(1000*stack('common_seconds').mean((0,1))).tolist(),actual_prior_decoder_head=stack('executed').sum((0,1)).tolist(),
            standalone_calls=w.BUDGETS,coverage_pct=float(100*diag[:,:,1].mean()/1024),rho_mean=diag[:,:,8:].mean((0,1)).tolist(),
            clipped_fraction=((diag[:,:,5:8]<0)|(diag[:,:,5:8]>1)).mean((0,1)).tolist(),
            csv={k:w.digest(dest/(ds+'_'+k)) for k in results})
        print(ds,times.size,stack('executed').sum((0,1)),times.mean((0,1)).round(2),100*hit.mean((0,1)))
    with (dest/'receipt.json').open('x') as f:
        json.dump(rec,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
