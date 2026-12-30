"""Compare identical keyed subjects between the 9-arm pilot and 5-arm run."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from knowledge.evidence.xyz_joint_classify_20261226.report import csv_text
from knowledge.evidence.xyz_pairs_20261227.verify import score_check, read
from .worker import w, settings, validate, select

PILOT = '34aeed92a2d319d1e723b1e6073ac0367bb2a795d5207b901e4f09903725e559'


def compare(ds,parts,first):
    arc = first.with_name(first.name+'_complete.zip')
    assert w.lion.digest(arc)==PILOT
    rows = []
    with ZipFile(arc) as z:
        for k,b in parts.items():
            key = ds+'/'+k+'.npz'
            assert (first/key).read_bytes()==z.read(key)
            with np.load(first/key,allow_pickle=False) as orig:
                assert tuple(orig['methods'][:3])==w.METHODS[:3]
                for j,i in enumerate(b['ids']):
                    assert i==orig['ids'][j] and orig['keys'][j]==b['keys'][j] and orig['labels'][j]==b['labels'][j]
                    same = orig['shared_sha256'][j,:6]==b['shared_sha256'][j]
                    assert same[2] and same[5]
                    for m,name in enumerate(w.METHODS[:3]):
                        a,r = orig['logits'][j,m],b['logits'][j,m]
                        rows.append(dict(dataset=ds,kind=k,train_id=i,method=name,label=b['labels'][j],
                            equal_global=int(same[0]),equal_local=int(same[1]),equal_noise=int(same[2]),
                            equal_style=int(same[3]),equal_fourth_noise=int(same[5]),
                            original=int(a.argmax()),repeated=int(r.argmax()),changed=int(a.argmax()!=r.argmax()),
                            max_abs_logit_delta=float(np.abs(r-a).max())))
    return rows


def run(root,old,dest,first):
    rec = read(root.with_suffix('.receipt.json'))
    assert rec['rid']==root.name and rec['study']=='xyz_replay_20261228'
    assert w.lion.digest(root.with_name(rec['archive']))==rec['sha256'] and rec['execution_status']=='complete'
    assert w.lion.digest(root/'source.zip')==rec['source'] and w.lion.digest(root/'setup.json')==rec['setup']
    assert rec['inputs']==w.lion.x.INPUT and read(root/'exit.json')['code']==0
    log = (root/'stdout.log').read_text().splitlines()
    assert log[-1].endswith(' WORKER_COMPLETE '+root.name)
    rec.update(methods=w.METHODS,coverage='same-seed training replay',study_config=settings(),pilot=PILOT,domains={})
    changes = []
    for ds in ('modelnet','scan'):
        d = root/ds
        cfg,dev = read(d/'config.json'),read(d/'environment.txt')
        assert cfg['study']==settings() and cfg['severity']==5 and cfg['batch']==1 and cfg['bootstrap_seed']==20261227
        assert cfg['inputs']==rec['inputs'] and cfg['source']==rec['source'] and cfg['cutoff']==rec['cutoff']
        assert cfg['run_id']==root.name and cfg['dataset']==ds and tuple(cfg['kinds'])==w.KINDS
        assert tuple(cfg['methods'])==w.METHODS and abs(cfg['alpha_bar']-np.prod(1-np.linspace(.0001,.02,1000)[:71]))<1e-6
        assert dev['gpu']=='Tesla T4' and dev['cuda']=='12.1' and dev['boot']==rec['boot']
        assert dev['warmup']['executed']==[40,5,5] and dev['warmup']['id'] not in cfg['ids']
        panel,_,stride = w.lion.inputs(old/'unpacked',ds,False)
        with panel:
            take = select(panel,stride,ds)
            ids,labels = panel['ids'][take],panel['labels'][take]
            assert ids.tolist()==cfg['ids'] and cfg['stride']==stride
        parts = {}
        assert {f.stem for f in d.glob('*.npz')}==set(w.KINDS)
        for k in w.KINDS:
            file = d/(k+'.npz')
            mark = ' BLOCK_READY '+ds+' '+k+' '+w.lion.digest(file)
            assert sum(s.endswith(mark) for s in log)==1
            with np.load(file,allow_pickle=False) as a:
                b = parts[k] = dict(a)
            validate(b,ds,k,ids,labels)
        results = w.pilot.contrasts(root.name,ds,parts,w.CONTROLS)
        score_check(d,results)
        for name,body in results.items():
            with (dest/(ds+'_'+name)).open('x') as f:f.write(body)
        rows = compare(ds,parts,first)
        changes.extend(rows)
        def stack(k):
            return np.stack([b[k] for b in parts.values()])
        ms = 1000*stack('seconds')
        rec['domains'][ds] = dict(ids=ids.tolist(),blocks=len(parts),decisions=ms.size,
            B1_ms=ms.mean((0,1)).tolist(),peak_mib=stack('peak_mib').max((0,1)).tolist(),
            actual_prior_decoder_head=stack('executed').sum((0,1)).tolist(),
            same_seed_decisions=len(rows),changed_top1=sum(r['changed'] for r in rows),
            csv={k:w.lion.digest(dest/(ds+'_'+k)) for k in results})
        print(ds,len(rows),sum(r['changed'] for r in rows),'changed, max abs',max(r['max_abs_logit_delta'] for r in rows))
    with (dest/'repeat.csv').open('x') as f:f.write(csv_text(changes))
    rec['repeat'] = w.lion.digest(dest/'repeat.csv')
    with (dest/'receipt.json').open('x') as f:
        json.dump(rec,f,indent=2)
        f.write('\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
