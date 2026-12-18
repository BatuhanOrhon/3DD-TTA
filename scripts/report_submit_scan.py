"""Recount the two-stage matched Scan panel from the authenticated blocks."""
from pathlib import Path
import io
import json
import sys
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudfixer_store import MountStore, sha
from scripts.submit_scan import PLAN, schedule, validate
from scripts.report_publication_tests import checked, csv_bytes
from scripts.report_submit_axis import pairs
from scripts.publication_protocol import probabilities


def recount(read):
    raw=checked(read,'config.json')
    cfg=json.loads(raw)
    if cfg['plan']!=PLAN:
        raise ValueError('Wrong protocol')
    blocks={k:{} for k in ('xyz','score')}
    scores,truth={},{}
    for cond,seed,ids,suffix in schedule():
        last=None
        for phase in blocks:
            name=phase+'_'+suffix
            payload=checked(read,name)
            blocks[phase][name]=sha(payload)
            with np.load(io.BytesIO(payload),allow_pickle=False) as z:
                row=dict(z)
            if (row['config']!=sha(raw) or row['ids'].tolist()!=ids or row['seed']!=seed
                    or row['condition']!=cond or row['phase']!=phase or not str(row['producer_boot'])):
                raise ValueError('Unexpected identity '+name)
            validate(row)
            if phase=='score':
                if row['xyz_sha']!=blocks['xyz']['xyz_'+suffix] or row['raw_sha']!=last['raw_sha']:
                    raise ValueError('Unpaired inputs '+name)
            for i,y in zip(ids,row['labels']):
                if truth.setdefault(i,y)!=y:
                    raise ValueError('Label mismatch '+name)
            last=row
        scores.setdefault((cond,seed),[]).append(row['logits'])
    for phase,hashes in blocks.items():
        done=json.loads(checked(read,phase+'_complete.json'))
        if done!=dict(config=sha(raw),blocks=hashes):
            raise ValueError('Wrong inventory '+phase)
    y=np.array([truth[i] for i in PLAN['ids']])
    draws=np.random.default_rng(PLAN['bootstrap_seed']).integers(len(y),size=(10000,len(y)))
    ok={}
    for key,parts in scores.items():
        logits=np.concatenate(parts)
        values={}
        for name,views in zip(PLAN['arms'],np.split(logits,np.cumsum(PLAN['views'])[:-1],axis=1)):
            values[name]=probabilities(views).mean(1).argmax(-1)==y
            if views.shape[1]>1:
                values[name+'_t0']=views[:,-1].argmax(-1)==y
        ok[key]=values
    groups={k:[k] for k in PLAN['conditions']}
    groups['all15']=PLAN['conditions'][1:]
    groups['other14']=[c for c in groups['all15'] if c!='rotation']
    results=[]
    for name,group in groups.items():
        def decisions(arm,seeds):
            return np.stack([ok[c,s][arm] for c in group for s in seeds])
        seeds=PLAN['seeds']
        for arm in next(iter(ok.values())):
            x=decisions(arm,seeds)
            refs=['source'] if arm!='source' else []
            if arm=='LION':
                refs+=['XYZ','CF30','old']
            if arm=='XYZ':
                refs+=['CF30']
            if arm=='LION_t0':
                refs+=['XYZ_t0','CF30']
            if arm!='source' and not refs:
                raise ValueError('Comparison missing')
            for ref in refs:
                d=pairs(x,decisions(ref,seeds),draws)
                results.append(dict(run_id=cfg['run_id'],group=name,arm=arm,reference=ref,**d,
                                    seed_correct='|'.join(str(decisions(arm,[s]).sum()) for s in seeds)))
    summary=[r for r in results if r['group'] in ('original','all15','other14','rotation')]
    return {'summary.csv':csv_bytes(summary),'per_corruption.csv':csv_bytes(results)},cfg


def verify(path):
    if sha(path.read_bytes())!=path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Archive digest mismatch')
    with ZipFile(path) as z:
        if (len(z.namelist())!=len(set(z.namelist())) or sum(u.file_size for u in z.infolist())>2**30
                or any(Path(u.filename).name!=u.filename or u.filename=='..' or chr(92) in u.filename
                       or (u.external_attr>>16)&0o170000==0o120000 for u in z.infolist()) or z.testzip()):
            raise ValueError('Unsafe archive')
        docs,cfg=recount(z.read)
        for key,data in docs.items():
            if data!=z.read(key):
                raise ValueError('Counts differ '+key)
        command=z.read('command.txt')
        if (cfg['run_id'].encode() not in command or cfg['package_sha'].encode() not in command
                or not z.read('notes.md') or not z.read('environment.txt') or
                not all(b'SCAN_PHASE_VERIFIED '+m in z.read('stdout.log') for m in (b'xyz',b'score'))):
            raise ValueError('Missing evidence')
        return cfg


if __name__=='__main__':
    if sys.argv[1]=='--write':
        store=MountStore(Path(sys.argv[2]))
        docs,cfg=recount(store.get)
        for key,data in docs.items():
            store.put(key,data)
    else:
        cfg=verify(Path(sys.argv[1]))
    print('SCAN_RECOUNT_VERIFIED',cfg['run_id'])
