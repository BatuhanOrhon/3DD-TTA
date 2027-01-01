"""Reject incomplete or mispaired submissions before joining local TRAIN labels."""
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from .worker import w, x

BASE = Path('result/preparation/drn_kaggle_20270101')
ARMS = {
    'impact': 'measure high_limit high_prox',
    'control': 'legacy mask unique tight raw_legacy raw_mask raw_unique raw_tight off cf9 cf30a cf30b cf_unique',
    'geometry': 'base surface cap_only compact head_only zero_all zero_cap local_all local_cap local_cap_b '
                'energy shell local_surface local_surface_b prox cauchy balanced robust_half robust_one robust_surface',
    'transport': 'base surface fresh_5_1 fresh_5_2 fresh_8_1 fresh_8_2 fresh_10_1 fresh_10_2 same shrink full '
                 'stop fresh_surface fresh_8_2_b same_b fresh_surface_b',
}
SHAPE = '0059c9f87e1a57fa5f11aeb12bc89ad3584369bc35fc8091127d19c43a2e727f'
SHAPE_HEAD = '84bfa0812202b283689449a459d727c09d3ac04916c090d7d5913af59844844b'
DOMAINS = ('modelnet','scan','shapenet')


def names(phase,ds):
    if phase != 'half':
        return ARMS[phase].split()
    return ['single']+([] if ds=='shapenet' else ['repeat_head'])+[
        f'{lock}_{count}_{noise}' for lock in ('locked','free') for count in ('all','cap')
        for noise in ('zero','g0','g1')]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def delivery(folder):
    target = folder/'raw'
    cfg = load(folder/'config.json')
    phase = cfg['phase']
    meta = load(folder/'kernel/kernel-metadata.json')
    actual = load(folder/'pull/kernel-metadata.json')
    for k in ('is_private','enable_internet','enable_gpu','id','kernel_type','language'):
        assert meta[k]==actual[k]
    assert actual['is_private'] and not actual['enable_internet'] and actual['enable_gpu']
    assert set(actual['dataset_sources'])==set(meta['dataset_sources'])
    script = sha(folder/'kernel/drn.py')
    assert script==sha(folder/'pull'/actual['code_file'])
    assert cfg==load(target/'config.json') and cfg['inputs']==x.INPUT
    assert cfg['source']==sha(folder/'source.zip')==sha(target/'source.zip')
    with ZipFile(target/'source.zip') as z:
        assert z.testzip() is None
    done = load(target/'complete.json')
    assert 0<done['seconds']<cfg['timeout']
    groups = DOMAINS if phase=='half' else DOMAINS[:2]
    kinds = ('original',) if phase=='half' else w.KINDS
    files = {f'{ds}_{kind}_{i}.json' for ds in groups for kind in kinds for i in range(2)}
    files.update(('config.json','source.zip','env0.json','env1.json'))
    assert files == set(done['files'])
    for f,h in done['files'].items():
        assert sha(target/f)==h, f
    envs = [load(target/f'env{i}.json') for i in range(2)]
    for i,a in enumerate(envs):
        assert (a['rank'],a['device'],a['phase'])==(i,str(i),phase)
        assert a['heads']==x.STATES and a['prior']==x.source.AUTHOR_STATES['prior'] and 'T4' in a['gpu']
        assert a['backend']==envs[0]['backend'] and a['torch']==envs[0]['torch']
        if phase=='half':
            assert a['shape_head']==SHAPE_HEAD
    return dict(**cfg, kernel=actual['id'],image=actual['docker_image'],script=script,elapsed=done['seconds'],
                manifest=sha(target/'complete.json'),gpu=envs[0]['gpu'],torch=envs[0]['torch'],
                numpy=envs[0]['numpy'],cuda=envs[0]['cuda'],source_blocks=len(files)-4),envs,groups,kinds


def labels(ds, phase, folder):
    if ds=='shapenet':
        src=BASE/'shape/shrec_train.bin'
        assert sha(src)==SHAPE
        panel=np.load(src,allow_pickle=False)
        take=np.arange(32)
    else:
        panel,take,_=w.inputs(folder,ds,phase=='half')
        if phase!='half':
            take=np.flatnonzero(np.isin(panel['ids'],w.CHECK[ds]['half_missing']))
    with panel:
        ids=panel['ids'][take]
        truth=panel['labels'][take]
    assert len(ids)==len(set(ids))==dict(modelnet=40,scan=45 if phase=='half' else 15,shapenet=32)[ds]
    return ids,truth


def validate(folder, dest):
    cfg,envs,groups,kinds = delivery(folder)
    phase=cfg['phase']
    inputs=Path(os.environ['P'])
    assert sha(inputs/'inputs.zip')==x.INPUT
    packed = {}
    nrows=0
    for ds in groups:
        arms=names(phase,ds)
        ids,truth=labels(ds,phase,inputs/'unpacked')
        fields=('seconds','peak','H','F','C','degree','over12','moves','n','anchors','fwd','rev','prep','at_risk','max_gap')
        shape=(len(ids),len(kinds),len(arms))
        arr={f:np.full(shape,np.nan,dtype=np.float32) for f in fields}
        arr.update({k:np.full(shape,-1,dtype=np.int16) for k in ('pred','calls')})
        for rank,env in enumerate(envs):
            assert ids[rank::2].tolist()==env[ds]['ids'] and env[ds]['free']>.2*env[ds]['total']
            for k,kind in enumerate(kinds):
                block=load(folder/f'raw/{ds}_{kind}_{rank}.json')
                assert (block['ds'],block['kind'],block['rank'])==(ds,kind,rank)
                assert [v['uid'] for v in block['results']]==ids[rank::2].tolist()
                for j,item in enumerate(block['results']):
                    i=2*j+rank
                    assert item['seed']==20270101+100000*DOMAINS.index(ds)+ids[i]
                    rows=item['rows']
                    assert set(rows)==set(arms)
                    for a,key in enumerate(arms):
                        r=rows[key]
                        z=np.asarray(r['logits'])
                        assert z.shape==({'modelnet':40,'scan':15,'shapenet':55}[ds],) and np.isfinite(z).all()
                        assert int(z.argmax())==r['pred']
                        if 'reuse' in r:
                            assert r['logits']==rows[r['reuse']]['logits'] and r['calls']==r['seconds']==0
                        else:
                            calls=0 if key in ('head_only','repeat_head') else 30 if key in ('cf30a','cf30b','cf_unique') else 9
                            assert r['calls']==calls and r['seconds']>0 and r['peak']>0
                        if phase=='half':
                            assert r['H']>0 and r['C']>=0
                            if key.startswith(('free_','locked_')):
                                assert r['F']>0 and r['fwd']==int(.95*(r['anchors'] if '_cap_' in key else r['n']))
                        for field in arr:
                            if field in r:
                                assert np.isfinite(r[field])
                                arr[field][i,k,a]=r[field]
                        nrows+=1
        assert (arr['pred']>=0).all() and (arr['calls']>=0).all()
        for field,value in dict(**arr,ids=ids,truth=truth,kinds=kinds,arms=arms).items():
            if field not in fields or np.isfinite(value).any():
                packed[ds+'_'+field]=value
    dest.mkdir(parents=True,exist_ok=True)
    scores=dest/(phase+'.npz')
    with scores.open('xb') as f:
        np.savez_compressed(f,**packed)
    receipt=dict(**cfg,rows=nrows,scores=sha(scores))
    (dest/(phase+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    print(phase,nrows,'records',receipt['scores'])


if __name__=='__main__':
    validate(Path(sys.argv[1]),Path(sys.argv[2]))
