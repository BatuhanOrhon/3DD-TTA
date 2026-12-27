"""Verify both matched prior runs against archived test IDs, scores and checkpoints."""
import json
import os
from pathlib import Path
import numpy as np
from knowledge.evidence.xyz_transfer_20261226.verify import digest, inputs
from . import cross as c, policy as p
from .submit import HERE,TRANSFER
from .rules import spatial,component_keep

DS='shapenet'


def blocks(root,plan,spec,cfg,log):
    matched=spec['matched']
    ref=spec['parent']
    assert ref==json.loads((TRANSFER/'receipt_shapenet.json').read_bytes())
    assert matched==json.loads((HERE/'receipt_shapenet_check.json').read_bytes())
    mn=json.loads((TRANSFER/'receipt_modelnet.json').read_bytes())
    half=cfg['half']
    filtered=half=='filter'
    methods=c.FILTERED if filtered else c.METHODS
    assert plan['datasets']==[DS] and plan['cross']==spec['cross']==half
    assert plan['boot']==matched['boot']==ref['boot']==mn['boot']
    assert cfg['parent']==matched['rid'] and spec['modelnet_rid']==mn['rid']
    assert p.choose()==spec['choice']==json.loads((HERE/'choice.json').read_bytes())
    assert cfg['selection']==spec['choice']['winner'] and cfg['weight']==spec['prior_hash']==c.WEIGHT
    assert tuple(cfg['methods'])==methods and tuple(cfg['kinds'])==p.r.KINDS
    assert cfg['stride']==p.r.STRIDES[DS] and cfg['subset_seed']==c.SEED
    src=ref['domains'][DS]
    prior=Path(src['path'])
    assert digest(prior/'config.json')==src['sha']['config.json'] and digest(prior/'source.zip')==ref['source']
    orig=json.loads((prior/'config.json').read_bytes())
    alt=[mn['domains']['modelnet']['weights'][0],orig['states'][1]]
    if filtered:
        assert cfg['states']==orig['states'] and cfg['alt_states']==spec['alt_states']==alt
        assert spec['paired']==[json.loads((HERE/('receipt_shapenet_cross_'+h+'.json')).read_bytes()) for h in 'ab']
        assert cfg['paired']==[m['rid'] for m in spec['paired']]
    else:assert cfg['states']==alt
    assert cfg['cf']==orig['cf'] and cfg['cf']['n_update']==30 and orig['inputs']==cfg['inputs']
    panel=Path(os.environ['SHAPE_PANEL'])
    ids,y=inputs(DS,panel,orig,prior/'source.zip')
    pos=np.arange(64) if filtered else c.positions(half)
    split=json.loads((HERE/'prior_split.json').read_bytes())
    assert split['seed']==c.SEED and cfg['ids']==ids[pos].tolist()
    if not filtered:assert cfg['ids']==split['ids'][half]
    cached=matched['domains'][DS]
    parent=Path(cached['path'])
    assert digest(parent/'config.json')==cached['sha']['config.json']
    prev=json.loads((parent/'config.json').read_bytes())
    assert prev['selection']==cfg['selection'] and prev['parent']==ref['rid'] and prev['states']==orig['states']
    out={}
    for k in p.r.KINDS:
        file=k+'.npz'
        path=root/DS/file
        token=' BLOCK_READY '+DS+' '+k+' '+digest(path)
        assert sum(l.endswith(token) for l in log)==1 and digest(parent/file)==cached['sha'][file]
        with np.load(path) as f:b=out[k]=dict(f)
        assert tuple(b['methods'])==methods and str(b['condition'])==k
        for tag,v in [('ids',ids),('labels',y),('keys',ids+p.r.KINDS.index(k)*cfg['stride'])]:
            np.testing.assert_array_equal(b[tag],v[pos])
        z=b['logits']
        assert z.shape==(len(pos),5,55) and np.isfinite(z).all() and z.dtype==np.float32
        with np.load(parent/file) as old:
            np.testing.assert_array_equal(old['ids'],ids)
            np.testing.assert_array_equal(old['labels'],y)
            np.testing.assert_array_equal(old['keys'][pos],b['keys'])
            previous=c.original(old,cfg['selection'],pos)
            if filtered:
                assert cfg['single']=='prox_filtered'
                np.testing.assert_array_equal(old['partial'],b['partial'])
                np.testing.assert_array_equal(c.original(old,cfg['single'],pos)[:,2],b['single'][:,0])
        if filtered:
            parts=[]
            for item in spec['paired']:
                rec=item['domains'][DS]
                srcpath=Path(rec['path'])/file
                assert digest(srcpath)==rec['sha'][file] and rec['states']==alt
                with np.load(srcpath) as f:parts.append(dict(f))
            original=c.merge(parts)
            for field in ('ids','labels','keys'):np.testing.assert_array_equal(original[field],b[field])
            np.testing.assert_array_equal(previous,original['logits'][:,:3])
            np.testing.assert_array_equal(z[:,[2,4]],original['logits'][:,[2,4]])
            a=b['single']
            assert a.shape==(64,2,55) and np.isfinite(a).all()
            np.testing.assert_allclose(np.exp(a.astype('float64')).sum(-1),1.,atol=2e-6)
            np.testing.assert_array_equal(a[~b['partial']],z[~b['partial']][:,[2,4]])
            keep=b['removed']==0
            np.testing.assert_array_equal(z[keep],original['logits'][keep])
        else:np.testing.assert_array_equal(previous,z[:,:3])
        name='data/shapenet_c/data_'+('original' if k=='original' else k+'_5')+'.npy'
        assert digest(panel/name)==orig['files'][name]['sha256']
        raw=np.load(panel/name,mmap_mode='r')[ids[pos]]
        for i,a in enumerate(raw):
            keep,partial,_=spatial(a)
            if filtered:
                assert b['removed'][i]==int((~keep).sum()) and not b['extra'][i]
                continue
            if not keep.all() and cfg['selection'].endswith('graph'):keep=component_keep(a)
            assert b['removed'][i]==(0 if cfg['selection']=='prox' else int((~keep).sum()))
            assert b['extra'][i]==(partial and cfg['selection'].endswith('combined'))
        assert b['elapsed'].shape==(len(pos),) and np.isfinite(b['elapsed']).all() and (b['elapsed']>0).all()
        assert 0<float(b['seconds'])<np.inf and 0<float(b['peak_mib'])<np.inf
    if filtered:
        assert sum(np.count_nonzero(b['removed']) for b in out.values())==61
        assert sum(np.count_nonzero(b['partial']) for b in out.values())==189
    for name,body in c.tables(root.name,out,methods).items():
        assert (root/DS/name).read_text()==body,name
    print('ShapeNet',half,len(pos),len(out),cfg['selection'],'verified')


def pool():
    receipts=[json.loads((HERE/('receipt_shapenet_cross_'+h+'.json')).read_bytes()) for h in 'ab']
    parts=[v['domains'][DS] for v in receipts]
    for field in ('boot','inputs','integration','kinds'):
        assert receipts[0][field]==receipts[1][field]
    assert parts[0]['states']==parts[1]['states']
    idx=np.concatenate([c.positions(h) for h in 'ab'])
    order=np.argsort(idx)
    np.testing.assert_array_equal(idx[order],np.arange(64))
    combined={}
    for k in p.r.KINDS:
        pieces=[]
        for d in parts:
            file=Path(d['path'])/(k+'.npz')
            assert digest(file)==d['sha'][file.name]
            with np.load(file) as f:pieces.append(dict(f))
        b=combined[k]={m:np.concatenate([v[m] for v in pieces])[order] for m in ('logits','ids','labels','keys')}
        np.testing.assert_array_equal(b['ids'],p.r.SHAPE_IDS)
        np.testing.assert_array_equal(b['keys'],p.r.SHAPE_IDS+p.r.STRIDES[DS]*p.r.KINDS.index(k))
        np.testing.assert_array_equal(b['labels'],combined['original']['labels'])
        b['seconds']=sum(float(a['seconds']) for a in pieces)
        b['peak_mib']=max(float(a['peak_mib']) for a in pieces)
    for f,body in c.tables('+'.join(r['rid'] for r in receipts),combined).items():
        with (HERE/('shapenet_cross_all_'+f)).open('x') as output:output.write(body)


if __name__=='__main__':
    pool()
