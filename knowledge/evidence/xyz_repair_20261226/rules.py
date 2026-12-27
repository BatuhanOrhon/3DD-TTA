"""Preprocessing uses geometry alone. The score selector never sees a label or a condition."""
import numpy as np
from scipy.spatial import cKDTree
from knowledge.evidence.xyz_transfer_20261226.scores import decide

RULE=dict(k=8,tail_radius=4.,min_tail=.02,drop_radius=2.,max_drop=.10,
          partial_tail=.02,duplicate_fraction=.10)
ARMS=('aligned','CF30','F','off','half','double','trim80','obs_only','filtered','random_drop','inverse',
      'graph','prox','prox_half','prox_trim80','prox_filtered','prox_random','prox_extra','prox_graph','prox_t0')


def component_keep(raw):
    from scipy.sparse.csgraph import connected_components
    u,idx=np.unique(raw,axis=0,return_inverse=True)
    if len(u)<=RULE['k']:return np.ones(len(raw),bool)
    tree=cKDTree(u)
    radius=np.median(tree.query(u,RULE['k']+1)[0][:,-1])
    graph=tree.sparse_distance_matrix(tree,1.25*radius,output_type='coo_matrix')
    _,labels=connected_components(graph,directed=False)
    keep=np.bincount(labels)[labels[idx.reshape(-1)]]>=.01*len(u)
    return keep if keep.mean()>=.90 else np.ones(len(raw),bool)


def mean_logprob(logits):
    assert logits.ndim==2 and logits.shape[0]==3 and np.isfinite(logits).all()
    z=logits.astype('float64')
    z-=z.max(-1,keepdims=True)
    p=np.exp(z)
    return np.log((p/p.sum(-1,keepdims=True)).mean(0).clip(min=1e-300)).astype('float32')


def spatial(raw):
    if raw.ndim!=2 or raw.shape[1]!=3 or not np.isfinite(raw).all():raise ValueError('Invalid cloud')
    pts,idx=np.unique(raw,axis=0,return_inverse=True)
    keep=np.ones(len(raw),bool)
    dup=1.-len(pts)/len(raw)
    if len(pts)<=RULE['k']:return keep,False,dict(dup=dup,tail=0.,sparse=0.)
    radius=cKDTree(pts).query(pts,RULE['k']+1)[0][:,-1]
    ratio=radius/np.median(radius)
    tail=float(np.mean(ratio>RULE['tail_radius']))
    sparse=float(np.mean(ratio>RULE['drop_radius']))
    partial=dup>=RULE['duplicate_fraction'] or sparse>=RULE['partial_tail']
    if tail>=RULE['min_tail'] and sparse<=RULE['max_drop'] and dup<RULE['duplicate_fraction']:
        keep=ratio[idx.reshape(-1)]<=RULE['drop_radius']
        partial=False
    return keep,bool(partial),dict(dup=dup,tail=tail,sparse=sparse)


def choices(z,partial):
    scores={k:z[...,i,:] for i,k in enumerate(ARMS)}
    base=scores['F']
    best=decide(base,scores['inverse'])
    scores['two_views']=best
    scores['gated_view']=np.where(partial[...,None],best,base)
    scores['combined']=np.where(partial[...,None],best,scores['filtered'])
    scores['prox_combined']=np.where(partial[...,None],decide(scores['prox'],scores['prox_extra']),scores['prox_filtered'])
    del scores['prox_extra']
    for k in ('F','CF30','combined'):
        scores[k+'_guard']=decide(scores['aligned'],scores[k])
    return scores
