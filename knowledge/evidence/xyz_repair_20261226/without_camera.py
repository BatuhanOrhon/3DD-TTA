"""Read-only sensitivity comparisons. Keep both cached two-view outputs in the record."""
from pathlib import Path
import json
import numpy as np
from . import cross as c
from .stress_verify import read
from .policy import HERE, GROUPS
from .tables import r


def analyze():
    ds='shapenet'
    def receipt(suffix):
        return json.loads((HERE/('receipt_shapenet_'+suffix+'.json')).read_bytes())
    halves=list(map(receipt,('cross_a','cross_b')))
    fair=receipt('cross_filter')
    parent=receipt('check')
    blocks={}
    equal={}
    data=[]
    for k in r.KINDS:
        saved=c.merge([read(f,ds,k) for f in halves])
        b=read(fair,ds,k)
        x=read(parent,ds,k)
        for tag in ('ids','keys','labels'):
            np.testing.assert_array_equal(saved[tag],b[tag])
            np.testing.assert_array_equal(saved[tag],x[tag])
        u=saved['logits']
        v=b['logits']
        clean=b['single']
        np.testing.assert_array_equal(u[:,[2,4]],v[:,[2,4]])
        np.testing.assert_array_equal(clean[~b['partial']],u[~b['partial']][:,[2,4]])
        grad=c.original(x,'filtered',np.arange(64))[:,2]
        data.append(dict(aligned=u[:,0],source_filtered=v[:,0],cf_shape=u[:,1],cf_mn=u[:,3],
                         cf_shape_filtered=v[:,1],cf_mn_filtered=v[:,3],two_shape=u[:,2],two_mn=u[:,4],
                         single_shape=clean[:,0],single_mn=clean[:,1],grad_filtered=grad))
        tmp=u.copy()
        tmp[:,[2,4]]=clean
        blocks[k]=dict(b,logits=tmp)
        same=v.copy()
        same[:,[2,4]]=clean
        equal[k]=dict(b,logits=same)
    comparisons=[('grad_filtered','cf_shape_filtered'),('grad_filtered','source_filtered'),('source_filtered','aligned')]
    for t in ('shape','mn'):
        cf='cf_'+t
        adapted='single_'+t
        comparisons.extend([(adapted,cf),(adapted,cf+'_filtered'),(adapted,'source_filtered'),
                            (cf+'_filtered',cf),('two_'+t,adapted)])
    comparisons.append(('single_mn','single_shape'))
    y=blocks['original']['labels']
    names={m:np.stack([z[m] for z in data]) for m in data[0]}
    groups=dict(GROUPS,other12=[j for j in GROUPS['ex_background'] if r.KINDS[j] not in ('lidar','occlusion')])
    paired=r.paired(names,y,comparisons,ds,groups=groups)
    tables=c.tables(fair['rid']+'_without_camera',blocks)
    balanced=c.tables(fair['rid']+'_without_camera',equal,c.FILTERED)
    return {'single_paired.csv':r.csv_text(paired),'single_transfer.csv':tables['summary.csv'],
            'single_equal_transfer.csv':balanced['summary.csv']}


if __name__=='__main__':
    for filename,body in analyze().items():
        path=HERE/filename
        if path.exists():assert path.read_text()==body
        else:
            with path.open('x') as out:out.write(body)
