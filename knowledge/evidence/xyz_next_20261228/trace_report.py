"""Rebuild trace comparisons from the raw content-addressed arrays."""
import json
import sys
import numpy as np
from .audit import digest, panel, csv_text, save
from .verify import PREP, ROOT

def report(rid):
    receipt=json.loads((ROOT/(rid+'.json')).read_bytes())
    assert receipt['status']=='complete' and receipt['module']=='diagnostic'
    results=[]
    for ds,domain in receipt['domains'].items():
        with panel(ds) as inputs:
            for kind,sha in domain['blocks'].items():
                path=PREP/rid/ds/(kind+'.npz')
                assert digest(path.read_bytes())==sha
                with np.load(path,allow_pickle=False) as b:
                    for j,uid in enumerate(b['ids']):
                        i,=np.flatnonzero(inputs['ids']==uid)
                        info=json.loads(str(b[str(i)+'_trace']))
                        values={}
                        def load(field):
                            h,dtype,shape=field
                            if h not in values:
                                values[h]=b[str(i)+'_'+h]
                                assert digest(values[h].tobytes())==h
                            return values[h].view(dtype).reshape(shape)
                        traces={m:{k:load(v) for k,v in trace.items()} for m,trace in info['mapping'].items()}
                        for n,m in enumerate(b['methods']):
                            np.testing.assert_array_equal(traces[m]['logits'][0],b['logits'][j,n])
                        for name,a,c in [('observer','plain','first'),('repeat','first','second'),
                                         ('prefix','second','full'),('order','full','cross')]:
                            left,right=traces[a],traces[c]
                            maxima={}
                            for field,val in left.items():
                                assert val.shape==right[field].shape and val.dtype==right[field].dtype
                                maxima[field]=float(np.abs(val.astype('d')-right[field].astype('d')).max())
                            assert list(map(tuple,info['checks'][name]))==list(maxima.items())
                            if name!='observer':
                                assert all(maxima[f'{step:02d}/{field}']==0 for step in range(30) for field in ('t','eps'))
                            diff=[f for f,d in maxima.items() if d]
                            first=diff[0] if diff else ''
                            results.append(dict(dataset=ds,condition=kind,id=uid,key=b['keys'][j],comparison=name,
                                fields=len(maxima),first=first,first_max=maxima.get(first,0.),
                                final=maxima['final'],input=maxima['classifier_input'],logit=maxima['logits'],
                                argmax=int(left['logits'].argmax()!=right['logits'].argmax()),
                                pose_change=int(b['angle'][j,0]!=b['angle'][j,1]),
                                xyz_max=float(np.abs(np.diff(b['xyz_logits'][j],axis=0)).max())))
    assert len(results)==104
    save(rid+'_trace.csv',csv_text(results))
    from collections import Counter
    for name in ('observer','repeat','prefix','order'):
        rows=[r for r in results if r['comparison']==name]
        print(name,Counter(r['first'] for r in rows),max(r['logit'] for r in rows),
              sum(r['logit']>1.e-4 for r in rows),sum(r['argmax'] for r in rows),
              sum(r['pose_change'] for r in rows),max(r['xyz_max'] for r in rows))

if __name__=='__main__':
    assert __debug__
    report(sys.argv[1])
