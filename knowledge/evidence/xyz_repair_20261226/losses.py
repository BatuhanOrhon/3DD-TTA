"""All mistakes relative to the same CF30 comparator. Do not select on absolute difficulty."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from knowledge.evidence.xyz_transfer_20261226 import report as r
from knowledge.evidence.xyz_transfer_20261226.verify import HERE as TRANSFER,digest

HERE=Path(__file__).resolve().parent
NAMES=dict(modelnet='ModelNet40',scan='ScanObjectNN',shapenet='ShapeNet-C')
HEAD=('aligned','CF9','CF30','F','noPCA','F_guard','CF30_guard')


def data(ds):
    tag=ds+'_pca' if ds=='shapenet' else ds
    key=tag if ds=='shapenet' else 'modelnet'
    desc=json.loads((TRANSFER/('receipt_'+key+'.json')).read_bytes())['domains'][ds]
    rows={}
    for name in ('summary.csv','per_corruption.csv','paired.csv'):
        p=TRANSFER/(tag+'_'+name)
        assert digest(p)==desc['sha'][name]
        for v in csv.DictReader(p.read_text().splitlines()):
            assert v['dataset']==ds
            g=v['group']
            rec=rows.setdefault(g,dict(dataset=ds,condition=g,n=int(v['n'])))
            assert rec['n']==int(v['n'])
            if 'reference' not in v:
                rec[v['method']]=int(v['correct'])
            elif (v['method'],v['reference'])==('F','CF30'):
                rec.update({m:int(v[m]) for m in ('fixes','losses')})
                rec.update({m:float(v[m]) for m in ('pp','lo','hi')})
    out=[]
    for k in ['original',*r.KINDS[1:],'all15']:
        v=rows[k]
        delta=v['F']-v['CF30']
        assert delta==v['fixes']-v['losses'] and abs(100*delta/v['n']-v['pp'])<1e-5
        item={a:v[a] for a in ('dataset','condition','n',*HEAD,'fixes','losses','pp','lo','hi')}
        item['raw_source']=v.get('source','')
        item['loss_5pp']=k in r.KINDS[1:] and delta*100<=-5*v['n']
        item['inverse_source']=''
        if ds!='shapenet' and k in ('occlusion','lidar'):
            p=Path(desc['path'])/(k+'.npz')
            assert digest(p)==desc['sha'][p.name]
            with np.load(p) as b:
                assert (b['logits'][:,0].argmax(-1)==b['labels']).sum()==v['aligned']
                item['inverse_source']=int((b['inverse'].argmax(-1)==b['labels']).sum())
        out.append(item)
    for key in (*HEAD,'n','fixes','losses'):
        assert sum(v[key] for v in out[1:-1])==out[-1][key]
    return out


if __name__=='__main__':
    selected=sys.argv[1:] or NAMES
    rows=[]
    for ds in selected:
        items=data(ds)
        rows.extend(items)
        n=items[-1]['n']
        print(ds,'all15',*[str(round(100*items[-1][c]/n,2)) for c in HEAD],
            'CI',items[-1]['lo'],items[-1]['hi'])
        print('losses',[(i['condition'],round(i['pp'],2)) for i in sorted(items[1:-1],key=lambda i:i['pp']) if i['pp']<0])
        print('frame',[(i['condition'],i['aligned'],i['inverse_source']) for i in items if i['inverse_source']!=''])
    if not sys.argv[1:]:
        with (HERE/'losses.csv').open('x') as f:f.write(r.csv_text(rows))
