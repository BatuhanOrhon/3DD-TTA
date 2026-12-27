"""Lock one cross-domain rule before measuring its 15-corruption panel."""
import json
from pathlib import Path
from hashlib import sha256

import numpy as np
from knowledge.evidence.xyz_transfer_20261226.scores import decide
from .rules import ARMS
from .tables import CORE,r,validate

HERE=Path(__file__).resolve().parent
CAND=('filtered','graph','prox','combined','prox_filtered','prox_graph','prox_combined')
CONTROLS=('protected','combined_guard')
EXTRA=('graph','prox','prox_extra','prox_graph')
BASE=('aligned','CF30','F')
GROUPS=dict(r.GROUPS,ex_background=[i for i in r.GROUPS['all15'] if r.KINDS[i]!='background'])

def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def results(z,extra,filtered,partial,variants):
    assert z.shape[:-2]==extra.shape[:-1]==filtered.shape==partial.shape and not (partial&filtered).any()
    aligned,cf,base=[z[...,j,:] for j in range(3)]
    clean=np.where(filtered[...,None],extra,base)
    combo=np.where(partial[...,None],decide(base,extra),clean)
    guarded=decide(aligned,combo)
    graph,prox,pm_view,pm_graph=[variants[...,j,:] for j in range(len(EXTRA))]
    pm_clean=np.where(filtered[...,None],pm_view,prox)
    return dict(aligned=aligned,CF30=cf,F=base,filtered=clean,combined=combo,combined_guard=guarded,
                graph=graph,prox=prox,prox_graph=pm_graph,prox_filtered=pm_clean,
                prox_combined=np.where(partial[...,None],decide(prox,pm_view),pm_clean),
                protected=np.where((partial|filtered)[...,None],combo,guarded))


def pilot_scores(ds,receipt):
    record=receipt['domains'][ds]
    blocks=[]
    for k in CORE:
        path=Path(record['path'])/(k+'.npz')
        assert digest(path)==record['sha'][path.name]
        with np.load(path) as f:b=dict(f)
        if not blocks:y=b['labels']
        validate(ds,k,b,np.array(record['ids']),y)
        a=b['logits']
        mask=b['removed']>0
        other=np.where(mask[:,None],a[:,ARMS.index('filtered')],a[:,ARMS.index('inverse')])
        z=results(a[:,:3],other,mask,b['partial'],a[:,[ARMS.index(m) for m in EXTRA]])
        blocks.append({m:int((v.argmax(-1)==y).sum()) for m,v in z.items()})
    return dict(n=len(y),clean=blocks[0],core7={m:sum(b[m] for b in blocks[1:]) for m in blocks[0]})


def ranking(scores):
    rows={}
    for name in CAND:
        damage=[s['clean']['F']-s['clean'][name] for s in scores.values()]
        delta=[(s['core7'][name]-s['core7']['CF30'])*100/(7*s['n']) for s in scores.values()]
        rows[name]=dict(clean_loss=damage,deltas=delta,worst=min(delta),mean=sum(delta)/len(delta))
    loss=min(max(v['clean_loss']) for v in rows.values())
    allowed=[k for k,v in rows.items() if max(v['clean_loss'])<=max(1,loss)]
    best=max(allowed,key=lambda k:(round(rows[k]['worst'],8),round(rows[k]['mean'],8)))
    return dict(winner=best,rank=rows,counts=scores)


def choose():
    inp={k:HERE/('receipt_'+k+'.json') for k in ('modelnet','shapenet')}
    out=ranking({d:pilot_scores(d,json.loads(inp['shapenet' if d=='shapenet' else 'modelnet'].read_bytes()))
                 for d in ('modelnet','scan','shapenet')})
    out['pilot_sha256']={k:digest(v) for k,v in inp.items()}
    return out


def tables(ds,rid,blocks):
    z=np.stack([blocks[k]['base'] for k in r.KINDS])
    fields=[np.stack([blocks[k][tag] for k in r.KINDS]) for tag in ('extra','filtered','partial','variants')]
    scores=results(z,*fields)
    y=blocks['original']['labels']
    pairs=[(a,b) for a in (*CAND,*CONTROLS) for b in ('F','CF30')]+[('F','CF30')]
    pairs.extend((m,'prox') for m in ('prox_filtered','prox_graph','prox_combined'))
    summary=[];per=[]
    for g,ix in {**{k:[i] for i,k in enumerate(r.KINDS)},**GROUPS}.items():
        for name,v in scores.items():
            ok=v[ix].argmax(-1)==y[None]
            (per if g in r.KINDS else summary).append(dict(run_id=rid,dataset=ds,group=g,method=name,
                 n=ok.size,correct=int(ok.sum()),accuracy_pct=round(100*float(ok.mean()),6),
                 filtered=int(fields[1][ix].sum()),second_view=int(fields[2][ix].sum()),
                 reused=sum(int(blocks[r.KINDS[i]]['reused'].sum()) for i in ix),
                 additional_seconds=round(sum(float(blocks[r.KINDS[i]]['seconds']) for i in ix),4),
                 peak_mib_shared=max(float(blocks[r.KINDS[i]]['peak_mib']) for i in ix)))
    return dict(zip(('summary.csv','per_corruption.csv','paired.csv'),map(r.csv_text,
             (summary,per,r.paired(scores,y,pairs,ds,groups=GROUPS)))))


if __name__=='__main__':
    result=choose()
    with (HERE/'choice.json').open('x') as f:json.dump(result,f,indent=2)
    print(result['winner'],result['rank'])
