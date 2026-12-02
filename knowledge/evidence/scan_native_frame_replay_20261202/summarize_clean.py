"""Join native clean-geometry distances to the published paired top-1 decisions."""
import argparse,csv,io,json
from pathlib import Path
import sys
from zipfile import ZipFile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts import report_scan_t50 as r

def main(csv_path,archive,output):
    assert r.file_sha(csv_path)=='331d9c8b3cfef7a196068a6ffc22c1e371b2b6dc5cb9ef89991fc6fee0dbf3e3'
    assert r.file_sha(archive)=='1450012b5c76bf9d9739670fe89d519c9cbbc0deb00b7155af34452abfd0e25b'
    with csv_path.open() as f:
        rows={(x['condition'],int(x['id'])):x for x in csv.DictReader(f)}
    assert len(rows)==len(r.CORRUPTIONS)*r.N
    keys=('input','input_next_object','cf','t20','t10','t0')
    all_cd=[];cf_ok=[];pm_ok=[]
    def summary(ds,co,po):
        pm_cd=ds[...,3:].mean(-1)
        cf_better=ds[...,2]<pm_cd
        return dict(shapes=int(cf_better.size),avg_cd=dict(zip(keys,ds.reshape(-1,len(keys)).mean(0).tolist())),
           points_to_same_object_closer_than_next=int((ds[...,0]<ds[...,1]).sum()),
           objects_cf_closer_than_avg_t50=int(cf_better.sum()),
           net_cf_correct_all=int(co.sum()-po.sum()),
           net_cf_correct_where_cf_closer=int(co[cf_better].sum()-po[cf_better].sum()),
           net_cf_correct_else=int(co[~cf_better].sum()-po[~cf_better].sum()))
    counts={}
    with ZipFile(archive) as z:
        labels=r.labels_from(z.read('label.npy'))
        data=z.read(r.CF_PRED);assert r.sha(data)==r.CF_PRED_SHA
        pc=np.frombuffer(data,np.uint8).reshape(5,15,r.N)
        for j,k in enumerate(r.CORRUPTIONS):
            cf=pc[:,j,:].T==labels[:,None]
            ours=[]
            for h in r.HEADS:
                pred=[]
                for ids in r.blocks(r.BLOCK):
                    n=f'store/{h}_{k}_{ids[0]:04}.npz'
                    br,_=r.checked_object(z.read,n)
                    with np.load(io.BytesIO(br),allow_pickle=False) as b:
                        r.check_ids(b,ids,labels,n);pred.extend(r.probabilities_and_terminal(b['logits'])[0])
                ours.append(np.array(pred)==labels)
            pm=np.stack(ours,1)
            assert all(int(rows[k,i]['label'])==labels[i] for i in range(r.N))
            cd=np.array([[float(rows[k,i][m]) for m in keys] for i in range(r.N)])
            assert np.isfinite(cd).all() and (cd>=0).all()
            counts[k]=summary(cd,cf,pm);all_cd.append(cd);cf_ok.append(cf);pm_ok.append(pm)
    total=summary(np.stack(all_cd),np.stack(cf_ok),np.stack(pm_ok));assert total['net_cf_correct_all']==3153
    output.write_text(json.dumps(dict(overall=total,conditions=counts),indent=2)+'\n')
    print(json.dumps(total))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ('csv_path','archive','output'):p.add_argument(s,type=Path)
    a=p.parse_args();main(a.csv_path,a.archive,a.output)
