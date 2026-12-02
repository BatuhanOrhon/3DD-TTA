"""Independently verify the 75 classifier outputs and count their paired decisions."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

HEADS=('point2vec','pointmae','dgcnn','curvenet','pointnext')
KINDS=('uniform','gaussian','background','impulse','upsampling','distortion_rbf','distortion_rbf_inv','density','density_inc','shear','rotation','cutout','distortion','occlusion','lidar')
N=581

def recount(read, source):
    rows=[]
    primary=[]
    for h in HEADS:
        for c in KINDS:
            name=f'{h}_{c}.npz'
            raw=read(name)
            assert hashlib.sha256(raw).hexdigest()==read(name+'.sha256').decode().strip()
            with np.load(io.BytesIO(raw),allow_pickle=False) as b:
                assert str(b['head'])==h and str(b['condition'])==c and str(b['source_sha256'])==source
                assert np.array_equal(b['ids'],np.arange(N))
                labels=b['labels']
                if not primary: base_labels=labels.copy()
                assert np.array_equal(labels,base_labels) and set(labels.tolist())==set(range(15))
                pred={}
                for k in ('cf_unit','cf_restored','t50_unit','t50_restored'):
                    v=b[k]
                    assert np.isfinite(v).all() and v.dtype==np.float32
                    if k.startswith('t50'):
                        assert v.shape==(N,3,15)
                        v=v.astype(np.float64)
                        v=np.exp(v-v.max(-1,keepdims=True))
                        v=(v/v.sum(-1,keepdims=True)).mean(1)
                    assert v.shape==(N,15)
                    pred[k]=v.argmax(1)
                row=dict(head=h,condition=c,n=N)
                for k,y in pred.items():row[k]=int((y==labels).sum())
                for m in ('cf','t50'):
                    native=b['native_'+m]
                    assert native.shape==(N,) and native.min()>=0 and native.max()<15
                    u,r=pred[m+'_unit'],pred[m+'_restored']
                    row[m+'_native']=int((native==labels).sum())
                    row[m+'_native_disagree']=int((native!=u).sum())
                    row[m+'_fixed']=int(((u!=labels)&(r==labels)).sum())
                    row[m+'_broken']=int(((u==labels)&(r!=labels)).sum())
                    assert row[m+'_fixed']-row[m+'_broken']==row[m+'_restored']-row[m+'_unit']
                rows.append(row)
                primary.append(((pred['cf_restored']==labels).astype(int)-(pred['t50_restored']==labels))-
                               ((pred['cf_unit']==labels).astype(int)-(pred['t50_unit']==labels)))
    def aggregate(sub):
        return {k:sum(row[k] for row in sub) for k in sub[0] if k not in ('head','condition')}
    overall=aggregate(rows)
    assert (overall['cf_native'],overall['t50_native'])==(21830,18677)
    # Resample the 581 physical IDs, keeping all 15 corruptions and five heads together.
    effect=np.stack(primary).mean(0)*100
    rng=np.random.default_rng(20261202)
    boot=np.concatenate([effect[rng.integers(N,size=(250,N))].mean(1) for _ in range(40)])
    result=dict(per_head={h:aggregate([r for r in rows if r['head']==h]) for h in HEADS},overall=overall,
                restored_minus_unit_cf_lead_pp=float(effect.mean()),cluster_95_pp=np.quantile(boot,[.025,.975]).tolist())
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    return result,buf.getvalue().encode()


def write_summary(directory, data):
    lines = [
        "# ScanObjectNN-C'de sınıflandırma öncesi merkez ve yarıçapın etkisi", "",
        "Aynı düzeltilmiş geometriler iki koordinat sisteminde aynı A100'de yeniden sınıflandırıldı. Doğruluklar yüzde, farklar yüzde puan.",
        "",
        "| Sınıflandırıcı | Karar | CF birim | t50 birim | Fark | CF özgün | t50 özgün | Fark |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def percent(value):
        return f"{value:.2f}".replace(".", ",")
    for head, record in [*data["per_head"].items(), ("Tümü", data["overall"])]:
        n = record["n"]
        row = [head, str(n)]
        for frame in ("unit", "restored"):
            cf, t50 = (record[f"{method}_{frame}"] for method in ("cf", "t50"))
            row.extend(percent(100 * count / n) for count in (cf, t50, cf - t50))
        lines.append("| " + " | ".join(row) + " |")
    low, high = data["cluster_95_pp"]
    effect = percent(data["restored_minus_unit_cf_lead_pp"])
    overall = data["overall"]
    lines.extend(["", f"Özgün merkez ve yarıçap geri verilince CF ile t50 arasındaki fark {effect} puan değişti. "
                  f"Aynı 581 nesnenin tüm bozulma ve sınıflandırıcıları birlikte tutularak hesaplanan %95 aralık {percent(low)} ile {percent(high)} puan.",
                  "", f"A100 birim çerçeve tekrarında tarihsel top-1 kararıyla ayrışma sayısı CloudFixer için {overall['cf_native_disagree']}, "
                  f"t50 için {overall['t50_native_disagree']}. Çerçeve etkisi A100 üzerinde ölçülen iki kol arasındaki eşli farktır. Tek üretim seed'i kullanıldı.",
                  "", "[Nesne bazında doğrulanmış sayımlar](verified.json) · [Bozulmalara göre sonuçlar](per_corruption.csv)"])
    (directory / "full_results.md").write_text("\n".join(lines) + "\n")

def main():
    p=argparse.ArgumentParser()
    p.add_argument('archive',type=Path);p.add_argument('--pack',type=Path);p.add_argument('--evidence',type=Path)
    a=p.parse_args()
    if a.pack:
        root=a.pack
        read=lambda n:(root/n).read_bytes()
        source=hashlib.sha256(read('run_scan_native_frame.py')).hexdigest()
        data,table=recount(read,source)
        with ZipFile(a.archive,'x',compression=ZIP_DEFLATED) as z:
            for h in HEADS:
                for c in KINDS:
                    for suf in ('.npz','.npz.sha256'):
                        name=f'{h}_{c}'+suf;z.writestr(name,read(name))
            for name in ('command.txt','config.json','environment.txt','stdout.log','notes.md','run_scan_native_frame.py','report.py'):
                z.writestr(name,read(name))
            if (root/'curve_calibration.json').is_file():
                for name in ('curve_calibration.json','curve_smoke.py','curve_pair.py','optimized_four.py'):
                    z.writestr(name,read(name))
            z.writestr('per_corruption.csv',table)
            compact=io.StringIO()
            fields=['head',*data['overall']]
            w=csv.DictWriter(compact,fields,lineterminator='\n');w.writeheader()
            for h,summary in dict(data['per_head'],overall=data['overall']).items():w.writerow(dict(head=h,**summary))
            z.writestr('summary.csv',compact.getvalue())
            z.writestr('verified.json',json.dumps(data,indent=2)+'\n')
    with ZipFile(a.archive) as z:
        source=hashlib.sha256(z.read('run_scan_native_frame.py')).hexdigest()
        data,table=recount(z.read,source)
        assert len(z.namelist())==len(set(z.namelist())) and data==json.loads(z.read('verified.json')) and z.read('per_corruption.csv')==table
        if a.evidence:
            a.evidence.mkdir(exist_ok=True,parents=True)
            for name in ('summary.csv','per_corruption.csv','verified.json'):
                (a.evidence/name).write_bytes(z.read(name))
            write_summary(a.evidence, data)
    print('FRAME_ARCHIVE_VERIFIED',data['overall'],hashlib.sha256(a.archive.read_bytes()).hexdigest())

if __name__=='__main__':main()
