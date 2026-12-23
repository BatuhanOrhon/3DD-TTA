"""Publish only complete, double-checked condition tables. No Colab calls."""
import csv
import datetime
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from verify import HERE, PREP, p, verify

TITLES={'scan':'ScanObjectNN-C','modelnet':'ModelNet40-C'}
NAMES=['Ham kaynak','CloudFixer 30','D','Sıfır XYZ PM','Sıfır XYZ t0','Koşullu XYZ + LION']


def fmt(x):
    return f'{x:.2f}'.replace('.',',')


def clean(ds,blocks):
    n=p.SETS[ds][0]
    hit=np.concatenate([b['pred']==b['labels'][:,None,None] for b in blocks]).astype(float)*100
    assert hit.shape==(n,2,6)
    w=np.random.default_rng(p.SEED+1).multinomial(n,np.full(n,1/n),10000)/n
    rows=[]
    for i,h in enumerate(p.HEADS):
        for j,m in enumerate(p.METHODS):
            a=hit[:,i,j]
            d=a-hit[:,i,1]
            lo,hi=np.quantile(w@d,[.025,.975])
            rows.append(dict(head=h,method=m,n=n,correct=round(a.sum()/100),pct=a.mean(),
                             pp_cf=d.mean(),lo=lo,hi=hi,pp_source=a.mean()-hit[:,i,0].mean()))
    return rows


def render(plan,progress,cache):
    n=progress['inputs']
    dt=datetime.datetime.fromtimestamp(progress['at'],datetime.timezone.utc).strftime('%d.%m.%Y %H.%M UTC')
    lines=['# DGCNN ve CurveNet · Test sonuçları','',
           f"Son kayıt {dt} · **{n:,} / 48,784 girdi** · {progress['verified_blocks']} / 1552 blok".replace(',','.'),
           '', 'Sıra ScanObjectNN-C ve ModelNet40-C. Her veri kümesinde temiz girdi ve şiddet 5 düzeyinde 15 bozulma. '
           'Yalnız tüm nesneleri doğrulanmış koşullar tabloda görünür. Saat, son yerel denetimi gösterir.','']
    for ds,title in TITLES.items():
        folder=PREP/'recount'/ds
        lines.extend(['## '+title,''])
        done=progress['downloaded'][ds]
        if not done:
            lines.extend(['Henüz tam koşul doğrulanmadı.',''])
            continue
        for kind in done:
            if (ds,kind) not in cache:
                rec=json.loads((PREP/(ds+'_'+kind+'_verified.json')).read_bytes())
                blocks=verify(HERE.parents[2]/rec['local'],plan,ds,kind,rec['sha256'])
                cache[ds,kind]=p.report(blocks,ds,[kind],plan['run_id'])
                if kind=='original':
                    cache[ds,'clean']=clean(ds,blocks)
                else:
                    # A recovered condition may contain timings from two different GPUs.
                    groups=cache.setdefault((ds,'timing'),{})
                    for b in blocks:
                        if len(b['ms']):
                            groups.setdefault((str(b['attempt']),str(b['boot'])),[]).append(b['ms'])
        for h,label in zip(p.HEADS,['DGCNN','CurveNet']):
            lines.extend(['### '+label,'','| Koşul · doğruluk (%) | '+' | '.join(NAMES)+' |',
                          '|---|'+'---:|'*len(NAMES)])
            for kind in done:
                row=[fmt(r['accuracy_pct']) for r in cache[ds,kind] if r['head']==h]
                name='Temiz' if kind=='original' else kind.replace('_',' ')
                lines.append('| '+name+' | '+' | '.join(row)+' |')
            lines.append('')
            if 'original' in done:
                clean_row=next(r for r in cache[ds,'clean'] if r['head']==h and r['method']==p.PRIMARY)
                lines.extend([f"Koşullu yöntemin temizde CloudFixer farkı {fmt(clean_row['pp_cf'])} puan "
                              f"(%95 eşli aralık [{fmt(clean_row['lo'])}, {fmt(clean_row['hi'])}]).",''])
            if ds in progress['recount']:
                with (folder/'summary.csv').open() as f:
                    rows=[r for r in csv.DictReader(f) if r['head']==h and r['group']=='all15']
                with (folder/'paired.csv').open() as f:
                    pair=next(r for r in csv.DictReader(f) if r['head']==h and r['group']=='all15' and
                              r['method']==p.PRIMARY and r['base']=='CF30')
                lines.extend(['| 15 bozulma | Doğruluk (%) |','|---|---:|'])
                for m,r in zip(NAMES,rows):
                    lines.append('| '+m+' | '+fmt(float(r['accuracy_pct']))+' |')
                lines.extend(['',f"Koşullu yöntemin bozukta CloudFixer farkı {fmt(float(pair['pp']))} puan "
                              f"(%95 eşli aralık [{fmt(float(pair['lo']))}, {fmt(float(pair['hi']))}]).",''])
                for (attempt,boot),parts in cache[ds,'timing'].items():
                    assert attempt.startswith('r') and attempt[1:].isdigit()
                    source=json.loads((PREP/f'plan_{attempt}.json').read_bytes())
                    assert source['attempt']==attempt and source['run_id']==plan['run_id']
                    assert source['boot']==boot and source['frozen']==plan['frozen']
                    ms=np.concatenate(parts)[:,p.HEADS.index(h)]
                    mean=ms.mean(0)
                    gpu=source.get('gpu','NVIDIA L4')
                    lines.extend([f'**{gpu} · {attempt} · {len(ms)} tek nesne ölçümü/yöntem**','',
                                  '| Yöntem | B1 ms | p95 ms | Hız oranı |','|---|---:|---:|---:|'])
                    for m,avg,p95 in zip(NAMES,mean,np.quantile(ms,.95,axis=0)):
                        lines.append(f'| {m} | {fmt(avg)} | {fmt(p95)} | {fmt(mean[1]/avg)} |')
                    lines.append('')
    lines.extend(['## Okuma notu','',
                  'Koşullu XYZ t0 + LION birincil aday, DGCNN birincil ağdır. Tam doğruluk tüm test kimliklerini, '
                  'süreler önceden belirlenmiş 16 nesnenin bağımsız tekil tekrarlarını kullanır. '
                  'Hız oranı CloudFixer süresinin yöntem süresine bölümüdür. '
                  'Tek tohum ve önceki test erişimi genelleme iddiasını sınırlar.'])
    return '\n'.join(lines)+'\n'


def watch(attempt):
    assert attempt.startswith('r') and attempt[1:].isdigit()
    plan=json.loads((PREP/('plan_'+attempt+'.json')).read_bytes())
    output=PREP/('report_'+attempt+'.md')
    cache={}
    print('REPORTING',os.getpid(),flush=True)
    while time.time()<plan['cutoff']+1800:
        progress=json.loads((PREP/('progress_'+attempt+'.json')).read_bytes())
        assert progress['run']==plan['run_id']
        text=render(plan,progress,cache)
        temp=output.with_suffix('.tmp')
        temp.write_text(text)
        temp.replace(output)
        if len(progress['recount'])==2:
            print('REPORT_COMPLETE',flush=True)
            return
        time.sleep(60)


if __name__=='__main__':
    watch(sys.argv[1])
