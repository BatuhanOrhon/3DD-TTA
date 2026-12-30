"""Combine already verified paired rows without pooling objects, heads or devices."""
import csv

from .audit import ROOT
from .tables import csv_text


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def sources():
    for run in rows(ROOT/'runs.csv'):
        if run['mode']=='parity':
            continue
        yield 'L4',run['mode'],run['severity'],rows(ROOT/(run['run_id']+'_pairs.csv'))
    yield 'T4','legacy_xyz','5',rows(ROOT/'legacy_pairs.csv')
    for ds in ('modelnet','scan'):
        base=ROOT.parent/'xyz_channels_20261228/t4'
        hits={(r['group'],r['method']):r['correct'] for r in rows(base/(ds+'_pooled_summary.csv'))}
        pairs=[]
        for r in rows(base/(ds+'_pooled_paired.csv')):
            if r['group'] in ('original','all15'):
                pairs.append(dict(r,panel='development',objects=120,hits=hits[r['group'],r['method']],
                                  baseline_hits=hits[r['group'],r['control']]))
        yield 'T4','legacy_lion','5',pairs


def summary():
    data=[]
    for gpu,mode,level,pairs in sources():
        for r in pairs:
            if r['group'] not in ('original','all15') or r['panel']=='exclude_1206' or not r['hits']:
                continue
            n,a,b=int(r['n']),int(r['hits']),int(r['baseline_hits'])
            assert n==int(r['objects'])*(1 if r['group']=='original' else 15)
            assert a-b==int(r['gain'])-int(r['loss'])
            assert abs(100*(a-b)/n-float(r['diff_pp']))<1e-8
            data.append(dict(deney=mode,cihaz=gpu,küme=r['dataset'],grup=r['panel'],
                şiddet='temiz' if r['group']=='original' else level,nesne=r['objects'],karar=n,
                yöntem=r['method'],referans=r['control'],doğru=a,referans_doğru=b,düzelen=r['gain'],bozulan=r['loss'],
                fark_puan=round(float(r['diff_pp']),4),alt_95=round(float(r['lo']),4),üst_95=round(float(r['hi']),4),
                kayıt=r['run_id']))
    return data


if __name__=='__main__':
    assert __debug__
    out=ROOT/'comparison.csv'
    body=csv_text(summary())
    if not out.exists():
        with out.open('x') as f:
            f.write(body)
    assert out.read_text()==body
    print('Paired rows',len(rows(out)))
