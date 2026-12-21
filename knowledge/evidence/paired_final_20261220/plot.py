"""Accuracy differences in percentage points. The clean row is separate."""
import csv
from pathlib import Path
import sys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from knowledge.evidence.scan_mean_20261220.plot import DARK, GRAY, plt
from . import protocol as p

HERE=Path(__file__).parent


def plot(ds):
    title={'scan':'ScanObjectNN-C','modelnet':'ModelNet40-C'}[ds]
    rows={}
    for suffix in ('per_corruption','summary'):
        with (HERE/f'{ds}_{suffix}.csv').open() as f:
            for r in csv.DictReader(f):
                rows[r['head'],r['group'],r['method']]=float(r['accuracy_pct'])
    kinds=(*p.KINDS[1:],'all15','original')
    labels=[s.replace('_',' ').capitalize().replace('rbf','RBF').replace('Lidar','LiDAR') for s in kinds[:-2]]
    fig,axes=plt.subplots(1,2,figsize=(12.4,9.3),gridspec_kw=dict(left=.174,right=.985,top=.78,bottom=.12,wspace=.055))
    fig.text(.031,.94,title+'    /    CloudFixer’a göre doğruluk farkı',size=20,weight='bold')
    fig.text(.031,.892,f'{p.SETS[ds][0]:,} test nesnesi   ·   15 bozulma   ·   Şiddet 5   ·   Yüzde puan'.replace(',','.'),color=GRAY,size=12)
    colors=LinearSegmentedColormap.from_list('delta',['#e88b62','#f6f7fa','#58c5b4'])
    for ax,h,name in zip(axes,p.HEADS,('DGCNN','CurveNet')):
        values=np.array([[rows[h,k,m]-rows[h,k,'CF30'] for m in p.METHODS[2:]] for k in kinds])
        np.testing.assert_allclose(values[:15].mean(0),values[15])
        ax.imshow(values,aspect='auto',cmap=colors,norm=TwoSlopeNorm(0,-14,14))
        ax.set_xticks(range(4),['D','XYZ PM','XYZ t0','Koşullu'])
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=7)
        ax.set_title(name,loc='left',pad=35)
        ax.set_yticks([])
        for y in (3.5,14.5,15.5):
            ax.axhline(y,color='white',lw=3)
        for (i,j),v in np.ndenumerate(values):
            txt=(f'{v:+.2f}' if v else '0,00').replace('.',',').replace('-','−')
            ax.text(j,i,txt,ha='center',va='center',weight='bold' if i>=15 else 'normal')
    axes[0].set_yticks(range(17),labels+['15 tür ortalaması','Temiz'])
    axes[0].get_yticklabels()[15].set_weight('bold')
    fig.text(.031,.061,'Yeşil hücrelerde doğruluk daha yüksek, turuncu hücrelerde daha düşük. Referans tek oylu, 30 adımlı CloudFixer.',size=10.5,color=DARK)
    fig.text(.031,.028,'D rastgele başlangıç kullanır. XYZ PM ve t0 sıfır başlangıçlıdır. Koşullu yöntem, kaynak ve t0 ayrıştığında LION’a başvurur.',size=10,color=GRAY)
    fig.savefig(HERE/f'{ds}_difference.png',dpi=125)
    plt.close(fig)


if __name__=='__main__':
    plot(sys.argv[1])
