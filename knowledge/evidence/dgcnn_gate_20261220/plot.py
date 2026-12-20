"""Compare the three candidates by corruption, without pooling datasets."""
import csv
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from knowledge.evidence.scan_mean_20261220.plot import DARK, GRAY, plt

HERE = Path(__file__).parent
METHODS = ('XYZ_PM','XYZ_t0','conditional')


def panel(ax,tag,title):
    data = {}
    for suffix in ('per_corruption','summary'):
        with (HERE/f'{tag}_{suffix}.csv').open() as f:
            data.update({(r['group'],r['method']):r for r in csv.DictReader(f)})
    kinds = [k for k,m in data if m=='XYZ_PM' and k not in ('original','clean')]
    assert len(kinds)==16 and kinds[-1]=='all15'
    ratios = np.array([[float(data[k,m]['speedup']) for m in METHODS] for k in kinds])
    colors = LinearSegmentedColormap.from_list('speed',['#f29c6a','#fafbfc','#87d8c1'])
    ax.imshow(ratios,aspect='auto',cmap=colors,norm=TwoSlopeNorm(1,.5,3.6))
    ax.set(xlim=(-.5,3.65),ylim=(15.52,-.52))
    ax.set_xticks(range(4),['XYZ PM','XYZ t0','Koşullu','LION çağrısı'])
    ax.xaxis.tick_top()
    ax.set_title(title,loc='left',pad=46)
    ax.tick_params(length=0,pad=10)
    for (i,j),v in np.ndenumerate(ratios):
        ax.text(j,i,f'{v:.2f}×'.replace('.',','),ha='center',va='center',weight='bold' if i==15 else 'normal')
    for i,k in enumerate(kinds):
        r = data[k,'conditional']
        assert int(r['n'])==(240 if i==15 else 16)
        ax.text(3,i,r['lion_calls']+'/'+r['n'],ha='center',va='center',color=GRAY,weight='bold' if i==15 else 'normal')
    ax.axhline(14.5,color=DARK,lw=1)
    return kinds


if __name__ == '__main__':
    fig,(a,b) = plt.subplots(1,2,figsize=(12.6,8.7),sharey=True)
    fig.subplots_adjust(left=.156,right=.982,top=.754,bottom=.137,wspace=.055)
    fig.text(.033,.936,'CloudFixer’a göre tek nesnede hız',size=21,weight='bold')
    fig.text(.033,.889,'DGCNN   /   NVIDIA L4   /   Her kümede 16 eğitim nesnesi × 15 bozulma   /   Şiddet 5',color=GRAY,size=12)
    kinds = panel(a,'scan','ScanObjectNN  ·  OBJ_BG')
    other = panel(b,'modelnet','ModelNet40  ·  H5')
    assert kinds==other
    labels = [k.replace('_',' ').capitalize().replace('rbf','RBF').replace('Lidar','LiDAR') for k in kinds[:-1]]
    a.set_yticks(range(16),[*labels,'Tüm bozulmalar'])
    a.get_yticklabels()[-1].set_weight('bold')
    fig.text(.033,.073,'Oran, tek oylu CloudFixer süresinin yöntem süresine bölümüdür. 1× üzeri daha hızlı, 1× altı daha yavaştır.',size=11)
    fig.text(.033,.035,'LION çağrısı yalnız koşullu yöntem içindir. Temiz girdiler ayrı tutuldu. Ölçümler eğitim örneklerinden üretilen bozulmalara aittir.',size=10.5,color=GRAY)
    fig.savefig(HERE/'speed.png',dpi=131)
    plt.close(fig)
