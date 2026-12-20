"""Plot the checked B1 timing table, preserving the 15 individual conditions."""
import csv
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from knowledge.evidence.scan_mean_20261220.plot import DARK, GRAY, TEAL, plt

HERE = Path(__file__).parent
METHODS = ['XYZ_PM', 'XYZ_t0', 'LION_G', 'lazy', 'full', 'CF30_native']
LABELS = ['XYZ PM', 'XYZ t0', 'LION G', 'Koşullu', 'Tam', 'CF30']


def plot():
    with (HERE/'latency.csv').open() as file:
        data = {(r['group'],r['method']):r for r in csv.DictReader(file)}
    kinds = [k for k, m in data if m == METHODS[0] and int(data[k,m]['n']) == 16 and k != 'original']
    assert len(kinds) == 15 and all(int(data['all15',m]['n']) == 240 for m in METHODS)

    def times(k, field='mean_ms'):
        return np.array([float(data[k,m][field]) for m in METHODS])

    fig, (ax, heat) = plt.subplots(1, 2, figsize=(14.8, 7.8))
    fig.subplots_adjust(left=.10, right=.973, top=.77, bottom=.185, wspace=.49)
    fig.text(.035,.927,'ScanObjectNN  ·  Tek taramada işlem süresi',size=21,weight='bold')
    fig.text(.035,.873,'CurveNet   /   NVIDIA L4   /   B1   /   16 eğitim taraması × 15 bozulma   /   Şiddet 5',color=GRAY,size=12)
    ax.set_title('Karara kadar geçen süre (ms)', loc='left',pad=23)
    y = np.arange(len(METHODS))
    means, tail = times('all15'), times('all15','p95_ms')
    ax.barh(y, means, height=.41, color=[TEAL,TEAL,GRAY,'#426cad','#426cad',DARK])
    ax.scatter(tail,y,marker='|',s=260,color=DARK,lw=2)
    ax.set(yticks=y,yticklabels=LABELS,xlim=(0,3050),ylim=(len(y)-.5,-.5))
    ax.tick_params(length=0,pad=7)
    ax.grid(axis='x',color='#e2e9ef')
    for i,(mu,q) in enumerate(zip(means,tail)):
        ax.text(mu-40,i,f'{mu:.0f}',color='white',va='center',ha='right',weight='bold')
        ax.text(q+54,i,f'{q:.0f}',va='center',size=10)
    heat.set_title('CF30 süresi / yöntem süresi',loc='left',pad=23)
    ratio = np.stack([times(k)[-1]/times(k)[:-1] for k in kinds])
    colors = LinearSegmentedColormap.from_list('relative',['#f1ae85','#f9fafb','#86d6c3'])
    heat.imshow(ratio, aspect='auto', cmap=colors, norm=TwoSlopeNorm(1,0,2.6))
    heat.set_xticks(y[:-1], LABELS[:-1])
    heat.set_yticks(range(len(kinds)), [k.replace('_',' ').capitalize().replace('rbf','RBF').replace('Lidar','LiDAR') for k in kinds])
    heat.tick_params(length=0,pad=7)
    for (i,j),v in np.ndenumerate(ratio):
        heat.text(j,i,f'{v:.2f}×'.replace('.',','),ha='center',va='center',fontsize=10)
    fig.text(.035,.078,'Çubuklar ortalamayı, dik işaretler 95. yüzdelik süreyi gösterir. Sağda 1× üzeri daha hızlı (yeşil), 1× altı daha yavaştır (turuncu).',size=11)
    fig.text(.035,.036,'CF30 tek oylu yerel CloudFixer sürümüdür. Koşullu yöntemde LION yalnız kaynak ve XYZ t0 farklı sınıflar seçtiğinde çalışır. Tam yöntemde her zaman çalışır.',size=10.5,color=GRAY)
    fig.savefig(HERE/'speed.png',dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    plot()
