"""Plot the signed controls from compare.py using Matplotlib."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

folder = Path(__file__).resolve().parent
data = json.loads((folder/'paired.json').read_bytes())['panels']
labels = {'z_30': 'z ekseni ±30°', 'z_60': 'z ekseni ±60°', 'xyz_45': 'Çapraz ±45°',
          'noisy_45': 'Gürültülü çapraz ±45°', 'xyz_60': 'Çapraz ±60°'}
arms = [('move60', '60° kabul ve hareket', '#a64b18', 's'), ('axis', 'Eksene göre seçim', '#006f74', 'o')]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
fig.subplots_adjust(left=.19, right=.973, bottom=.21, top=.745, wspace=.12)
fig.text(.04,.916,'Dönüş aralığını genişletmek hangi eksende işe yarıyor?', fontsize=19, weight='bold',color='#142f45')
fig.text(.04,.855,'5–30° referansına göre sınıflandırma doğruluğu farkı (yüzde puan)',fontsize=12,color='#405465')
legend = [Line2D([],[],color=color,marker=marker,label=title,lw=2) for _,title,color,marker in arms]
fig.legend(handles=legend, frameon=False, ncol=2, loc='upper right',bbox_to_anchor=(.978,.88),fontsize=10)
for ax, head in zip(axes, ('Point2Vec','DGCNN')):
    table, = [p['groups'] for run,p in data.items() if head.lower()+'_signed_' in run]
    ax.set_title(head, fontsize=13, weight='bold',color='#142f45',pad=8)
    ax.set(xlim=(-23,55), ylim=(-.54,4.54),xticks=range(-20,51,10),yticks=range(4,-1,-1),yticklabels=list(labels.values()))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7,colors='#2f4758')
    ax.grid(axis='x',color='#e6ecef',lw=.9)
    ax.axvline(0,color='#455767',lw=1.2)
    for i,k in enumerate(labels):
        assert table[k]['n']==384
        for j,(method,_,color,marker) in enumerate(arms):
            _,_,_,d,lo,hi=table[k]['vs_D'][method]
            y=4-i+.145-j*.29
            ax.errorbar(d,y,xerr=[[d-lo],[hi-d]],color=color,fmt=marker,lw=2,capsize=3,markersize=6)
            ax.text(hi+1.5,y,format(d,'+.1f').replace('.',',') if d else '0',ha='left',va='center',color=color,fontsize=10)
fig.text(.04,.089,'Her satırda 64 nesne, iki dönüş yönü ve üç tohum var. Çizgiler nesne düzeyindeki %95 güven aralığını gösteriyor.',fontsize=10,color='#405465')
fig.text(.04,.043,'ModelNet40 üzerinde sentetik dönüşler • 10.000 eşli yeniden örnekleme • Eksen seçimi kayıtlı kararlardan hesaplandı.',fontsize=10,color='#405465')
fig.savefig(folder/'signed.png', dpi=155, facecolor='white')
