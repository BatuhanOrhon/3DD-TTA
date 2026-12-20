"""Generate training distribution and method comparisons from checked artifacts."""
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE=Path(__file__).parent
DARK='#19304a'
TEAL='#00796a'
GRAY='#536478'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':DARK,'axes.labelcolor':GRAY,
                     'xtick.color':GRAY,'ytick.color':DARK,'axes.titlesize':13,'axes.titleweight':'bold',
                     'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.axisbelow':True})


def panel(path):
    from scripts.prepare_scan_development import read_h5, TRAIN, cov_spectra
    x,y=read_h5(path,TRAIN,2309)
    with h5py.File(path,'r') as f:
        fg=(f['mask'][:]>=0).mean(1)
    spec=json.loads((HERE/'sample.json').read_bytes())
    ix=np.array(spec['ids'])
    colors=('#8296ad',TEAL)
    fig=plt.figure(figsize=(11.5,6.4))
    gs=fig.add_gridspec(2,2,left=.11,right=.97,top=.80,bottom=.14,hspace=.50,wspace=.22)
    ax=fig.add_subplot(gs[:,0])
    labels=('Eğitim kümesi  ·  2.309','Örneklem  ·  384')
    for k,v in enumerate((y,y[ix])):
        ax.barh(np.arange(15)+(k-.5)*.38,100*np.bincount(v)/len(v),height=.34,color=colors[k],label=labels[k])
    ax.set_yticks(np.arange(15),spec['balance']['classes'])
    ax.invert_yaxis()
    ax.grid(axis='x',color='#e4eaf2')
    ax.set_xlabel('Kayıtların yüzdesi')
    ax.set_title('Sınıf payları',loc='left',pad=10)
    fig.legend(loc='upper right',frameon=False,bbox_to_anchor=(.982,.975),fontsize=10)
    for i,(data,name,xlabel) in enumerate([(fg,'Nesneye ait noktalar','Ön plan payı (%)'),
            (cov_spectra(x.astype(float))[:,0],'Şekil kalınlığı','En küçük özdeğerin toplam içindeki payı (%)')]):
        a=fig.add_subplot(gs[i,1])
        for k,v in enumerate((data,data[ix])):
            a.step(np.sort(v)*100,np.arange(1,len(v)+1)/len(v)*100,where='post',color=colors[k],lw=2.1)
        a.set_ylim(0,102)
        a.set_yticks([0,25,50,75,100])
        a.grid(color='#e4eaf2')
        a.set_title(name,loc='left',pad=10)
        a.set_ylabel('Birikimli pay (%)')
        a.set_xlabel(xlabel)
    fig.text(.055,.916,'ScanObjectNN  ·  Örneklem denetimi',fontsize=19,fontweight='bold')
    fig.text(.055,.864,'15 sınıfın her birinde ön plan oranına göre dört grup. En büyük sınıf payı farkı 0,165 yüzde puanı.',fontsize=10)
    fig.text(.055,.026,'OBJ_BG eğitim bölmesi. Önceki 240 tarama seçim dışında kaldı. Sahne bağımsızlığı doğrulanamadı.',fontsize=9,color=GRAY)
    fig.savefig(HERE/'balance.png',dpi=165)
    plt.close(fig)


def accuracy():
    data=list(csv.DictReader((HERE/'estimates.csv').open()))
    scores={(r['head'],r['group'],r['method']):float(r['standardized_pct']) for r in data}
    spec=json.loads((HERE/'sample.json').read_bytes())
    rows=spec['conditions'][1:]+['all15','original']
    display=['Uniform','Gaussian','Impulse','Upsampling','Background','Rotation','Shear','Cutout',
             'Density','Density Increase','FFD','RBF','RBF Inverse','Occlusion','LiDAR','15 tür ort.','Temiz']
    methods=['source','A','B','C','D','E','F','G','XYZ']
    values=np.array([[scores['curvenet',k,m] for m in methods] for k in rows])
    diff=values-values[:,:1]
    fig,ax=plt.subplots(figsize=(11.4,8.6))
    fig.subplots_adjust(left=.18,right=.98,top=.80,bottom=.18)
    ax.imshow(diff,cmap='BrBG',norm=TwoSlopeNorm(0,vmin=-25,vmax=25),aspect='auto')
    for (i,j),v in np.ndenumerate(values):
        ax.text(j,i,f'{v:.1f}'.replace('.',','),ha='center',va='center',fontsize=10,
                weight='bold' if i==15 else 'normal',color=('white' if abs(diff[i,j])>15 else DARK))
    ax.set_xticks(np.arange(len(methods)),['Kaynak',*methods[1:]])
    ax.set_yticks(np.arange(len(rows)),display)
    ax.tick_params(top=False,bottom=False,labeltop=True,labelbottom=False,left=False)
    for pos in [14.5,15.5]:
        ax.axhline(pos,color=DARK,lw=1.1)
    fig.text(.05,.934,'CurveNet  ·  15 bozulmada doğruluk (%)',fontsize=20,fontweight='bold')
    fig.text(.05,.889,'384 eğitim taraması, şiddet 5. Renkler aynı satırdaki kaynağa göre artışı (yeşil) ve düşüşü (kahverengi) gösterir.',fontsize=10)
    fig.text(.05,.86,'Eğitim kümesindeki sınıf ve ön plan paylarına göre ağırlıklandırıldı. Temiz taramalar ortalamaya girmedi.',fontsize=10)
    fig.text(.05,.115,'A    Yalnız VAE, örnekleme      B    Yalnız VAE, ortalama      C    B + PCA      D    Örneklemeli LION, PCA ve PM',fontsize=10)
    fig.text(.05,.08,'E    Ortalamalı LION, t0       F    E + PCA       G    F + geç PM       XYZ    Koordinatlarda sıfır başlangıç, PCA ve PM',fontsize=10)
    fig.text(.05,.037,'A ve D üç çekimin ortalamasıdır. Her satırda aynı gözlemler ve ortak FPS kullanıldı. Bu bir geliştirme ölçümüdür.',fontsize=9,color=GRAY)
    fig.savefig(HERE/'accuracy.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    if len(sys.argv)>1:
        panel(Path(sys.argv[1]))
    else:
        accuracy()
