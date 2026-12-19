"""Show measured percentage-point changes against the frozen source for each Scan head."""
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

ROOT = Path(__file__).parent
GROUPS = ['uniform','gaussian','impulse','upsampling','background','rotation','shear','cutout','density',
          'density_inc','distortion','distortion_rbf','distortion_rbf_inv','occlusion','lidar','all15','original']
LABELS = ['Uniform','Gaussian','Impulse','Upsampling','Background','Rotation','Shear','Cutout','Density',
          'Density Inc.','FFD','RBF','Ters RBF','Occlusion','LiDAR','15 tür ort.','Temiz']
ARMS = ['d','half','zero','both','cf30']


def plot(dest):
    changes = {}
    for panel in ('matched','clean'):
        with (ROOT/(panel+'_effects.csv')).open() as f:
            for row in csv.DictReader(f):
                group = row['group']
                if (row['reference']!='source' or group not in GROUPS or row['arm'] not in ARMS
                        or (group=='original')!=(panel=='clean')):
                    continue
                key = row['head'],group,row['arm']
                if key in changes or int(row['objects'])!=(240 if group=='original' else 60):
                    raise ValueError('Duplicate entry or unexpected cohort')
                changes[key] = float(row['pp'])
    if len(changes)!=3*(17*5-1):
        raise ValueError('Incomplete measured data')
    fig,axes = plt.subplots(1,3,figsize=(14,9.8))
    fig.subplots_adjust(left=.126,right=.976,top=.808,bottom=.164,wspace=.101)
    ink = '#172d43'
    cmap = LinearSegmentedColormap.from_list('pp',['#a33e24','#f7f7f4','#00655e'])
    fig.text(.024,.943,'ScanObjectNN  /  Hangi bozulmalarda doğruluk artıyor?',size=21,weight='bold',color=ink)
    fig.text(.024,.901,'Uyarlamasız kaynak modele göre doğruluk farkı, yüzde puan   ·   Aynı 60 eğitim nesnesi   ·   Şiddet 5',size=13,color=ink)
    for i,(ax,head) in enumerate(zip(axes,['CurveNet','DGCNN','PointNeXt'])):
        ax.set(xlim=(0,5),ylim=(17,0))
        ax.set_axis_off()
        ax.set_title(head,color=ink,fontsize=15,weight='bold',pad=30)
        for x,name in enumerate(['D','Yarım','Sıfır','Birlikte','CF30']):
            ax.text(x+.5,-.43,name,ha='center',va='center',size=11,color=ink,weight='bold' if x==2 else None)
        for y,(group,label) in enumerate(zip(GROUPS,LABELS,strict=True)):
            weight = 'bold' if y>=15 else None
            if i==0:
                ax.text(-.16,y+.5,label,ha='right',va='center',color=ink,size=11,weight=weight)
            for x,arm in enumerate(ARMS):
                if group=='original' and arm=='both':
                    ax.text(x+.5,y+.5,'—',color=ink,ha='center',va='center')
                    continue
                value = changes[head.lower(),group,arm]
                ax.add_patch(Rectangle((x,y),1,1,fc=cmap(.5+value/40.),ec='white',lw=1.5))
                s = f'{value:+.1f}'.replace('.',',').replace('-','−') if abs(value)>.049 else '0'
                ax.text(x+.5,y+.5,s,color='white' if abs(value)>=12 else ink,
                        size=10.7,ha='center',va='center',weight=weight)
        for at in (4,15):
            ax.axhline(at,color='#718398',lw=1)
    fig.text(.024,.119,'Artış',color='#00655e',size=12,weight='bold')
    fig.text(.075,.119,'Düşüş',color='#a33e24',size=12,weight='bold')
    fig.text(.135,.119,'Renk ±20 puanda doyar. Sayılar gerçek farkı gösterir. Temiz satırı 240 ayrı nesneye aittir ve ortalamaya girmez.',size=11,color=ink)
    fig.text(.024,.08,'D mevcut yöntem. Yarım ilk SCD hareketini yarıya indirir. Sıfır ilk rastgele gürültüyü kaldırır. Birlikte iki değişikliği de uygular.',size=11,color=ink)
    fig.text(.024,.041,'D, Yarım ve yerel CF30 üç tohumun ortalamasıdır. Sıfır ve Birlikte aynı girdi için bir kez hesaplandı. Birlikte 240 nesnede ölçülmedi.',size=11,color=ink)
    with dest.open('xb') as f:
        fig.savefig(f,format='png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
