"""Plot measured changes against each frozen source, excluding clean inputs."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).parent
HEADS = ('CurveNet','DGCNN','PointNeXt')
ARMS = [('d','Mevcut D','#36485f'), ('half','İlk hareket ½','#98621d'),
        ('zero','Sıfır başlangıç','#00786f'), ('cf30','CloudFixer 30','#6655b4')]
PANELS = [('', 'Pilot', '60 nesne  ·  10 tür  ·  3 tohum'),
          ('repeat','Tekrar', '120 nesne  ·  10 tür  ·  3 tohum'),
          ('deformation','Deformasyonlar','60 nesne  ·  3 tür  ·  1 tohum')]


def panel(folder):
    with (ROOT/folder/'summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    results = {}
    for head in HEADS:
        for arm,_,_ in ARMS:
            seed = 'fixed' if arm=='zero' else ('0' if folder=='deformation' else 'mean')
            group = 'deformations' if folder=='deformation' else 'all10'
            r, = [r for r in rows if (r['head'],r['arm'],r['reference'],r['group'],r['seed'])
                  ==(head.lower(),arm,'source',group,seed)]
            results[head,arm] = [float(r[k]) for k in ('pp','lo','hi')]
    return results


def plot(dest):
    panels = [(title,scope,panel(d)) for d,title,scope in PANELS if (ROOT/d/'summary.csv').is_file()]
    values = [x for _,_,data in panels for row in data.values() for x in row]
    left,right = min(0,min(values))-1.6,max(0,max(values))+1.6
    fig,axes = plt.subplots(1,len(panels),figsize=(15,8.5),squeeze=False,facecolor='white')
    fig.subplots_adjust(left=.16,right=.93,wspace=.40,top=.74,bottom=.17)
    fig.text(.035,.925,'ScanObjectNN   /   Kaynak modele göre doğruluk farkı',fontsize=23,weight='bold',color='#1b3249')
    fig.text(.035,.875,'Ayrı eğitim nesnelerindeki geliştirme sonuçları   ·   Farklar yüzde puan cinsinden',fontsize=13,color='#485767')
    for j,(ax,(title,scope,data)) in enumerate(zip(axes[0],panels)):
        ax.set(xlim=(left,right),ylim=(14.1,-.7),yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,5,10]))
        ax.tick_params(axis='x',colors='#495b68',length=0,pad=9)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e2e9ed',lw=1)
        ax.axvline(0,color='#81909b',lw=1.3)
        ax.text(0,1.097,title,transform=ax.transAxes,fontsize=16,weight='bold',color='#1b3249')
        ax.text(0,1.042,scope,transform=ax.transAxes,fontsize=11,color='#475968')
        for i,head in enumerate(HEADS):
            y=5*i
            ax.axhspan(y-.55,y+.33,color='#edf2f6')
            ax.text(.02,y,head,transform=ax.get_yaxis_transform(),va='center',weight='bold',fontsize=11,color='#1b3249')
            for n,(arm,label,color) in enumerate(ARMS,1):
                effect,lo,hi = data[head,arm]
                at=y+n*.92
                ax.plot([lo,hi],[at,at],lw=2.1,color=color,solid_capstyle='round')
                ax.plot(effect,at,'o',ms=8.5,color=color,mec='white',mew=1)
                style=dict(transform=ax.get_yaxis_transform(),va='center',fontsize=11,color=color)
                if j==0:
                    ax.text(-.055,at,label,ha='right',**style)
                ax.text(1.04,at,f'{effect:+.2f}'.replace('.',','),**style)
    fig.text(.035,.072,'Nokta ortalama farkı, çizgi nesne bazında eşli %95 güven aralığını gösterir. Sıfırın sağı kaynak modelden daha yüksek doğruluktur.',fontsize=11,color='#36485f')
    fig.text(.035,.038,'Sıfır başlangıç her nesne ve koşulda bir kez hesaplandı. Temiz veriler ve 581 nesnelik test bu grafiğin dışında.',fontsize=11,color='#36485f')
    with dest.open('xb') as stream:
        fig.savefig(stream,format='png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
