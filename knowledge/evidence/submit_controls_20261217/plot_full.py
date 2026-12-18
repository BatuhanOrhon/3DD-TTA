"""Paired accuracy differences on the complete s5 panel, in percentage points."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

folder = Path(__file__).resolve().parent
with (folder / 'full_s0_per_corruption.csv').open() as f:
    rows = list(csv.DictReader(f))
heads = ['Point-MAE', 'Point2Vec', 'DGCNN']
keys = ['all15', 'other14', *dict.fromkeys(r['group'] for r in rows if r['group'].endswith('_5'))]
labels = ['Tüm 15', 'Rotation hariç', 'Rotation', 'Uniform', 'Gaussian', 'Background', 'Impulse',
          'Upsampling', 'Distortion RBF', 'Distortion RBF Inv', 'Density', 'Density Inc', 'Shear',
          'Cutout', 'Distortion', 'Occlusion', 'LiDAR']
assert [k.replace('_5', '').replace('_', '') for k in keys[2:]] == [s.lower().replace(' ', '') for s in labels[2:]]
values = {(r['reference'], r['group'], r['head']): float(r['pp']) for r in rows}
assert len(values) == len(rows) == 153 and all(r['seed'] == '0' and r['batch'] == '96' for r in rows)
cmap = LinearSegmentedColormap.from_list('accuracy', ['#a44317', '#f4f6f8', '#006d74'])
fig, axes = plt.subplots(1, 2, figsize=(10, 9))
fig.subplots_adjust(left=.225, right=.965, top=.808, bottom=.12, wspace=.10)
fig.text(.042, .945, 'ModelNet40-C  ·  Yüzey onaylı t50 + geç PM', size=18, weight='bold', color='#142f45')
fig.text(.042, .902, 'Doğruluk farkı (yüzde puan)     /     Her bozulmada 2.468 nesne, şiddet 5, tohum 0, B96', size=11, color='#405465')
for ax, ref in zip(axes, ['CF30', 'CF10']):
    matrix = [[values[ref, k, h.lower().replace('-', '')] for h in heads] for k in keys]
    ax.imshow(matrix, cmap=cmap, vmin=-20, vmax=20, aspect='auto')
    ax.set_title(f'Yöntem − CloudFixer ({ref[2:]} adım)', pad=10, size=12, weight='bold', color='#142f45')
    ax.set_xticks(range(3), heads)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(keys)), labels if ax is axes[0] else [])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors='#294355', labelsize=10.5)
    ax.axhline(1.5, color='white', lw=3)
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(j, i, f'{v:+.2f}'.replace('.', ',').replace('-', '−'), ha='center', va='center',
                    fontsize=10.5, color='white' if abs(v) >= 13 else '#102c3c',
                    weight='bold' if i < 2 else 'normal')
fig.text(.042, .068, 'Pozitif değerler t50 + geç PM lehine', size=11, weight='bold', color='#006d74')
fig.text(.54, .068, 'Negatif değerler CloudFixer lehine', size=11, weight='bold', color='#a44317')
fig.text(.042, .029, 'Aynı girdiler ve donmuş sınıflandırıcılar kullanıldı. İki panel de aynı renk ölçeğini kullanır.', size=10, color='#405465')
fig.savefig(folder / 'full_s0.png', dpi=160, facecolor='white')
