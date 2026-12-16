"""Plot all 24 known rotations from pose_effects.py. Run with uv run --with matplotlib."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

folder = Path(__file__).resolve().parent
angles = np.array([3, 10, 20, 30, 35, 45, 60, 90])
styles = [('A', 'Dönüş yok', '#677282', 'o'), ('D', 'Kabul 30° · hareket 30°', '#184a88', 's'),
          ('gate60', 'Kabul 60° · hareket 30°', '#00796c', '^'), ('move60', 'Kabul 60° · hareket 60°', '#be4b20', 'D')]
with (folder/'pose_angles_effects.csv').open() as file:
    rows = {(r['group'], r['method']): r for r in csv.DictReader(file) if r['reference'] != 'gate60'}
if len(rows) != 280 or any(int(r['n']) != 192 for r in rows.values()):
    raise ValueError('Expected 28 conditions and 10 arms with 64 objects and 3 seeds each')

fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), sharex=True, sharey='row')
fig.subplots_adjust(left=.078, right=.978, top=.79, bottom=.155, hspace=.14, wspace=.1)
fig.text(.05,.936,'Dönüş sınırı doğruluğu ve yön hatasını nasıl etkiliyor?', size=18, weight='bold', color='#13293d')
for i, (prefix, title) in enumerate([('z', 'Tek eksen (z)'), ('xyz', 'Çapraz eksen (1, 1, 1)'),
                                     ('noisy', 'Çapraz eksen + gürültü')]):
    axes[0,i].set_title(title, fontsize=12, weight='bold', pad=10)
    for j, (method, label, color, marker) in enumerate(styles):
        sel = [rows[f'{prefix}_{angle}', method] for angle in angles]
        accuracy = [100*int(r['correct'])/int(r['n']) for r in sel]
        gain = angles - [float(r['remaining_deg']) for r in sel]
        if method == 'A':
            np.testing.assert_allclose(gain, 0, atol=1e-5)
        for ax, y in zip(axes[:,i], (accuracy, gain)):
            ax.plot(np.arange(8)+(j-1.5)*.055, y, color=color, marker=marker, label=label,
                    ls='--' if j==0 else '-', lw=1.65, ms=4.5, markeredgewidth=.6, markeredgecolor='white')
    axes[1,i].set_xticks(range(8), [f'{a}°' for a in angles])
    for ax in axes[:,i]:
        ax.grid(axis='y', color='#dbe3e9', linewidth=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9, colors='#3a5064')
axes[0,0].set_ylabel('Top-1 doğruluk (%)', fontsize=11, labelpad=10)
axes[0,0].set_ylim(-2,102)
axes[1,0].set_ylabel('Yön hatasında azalma (°)', fontsize=11, labelpad=10)
fig.legend(*axes[0,0].get_legend_handles_labels(), loc='center', bbox_to_anchor=(.5,.882), frameon=False, ncol=4)
fig.text(.05,.062,'ModelNet40-C  /  Point2Vec  /  64 nesne × 3 tohum     •     Yatay eksen bilinen giriş açısıdır. Aralıklar eşit çizildi.', color='#34495e', size=10)
fig.text(.05,.028,'Alt satırda pozitif değer daha küçük SO(3) hatası gösterir. Reddedilen öneriler ortalamaya sıfır kazançla katıldı.', color='#34495e', size=10)
fig.savefig(folder/'pose_angles.png', dpi=155)
