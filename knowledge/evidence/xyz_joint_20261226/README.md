# Eğitim nesnelerinin hazırlanması ve pilotun tekrarı

26 Aralık 2026 · [Bilimsel kapsam ve sonuçlar](../../xyz_joint_20261226.md) · [Küçük geometri denetimi](pilot_plan.md)

[Code] Çalışma ağacının kökünden çalıştır. Python 3.11, macOS, Apple Metal. Kök değişirse W altında yalnız ham kaynakların bulunduğu kardeş çalışma ağaçlarını göster. Aşağıdaki komutlar mevcut çalışmanın üzerine yazmaz. Ham eğitim nesnelerini ve ağırlıkları Git'e ekleme.

```sh
set -eo pipefail
W=/Users/batuhan/Desktop/projects/3DD-TTA-worktrees
A="$W/scan-development-20261219/result/preparation/scan_development_20261219"
M="$W/dgcnn-gate-20261220/result/preparation/dgcnn_gate_20261220/modelnet40_ply_hdf5_2048.zip"
S="$A/sources/training_objectdataset.h5"
P="$W/cloudfixer-scan-20261128/result/preparation/cloudfixer_scan_20261128/inputs.zip"
E=knowledge/evidence/xyz_joint_20261226
R=result/preparation/xyz_joint_20261226
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$A/deformation/PyGeM"
panel_python=(uv run --no-project --python 3.11 --with numpy==2.4.6 --with h5py==3.16.0 --with scipy==1.17.1 --with open3d==0.19.0 python -B)
"${panel_python[@]}" -m unittest knowledge.evidence.xyz_joint_20261226.test_panel
# Yalnız ilk oluşturma için boş bir dizin kullan.
"${panel_python[@]}" "$E/panel.py" modelnet "$M" "$R"
"${panel_python[@]}" "$E/panel.py" scan "$S" "$R"
for ds in modelnet scan; do
  cmp "$R/${ds}_split.json" "$E/${ds}_split.json"
  cmp "$R/${ds}_receipt.json" "$E/${ds}_receipt.json"
done
export PYTHONPATH="$PWD" OMP_NUM_THREADS=3
probe_python=(uv run --no-project --python 3.11 --with numpy==2.4.6 --with torch==2.15.0 --with scipy==1.17.1 python -B)
"${probe_python[@]}" "$E/probe.py" "$A/pilot_science_l4.zip" "$P" "$R" "$R/pilot.csv"
"${probe_python[@]}" "$E/probe.py" "$A/pilot_science_l4.zip" "$P" "$R" "$R/wide.csv" --wide
"${probe_python[@]}" "$E/summarize.py" "$R/pilot.csv" "$R/wide.csv" | cmp - "$E/geometry.csv"
```

[Code] Arşivler mevcutsa yeniden üretmeden kayıtlı sonuçların sayımını tek başına denetle.

```sh
E=knowledge/evidence/xyz_joint_20261226
uv run --no-project --python 3.11 --with numpy==2.4.6 python -B "$E/summarize.py" "$E/pilot.csv" "$E/wide.csv" | cmp - "$E/geometry.csv"
```

[Open] Görünümler için Open3D 0.19.0 ve çalışan bir grafik bağlamı gerekir. Başka bir ortamda dosya özetleri veya geometri değişirse farklı sürümü ayrı kaydet. Sıfır kolun aynı makinedeki tekrarı için kimlik, kabul ve açı eşitliği aranıyor. Cihazlar arası birebir eşitlik iddiası yok.
