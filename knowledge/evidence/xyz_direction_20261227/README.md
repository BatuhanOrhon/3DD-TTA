# Yön ve ilk tahmin denetimi

[Protokol, karar ve ham ZIP imzaları](../../xyz_direction_20261227.md). Bu klasör 27 Aralık 2026 tarihli eğitim pilotunun kanıtı. İlgili ham arşiv kullanıcı Drive'ında [makbuzdaki](t4/receipt.json) tam konumda. Yerelde ZIP'i aynı isimden `_complete.zip` çıkarılarak açılmış dizin ve önceki girişler gerekiyor. Dondurulmuş çalıştırıcı imzası 707600d. `reverse.py` ek tablosu kontrolün sonradan yorumlanmasıdır. `partial` etiketli tablolar pilot kapsamındadır.

```sh
set -eu
d=knowledge.evidence.xyz_direction_20261227
r=result/preparation/xyz_direction_20261227/20261227T145035Z_xyz_direction
p=result/preparation/xyz_joint_classify_20261226
out=$(mktemp -d)
python -B -m unittest "$d.test_direction" "$d.test_report"
python -B -m "$d.verify" "$r" "$p" "$out"
python -B -m "$d.reverse" "$r" "$out"
for f in "$out"/*.csv; do cmp "$f" "knowledge/evidence/xyz_direction_20261227/t4/$(basename "$f")"; done
```

Python 3.11, torch 2.15.0 CPU, NumPy 2.4.6, SciPy 1.17.1, h5py 3.16.0. Anlamlı rakamlarda yuvarlama farkı için `verify.py` ham arşivdeki GPU tablolarını da sayısal olarak kontrol eder. Yeni GPU deneyinde eski kimliği tekrar kullanma.
