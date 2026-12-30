# XYZ zaman seçimini yeniden sayma

[Kararlar, maliyetler ve deney tanımı](../../xyz_time_20261227.md). `source_receipt.json` üretimi, `fit_config.json` eğitimi, `policy.json` tahmin öncesi kilidi, `t4/receipt.json` sınıf deneyini tanımlar. İki ana ZIP'in tam Drive yolu ve SHA-256 değerleri makbuzlarda. Eğitim ZIP'i ayrıca son arşivin `source.zip` dosyasında göreli `result/preparation/xyz_time_20261227/` yolu altında. Ham ZIP'leri değiştirme. Aşağıdaki yol makbuzla eşlenip güvenli açılmış yerel arşivleri kullanır. `<kimlik>.receipt.json` arşivden çıkarma sırasında oluşturulan makbuzdur. Gerekiyorsa küçük ortak alanları taahhüt edilmiş makbuzdan kopyala.

```sh
set -eu
a=knowledge.evidence.xyz_time_20261227
h=result/preparation/xyz_time_20261227
p=result/preparation/xyz_joint_classify_20261226
r=result/preparation/xyz_pairs_20261227/20261227T111815Z_xyz_pairs
out=$(mktemp -d)
python -B -m unittest "$a.test_selector" "$a.test_table"
python -B -m "$a.source" "$h/20261227T161840Z_xyz_source" "$out/source.json"
python -B -m "$a.verify" "$h/20261227T165840Z_xyz_time" "$p" "$out" "$r"
for f in "$out"/*.csv; do cmp "$f" "knowledge/evidence/xyz_time_20261227/t4/$(basename "$f")"; done
```

Python 3.11, CPU torch 2.15.0, NumPy 2.4.6, SciPy 1.17.1, h5py 3.16.0. Hedefi oluşturmak için `prepare.py` ModelNet eğitim ZIP'i, Scan eğitim H5 ve boş hedef dizinini alır. Eğitim için `train.py` açılmış üretim dizini, hedef dizini, önceki açılmış girişler ve yeni çıktı dizini alır. Sabit modeller için `freeze.py` eğitim dizini ve yeni boş kanıt dizini alır. Kaydedilen CPU süreleri ve ZIP tarihleri her tekrarda değişebilir. Adayları sonradan yeniden eşikleme. Sınıf tablosunda `first` geçişsiz t40 duyarlılığıdır, `clean_target` ek gerçek veri kullanır, `generated_clean` negatif kontroldür.
