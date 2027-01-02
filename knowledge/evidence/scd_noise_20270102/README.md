# Nokta seçimi deneylerinin tekrarı

2 Ocak 2027 · [Bulgular](../../scd_noise_20270102.md) · [Ölçüm sırası ve plan](../../plans/scd_noise_20270102.md) · [Kaynaklar](../../scd_noise_literature_20270102.md)

[Code/Run] Taban `00d2f4c`. Ölçümden önceki kararlar `fa8fe98`, `7b33e90` ve `7733690`. Çalıştırılan kod sırasıyla `7b33e90`, `060bd9f` ve `32d7069`. Görülmüş TRAIN, şiddet 5, her alandan sekiz nesne, k=8 kapalı. Nokta tanısında sınıflandırıcı sorgusu yok. İki müdahalede de donmuş DGCNN, B1, t52 yüzey onayı, t0 tek okuma, geri yayılım yok. Makine Darwin arm64, Python 3.11.17. Modüllerdeki bütünlük kontrollerini etkin tutmak için Python optimizasyonu kapalı.

| Kaynak | İçerik |
|---|---|
| [points.csv](points.csv) → [ranking.csv](ranking.csv) | 96 nesne ve bozulma çifti × 7 puan. AUROC ve isabet 0–1, R eksi diğerleri de aynı ölçekte. Eşitlikte ortalama sıra ve sınırda kesirli katkı. |
| [intervention.csv](intervention.csv) → [effect.csv](effect.csv) | 16 girdi × 3 çekim × 4 seçici. Tek 52→45 geçişi, 9 önsel çağrısı. |
| [start_modelnet.csv](start_modelnet.csv) + [start_scan.csv](start_scan.csv) → [start_effect.csv](start_effect.csv) | 16 girdi × 3 çekim × 5 seçici. Bir pilot ve yeni 9 çağrılı yol. |
| [archive.csv](archive.csv) + [objects.csv](objects.csv) | 31 Aralık çalışmasının 3 alan × 2 kol × 20 karşılaştırması ve 4 toplu koşulun nesne farkları. Yeni çıkarım yok. `original` ile `clean` aynı girdidir. |

[Code] `shared_R` aynı 52 seçim içindeki ortak satır sayısı, `same_rank_R` aynı sıra numarasındaki ortak satır sayısı. `rot` sıfır yolunun ve `moved` yeniden başlatılan yolun poz kararı. `variance` seçilen satırlarda tek koordinatın ek Gauss varyansı. `innovation` yeni Gauss teriminin, `change` tüm adım farkının kare normu. `energy` ikincinin ortalaması. `fixed` ve `broken` referansa göre düzeltilen ve bozulan çekim kararlarıdır. `changes` yanlış sınıftan başka bir yanlış sınıfa geçişi de içerir. `overlap_R` satırda belirtilen `arm` ile R kesişiminin 52'ye oranı. Özetler yüzde ve yüzde puan. %95 aralıklar nesne içinde üç çekim ortalamasından sonra 10.000 eşli nesne örneklemesi, NumPy tohumu 20270102. Aralıklar çoklu kıyas düzeltmesi içermez.

## Yalnız depodaki sayımlardan kontrol

Depo kökünden, yerel paketler hazırken çalıştırıldı. Aşağıdaki ortam bir defa kurulur. Çıktı dosyaları mevcutsa üzerine yazılmaz.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD"
xyz_audit_python() {
  uv run --offline --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 \
    --with torch==2.15.0 --with h5py==3.16.0 python -B "$@"
}
M=knowledge.evidence.scd_noise_20270102
E=knowledge/evidence/scd_noise_20270102
xyz_audit_python -m unittest "$M.test_study"
V=$(mktemp -d)
xyz_audit_python -m "$M.summary" "$E" "$V"
for f in ranking.csv effect.csv start_effect.csv; do cmp "$V/$f" "$E/$f"; done
```

## İmzalı yerel girdilerle tam tekrar

[Code] Mevcut kaynak ağacı `research/xyz-contribution-audit-20261226@1620db67523aec54808581cdb8bcaece9c08aa38`. Yalnız yerel girdi ve 31 Aralık raporu okunur. [Yükleyici](../xyz_joint_classify_20261226/inference.py) `inputs.zip` özetini (`60c5f4bd501a5be026a3d20e81eab8aaf4a32506cd88d3872c42d44a6221cb44`), önseli (`b06cec8f25456e182c469304d9bfac98ea673db693fe3f92e7a3ed2251aa5574`) ve iki DGCNN durumunu doğrular. [Geliştirme bölümü](../xyz_joint_classify_20261226/worker.py) panel ve nesne kimliklerini, [probe.py](probe.py) SHREC arşivini, [summary.py](summary.py) önceki `predictions.csv` ve `per_corruption.csv` imzalarını denetler. Önceki yöntemin kaynağı aynı ağacın `scripts/xyz_pilot_20261231/noise.py` dosyası. Bu dosyaların kendileri, ham eğitim verileri ve ağırlıklar eklenmedi.

```sh
XYZ="$(cd ../xyz-contribution-audit-20261226 && pwd)"
P="$XYZ/result/preparation/xyz_joint_classify_20261226"
R="$XYZ/result/preparation/xyz_pilot_20261231"
T="$R/reports/20261231T070953Z_paired_controls"
O=$(mktemp -d)
xyz_audit_python -m "$M.probe" "$P/unpacked" "$R/shape/shape_train8_s5.npz" "$O/points.csv"
OMP_NUM_THREADS=3 xyz_audit_python -m "$M.impulse" "$P/unpacked" "$O/intervention.csv"
for ds in modelnet scan; do
  OMP_NUM_THREADS=3 xyz_audit_python -m "$M.start" "$P/unpacked" "$ds" "$O/start_$ds.csv"
done
xyz_audit_python -m "$M.summary" "$O" "$O" "$T"
for f in "$E"/*.csv; do cmp "$O/$(basename "$f")" "$f"; done
xyz_audit_python -m "$M.view" "$P/unpacked" "$R/shape/shape_train8_s5.npz" "$O/chamfer.html"
```

[Run] Araştırma ağacındaki çıktılar `result/preparation/scd_noise_20270102/` altında. `timing.log` tek geçişin, `start_modelnet.log` ve `start_scan.log` başlangıç deneylerinin kayıtları. İlk ara adım girişiminde 1×1×1 katsayısı 52×3 tensöre fazladan boyut ekledi. İlk veri satırı yazılmadan durdu. `failed_shape.csv` yalnız başlık, `failed_shape.log` hata kaydı. Katsayılar skalere çevrildi, güncelleme denetlendi ve bütün örnekler baştan çalıştırıldı. Bu denemeden rapora veri alınmadı.

[Run] Çevrimdışı görünüm için [view.py](view.py) ve [şablon](view.html.in) ilk nesnedeki puanları tekrar üretip 84 sayım çiftini kontrol eder. Eşit puanlı satırlar ekranda ve müdahalelerde giriş sırasına göre ayrılır. Üretilen `chamfer.html` yerel eğitim koordinatlarını içerdiği için yalnız çalışma ağacında tutulur. Üç alan, dört tür, iki zaman ve üç oranla 72 görünüm denendi. `sources/` yalnız yerel makale kopyalarıdır.


[Run] Üç CPU iş parçacığıyla ortak iki sorgudan sonra çalışan tek geçiş deneyi 386,14 sn ve en yüksek 881.508.352 bayt yerleşik bellek kullandı. 16 × (2 + 13 × 7) ve iki bağımsız 9 çağrılı eşlik kontrolüyle toplam 1.506 önsel sorgusu. Başlangıçta eşzamanlı iki ayrı süreç vardı. ModelNet40 479,14 sn ve 863.174.656 bayt, Scan 469,55 sn ve 803.225.600 bayt. 16 × (1 + 16 × 9) = 2.320 sorgu. Bu süreler alternatif kolların hepsini ve yüklemeyi içeriyor. Tek örnek gecikmesi veya cihazlar arası hız kıyası için kullanılamaz. RNG tohumu 20270102 + alan × 1000000 + uid. ModelNet40 için alan 0, Scan için 1. `torch.Generator` ile sırasıyla 52×3 Gauss ve 1.024 satırlık rastgele permütasyon, üç tekrar.

[Run] Tek iş parçacıklı nokta tanısı ham girdilerden iki kez geçti. Her seferinde 192 önsel çağrısı. `probe_replay.csv` ilk `points.csv` ile bayt düzeyinde aynı. `diagnostic_replay.log` oluşturulması ile son yazımı arasında yaklaşık 131 sn var. Bu modül için bağımsız tepe bellek ölçümü kaydedilmedi.
