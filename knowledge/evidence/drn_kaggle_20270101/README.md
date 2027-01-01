# Kaggle XYZ deneylerinin yeniden denetimi

[Code] [Plan ve karar koşulları](../../plans/drn_kaggle_20270101.md) · [Kod](../../../scripts/drn_kaggle_20270101/) · [Önceki yanlışlama](../../drn_review_20270101.md).

[Run] Yerel ana dizin `result/preparation/drn_kaggle_20270101/`. Her koşunun `kernel/` dizini gönderilen betiği, `pull/` Kaggle'dan geri alınan aynı sürümü, `raw/` ham veriyi, `live.log` akış kaydını, `status.log` uzaktan durumları tutar. Bunlar özel hesap ve yerel arşivde kalır. Her aşamanın buradaki JSON makbuzu gönderilen Python dosyası, kaynak ZIP, giriş paketi, çıktı bildirimi ve özet NPZ dosyasının SHA-256 değerlerini içerir. JSON içindeki `commit` hesaplama kodunun sürümüdür. Özetler çıktıdaki sınıf puanlarının en büyüğünü alır, doğru sınıfları yerelde imzalı geliştirme verisinden ekler. Aynı nesnenin tüm tür ve tohumları birlikte yeniden örneklenir.

## Tekrar

[Code] Yerel kök 3625eb6'dan açılan `research/drn-kaggle-20270101`. Model ve kaynak paketleri araştırma çalışma ağaçlarının yok sayılan sonuç klasörlerindedir. Komutlar bu dizinin kökünden çalışır. Yalnız tablo üretmek için NumPy yeterli. Makbuz doğrulaması için imzalı girdiler, özgün Kaggle teslimi, SciPy ve PyTorch da gerekir.

```sh
set -eu
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export P="$(cd ../xyz-contribution-audit-20261226 && pwd)/result/preparation/xyz_joint_classify_20261226"
D=result/preparation/drn_kaggle_20270101
E=knowledge/evidence/drn_kaggle_20270101
xyz_audit_python() {
  uv run --offline --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 --with torch==2.15.0 --with h5py==3.16.0 python -B "$@"
}
xyz_audit_python -m unittest scripts.drn_kaggle_20270101.test_drn
xyz_audit_python -m scripts.drn_kaggle_20270101.report "$E"
```

[Code] Tam ham çıktı tekrarında `T=$(mktemp -d)` ile ayrı hedef oluştur. Her iş için `xyz_audit_python -m scripts.drn_kaggle_20270101.readback "$D/$run" "$T"` ve ardından bir kez `xyz_audit_python -m scripts.drn_kaggle_20270101.report "$T"` çalıştır. Kaggle CLI geri alma komutları `kaggle kernels pull "$kernel/1" -m -p "$R/pull"` ve `kaggle kernels output "$kernel/1" -p "$R/raw" --page-size 200`. `kernel` makbuzda belirtilen hesap ve iş adı, `R` o işin yeni yerel klasörü. Özel gönderim araçları `entry.py` ve `pack.py` yerel deney dalında. Paketler bu dalda `pack.py` ile `$P/../xyz_r5_20261230/20261230T094611Z_xyz_direction5/source.zip` adlı kaynak listesinden yeniden oluşturuldu. Kaggle kimlik bilgileri ve ağırlıklar Git'e dahil edilmez.

## Alanlar

- [reader_cpu.csv](reader_cpu.csv) içindeki `mask`, `scale` ve `tol` değerleri önceki adıma göre girdisi değişen nesne sayıları. `above1e4` bir pilot örneğinde sıralama değişince Öklid farkı 10⁻⁴'ü aşan satır sayısı. `bit_equal` beş tam uzunluklu girdide poz kapalı önceki yöntem ile aynı sıranın birebir kontrolü. Boş alan ölçülmeyen durumdur. Tekrar için `xyz_audit_python -m scripts.drn_kaggle_20270101.audit "$T/reader_cpu.csv"`.
- NPZ'deki `pred`, `calls` ve diğer alanların sırası nesne × koşul × kol. `ids`, `truth`, `kinds` ve `arms` ilgili eksenleri verir. Eksik tanı hücreleri NaN. Küme adı her alanın öneki. `seconds` ön işleme ile tek okuma dahil süre, `peak` CUDA en yüksek tahsis MiB. Yarı kesim süreleri hazır gözlemden başlar. Aynı yolun yeniden kullanıldığı satırlar 0 çağrı ve 0 süre. Salt başlık tekrarları sadece okuma süresidir. Farklı girdilerdeki kısmi süreleri hız kıyasına dahil etme.
- `H` saklı gözlemden bütün çıktıya, `F` yalnız ek satırlardan tam yüzeye, `C` tüm çıktıdan tam yüzeye ortalama en yakın komşu uzaklığı. Birimleri temiz yüzeyin medyan 1-NN uzaklığı. H azalışı yüzde, F artışı mutlak fark. Küçük mesafe iyi. Eş alan özeti alan oranlarının ortalaması. `_b` ikinci çekim. Sınıf oyları birlikte birleştirilmez, ayrı ölçümlerin doğrulukları nesne içinde ortalanır. `draw0` kıyasları tek çekimli kontrolle aynı ilk çekimi ayrıca karşılaştırır.

## Arşivlere karşı kontrol

[Run] `half_replay.csv` için 31 Aralık `xyz_completion_20261231/20261231T172440Z_xyz_completion_summary.zip`, SHA-256 `fc8b6e77fac41a14f3cde3d5d60affb35a82511d83660f52c5e1a691888b110e` içindeki `objects.csv` kullanıldı. Yalnız `directional` koşulunda aynı ds ve uid üzerindeki `b60_{full,zero}_scd_{lock,free}` ile `{locked,free}_all_{g,zero}` eşleştirildi. İki çekimde doğruluk ve geometri ortalaması nesne içinde alındı. H_mae ve F_mae eski `final_H_nn` ve `final_F_nn` farklarının mutlak değer ortalamaları. `half_paired.csv` içindeki `cap_effect_g` satırları Gauss altında K azaltmanın etkisinden sıfır gürültüde K azaltmanın etkisini çıkarır. H sütunu bu iki yüzde azalmanın puan farkıdır.

[Run] `l4_replay.csv` için [30 Aralık arşivi](../xyz_r5_20261230/20261230T094611Z_xyz_direction5.json) doğrulandı. `$P/../xyz_r5_20261230/20261230T094611Z_xyz_direction5_complete.zip` içinde her alan ve koşul için `ids, labels, {i}_keep, logits, counts` kullanıldı. 120 eğitim nesnesi içindeki indeks i. `surface` ile `legacy`, `off` ile `off` karşılaştırıldı. T4 eksi L4 net doğru sayısı, değişen argmax ve t52 hareket sayıları verilir. Bu kontroller iki işin sayısal eşliğini ölçer. Değişen donanım, sürümler veya CUDA indirgemelerine ayrı ayrı neden atfetmez.

## Kaggle sürümleri ve sınama

[Run] İş klasörleri `control01, half01, geometry01, transport01, impact01`. Tamamı ilk sürüm. İşler sırasıyla abac320, 19df350, 45318b1, 45318b1, c5b56d0 sürümlerinden paketlendi. Kontrol ve A2 için `/kaggle/working` altındaki kaynak ve bloklara eklenen hizmet günlükleri de indirildi. Half ve A2'de canlı akış güncellemeyi bırakınca yerel akış okuyucusu sonlandırıldı. Ham günlükler bitmiş işin çıktısından alındı. Hizmetteki işler iptal edilmedi. Yeni sonuçlar için 1 Ocak UTC, Türkiye'de 1–2 Ocak 2027.

[Code] `degree.csv` eşleşme merkezi aşımını ayırır. `measure` açık adım, `high_limit` yalnız d>12'de merkez, `high_prox` yalnız o satırlarda sabit proksimal. `excess_before` ve `max_gap_before` her yoldaki düzeltme öncesi potansiyel aşımı ölçer. İki düzeltme kolunda sonradan hangi eşlerin oluştuğu değişebilir. Ek ölçümde başlangıç kontrolünün n, hareket, derece, eşik aşımı ve sınıf tahminleri A2'nin kontrolüyle karşılaştırılır. `summary.csv` içindeki `above12` her kolun tutulan eşlerinde derece eşiği sayımıdır. Proksimal kollarda doğrudan aşma anlamına gelmez.

[Run] Eski 59 test, yeni 5 birim testi, önceki [karşı örnek](../drn_review_20270101/check.py), üç gerçek CPU örneğinde eski yolla aynı t0 ve başlık çıktısı, 117 nesnede önceki geometri sonuçları, çapraz kontrol oyları ve ham paket imzaları denetlendi. Tam eşit sentetik oylar eleme koşulunu geçmedi. Bozuk NPZ reddedildi.
