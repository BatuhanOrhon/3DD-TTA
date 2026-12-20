# Aynı A100'de LION tekrarının sayısal denetimi

## 20 Aralık 2026 01.15 UTC · Ön kayıt

[Run/Code] [Ek koşul kontrolünde](scan_shared_20261220.md) eşit gözlem ve anahtarlar 288 son kararın beşinde farklı sınıflara yol açtı. Eski A100 kaynak ve XYZ eşliği geçti. [1 Kasım örneğinde](lion_reencode_depth_20261101.md) aynı girdiyle önsel çıktı farkı görülmüş ancak tek bir işlem ayrılmamıştı. [Kodlayıcı](../models/vae_adain.py#L56) önce küresel, ardından yerel dağılımdan çekiyor. [PVCNN](../third_party/pvcnn/functional/src/voxelization/vox.cu#L68) aynı hücreye düşen nokta katkılarını kayan noktalı atomicAdd ile topluyor. [Inference] Toplam sırası farklılıkları olası neden. Rastgele sayı üretecinin durumu veya başka işlemler henüz elenmedi.

[User report/Plan] Kullanıcı donanımlar arası farkın doğruluğa etkisini sordu ve aynı A100'de sonraki testleri ayrıca sormadan sürdürmemizi istedi. Şu anki beş koşulun arşivi korunduktan sonra yalnız tekrar tanısı. `20261220T011500Z_scan_voxel`, research/scan-pca-20261219, tta-scan-adapt-a100-20261219-r1, gpu-a100-s-usc1b0-2n0bcl189f5p, aynı boot 6a32a600-3068-4ca9-a586-60a618a742aa. Önsel paketindeki d334dd3e, fb3fef67, seed anahtarları ve ağırlık özetleri, ilk 32 Rotation eğitim satırı, şiddet 5. B1 geometri, B32 üç başlık. Sınıf etiketleri yalnız son sayımda. Her durumda üç posterior çekimiyle önceki XYZ ve LION ayarları aynen korunacak.

[Plan] Özgün voxel ortalamasıyla iki ve aynı koordinat, sayım ve nokta ağırlıklarını sabit sıralı toplama ile işleyen bir denetimle iki geçiş. Yalnız bu süreçte geçici fonksiyon değişimi. Gözlem ve örnekleme girdileri, ağ ve parametreler, çekim öncesi ve sonrası rastgele durumlar, gizil durumlar, geometri, dönüş kabulleri, üç geç ve ortalama sınıf kararlarını karşılaştır. Aynı özellik ve hücre girdileriyle özgün ortalamayı birden fazla kez çağır. Aynı girdi için özgün işlemin çıktısı farklıysa ve yalnız toplama değişikliğinde iki geçişin tüm gizil durumları, geometrileri ve skorları eşitlenirse, bu koşulda işlem kaynaklı sayısal sapma lehine destek var. Eşitlenmezse başka kaynaklar açık kalır. Genel GPU eşliği veya yeni doğruluk rekoru iddiası yok. Çıktı farklılıkları bu aşamanın ölçüsüdür. Fiziksel girdiler, anahtarlar, eski A100 kaynak ve XYZ, model özetleri, boot, sonluluk ve ortam kontrolleri zorunlu.

[Plan] Önceki hızla yaklaşık 7–14 dakika, 1,1–2,3 CU. En çok 20 dk ve 3,20 CU. Tüm işler için 02.45 UTC, 38 CU, tarife en çok 10 CU/saat, en az %20 boş bellek. 425,73 CU'dan az kalırsa veya süre yetmezse başlatma. İlk ham arşivi değiştirme. Drive `MyDrive/thesis/result/scan_voxel_20261220/`, yerel `result/scanobjectnn_c/scan_voxel_20261220/`, önceki yedi çıktı ve ek denetim tabloları, ham skorlar, anlık kaynak kaydı, ZIP ve özet geri okuma. Kesintide önce süreç, boot, günlük ve dosyaları denetle. İkinci bir canlı iş başlatma. Başarısız veya yarım girişimi sakla. Oturumu kapatma izni yok.

[Code/Plan, 01.18 UTC] [Tanı](evidence/scan_voxel_20261220/voxel.py) `nativeA, nativeB, orderedA, orderedB` sırasıyla her taramayı dört kez okur. Her geçişin ilk voxel çağrısında aynı iki girdiye hem özgün işlemi hem PyTorch deterministik kipindeki scatter_add işlemini ikişer kez uygular. Boş hücrelere sıfır, dolu hücrelere özellik × hücre nokta sayısının tersi toplanır. Konumlar ve ağırlıklar aynı. Yalnız geçici fonksiyon bağlama. İşlem öncesi ve sonrası üreteç özetleri Python, NumPy, Torch ve CUDA için birlikte alınır. İkinci ve sonraki çağrılarda seçilen yöntem kullanılır. Etkin toplam 4 × 32 × 3 posterior çekimi. İlk kontrol yalnızca 32 gerçek satıra karşılık gelir. 51 yerel test geçti.

[Code/Plan, 01.20 UTC] Tanı kaynağı `ceb59f76c36686b6d5ca14540a02a9342f9cc904`. Paket `632445c20e36bd7d3331dc2220d105eb725c4f1164c075e5072b7df9a678552d`, başlatıcı `c378cff53c1f34747110c7db478e344d717e3064410e11a3f3d16fb2196932d6`, giriş `3ed5ae5efcf74b6b93570526d2f73903fe938f7f82bf1aa7045dbe688e18bdf3`. Aynı oturuma aktarıldı. Önceki işin arşiv ve tekrar farkı denetiminin ardından `result/preparation/scan_adapt_20261220/` içinde `colab exec -s tta-scan-adapt-a100-20261219-r1 -f exec_voxel.py --timeout 3600`. Kesin üst sınır önceki kayıttaki 1.200 saniye. Çalıştırılan komut, yerel ve uzak kaynaklar, durumlar, ham vektörler, kontroller ve çekim özetleri arşivde saklanacak. Kalıcı model ve yerel CUDA kaynakları aynı kalacak.

[Run/Plan, 01.40 UTC] Beş ek koşulun arşivi ba5506e6 iki yerde doğrulandı. Eski eşlik hatası ham kayıttan yeniden görüldü. 600 yeni gözlem ve 32 tekrara ilişkin dosyalar saklandı. Aynı tahsis boş, 433,35 CU ve 9,59 CU/saat. 632445c2 ile dört geçişli sayısal denetim başlatılıyor. Genel bütçe ve son süre değişmedi.

## 01.48 UTC · Kodlama düzeldi, son yörüngede fark var

[Run] [İşlem ölçüleri](evidence/scan_voxel_20261220/diagnostics.json) · [Karar farkları](evidence/scan_voxel_20261220/changes.csv) · [Tür ve çekimler](evidence/scan_voxel_20261220/per_corruption.csv) · [Özet](evidence/scan_voxel_20261220/summary.csv). 32 satır ve dört geçiş. Her geçişte 639 voxel ortalaması çağrısı görüldü. Her nesne ve geçişin **ilk çağrısında** iki kez verilen aynı özellik ve koordinatlar için özgün çıktılar 128/128 karşılaştırmada farklı. En büyük mutlak farklar 2,38 × 10⁻⁷ ile 4,77 × 10⁻⁷ arasında. Deterministik kipteki scatter_add ile 0/128 fark. Özgün ve kontrollü çıktı arasındaki en büyük fark 7,15 × 10⁻⁷. Kodlama öncesi ve sonrasındaki Python, NumPy, Torch ve CUDA durumları dört geçişte eşleşti.

| İki tekrar | Küresel örnekte farklı iz | Yerel örnekte farklı iz | VAE bulutunda farklı iz | Geç bulut grubunda farklı iz | Değişen LION kararı |
|---|---:|---:|---:|---:|---:|
| Özgün voxel | 96/96 | 96/96 | 96/96 | 96/96 | 8/288 |
| Sabit voxel | 0/96 | 0/96 | 0/96 | 96/96 | 4/288 |

[Run] Üç çekim × 32 nesne × üç başlık = 288 son karar. t20/10/0 kararlarını ayrı ayrı sayarsak özgün iki geçiş arasında 29/864, kontrollü iki geçiş arasında 16/864 fark var. VAE'nin sınıf kararları her iki durumda da aynı. Son LION logitlerinin en büyük mutlak farkı tüm geç görünümlerde sırasıyla 2,2218 ve 1,9461. Dönüşün kabulü ve reddi değişmedi. Kabul edilen açılarda en fazla 0,1725° ve 0,0757° fark görüldü.

| Başlık | Özgün A → B doğru / 96 | Değişen sınıf | Sabit A → B doğru / 96 | Değişen sınıf |
|---|---:|---:|---:|---:|
| CurveNet | 84 → 87 | 3 | 86 → 85 | 1 |
| DGCNN | 74 → 74 | 2 | 74 → 75 | 2 |
| PointNeXt | 58 → 61 | 3 | 59 → 60 | 1 |

[Inference] Özdeş girdide özgün voxel toplamasının değiştiğini ölçtük. Toplama yöntemini sabit tutmak kodlamayı ve VAE çözümünü bu satırlarda tekrarlanabilir kıldı. Son kararlar için tam eşlik koşulu hâlâ karşılanmadı. İki kez oluşan fark sayısını genel hata olasılığı gibi kullanma. 96 paydası üç çekim için, bağımsız nesne sayısı 32. [Sonraki denetim](scan_scd_20261220.md) sabit kodlamadan sonra SCD'deki ters komşu katkılarını ayırıyor.

[Run] 01.40.34–01.48.27 UTC, yaklaşık 1,26 CU. PID 96323/96334/64035/64420. Isınma 64,83 sn ve 5.268,11 MiB, kalan 31.905.480.704 bayt. Ölçüm 368,78 sn ve 2.957,36 MiB. [Makbuz](evidence/scan_voxel_20261220/receipt.json). Tek blok, 8.544 ham vektör, 25 ZIP girdisi, 27.312.328 bayt. Yerel `result/scanobjectnn_c/scan_voxel_20261220/20261220T011500Z_scan_voxel.zip`. Drive `MyDrive/thesis/result/scan_voxel_20261220/archives/20261220T011500Z_scan_voxel_e5dee71ad2eaa15b48cb98f076f9faa5c2f3d5f542ad0f0e4e5a18695105d998.zip`. SHA-256 `e5dee71ad2eaa15b48cb98f076f9faa5c2f3d5f542ad0f0e4e5a18695105d998`.

[Code/Run] [Ortak A100 referansı](evidence/scan_guard_20261220/receipt.json) ve bu ZIP ile `SCAN_DEV_PANEL=repeat python -m knowledge.evidence.scan_adapt_20261220.audit voxel`. Dört dosya tekrar üretildi, ek SciPy sayımı 327 tür satırı ve 252 geçiş karşılaştırmasını doğruladı. 2bf0be8 sürümünde aynı yardımcı kod SCD denetimi için genişletildi. Arşivdeki kaynak ceb59f7. Eski denetim yeniden sayıldı.
