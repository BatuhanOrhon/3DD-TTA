# 30 Aralık 2026 · Hibrit ×2, ön işlem ve dönüş dağılımı

[User report/Plan] Filtreli ve filtresiz doğruluk farkı ile dönüş kararlarının bozulma üretimine bağımlılığı soruldu. Taban 3cf382c. [İlk üç paket](xyz_r5_l4_20261230.md) koşullu filtreli. [Deney kararları](evidence/xyz_r5_20261230/live_design.md#30-aralık-1830-utc--filtre-farkı-ve-dönüş-dağılımı) 8443380 ve a86b325. CPU deney kodu b8db820. Aynı eğitim pilotu, 40 ModelNet40 ve 15 ScanObjectNN nesnesi. DGCNN, aynı dondurulmuş yazar önseli ve B1. T60, ek gürültü sıfır, sekiz geçiş + t0, %95 SCD. Yeni parametre seçimi, yeni L4, ayrılmış örnek ve resmî test yok.

## Filtre farkının kapsamı

[Run] [Önceki eşli L4 karşılaştırması](evidence/xyz_l4_20261228/comparison.csv) ve [tür ayrımı](evidence/xyz_next_20261228/20261229T025448Z_xyz_reverse5_filters.csv). T52 yüzey onaylı PCA, geliştirmede 120'şer nesne × 15 bozulma, şiddet 5. ModelNet 1.249 → 1.306 (+3,17 puan), Scan 1.315 → 1.397 (+4,56). 57 ve 82 ek doğrunun sırasıyla 57 ve 80'i Background'dan. İki sistemin farkı ön işlemle değişebilir. [Koşullu k=8 ortak ön işlem olarak kalıyor](xyz_l4_20261228.md#filtrenin-üreticiye-duyarlılığı--28-aralık-2016-utc).

[Code] [Filtre](evidence/xyz_repair_20261226/rules.py) ham koordinatlardan karar veriyor. Yazarın standart okuyucusunda Occlusion, LiDAR ve Density Increase için tekrar maskesi hazırlanırken tür adına bakılıyor. Dolayısıyla tüm okuma hattı için tür bağımsızlığı iddiası yok. Filtre etkisi ölçülürken okuyucu ve girdi anahtarları sabit.

### Hibrit ×2 için doğrudan eşli deney

[Run, 18.31–18.38 UTC] [CPU sınıflandırması](evidence/xyz_r5_20261230/sensitivity.py) · [Özet hesabı](evidence/xyz_r5_20261230/sensitivity_report.py) · [Eşli farklar](evidence/xyz_r5_20261230/sensitivity_filter.csv) · [ModelNet kararları](evidence/xyz_r5_20261230/filter_modelnet.csv) · [Scan kararları](evidence/xyz_r5_20261230/filter_scan.csv). Ölçüm yalnız koşullu k=8 filtresini açıp kapatıyor. Filtre kapalıyken de modelin standart okuyucusu ve SCD çalışıyor. Filtreli eksi filtresiz, sınıf doğruluğu yüzde puan. Aralıklar 10.000 nesne tekrarından nominal %95, tohum 20261227.

| Veri | Bozuk girdi | Girdisi değişen | Değişenlerde doğru, ham → filtreli | Kazanım / kayıp | 15 tür farkı | Background farkı | Diğer 14 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ModelNet40 | 600 | 30 | 6 → 27 | 21 / 0 | +3,50 [2,50, 4,50] | +52,50 | 0 |
| ScanObjectNN | 225 | 14 | 4 → 14 | 10 / 0 | +4,44 [2,67, 5,78] | +66,67 | 0 |

[Run] Aynı 880 pilot girdisinde tüm maskeler 20261230T094611Z_xyz_direction5 ile eşleşti. 781 bozuk ve 55 temiz girdide filtre hiçbir noktayı değiştirmedi. Aynı girdi, aynı anahtar, sabit model ve sabit zincir için eşli fark sıfır. Kalan 44 çiftte iki tam CPU yolu çalıştırıldı. Her alanda ilk üç çift aynı CPU'da tekrarlandığında karar ve logit eşliği sağlandı. 30 ModelNet ve 13 Scan Background girdisi değişti. Tek diğer değişim Scan Impulse 1870, iki yol da doğru. 44/44 filtreli CPU tahmini aynı pilotun L4 sınıfıyla uyuştu. Mutlak doğruluk için CPU ve L4 skorları birleştirilmedi. Bu ölçüm 825 girdi genelinde filtre farkını ve 44 değişen girdide her iki kolun doğruluğunu verir.

[Inference] Kazanılan 31 doğru yalnız Background'da. Büyütmenin açık veya kapalı olması bu 44 çiftin hiçbirinde sınıfı değiştirmedi. Pilotun Rotation kazanımı k=8'in etkisiyle açıklanamıyor. Değişen girişte filtreyle birlikte t60 ve t52 kararları da değişebilir. Bu sonuç filtreyi bağımsız bir tez katkısı yapmıyor. Ham iki kolu ve eş filtreli iki kolu ayrı raporla.

## Dönüş kuralı ne biliyor?

[Code] [Eğitim bulutlarının üretimi](../scripts/prepare_scan_development.py) için imzası doğrulanan [Rotation kodu](../datasets_mate/create_corrupted_dataset.py) e3b2d515. Şiddet 5'te üç eksende art arda, her birinde mutlak 12,5°–17,5° ve rastgele işaret. [55 gerçek eğitim çiftinin](evidence/xyz_r5_20261230/extensions.csv) net açıları 22,38°–29,96°. Bu aralığı kullanarak bir açı tahmini yapılmıyor. Doğru açı yalnız üretim ve değerlendirmede. [R₁⁸ ile ilk karar](evidence/xyz_r5_20261230/hybrid.py), [t52 PCA](../cloudfixer_rotation.py) ve [son büyütme](evidence/xyz_r5_20261230/pose_live.py) tür, şiddet veya gerçek açıyı parametre olarak almıyor. Son R5 yönü korunarak min(2θ, 30°) deneniyor. PCA'da ayrıca 5°–30° aralığı, özdeğer farkı ve iki yarıda tutarlılık kontrolü var.

[Code/Inference] Yüzey ölçütü düzlemsellik ağırlıklı normallerin en yakın koordinat ekseniyle hizalanmasını puanlıyor. İki yarıda da >0,015 ek destek gerek. [Kasım protokolündeki](evidence/cloudfixer_rotation_refocus_20261122/frame_design.md) bu eşik önceki pilotta seçilmişti. [1,5 ve 2 çarpanları](evidence/xyz_r5_20261230/design.md#ek-açı-deneyi--0838-utc) ölçüm öncesi yazıldı, tercih aynı pilotta sonuçların görülmesinden sonra yapıldı. Sınıf etiketini kullanmayan bir kural da veri kümesinin tipik nesne yönelimlerine ve yapay dönüş açılarının dağılımına uyum gösterebilir.

## Yalnız koordinat çerçevesini değiştirmek

[Run] [Denetim](evidence/xyz_r5_20261230/frame_test.py) · [Girdi başına sonuçlar](evidence/xyz_r5_20261230/frame_test.csv). İmzalı 20261229T050838Z_xyz_pose5 ve 20261230T094611Z_xyz_direction5. Her bulutta yüzey yamaları, ağırlıklar, eşleşmeler ve fiziksel öneri sabit. Normali nS, öneriyi SᵀRS ile aynı koordinat değişimine taşı. Özdeşlik ve eksenlerin döngüsel yer değiştirmesinde tüm kararlar korundu. Tohum 20261231 ve anahtar, girdi başına sekiz izotropik SO(3) tabanı. İlk R5 yönünü kabul kararı 2.232/6.600 (%33,82), ilk koşuda R5 seçilmiş sabit 80 bulutta son büyütme kararı 251/640 (%39,22) kez değişti. Bu sayılar tekrarlı kararları içeriyor, bağımsız nesne veya sınıf kararı sayısı değiller. Koordinat eksenlerine duyarlılık gösteriyorlar. Bozulma kodunun okunduğu veya doğruluğun aynı oranda değişeceği sonucu çıkarılamaz.

[Run] Son R5 açısı 80 bulutun yalnız birinde 15°'yi aştı. ModelNet Rotation 3413, anahtar 62453, 15,36° → 30,73° önerisi 30°'ye kırpıldı ve reddedildi. Sonradan sadece bu adayda sınır kaldırıldığında iki yarının puan kazancı 0,00560 ve 0,00898 ile yine 0,015'in altında kaldı. Bu pilotta **son büyütmenin** tavanı nihai kararı değiştirmedi. PCA'nın açı aralığı farklı bir kontrol.

## Aynı nesneler ve alternatif dönüşler

[Run, 18.31–18.43 UTC] [İki veri kümesi ayrı](evidence/xyz_r5_20261230/sensitivity_axes.csv) · [ModelNet satırları](evidence/xyz_r5_20261230/axes_modelnet.csv) · [Scan satırları](evidence/xyz_r5_20261230/axes_scan.csv). 55 eğitim nesnesinin her biri dört kez ölçüldü. İlkinde üreticinin Rotation çıktısı, ikincide nesneye ait aynı net dönüş açısı ve bağımsız izotropik bir eksen kullanıldı. 10° ve 45°'de o yeni eksen korundu. Alternatif dönüşler okuyucudan geçmiş temiz noktalara uygulandı. Her girdi için ağ baştan çalıştı. İki okuma aynı zincirin büyütme öncesi ve sonrası terminal çıktısına ait. Eksen tohumu 20261230 ve Rotation anahtarı. Orijinal 55 girdi için iki CPU okumasının sınıfları L4 ile aynı.

| Koşul, her satır aynı 55 nesne | R5 seçimi | Büyütme | Açısal hata azaldı / arttı | Kalan ortalama açı | Doğru, hibrit → ×2 |
|---|---:|---:|---:|---:|---:|
| Üreticinin Rotation koşulu | 30 | 13 | 13 / 0 | 18,37° → 16,65° | 50 → 51 |
| Aynı net açılar, yeni eksenler | 31 | 12 | 10 / 2 | 17,69° → 16,78° | 42 → 43 |
| 10°, yeni eksenler | 5 | 2 | 0 / 2 | 9,09° → 9,40° | 49 → 49 |
| 45°, yeni eksenler | 31 | 21 | 16 / 5 | 41,78° → 40,44° | 19 → 22 |

[Run/Inference] Aynı net açılarda eksen değişince ModelNet 13/40, Scan 2/15 nesnede ilk R5 seçimi değişti. ModelNet'te sekizer büyütme onayı alan iki grubun kesişimi boş. Scan'de dört nesne iki koşulda da onaylı. 10° dönüşlerde ModelNet 1060 ve Scan 274 için büyütme hatayı 7,29° → 12,88° ve 4,12° → 15,46° yaptı. Sınıf değişmedi. 45°'de 55 nesnede ortalama 40,44° hata kaldığı için +3 doğru genelleşmiş açı düzeltmesi kanıtı sağlamıyor. Tablodaki doğru sayıları iki pilotun ham toplamıdır. Birleşik bir test metriği veya bağımsız 220 nesne olarak kullanılmamalı. Eksen değişince her iki sınıflandırmanın da doğruluğunun düşmesinde ağ ve nesne yöneliminin etkisi de olabilir.

[Decision] ×2 birkaç yeni açıda da yararlı olabildi. Çarpanın en iyi değer olduğu, yüzey onayının her eksende güvenilir olduğu veya ana eksenlere hizalanma varsayımının gerçek taramalara taşınacağı gösterilmedi. İlk adımın yönü, 5°–30° PCA aralığı ve en çok 30° son büyütme farklı kararlardır. Son tavanın bu pilotta etkisiz olması PCA eşiğini doğrulamaz. Üretim kodu ve ana kontrol değişmedi. Bir sonraki karşılaştırmada önceden belirlenmiş farklı eksenler ve açı aralıklarında onaylı PCA, hibrit ve büyütme aynı koşullarda ölçülmeli. Tek tek açıya göre ayar seçme. Temiz hareket, artık açı ve sınıf farkını ayrı tut.

## Tekrarlama

[Code/Run] Yerel `result/preparation/xyz_r5_20261230/20261230T183110Z_sensitivity/`, [ham dosya imzaları](evidence/xyz_r5_20261230/sensitivity.sha256). [Önceki CPU ortamı](xyz_r5_20261230.md#tekrarlama), tohum 20261226, ikişer iş parçacığı, girdi 60c5f4bd ve [ağ kontrolleri](evidence/xyz_joint_classify_20261226/inference.py). Yeni boş klasörle `python -B -m knowledge.evidence.xyz_r5_20261230.sensitivity filter KLASÖR` ve aynı komutla `axes KLASÖR`, sonra aynı paket altında `sensitivity_report KLASÖR` ve `frame_test`. İki iş eşzamanlı. Filtre 432,65 sn, 885.506.048 bayt tepe RSS. Dönüşler 739,13 sn, 856.096.768 bayt. Koordinat denetimi 15,61 sn. 33/33 önceki birim testi, iki yapay sonuç kontrolü, girdi maskesi, ağ kimliği, tahmin ve tekrar kontrolleri geçti. CPU ve CUDA FPS eşit uzaklıkta farklı sıra seçebilir. Filtreli eşlik, yeni bir filtresiz GPU ölçümü sağlamaz.
