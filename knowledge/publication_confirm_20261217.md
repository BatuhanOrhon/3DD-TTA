# 17 Aralık 2026 · Dönüş sınırı ve maliyet için ayrık doğrulama

**[Inference] 5–30° varsayılanını koruyoruz.** Önceki [dört pilotun](publication_pilots_20261217.md) iki ana bulgusu farklı 64 nesnede ve ikinci sınıflandırıcıda tekrarlandı. Yüzey onayı, Rotation dışındaki gereksiz düzeltmeleri önlüyor. Dönüşsüz kola göre net kazancın tamamı Rotation’da. Her iki mimaride de öneriyi doğrudan gözlemden üretmek, t50’den üretmeye çok yakın sonuç verdi. Bu nedenle gürültüsü azaltılmış öneriyi zorunlu yenilik olarak sunmuyoruz.

[Run] ModelNet40-C testinde pilottan ayrılan, [önceden seçilmiş](evidence/publication_confirm_20261217/plan.json) 64 nesne, tohumlar 0, 1, 2, tek örneklik çağrılar. İki temel panelde temiz ve 15 bozulmanın şiddet 5 örnekleri, bir süre panelinde üç bozulma, iki dönüş panelinde beş koşulun iki yönü var. Toplam 1.320 blok ve 10.560 değerlendirme. Bu sayı tekrarları içeriyor. Bu benchmark daha önce kullanıldı. Sonuçlar dış doğrulama veya tam test ortalaması sayılmaz. %95 aralıklar 10.000 eşli yeniden örneklemeden geliyor. İki işaret, tüm tohumlar ve ilgili bozulmalar aynı özgün nesne altında tutuldu. İkincil sonuçlarda çoklu karşılaştırma düzeltmesi yok.

## 1. Poz düzeltmesi ve yüzey kontrolü

[Run] D, XYZ difüzyonunda t50'de tek yüzey onaylı PCA adımı ve t20/t10/t0 olasılık ortalamasıdır. A dönüşü kaldırır, B yüzey vetosunu kaldırır, F PCA önerisini doğrudan gözlemden üretir. CF30, aynı değerlendirme düzenindeki 30 güncellemeli yerel CloudFixer’dır. Farklar yüzde puan cinsinden.

| Ölçü | Point2Vec | DGCNN |
|---|---:|---:|
| D doğru / 2.880 bozuk girdi | 2.248 (%78,06) | 2.194 (%76,18) |
| CF30 | 2.256 (%78,33) | 2.167 (%75,24) |
| CF10 | 2.159 (%74,97) | 2.127 (%73,85) |
| D − A, 15 tür | +1,04 [+0,49, +1,67] | +0,35 [+0,07, +0,69] |
| D − B, Rotation dışındaki 14 tür | +2,27 [+0,97, +3,72] | +1,64 [+0,71, +2,68] |
| D − F, 15 tür | +0,03 [−0,17, +0,21] | 0,00 [−0,10, +0,10] |
| D − üç terminal oyu | +0,52 [−0,03, +1,08] | −0,03 [−0,59, +0,56] |
| D − CF30, 15 tür | −0,28 [−2,12, +1,70] | +0,94 [−0,90, +3,02] |
| D − CF30, yalnız Rotation | −10,94 [−20,83, −1,56] | −14,58 [−23,96, −5,21] |
| D − CF30, diğer 14 | +0,48 [−1,19, +2,31] | +2,05 [+0,33, +4,02] |
| D − CF10, 15 tür | +3,09 [+0,62, +5,69] | +2,33 [+0,56, +4,17] |
| Temiz, çerçeveli girdi → D / 192 | 183 → 180 | 186 → 186 |

[Inference] İki birincil karşılaştırmada D, A'ya göre 30 ve 10 ek doğru karar üretti. B’ye göre diğer 14 türde 74 düzeltme / 13 kayıp ve 55 düzeltme / 11 kayıp var. Diğer 14 türde A ile D arasındaki net fark iki modelde de sıfır. Üç okumanın üç terminal oyundan üstünlüğü doğrulanmadı. CF30 ile farkların aralıkları sıfırı içeriyor. Eşdeğerlik sınırı belirlenmediği için eşdeğerlik iddia edilemez.

## 2. Çalıştırma sırası ve kısa CloudFixer

[Run] İlk Point2Vec paneli sabit sırada. Ek Point2Vec panelinde Background, Upsampling ve Rotation için D, CF30, CF9, CF10 sırası nesne sırası ve tohumla döndürüldü. DGCNN temel panelinde de bu sıra kullanıldı. D dokuz difüzyon ve üç sınıflandırıcı çağrısı, CF9 dokuz difüzyon ve bir sınıflandırıcı çağrısı yapıyor. Medyan ve p95 süreleri aynı L4 üzerinde ms cinsinden. Temel panel sürelerine temiz girdiler dahil. Süreler eğitim veya veri aktarımını kapsamıyor.

| Panel | D | CF9 | CF10 | CF30 |
|---|---:|---:|---:|---:|
| Point2Vec temel, 3.072 | 259,6 / 605,6 | — | 282,2 / 662,6 | 810,7 / 1.961,0 |
| Point2Vec dengeli, 576 | 272,6 / 640,5 | 261,5 / 602,8 | 288,6 / 668,2 | 826,3 / 1.972,5 |
| DGCNN temel, 3.072 | 227,9 / 592,1 | 245,8 / 594,0 | 271,9 / 659,3 | 800,5 / 1.966,0 |

[Run] Üç türde Point2Vec D %73,78, CF9 %55,21, CF10 %65,10, CF30 %81,08. D−CF9 +18,58 [+11,46, +25,87], D−CF10 +8,68 [+2,78, +15,10], D−CF30 −7,29 [−12,50, −2,26]. Upsampling için D / CF30 medyanları 620,8 / 1.965,3 ms. Rotation CF30 sabit sırada 144, dengeli sırada 142 doğru verdi. Eşleşen girdiler tüm GPU kararlarını bire bir sabitlemedi. DGCNN’de 15 bozulmada D−CF9 +3,82 [+1,60, +6,28]. Temel panellerde tepe bellek D / CF30 Point2Vec 585,28 / 585,37 MiB ve DGCNN 507,85 / 507,94 MiB.

[Inference] Medyan süre avantajını ve doğruluk farkını birlikte ver. Üç türdeki sonucu 15 türe genişletme. D, Point2Vec’te CF9’dan biraz yavaş. Her iki mimaride de CF10'dan daha hızlı ve 15 türde daha doğru. Önceki A100 süreleri bu hesaplara girmiyor.

## 3. Dönüş aralığı ve eksen

[Code] 5–30° kabul ve 30° hareket sınırı referans. Geniş kolda iki üst sınır da 60°. Diğer bir kontrol yalnız kabulü 60°'ye açıyor. [Eksen kuralı](../scripts/axis_gate_replay.py) 8a7c5bf ile ayrık sonuçlardan önce sabitlendi. Yüzey onaylı geniş öneri 30°'yi geçerse ve tahmin edilen eksen bir koordinat ekseninden çok işaretli uzay köşegenine yakınsa geniş kolu kullanır. Diğer durumlarda D’yi seçer. Gerçek açı, etiket ve sınıf skoru seçimde yok. Bu analiz kayıtlı iki kolu yeniden sayıyor. Tek yörüngede çalışma süresi ölçülmedi.

![İki sınıflandırıcıda beş çift yönlü dönüş için geniş aralık ve eksen seçiminin D’ye göre etkisi](evidence/publication_confirm_20261217/signed.png)

[Run] Her hücre 384 değerlendirme içeriyor. Doğru sayıları sırasıyla **D / yalnız kabul 60° / iki sınır 60° / eksen seçimi**. Gürültü standart sapması 0,02, çapraz eksen (1,1,1)/√3. Her nesne her iki yönde sınandı.

| Koşul | Point2Vec | DGCNN |
|---|---:|---:|
| z ±30° | 349 / 352 / 351 / 349 | 340 / 347 / 347 / 341 |
| z ±60° | 297 / 262 / 261 / 289 | 227 / 208 / 206 / 226 |
| Çapraz ±45° | 75 / 157 / 189 / 189 | 93 / 204 / 216 / 216 |
| Gürültülü çapraz ±45° | 75 / 156 / 189 / 189 | 91 / 204 / 212 / 212 |
| Çapraz ±60° | 51 / 65 / 102 / 101 | 55 / 83 / 106 / 103 |

[Run] Çapraz ±45° seçim kazancı +29,69 [+19,79, +40,10] ve +32,03 [+21,88, +42,45]. İki yönde net +60/+54 ve +63/+60. Z ±60°’de geniş kol −9,38 ve −5,47 puan. Seçimle −2,08 [−5,73, 0] ve −0,26 [−0,78, 0] kaldı. Gerçek ModelNet40-C Rotation bozulmasında seçim D'ye göre 15 ve 5 net doğru ekledi. 15 türde toplam +0,49 [+0,10, +0,94] ve +0,21 [0,00, +0,52].

[Inference] Çapraz ±45° kazancını koruma koşulu sağlandı. Z ±60° zararını kaldırma koşulu sağlanmadı. Geometri de bu ayrımı destekliyor. Çapraz ±45° kalan ortalama SO(3) açısı D’den seçime 44,79° → 29,06°, yarıçapa göre normalize edilen çift yönlü en yakın nokta uzaklığı 0,232 → 0,146. Z ±60° için 63,51° → 64,34° ve 0,200 → 0,202. Çapraz ±60° sınıflandırma iyileşirken açı 60,00° → 60,76°, uzaklık 0,289 → 0,265. Sınıflandırma başarısı doğru fiziksel pozu tek başına kanıtlamıyor.

## 4. ScanObjectNN-C ve LION

[Run] [Yeni eşli sayım](evidence/publication_confirm_20261217/scan_joint.json) 28 Kasım, 1 Aralık ve 2 Aralık arşivlerinin ortak Point-MAE, BFTT3D şiddet 5, seed 0 sonuçlarını kullanıyor. 581 nesne × 15 tür, 8.715 bozuk girdi. Bu bölümde yeni GPU eğitimi veya çıkarımı yapılmadı.

| Yöntem | Tek başına | Çerçeveli gözlemle 1:1 olasılık ortalaması |
|---|---:|---:|
| XYZ t50 | %31,62 | %33,15 |
| LION t50 | %36,41 | %36,25 |
| Eski LION | %37,61 | %36,50 |
| Yerel CF30 | %40,39 | %37,50 |

[Run] Son adım t0'da LION−XYZ +4,69 [+3,32, +6,07], geç olasılık ortalamasında +4,78 [+3,37, +6,22]. İki etkinin farkı +0,09 [−0,28, +0,46]. LION ve XYZ onarımlarının 1:1 ortalaması 3.089 doğru (%35,44), LION'a göre −0,96 [−1,88, −0,05]. Çerçeveli gözlemle karıştırmak XYZ'ye +1,53 puan, LION'a −0,16 ve CF'ye −2,89 puan getirdi. Karıştırılmış LION ile karıştırılmış CF arasındaki açığın küçülmesini CF'nin kaybı açıklıyor.

[Inference] Difüzyon modelinin önemli olabileceği hipotezi anlamlı. Aynı zamanda FPS, koordinat dönüşümleri ve örnekleme değişiyor. [Önceki LION kontrolü](lion_scan_surface_pm_20261202.md) eski LION'un yeni LION’dan 1,20 puan ileride olduğunu gösteriyor. [ModelNet40-C'de](lion_surface_pm_20261202.md) yön tersine dönüyor. LION sonucu, XYZ, eski LION ve yerel CF ile birlikte verilmeli. Uygulanabilirlik iki ailede gösterildi. Her difüzyon modelinde iyileşme iddiası desteklenmiyor. [PointDA-10 → ScanNet](pointda_plain_cf_20261202.md) farklı bir görev. ScanObjectNN-C'deki yerel CF satırı yazarların yayımladığı bir sonuç olarak etiketlenmemeli.

## 5. Yayın kararı ve öncelikler

[Inference] [Önceki hakem değerlendirmesinden](publication_readiness_20261215.md) sonra en güçlü iki katkı, yanlış poz güncellemelerini yüzey bilgisiyle engellemek ve kısa zaman bütçesinde elde edilen doğruluk. Bu sonuçlar dar kapsamlı bir makale için güçlü bir temel. Tüm bozulmalarda üstünlük, t50 önerisinin zorunluluğu, PM’nin her mimaride üstünlüğü veya herhangi bir difüzyon modeliyle iyileşme iddiaları için yeterli kanıt yok.

1. **Birincil deney.** D ve F'yi sabitle. Aynı zaman protokolünde tam ModelNet40-C, Point2Vec, DGCNN ve eksik Point-MAE karşılaştırmasını CF30 ve kısa CF ile tamamla. En az üç tohum kullan. Birincil ölçüler 15 tür, Rotation ve diğer 14 tür. Hız ve doğru sayısını birlikte ver. F aynı sonucu verirse daha basit F’yi ana yöntem olarak değerlendir.
2. **Açı sınırı.** Varsayılanı koru. Eksen kuralı tek geçişte uygulandıktan sonra daha önce ayar için kullanılmamış nesne ve eksenlerde, simetriye duyarlı geometri ve z ±60° zarar sınırıyla değerlendir. Önce zarar toleransını sabitle. Z ekseninde kayıp sürerse geniş aralığı ek analiz olarak bırak.
3. **P3.** Dondurulmuş Point-MAE, eşleşen temiz ve bozuk Scan girdileri, FPS ve çıktı çerçevesiyle eski ve yeni LION, XYZ ve CF30'u en az üç tohumda ölç. Kaynaktaki doğru sınıfların korunması ve hataların düzelmesi ayrı ölçüler olsun. Bu kontrol olmadan sonuç farkını tek başına difüzyon ağırlıklarına bağlama.

## Yeniden üretim ve sınırlar

[Code/Run] Dal `experiment/reviewer-confirm-20261217`, ilk panel 20d16aa, dengeli kontroller 9680764, eksen seçimi 8a7c5bf. [Protokol](../scripts/publication_protocol.py) · [Yürütücü](../scripts/run_publication_tests.py) · [DGCNN kaynak kimlikleri](../cfgs/confirm_dgcnn.json) · [Bağımsız sayım](../scripts/report_publication_tests.py). Kurulum dev@a458cd46 ve 10 ayrı hücre. Colab CLI 0.8.1, tek NVIDIA L4, çıkarım Python 3.10.14 / PyTorch 2.1.2+cu121 / NumPy 1.24.4. A100 tahsisi sekiz kez başarısız oldu. Kullanıcının atadığı L4 kullanıldı. İlk Drive kök uyuşmazlığı ve DGCNN için PointNet++ eklenmesinden doğan paket listesi farkı sıfır blokta durdu. İzin verilen yol düzeltildi. Tek paket farkı doğrulandı ve bağımlılık, ağırlık, CUDA ve FPS testleri yeniden geçti. Başarısız klasörler saklandı, hesaplar ayrı kimliklerle yapıldı.

[Run] [Arşiv dizininde](evidence/publication_confirm_20261217/archive_index.json) çalışma kimliği, sürüm, kaynak paketi, ağırlık ve arşiv SHA-256 değerleri var. Her satırdaki `path` için yerel kök `result/modelnet40_c/<path>/`, Drive kökü `MyDrive/thesis/result/<path>/`. Panel adları `modelnet40_{base,timing,signed}_confirm`. Drive `archives/<panel>_<sha256>.zip` ve `deployment/science.zip` içerir. Yerel ZIP ve yanındaki .sha256 birlikte kullanılmalı. İlk panel ve iki Point2Vec kontrolü r2, iki DGCNN paneli r3. Yukarıdaki commit’lerden ayrılan donanım, Drive yolu, koşum kimliği ve hazırlık değişikliklerini içeren kesin yürütme kaynakları bu Drive paketlerindedir. A100 için olan kaynak varsayılanlarını doğrudan L4’te kullanma.

[Run] Bloklar sekiz girdide bir Drive'a yazıldı ve SHA ile geri okundu. Beş ZIP ayrıca Drive'dan indirildi ve VM'den indirilenlerle bayt düzeyinde eşleşti. İlk yeniden sayım tüm blokları, SO(3) matrislerini, kimlikleri, tohumları ve CSV’leri doğruladı. [Ortak hesap](evidence/publication_confirm_20261217/compare.py) her panelin ZIP yolunu argüman olarak alır ve [eşli tabloyu](evidence/publication_confirm_20261217/paired.json) üretir. JSON'da her satır yöntem eksi D yönünde, ana metinde farkın yönü her satırda belirtiliyor. [Grafik](evidence/publication_confirm_20261217/plot_signed.py) bu dosyayı okur. [Scan sayımı](evidence/publication_confirm_20261217/scan_joint.py) sırasıyla CF, XYZ ve LION ZIP yollarını bekler. [Pilot açı seçimi](evidence/publication_confirm_20261217/axis_pilot_angles.csv) ve [pilot temel panel](evidence/publication_confirm_20261217/axis_pilot_base.csv) geliştirme kanıtıdır.
