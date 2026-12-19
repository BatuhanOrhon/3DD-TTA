# ScanObjectNN-C’de doğru kararlar nerede kayboluyor?

**Yeni ana sonuç** · [GSDTTA yazar ağırlıklarıyla 581 nesne](gsd_scan_20261219.md). DGCNN, CurveNet ve PointNeXt’in üçünde de D kaynağın altında. [Dış örnekleme](scan_fps_20261219.md) açıklamadı. [Adım adım müdahale](scan_steps_20261219.md) ilk rastgele çekim sıfırken bile t80’de kayıp gösterdi. İlk beş bölüm eski ağırlıkları, 6. bölüm hakem açısından yeni durumu ele alır.

## Güncel tanı

[Run] 581 nesne × 15 bozulma, sınıflandırıcı başına 8.715 karar. Burada D, XYZ önseliyle t80’den başlayan sekiz güncelleme, gözleme yaklaştıran SCD, t50’de yüzey onaylı PCA ve son üç sınıf olasılığı vektörünün ortalaması. CF30 aynı önseli doğrudan gözlenen noktaların ve dönüşün optimizasyonunda kullanan yerel tek çıktılı CloudFixer. İki yöntem için de sınıflandırıcı sabit. [Okuma protokolü ve farkların aralıkları](gsd_scan_20261219.md).

| Yazar modeli | Kaynak | D | CF30 | D − kaynak, puan | D’nin düzelttiği / bozduğu |
|---|---:|---:|---:|---:|---:|
| CurveNet | %53,07 | %51,03 | %57,97 | −2,04 | 739 / 917 |
| DGCNN | %55,07 | %51,93 | %58,38 | −3,13 | 716 / 989 |
| PointNeXt | %51,89 | %45,23 | %55,66 | −6,66 | 729 / 1.309 |
| Ortalama ve toplam sayılar | %53,34 | %49,40 | %57,34 | −3,94 | 2.184 / 3.215 |

1. **Kaynağı eşleştir.** CurveNet’te yayınla ortalama fark 0,01 puan. Aynı sınıflandırıcı kodunda yalnız ağırlıkları yerelden yazar sürümüne değiştirince D − kaynak +1,56’dan −2,04’e döndü. İlk beşli arşivin okuma yolu da farklı. Bu üç satır birbirine karıştırılmamalı.
2. **Hatanın türünü belirle.** [Dört gürültü türünde](gsd_scan_20261219.md#üç-yazar-modelinde-zarar-ve-düzeltmenin-kaynağı) D − kaynak +6,81 puan, kalan 11 türde −7,85. CF30’un iki gruptaki değişimi +21,70 ve −2,44 puan. İlk grupta CF30’a karşı açıkta düzeltme eksikliği, ikinci grupta doğru kararların kaybı ağır basıyor.
3. **İlk temiz kestirimi ayır.** [32 nesnede](scan_steps_20261219.md) kalan 11 türde kaynak → ilk temiz t80 → son D, CurveNet’te 190 → 168 → 184, DGCNN’de 191 → 142 → 168 doğru. Kaynak doğrusunu en sonda bozan 37 ve 51 kararın sırasıyla 28’i ve 42’si ilk t80’de de yanlış. İlk çekimi sıfırlayınca başlangıç kararları kaynağa birebir eşitken ilk kestirimde doğru sayıları 155 ve 158’e iniyor. Sıfırlamanın belirgin kazanımı dört gürültü türünde. SCD’yi kapatmak zararlı. Bu deney kaybın başladığı işlemi gösterir. Modelin eğitim alanı, gürültü seviyesi ve güncellemenin etkilerini birbirinden ayırmak için başka veride kontrol gerekir.
4. **Dönüş ve oylama.** [İki PCA önerisinin de reddedildiği](gsd_scan_20261219.md#pca-önerisinin-değişebileceği-kararlar) 8.005 girdide 993 net kaynak kaybı var. Başka hiçbir şeyi değiştirmeden yalnız öneriyi gözlemden hesaplamanın üç modelde iyimser üst sınırı %52,81. Bu, yeni ölçülmüş F skoru değildir. t0’dan geç oylamaya geçiş CurveNet’te yalnız 6 net doğru ekledi.
5. **Kapsam.** İlk temiz kestirim deneyi iki modelde ve 32 nesnede. Pilotun CurveNet sonucu kaynağa göre artı, 581 nesnede eksi. Bu yüzden tam sonuç ile mekanizma pilotunu ayrı tut. ModelNet40-C, ScanObjectNN-C ve mevcut ScanNet yönleri yöntem geliştirme geçmişinde. Yeni seçimleri [ayrı geliştirme verisine](plans/submission_20261218.md) taşı.

19 Aralık 2026 · [Genelleme ve PointDA-10](transfer_validity_20261219.md) · [Dış FPS müdahalesi](scan_fps_20261219.md) · [GSDTTA ağırlıkları](gsd_scan_20261219.md)

## 1. Girdiyi ve karşılaştırmayı sabitle

[Run] Bu bölüm [Kasım CF30](cloudfixer_scan_20261128.md) ve [Aralık XYZ](scan_t50_five_20261201.md) arşivlerini inceler. Aynı 581 nesne, BFTT3D ana bölme, 15 sınıf, şiddet 5, 15 bozulma ve tohum 0. Her satırda 8.715 karar, beş satırda 43.575 karar var. Nesne sayısı her zaman 581. CF30 L4 B4, XYZ üretimi A100 B1. Yöntemler arası gürültü ve gruplama farklı. Yeni A100 ölçümlerini ayrı tut. Bu arşivlerdeki XYZ, t80’den başlayıp t50’de PCA önerisini yüzeyle denetleyen D sürümüdür. Sınıflandırma üç geç temiz kestirimin olasılık ortalamasıyla yapılır (PM). CF30 tek geometrili, dondurulmuş sınıflandırıcılı yerel CloudFixer.

[Code] [CF30 gözlenen noktaların yer değiştirmesini ve ortak dönüşü optimize ediyor](scan_axis_20261204.md). D ise ters difüzyonun ürettiği bulutları sınıflandırıyor. Aynı XYZ ağırlığı ve Scan dışı eğitim alanı, üretilen geometrilerin eşit olmasını gerektirmiyor. Önemli fark, birinde gözlemin doğrudan optimize edilen başlangıç şekli, diğerinde gürültü eklenen zincirin başlangıcı olması. Çerçeve, nokta seçimi ve sınıflandırıcı da sonucu etkileyebilir.

## 2. Temizden bozulmaya ve son üç okumaya ilerle

[Run] Sütunlar doğruluk yüzdesi. Temiz ve ham, eski sınıflandırıcının kendi ön işlemesini kullanıyor. Çerçeveli sütun, bozuk gözlemi düzeltme çıktılarına uygulanan çerçevede okuyor. t20, t10 ve t0 aynı zincir. CF30 ayrı yöntem. [Temiz sayımlar](evidence/cloudfixer_scan_20261128/per_corruption_and_clean.csv) · [Geç okuma sayımları](evidence/scan_gap_20261202/archive_counts.json) · [Bunları üreten kod](evidence/scan_gap_20261202/archive_probe.py)

| Model | Temiz ham | Bozuk ham | Çerçeveli | t20 | t10 | t0 | D (PM) | CF30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Point2Vec | 89,16 | 57,35 | 57,35 | 45,06 | 45,46 | 46,51 | 46,06 | 56,67 |
| Point-MAE | 70,22 | 34,08 | 33,46 | 31,80 | 31,41 | 31,54 | 31,62 | 40,39 |
| DGCNN | 68,67 | 32,78 | 34,72 | 38,71 | 38,63 | 38,58 | 38,84 | 41,26 |
| CurveNet | 77,45 | 52,07 | 52,08 | 52,54 | 53,06 | 53,01 | 53,22 | 58,85 |
| PointNeXt | 92,08 | 49,10 | 50,80 | 43,66 | 43,86 | 44,64 | 44,57 | 53,31 |
| Ortalama | 79,52 | 45,08 | 45,68 | 42,35 | 42,48 | 42,85 | 42,86 | 50,10 |

[Inference] Point2Vec, Point-MAE ve PointNeXt’te ilk kayıtlı geç adım olan t20’de kaynağın altındayız. DGCNN ve CurveNet kendi kaynağını geçiyor. Beşinde de t20, CF30’dan düşük. t0’dan PM’ye geçişte net değişimler sırasıyla −39, +7, +23, +18 ve −6 doğru. Toplam +3. Bu bulgu kaybın ne zaman başladığını t20 öncesinde belirlemiyor. CF30 ile aradaki farkı yalnız son oylamaya yüklemek için dayanak zayıf.

## 3. Düzeltme ile zarar verme etkilerini ayır

[Run] Her karşılaştırma aynı **çerçeveli kaynak** kararına göre yapılır. Düzeltme kaynağın yanlışını doğruya, zarar doğrusunu yanlışa çevirir. Eksik düzeltme = CF30 düzeltmeleri − D düzeltmeleri. Fazla zarar = D zararları − CF30 zararları. Toplamları CF30’un net ek doğrusudur. İki yöntem aynı yanlışları düzeltmek zorunda değil. [Eşli hesap ve %95 nesne aralıkları](evidence/transfer_validity_20261219/scan_transitions.csv)

| Model | D düzeltme / zarar | CF30 düzeltme / zarar | Eksik düzeltme | Fazla zarar | CF30 farkı | D − kaynak, puan [%95] |
|---|---:|---:|---:|---:|---:|---:|
| Point2Vec | 598 / 1.582 | 943 / 1.002 | 345 | 580 | 925 | −11,29 [−12,93, −9,64] |
| Point-MAE | 585 / 745 | 994 / 390 | 409 | 355 | 764 | −1,84 [−3,36, −0,32] |
| DGCNN | 1.121 / 762 | 1.138 / 568 | 17 | 194 | 211 | +4,12 [+2,58, +5,66] |
| CurveNet | 702 / 603 | 1.043 / 453 | 341 | 150 | 491 | +1,14 [+0,05, +2,23] |
| PointNeXt | 728 / 1.271 | 995 / 776 | 267 | 495 | 762 | −6,23 [−7,83, −4,65] |
| Toplam | 3.734 / 4.963 | 5.113 / 3.189 | 1.379 | 1.774 | 3.153 | −2,82 [−3,76, −1,87] |

[Inference] **CurveNet** eski tam arşivde kaynak üstünde 99 ek doğru üretiyor. CF30’un 491 net ek doğrusunun %69,45’i daha çok hata düzeltmesinden geliyor. Impulse’da D bile kaynağa 156 doğru ekliyor ama CF30 251 ekliyor. Rotation’da D 33 doğru kaybediyor, CF30 35 kazanıyor. Upsampling’de aralarında 67 doğru var. D, CF30’u yalnız iki türde geçiyor, birinde eşit. Kaynağa göre +1,14’ün alt sınırı sıfıra çok yakın. Tek tohum, beş sınıflandırıcı ve çok sayıda keşifsel karşılaştırma güçlü bir başarı iddiasına yetmez.

[Inference] **Point2Vec** en büyük kaybı yaşıyor. 925 net açığın 580’i fazladan zarar. Rotation, Impulse ve Upsampling farkları sırasıyla 108, 101 ve 99 karar. [Bu modelde dış FPS1024 yok](scan_cause_20261202.md). Bu nedenle tüm sınıflandırıcılarda aynı zararı tek bir son örnekleme adımıyla açıklayamayız. CF30 da bu modelde kaynağın 59 doğru altında.

[Inference] **Point-MAE** hem daha az hata düzeltiyor hem daha çok doğru bozuyor. CF30’u hiçbir türde geçemiyor. Background’da D kaynağa göre 36 doğru kaybederken CF30 67 ekliyor. Aynı modeli kullanan [64 nesneli B1 deneyi](transfer_validity_20261219.md) ile son örneklemeyi ve LION seçeneğini ayrıca denetledik.

[Inference] **DGCNN** için eski kaynak düzeyi özellikle düşük. D ile CF30’un düzelttiği hata sayıları yakın. 211 karar farkının 194’ü fazladan zarar. Rotation’da D’nin net değişimi sıfır, CF30 +45. Kaynak model ile düzeltme etkisini ayırmak için [yazarın ağırlık karşılaştırmasına](gsd_scan_20261219.md) bak.

[Inference] **PointNeXt** en yüksek temiz başarıya karşın D ile net 543 doğru kaybediyor. En büyük açıklar Rotation 96, Background 94 ve Impulse 92. Yerel [yükseklik özelliği ve normalizasyon](../scripts/eval_multibackbone_source.py) etkili olabilir. Yazarın XYZ tabanlı daha geniş modelini kullanmak kanal sayısını ve ağırlıkları birlikte değiştiriyor. Yalnız yüksekliği sorumlu tutmak için yeterli deney yok.

## 4. Hangi müdahale açığı ne kadar açıklayabilir?

[Run] Eski beş sınıflandırıcıda aynı 15 bozulmayı birlikte ele al. İlk sütun, gerçek sınıfı bilerek t20, t10 ve t0’ın **tekil sınıf tahminlerinden** birini seçmenin erişebileceği en yüksek doğruluk. Bu sütun dağıtılabilir bir yöntem veya her olasılık birleştiricisi için üst sınır sayılamaz. İkinci sütun CF30’un doğru ve üç geç tahminin de yanlış olduğu karar sayısı. Son iki sütunda bozuk gözlemin olasılıkları sırasıyla D ve CF30 ile yarı yarıya birleştiriliyor. [Geç okuma olayları](evidence/scan_gap_20261202/archive_counts.json) · [Gözlemi ekleme](evidence/scan_axis_20261204/readout_cells.csv) · [İki dönüş önerisi](evidence/transfer_validity_20261219/scan_proposals.csv)

| Model | Üçünden biri doğru (%) | CF30 doğru, üçü yanlış | İki PCA da reddedildiğinde net CF30 üstünlüğü | Gözlem + D (%) | Gözlem + CF30 (%) |
|---|---:|---:|---:|---:|---:|
| Point2Vec | 50,73 | 1.045 | 877 / 925 | 56,81 | 61,22 |
| Point-MAE | 33,83 | 928 | 693 / 764 | 33,15 | 37,50 |
| DGCNN | 46,06 | 551 | 188 / 211 | 38,26 | 39,23 |
| CurveNet | 58,34 | 566 | 458 / 491 | 54,45 | 58,29 |
| PointNeXt | 49,01 | 918 | 723 / 762 | 50,60 | 55,09 |
| Beş model | 47,59 | 4.008 | 2.939 / 3.153 | 46,65 | 50,27 |

[Inference] DGCNN dışındaki dört modelde etikete bakarak en iyi geç tahmini seçsen bile CF30’un altında kalırsın. DGCNN’de bunu seçebilen etiketsiz bir kural gösterilmedi. Gözlemi ekleme Point2Vec’te +10,75, PointNeXt’te +6,03 puan getiriyor. [Aynı imkân iki yönteme verildiğinde](scan_axis_20261204.md) ortalama fark −3,61 puan. Bu, gözlem bilgisinin faydalı olduğunu gösteriyor. Bozuk gözlemi koşulsuz karıştırmak özellikle gürültüde zarar veriyor.

[Inference] PCA için 8.005 ortak ret, geri kalan 710 girdi var. Yalnız PCA kaynağını değiştirmenin etki edebileceği yerde CurveNet’in 250, tüm modellerin 1.675 yanlış kararı bulunuyor. Bunların tamamının düzeldiği ve hiçbir doğrunun bozulmadığı iyimser durumda bile 491 ve 3.153 net fark kapanmaz. Bu sınır aynı gürültü, sabit eşikler, uygulama anı ve değişmeyen diğer adımlar içindir. Eşiği veya açı aralığını değiştirmek farklı bir müdahaledir. [Gözlem PCA’sı F için karar](transfer_validity_20261219.md#dönüş-önerisi-için-gözlem-mi-t50-mi) ayrı tutuluyor.

[Run/Inference] [Önceki çerçeve deneyi](scan_native_frame_replay_20261202.md) özgün öteleme ve ölçeğe dönüşle CF30 farkının kapanmadığını gösterdi. [32 nesnelik DGCNN pilotunda](scan_axis_20261204.md) ilk t80 temiz kestirimi gözleme göre 18 doğru kaybetti, geç ortalama ilk kestirimden 36 doğru geri aldı. İlk farkın aralığı sıfırı içeriyor. Pilot beş modelin nedenini kanıtlamıyor. Aynı pilotta X−90° dönüşünü kaldırmanın yararı görülmedi, standardizasyonu da kaldırmak belirgin zarar verdi.

## 5. Difüzyon modeli değişince ne oluyor?

[Run] [64 nesne, Point-MAE, B1, üç tohum](transfer_validity_20261219.md#19-aralık--scanobjectnn-c-üzerinde-ilk-tanı) farklı bir panel. Kaynağın temiz nesnede doğruyken bozulmada kaybettiği 687 kararı ve her ikisinde de doğru bildiği 1.023 kararı ayır.

| Yöntem | Bozuk doğruluk | 687 kayıptan kurtardı | 1.023 doğrudan bozdu |
|---|---:|---:|---:|
| Kaynak | %38,02 | 0 | 0 |
| XYZ t50 + PM | %35,38 | 79 | 158 |
| LION t50 + PM | %38,72 | 93 | 86 |
| Eski LION | %39,93 | 127 | 88 |
| CF30 | %43,92 | 208 | 92 |

[Inference] Yeni LION, XYZ’ye göre korunmuş doğruların 72’sini daha koruyor. Düzeltmede artış yalnız 14. CF30’dan dört daha az korunmuş doğruyu bozmasına karşın bozulmada kaybedilen 115 doğruyu daha az geri getiriyor. Diğer iki alt küme de [ayrı sayıldı](evidence/transfer_validity_20261219/scan_matched.csv). Yeni LION ile eski LION arasındaki farkı da açıklamak gerekiyor. Geometri, iç örnekleme ve zamanlar birlikte değişti. [Alternatif XYZ önselleri](scan_cause_20261202.md) küçük DGCNN pilotunda tutarlı kazanç vermedi. LION’u raporlamak yararlı, fakat tek modeli seçip başarısız XYZ satırlarını saklamak aktarım iddiasını zayıflatır.

[Open] En güçlü ortak aday, bozuk girdideki ayırt edici bilgiyi koruma ile gerçekten bozulan yapıyı geri kazanma arasındaki fark. Düşüşün ilk gürültüden, ilk temiz kestirimden, sonraki ters zincirden veya sınıflandırıcının geometriye hassasiyetinden hangisinde oluştuğu tüm modellerde ayrıştırılmadı. Aynı ağırlıkla gözlenen noktaların doğrudan düzeltilmesi daha iyi olduğuna göre yalnız difüzyon eğitim alanına dayanan açıklama yetersiz.

## 6. Hakem değerlendirmesi

[Inference] **Mevcut sürüm, farklı veri kümelerinde güvenilir iyileşme iddiasıyla gönderime hazır değil.** ModelNet40-C’de zaman ve doğruluk dengesinin değeri olabilir. Bunun sınırları açık yazılmalı. Aşağıdaki üç itiraz artık daha kesin yanıtlanabiliyor.

1. **“Kaynak başlangıcınız düşük. Başarınız zayıf modelden mi geliyor?”** [Yeni deney](gsd_scan_20261219.md) bu kaygıyı destekliyor. DGCNN ve CurveNet’te aynı geometri ve yazar koduyla, yerel ağırlıklarda kaynağa göre sırasıyla +5,07 ve +1,56, yazar ağırlıklarında −3,13 ve −2,04 puan. PointNeXt’in yazar yapılandırmasında −6,66 puan. Başlangıç düzeyi tek açıklama olamaz. Yazar CurveNet kaynak satırı 13/15 türde makaleyle aynı. O halde uyarlamanın zararını doğrudan açıklamak gerekiyor.
2. **“CloudFixer referansı adil mi?”** [GSDTTA’nın ekinde](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Wei_3D_Test-time_Adaptation_ICCV_2025_supplemental.pdf#page=2) K=3 ve model güncellemesi var. Yerel CF30 tek çıktı ve donmuş sınıflandırıcı kullanıyor. Bu yüzden makale değerlerini dış referans tut. Üç ağırlıkta da yerel CF30 ile D’nin aynı sınıflandırıcıda farklı yönlere gitmesi, yöntem kaynaklı bir soruna işaret ediyor. Ancak eski geometriler ayrı donanım ve gürültü düzenlerinde üretildi. Eşlenmiş üretim ve çoklu tohum olmadan aradaki her puanı tek bileşene yükleme.
3. **“Testi eğitimde kullandınız mı?”** [Bu ölçümde](../scripts/scan_gsd_readouts.py) sınıflandırma ve denetim ayrı. Puanlama dondurulmuş ağırlıklarla, gradyans kapalı yapılıyor. Kayıtlı durumlar başlangıç ve bitişte denetleniyor. Bu, bütün projenin geçmişi hakkında eksiksiz bir eğitim denetimi sağlamaz. Tekrar tekrar ModelNet40-C’ye bakarak yöntem ve eşik seçmek bağımsız test niteliğini zedeler. Benzer biçimde bu incelemede kullanılan ScanObjectNN-C ve ScanNet artık geliştirme geçmişine dahil. Aynı örneklerde tohum değiştirmek bağımsız doğrulama sağlamaz.

[Plan] Her veri kümesinin yönteme etkisini beyan et. Özellikle başarılı bozulmaları, modelleri ve tohumları seçip geri kalanları dışarıda bırakma. D ve CF30 için aynı örnek, kaynak ağırlıkları, okuma yolu ve ölçüm bütçesiyle üretimi kontrol et. Geliştirmeyi nesne bazında ayrılmış bir bölmeye taşı. Ön işleme, difüzyon parametreleri, PCA, oylama ve sonuç ölçütlerini orada sabitle. Sonrasında [eksik dört PointDA-10 yönü ve P1–P5 sırası](plans/submission_20261218.md) uygulanır. ModelNet ve ShapeNet adı geçen her hedef otomatik olarak bağımsız olmaz. Önselin ve sınıflandırıcının eğitim kayıtlarıyla kimlik çakışmalarını ayrıca denetle.
