# Yöntem farklı veri kümelerinde ne zaman işe yarıyor?

**ScanObjectNN-C için ayrıntılar** · [Beş sınıflandırıcı ve hata analizi](scan_mechanisms_20261219.md) · [Son örnekleme](scan_fps_20261219.md) · [Yeni açıklanan GSDTTA ağırlıkları](gsd_scan_20261219.md) · [Başlangıç gürültüsü ve SCD](scan_steps_20261219.md)

19 Aralık 2026 · [Güncel deney sırası](plans/submission_20261218.md) · [Önceki 12 test](submission_review_20261218.md) · Taban `origin/thesis-integration@4282520`

[User report/Decision] Öncelik, ScanObjectNN-C ve PointDA-10’da düşük sonuçları açıklamak ve genellemeyi sınamak. **P1, yöntemin ve değerlendirme protokolünün son hali belirlendikten sonra çalışacak.** Önce ScanObjectNN-C’de düşük doğruluğun nedeni araştırılacak. Kullanıcı dört eksik PointDA-10 yönünü son sürüme sakladı.

[Inference] ModelNet40-C üzerinde gelişime katkı veren sonuçları koruyoruz. Test nesneleri yöntem seçiminde kullanıldı. Başka tohumlar gürültüye duyarlılığı ölçebilir, bu kullanımı geri alamaz. Şu anki sonuçlar iki gerçek tarama görevinde tutarlı bir iyileşme göstermiyor. Birincil soru, aynı donmuş sınıflandırıcının aynı örneklerde uyarlama ile iyileşip iyileşmediği. CloudFixer ile sıralama ve süre ayrı sorular.

## PointDA-10 · Tablo 5 ve altı yönün ortalaması

[Paper] [CloudFixer, ECCV 2024, Tablo 5, s. 11](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=11) DGCNN ile ortak 10 sınıfın altı yönünü değerlendiriyor. Sütun sırası ve ilk 12 satırın sayıları bu tablodan. M = ModelNet, S = ShapeNet ve N = ScanNet (makaledeki S*). Hücreler yüzde. Avg. her yöne 1/6 ağırlık veriyor. Hedef nesne sayıları bu ağırlığı değiştirmez. PL, TENT, SHOT, SAR ve DUA çevrimiçi. CloudFixer-O da çevrimiçi model güncelliyor ve B64 kullanıyor. Tek oylu CloudFixer ve yerel yöntemler B1. Bu nedenle iki ayrı karşılaştırmayı koruyoruz.

| Yöntem | M → S | M → N | S → M | S → N | N → M | N → S | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uyarlamasız | 81,38 | 52,23 | 77,10 | 44,83 | 62,03 | 64,69 | 63,71 |
| PL | 75,52 | 50,99 | 66,82 | 50,42 | 58,88 | 61,12 | 60,63 |
| TENT | 76,77 | 52,63 | 65,07 | 49,46 | 57,59 | 59,31 | 60,14 |
| SHOT | 14,53 | 14,53 | 67,17 | 47,77 | 44,63 | 19,62 | 34,71 |
| SAR | 74,12 | 49,75 | 66,36 | 50,03 | 54,32 | 58,83 | 58,90 |
| DUA | 74,80 | 50,25 | 67,29 | 49,24 | 59,93 | 60,03 | 60,26 |
| LAME | 82,26 | 53,93 | 80,84 | 44,83 | 20,68 | 43,42 | 54,33 |
| MEMO | 75,84 | 47,26 | 73,25 | 50,99 | 47,90 | 60,27 | 59,25 |
| DDA | 82,46 | 51,89 | 80,72 | 44,77 | 65,42 | 66,85 | 65,35 |
| CloudFixer | 83,46 | 53,12 | 77,80 | 43,30 | 63,97 | 67,85 | 64,92 |
| CloudFixer, 3 oy | 83,51 | 53,47 | 77,92 | 43,64 | 64,48 | 68,37 | 65,23 |
| CloudFixer-O | 80,42 | 53,08 | 75,00 | 51,55 | 66,00 | 69,02 | 65,85 |
| Yerel kaynak | — | 52,97 | — | 44,88 | — | — | — |
| Yerel CF30 | — | 52,23 | — | 42,85 | — | — | — |
| **Bizim XYZ t50 + PM** | — | **50,14** | — | **44,43** | — | — | **—** |

[Run/Inference] Boş hücreler ölçülmedi. Yerel tam ortalama ve CloudFixer-O’ya göre tam fark şu anda hesaplanamaz. **Yalnız iki ortak ScanNet yönü** için bizim ortalamamız (887 + 786) / (2 × 1.769) = %47,29. CloudFixer-O’nun karşılıkları %53,08 ve %51,55, ortalaması %52,315. İki yön farkı **−5,03 puan**. Tek tek −2,94 ve −7,12 puan. Aynı iki yönde yayın plain CF %48,21, yerel CF30 %47,54, yerel kaynak %48,93. Farklı eğitim erişimi ve batch boyutundan dolayı bu karşılaştırmadan yöntem etkisi çıkarma.

[Inference] İki yerel sonuç aynı kalırsa basılı %65,85’e ulaşmak için diğer dört yönün ortalaması yaklaşık (6 × 65,85 − 100 × 1.673 / 1.769) / 4 = **%75,13** olmalı. CloudFixer-O’nun bu dört yönü %72,61. Bu eşik bir duyarlılık hesabı, performans tahmini değil. Makalede basılı hücrelerden %65,845 elde edilir. Son yüzde basamağı yuvarlamaya bağlıdır.

[User report/Decision] Dört yön nihai sürüme saklandı. Son sürümde ağırlıklar, yöntem veya protokol değişirse iki eski hücreyi de yenile. Altı yönü aynı sürümde ve aynı tohum planıyla tamamlayıp her tohumda altı doğruluğun aritmetik ortalamasını, ardından tohum ortalaması ve standart sapmasını ver. Yazar okuyucusuna sadık sürüm ile etiketsiz ShapeNet sürümü için ayrı tablolar kullan. Yayın değerini eksik yerel hücreye koyma.

### İki ScanNet yönünde yeniden üretim

[Paper] Ayrıntılı eşleştirme tek oylu CloudFixer ile. [Ek E.2 ve G](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf#page=5) veri alanlarını ve difüzyon için merkezleme ile birim varyansı açıklıyor. Ana makale ve ekte ScanObjectNN-C sonuç tablosu bulamadık.

[Run] B1, tohum 2, her yönde aynı 1.769 ScanNet nesnesi ve ilgili kaynak alanın DGCNN ve XYZ ağırlıkları. D, yüzey onaylı t50 ve son üç okumanın sınıf olasılıklarının ortalaması (PM). CF30 yerel 30 adım. Son iki sütun **yerel uyarlamasız modele göre** hesaplandı. Farklar yüzde puan.

| Kaynak → ScanNet | Makale kaynak / CF | Yerel kaynak / CF30 / D | CF30 − makale CF | CF30 − kaynak | D − kaynak ve %95 aralık |
|---|---|---|---:|---:|---:|
| ModelNet | %52,23 / %53,12 | %52,97 / %52,23 / %50,14 | −0,89 | −0,73 | −2,83 [−4,47, −1,13] |
| ShapeNet | %44,83 / %43,30 | %44,88 / %42,85 / %44,43 | −0,45 | −2,04 | −0,45 [−1,87, +0,90] |

[Run/Inference] Önceki çöküşü büyük ölçüde giriş ölçeği açıklıyor. [Özgün ölçekte](scannet_scanobjectnn_pipeline_20261202.md) CF30 %12,66 / %22,95, D %7,46 / %6,11. Difüzyon girdisi merkezlenip birim standart sapmaya ölçeklendi. DGCNN öncesi bu dönüşüm geri alındı. Kalan CF farkları tek bir tohumdan geliyor. Eşdeğerlik gösterilmiş değil. Makaledeki kaynak da farklı. Örneğin ModelNet yönünde makalede CF’nin kaynağa katkısı +0,89, yerelde −0,73. Yerel CF ile makaledeki kaynak tesadüfen aynı yüzdeyi veriyor. 1.769 karar içinde 939 ve 940 doğru sırasıyla %53,08 ve %53,14’e yuvarlanıyor. Yayımlanmış %53,12’yi bu paydadaki tek bir doğru sayısına çeviremeyiz. Yazarın örnek bazlı çıktıları ve birleştirme ayrıntıları olmadan farkın kalan nedenini bilmiyoruz.

[Run] [İki arşivden yeniden üretilen eşli sayımlar](evidence/pointda_plain_cf_20261202/paired.csv) ve [sınıf dökümü](evidence/pointda_plain_cf_20261202/per_class.csv). Kaynak kararları iki koşu arasında iki yönde de 1.769/1.769 eşleşti. D ile CF’nin gürültü çekim sırası farklıydı.

| Kaynak | D düzeltti / bozdu | CF30 düzeltti / bozdu | D − CF30 | Sınıf başına ortalama duyarlılık, D / CF30 |
|---|---:|---:|---:|---:|
| ModelNet | 92 / 142 | 71 / 84 | −37 doğru, −2,09 puan | %44,19 / %45,90 |
| ShapeNet | 78 / 86 | 48 / 84 | +28 doğru, +1,58 puan | %36,53 / %36,86 |

[Inference] ModelNet yönünde D, CF30’dan 21 fazla hata düzeltti ama 58 fazla doğruyu bozdu. Uyarlamasız modele karşı net 50 kaybın 49’u masa sınıfındaki net farktan geliyor. ShapeNet yönünde D’nin CF30’a göre 28 net ek doğrusunun 23’ü sandalyede. 1.769 nesnenin 801’i sandalye. Sınıflara eşit ağırlık verilince bu ikinci avantaj kayboluyor. Bunlar sonradan yapılan tanılar. Etikete veya sınıfa göre yöntem seçimi yapılmamalı.

## ScanObjectNN-C ve temiz ScanObjectNN

[Run] BFTT3D `main_split`, 15 sınıf, 581 nesne × 15 bozulma × beş sınıflandırıcı, şiddet 5, tohum 0. [Önceki beş model](scan_t50_five_20261201.md) ile [giriş çerçevesi denetimini](scan_cloudfixer_accuracy_protocols_20261202.md) birlikte kullandık. 43.575 karar aynı 581 nesneye ait. CF30 geometrisi L4 B4, D geometrisi A100 B1. Kimlikler, etiketler ve her sınıflandırıcının ağırlıkları eşleşiyor. Rastgele sayı sırası, cihaz ve gruplama farklı. Eski arşivlerden alınan sonuçlar doğrudan süre kıyasına veya tek değişkenli nedensellik iddiasına uygun değil.

[Run] [Yeni eşli sayım ve nesne aralıkları](evidence/transfer_validity_20261219/scan_transitions.csv). Burada kaynak, uyarlamasız sınıflandırıcıya uyarlama çıktılarıyla aynı çerçevede verilen girdidir (`source_cf_frame`). Ham girdide kaynak %45,08, bu çerçevede %45,68. İki tanımı ayrı raporla.

| Model | Çerçeveli kaynak | D | CF30 | D − kaynak, puan | D − CF30, puan |
|---|---:|---:|---:|---:|---:|
| Point2Vec | %57,35 | %46,06 | %56,67 | −11,29 | −10,61 |
| Point-MAE | %33,46 | %31,62 | %40,39 | −1,84 | −8,77 |
| DGCNN | %34,72 | %38,84 | %41,26 | +4,12 | −2,42 |
| CurveNet | %52,08 | %53,22 | %58,85 | +1,14 | −5,63 |
| PointNeXt | %50,80 | %44,57 | %53,31 | −6,23 | −8,74 |
| Ortalama | %45,68 | %42,86 | %50,10 | −2,82 | −7,24 |

[Run] 19.906 kaynak doğrusu üzerinden D 4.963 doğruyu bozup 3.734 hatayı düzeltti. CF30 3.189 doğruyu bozup 5.113 hatayı düzeltti. Yöntemler arasındaki 3.153 net farkın **1.774’ü koruma, 1.379’u düzeltme** farkı. D − kaynak −2,82 [−3,76, −1,87], CF30 − kaynak +4,42 [3,47, 5,38] puan. 10.000 eşli nesne çekiminde bozulmalar ve modeller birlikte tutuldu. Bunlar tek tohuma koşullu nominal %95 aralıklar. [Ham kaynakla önceki ayrım](evidence/scan_pipeline_audit_20261202/source_transitions.json) 1.549 ve 1.604 veriyor. Referans kararı değişince alt gruplar değişiyor, toplam fark aynı kalıyor.

[Run/Inference] DGCNN’de CF30’a göre 211 net kaybın 194’ü daha çok doğru bozmaktan geliyor. Point2Vec’te 925 kaybın 580’i bu bileşenden. Bu iki modelden biri kaynağı geçerken öbürü geriliyor. İkisini de izlemek, yalnızca tek bir iyi mimariyi seçmekten doğacak yanlılığı sınırlar. Beş sınıflandırıcı ortalamasında D, çerçeveli kaynağı Gaussian’da +12,74 puan geçiyor, Rotation’da −7,23, Background’da −5,37 ve Distortion’da −10,33 puan geride kalıyor. Dönüş aralığına ek olarak diğer bozulmalardaki kaybı da incelemek gerekiyor.

[Run/Open] **Temiz ScanObjectNN ayrı kontrol.** [Eski temiz satırlarda](evidence/cloudfixer_scan_20261128/per_corruption_and_clean.csv) beş sınıflandırıcı toplamında ham kaynak 2.310/2.905, çerçeveli kaynak 2.064/2.905, CF30 1.929/2.905. 581 nesnenin temiz D sonucunu bozuk test tablosundan çıkaramayız. [64 nesnelik eşli Point-MAE paneli](submit_controls_20261217.md#scan-p3-sonuçları-ve-yorumu) ayrıdır. Bozulmalarda kaynak %38,02, LION t50 %38,72, XYZ t50 %35,38, eski LION %39,93, CF30 %43,92. LION t50’nin XYZ’ye göre 96 ek doğrusunun 86’sı doğru tahminleri korumaktan geliyor. Temiz 192 kararda kaynak 114, LION t50 111 doğru. Mimari ve iç örnekleme de değiştiği için farkı yalnızca difüzyon ağırlıklarına bağlayamayız. [Eski ve yeni LION](lion_scan_surface_pm_20261202.md) birlikte tutulmalı. Yeni P5, temiz ve bozuk veride zarar ile kurtarılan hataları ayrı ölçmeli.

## 19 Aralık · ScanObjectNN-C üzerinde ilk tanı

[Plan] 17 Aralık’taki eşli B1 Point-MAE arşivinde, 64 nesne ve üç tohum için, uyarlamasız temiz karar ile aynı nesnenin bozuk girdideki kararını eşleştir. Bozulunca kaybedilen doğrulardan her yöntemin kaçını geri kazandığını ve bozukken hâlâ doğru sınıflananlardan kaçını kaybettiğini ölç. Temiz halde de yanlış olanları ayrıca say. Etiketleri yalnız puanlamaya aç.

[Plan] Aynı arşivin skorlarla eşlenmiş geometrilerinde CF30 ve XYZ’nin son adımını, sınıflandırıcı öncesi merkezleme ve en büyük yarıçapa bölme sonrasında temiz girişle karşılaştır. Her nesne için iki yöndeki ortalama karesel en yakın komşu uzaklıklarının ortalamasını (Chamfer) kullan. FPS öncesi ölç, ayrıca hizalama yapma. XYZ temizden daha uzağa gidiyor ve daha az doğruyu koruyorsa ilk kontrol gürültünün gücü ve başlangıç zamanı. Uzaklık düştüğü halde doğruluk artmıyorsa örnekleme ve sınıflandırıcıya giren yapıyı önce incele. Aynı nesnenin 15 türü ve 3 tohumu birlikte tutularak 10.000 bootstrap çekimi yap. LION için aynı kayıtta bulutlar bulunmadığından yalnız kararları karşılaştır. Bunlar görülmüş veride tanı amaçlı ölçümlerdir.

[Run] [Eşli kararlar ve Chamfer](evidence/transfer_validity_20261219/scan_matched.csv). Temiz 64 nesnede Point-MAE kaynağı 38 doğru. Bu nesnelerin 15 bozulma ve 3 tohumdaki 1.710 kararının 1.023’ü bozulmada da doğru kaldı, 687’si yanlışa döndü. Temizdeki 26 yanlışın ise 72 bozuk kararı doğruya döndü, 1.098’i yanlış kaldı. Tohum başına kaynak aynıdır. Bu 2.880 sonuç bağımsız nesneler değildir.

| Uyarlama | 687 kaybı kurtardı | 1.023 korunmuş doğruyu kaybetti | Temizde ve bozukta yanlış 1.098’i düzeltti | Yalnız bozukta doğru 72’yi kaybetti | Net doğru değişimi |
|---|---:|---:|---:|---:|---:|
| CF30 | 208 | 92 | 85 | 31 | +170 |
| XYZ t50 + PM | 79 | 158 | 43 | 40 | −76 |
| LION t50 + PM | 93 | 86 | 39 | 26 | +20 |
| Eski LION | 127 | 88 | 41 | 25 | +55 |

[Inference] LION t50 bozuk kaynakta 11 daha az doğru bozuyor, fakat CF30’dan 161 daha az hata düzeltiyor. 150 net farkın 115’i, temizden bozuğa kaybedilenleri geri almada. XYZ ile CF30 farkı 246. XYZ, CF30’a göre 75 fazla doğru bozuyor ve 171 daha az hata düzeltiyor. Beş modelin eski sonuçlarını bu yeni eşli panelle birleştirme. Panelde 64 nesne, tek Point-MAE ve üç tohum var.

[Run] 1.000 × simetrik karesel Chamfer ortalaması bozuk girdide 14,968, CF30’da 15,744 ve XYZ t0’da 14,834. XYZ t0 − CF30 −0,910 [−1,270, −0,513]. Aynı **tek son adımın** doğruluğu 1.026/2.880, CF30 1.265/2.880. Fark 239 doğru. Tüm türlerde aynı ilişki yok. LiDAR ve Occlusion toplam uzaklık farkını büyütüyor. Temiz nesneye yakınlık ile sınıflandırma kalitesi farklı ölçüler. Sonuç [2 Aralık geometrik gözlemiyle](scan_native_frame_replay_20261202.md) tutarlı. [A100’de FPS müdahalesi](scan_fps_20261219.md) bunun örnekleme ile ilişkisini denetliyor.

[Run] Background, Impulse ve Rotation’da toplam 576 kararda CF30 292, XYZ 193 ve LION 214 doğru. Bu üç tür XYZ açığının 99/246’sını, LION açığının 78/150’sini oluşturuyor. Background’da bozulma nedeniyle kaybolan 51 doğruyu XYZ 0, LION 6, CF30 17 kez geri kazandı. Bu seçilim keşif amaçlı. Toplam hesapta bütün türleri tut.

## Dönüş önerisi için gözlem mi t50 mi?

[User report/Code] Kullanıcı F’yi ana yöntem olarak değerlendirmeye açık. F, kaynak eğitim verisine veya temiz hedefe bakmadan **mevcut bozuk gözlemden** PCA çıkarır. D t50’deki temiz kestirimi kullanır. [İki kolda](../scripts/run_publication_tests.py) aynı gözlem normalleriyle yüzey onayı, 5–30° aralığı, aynı t50 uygulama anı ve aynı zincir kullanılır. Bu değişiklik kendi başına denoiser çağrısı tasarruf ettirmez.

[Run] [ModelNet40-C tohum 0](submission_review_20261218.md#12-tam-modelnet40-c-şiddet-5-tohum-0) D − F +0,015 [−0,027, +0,058] puan. Yeni CPU denetiminde [kayıtlı D kararları](evidence/scan_gap_20261202/pose.csv) ile [F’nin girişten hesaplanan kabulü](evidence/transfer_validity_20261219/scan_proposals.csv) 8.715 Scan girdisinde eşleştirildi. 637’si ikisinde de kabul, 39’u yalnız D, 34’ü yalnız F, **8.005’i ikisinde de ret**. İkisi de kabul ettiğinde matrisler farklı olabilir.

[Inference] 8.005 ortak ret içinde beş sınıflandırıcı toplamında CF30 tek başına 4.781, D tek başına 1.842 kez doğru. Bu 2.939 net karar, 3.153 toplam açığın %93,21’i. Rotation’da da 389 net farkın 381’i ortak retlerde. Aynı gürültü, aynı uygulama anı ve aynı diğer bileşenlerle yalnız PCA girdisini değiştirmek bu alt kümede müdahaleyi değiştirmez. Kalan 710 girdide D’nin yaptığı **1.675 hatanın tümü düzelip hiçbir yeni hata oluşmasa** beş modelde en çok +3,84 puan kazanılır. Tarihsel fark 7,24 puan. Bu bir üst sınır, F’nin ölçülmüş doğruluğu değil. F’yi eşli bağımsız doğrulamada doğruluk, temiz zarar, kabul ve maliyet açısından değerlendir. Önceden kaydedilen kayıp toleransı geçilirse daha yalın öneri kaynağı olarak F seçilebilir. D şimdilik referans.

## ShapeNet’i hedef olarak kullanmak

[Run/Open, 26 Aralık 2026] [PointDA-10 hedef dosyalarının denetimi](shapenet_integration_20261226.md#3-cloudfixer-için-pointda-10). İstenen veri incelemesinde ShapeNet test girdileri, sınıf sayıları ve okuyucunun etiket kullanan dalı görüldü. Dokuz sınıfın 2.462 test dosyasının kimlikleri SHREC16 doğrulama bölümünde, 30 plant dosyası kısmen eşleşti. Dört korunan yönde doğruluk ölçülmedi. Ana dönüşümün etiketten bağımsızlığı ve önceden sabitlenmesi gereği sürüyor.

[Paper/Code/Open] Bugünkü ShapeNet → ScanNet sonucu ShapeNet’te test başarısını ölçmüyor. [Tablo 5’te](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=11) ModelNet → ShapeNet için kaynak / CF %81,38 / %83,46, ScanNet → ShapeNet için %64,69 / %67,85. İkisi de yayımlanmış referans. Bu iki yönde yerel D sonucu saptamadık. İlk aşamada [kimlikleri kayıtlı](evidence/pointda10_scannet_t50_20261201/official_assets.json) 10 sınıflı PointDA ModelNet DGCNN ve aynı kaynakta eğitilmiş XYZ önseliyle ModelNet → ShapeNet daha kolay denetlenebilir. ModelNet40 ağırlığı bu kontrolün yerine geçmez. ScanNet → ShapeNet için ayrıca ScanNet kaynaklı iki ağırlığın kimliğini doğrula.

[Code] CloudFixer `f043e244` sürümündeki [PointDA10 okuyucusu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L511-L557) ShapeNet’te `plant` dışındaki sınıflara `rotate_pc` uyguluyor. Bu dal gerçek sınıf etiketini okuyor. Aynı kodda ScanNet koşulu her sınıf için aynı. [Kaynak kodun bu sürümü](https://raw.githubusercontent.com/shimazing/CloudFixer/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py) Tablo 5’in çalıştırıldığı komutu tek başına kanıtlamaz.

- **Birincil, etiketsiz değerlendirme** için veri alanına özgü tek dönüşümü seçip önceden kaydet. Öneri, aynı `rotate_pc` işlemini istisnasız uygulamak. Etiketleri ayrı değerlendirmeye bırak. Etiketler karıştırıldığında hazırlanan XYZ, örnekleme, maskeler ve kararlar değişmemeli. Ana sonuçları görmeden bu denetimi sentetik örneklerde yap.
- **Yazar okuyucusuyla karşılaştırma** için sınıf bilgisini kullanan tarihsel davranışı yalnızca ayrı bir tanı satırı olarak çalıştır. Sınıflandırıcı, örnekler ve tohumlar ortak olsun. Ana protokolü yayımlanmış yüzdelere göre değiştirme.
- **Bağımsızlık** için tasarım sırasında ShapeNet test etiketlerini, tahminlerini ve özetlerini kapalı tut. Eğitim ve önceki kullanım kökenini denetle. ShapeNet’te ön eğitimli LION’u ayrı belirt. Bu CAD kontrolü gerçek tarama aktarımına ek kanıt sağlar. [ScanObjectNN-C ve PointDA taramalarında olası sahne örtüşmesi](scannet_scanobjectnn_pipeline_20261202.md#hangi-girdiler-ortak) nedeniyle bu iki testi bütünüyle bağımsız gerçek veri tekrarları gibi sunma.

## Sonuçları yeniden üretme

[Code/Run] 19 Aralık’ta CPU ile dört tarihsel ZIP okundu. Yeni model çıkarımı veya Colab çalışması yapılmadı. Dosya yolları ilgili çalışma ağacına göre göreli. Arşivler Git dışında tutuluyor.

| Değişken | Arşiv |
|---|---|
| `SCAN_CF` | `result/scanobjectnn_c/cloudfixer_plain/20261128-153613_cloudfixer-scan-five-s5-seed0.zip` |
| `SCAN_D` | `result/scanobjectnn_c/pose_pca_surface_t50/20261201_scan_t50_five_seed0.zip` |
| `POINTDA_CF` | `result/pointda10_scannet/plain_cloudfixer/pointda-plain-cf-20261202-seed2/pointda-plain-cf-20261202-seed2.zip` |
| `POINTDA_D` | `result/pointda10_scannet/paired_diffusion_scale/pointda-scale-20261202-seed2/pointda-scale-20261202-seed2.zip` |

[Code] Proje kökünde değişkenlere tam ZIP yollarını ver. [PointDA CF makbuzu](evidence/pointda_plain_cf_20261202/receipt.json) ve [D makbuzu](evidence/pointda_native_scale_20261202/receipt.json) ile dosya özetlerini kontrol et. Aşağıdaki komutlar geçici dizine yazar.

```bash
set -eo pipefail
out=$(mktemp -d)
ev=knowledge/evidence
uv run --no-project --with numpy==2.4.6 python "$ev/pointda_plain_cf_20261202/report.py" \
  "$POINTDA_CF" "$POINTDA_D" --cf-sha256 d8d9dffa40e3372d1d1b9a6661924311ff1288e261f9d637fd0d44621ebcbd16 --output "$out"
uv run --no-project --with numpy==2.4.6 python "$ev/scan_axis_20261204/recount.py" readout \
  --plain "$SCAN_CF" --t50 "$SCAN_D" --out "$out"
uv run --no-project --with numpy==2.4.6 python "$ev/transfer_validity_20261219/scan_transitions.py" \
  "$SCAN_CF" "$SCAN_D" | cmp - "$ev/transfer_validity_20261219/scan_transitions.csv"
```

[Run] [PointDA sayımı](evidence/pointda_plain_cf_20261202/report.py) ile beş çıktı (`summary.csv`, `per_corruption.csv`, `paired.csv`, `per_class.csv`, `audit.json`), [Scan sayımı](evidence/scan_axis_20261204/recount.py) ile iki çıktı (`readout_cells.csv`, `readout_summary.json`) satır sonları eşitlenince kayıtlarla aynı. NumPy 1.26.4’te bazı PointDA aralık uçları değiştiği için aynı sayımda 2.4.6 kullanıldı. [Yeni hesap](evidence/transfer_validity_20261219/scan_transitions.py) önce iki Scan ZIP özetini, etiketleri, blok kimliklerini ve 75 hücreyi denetler. Ardından her nesneye ait bütün kararları birlikte yeniden örnekler (tohum 20261219). Çıktı 42 satır, her satırda kaynak doğruları + düzeltilen hatalar − bozulan doğrular = son doğrular.

[Code] Scan karar ayrımı için `MATCHED` değişkeni `result/scanobjectnn_c/submit_controls_20261217/20261217T180430Z_scan_matched.zip` ve yanındaki `.sha256` ile aynı dizinde olmalı. `INPUTS` dosyası `result/preparation/cloudfixer_scan_five_20261128/inputs.zip`, SHA-256 `35509cfa7fa3750830991db5fca85a6eb9dc7b6d20073e5e87218bc9e43d81a4`. `OFFICIAL`, CloudFixer `f043e24414fcf4165fdc892abff21215c9989141` klonudur. [Karar ve geometri](evidence/transfer_validity_20261219/scan_matched.py) ile [PCA karşılaştırması](evidence/transfer_validity_20261219/scan_proposals.py) eski kanıt okuyucularını kullanır. Python 3.11, NumPy 2.4.6, SciPy 1.17.1 ve Torch 2.15.0 ile doğrulandı. PCA tablosunda `n` geometri sayısıdır. `all` ve bozulma satırlarında hata sayıları beş sınıflandırıcının toplamıdır.

```bash
ev=knowledge/evidence/transfer_validity_20261219
python "$ev/scan_matched.py" "$INPUTS" "$MATCHED" | cmp - "$ev/scan_matched.csv"
python "$ev/scan_proposals.py" "$INPUTS" "$OFFICIAL" "$SCAN_CF" "$SCAN_D" | cmp - "$ev/scan_proposals.csv"
```
