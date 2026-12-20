# Aynı taramanın XYZ ve LION ile okunması

[User report/Plan, 19 Aralık 2026 23.00 UTC] Kullanıcı aynı A100'de takip deneylerinin de sürmesini istedi. [Planın 3. adımı](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı) için önce [önceki sahne denetimini](scan_development_20261219.md) doğrula. Sadece çakışma taraması için OBJ_BG eğitim ve test dosyalarının kimliklerini, farklı satır sırasına duyarsız tam nokta kümelerini ve normalleştirilmiş kovaryans özdeğerlerini denetle. Eğitim panellerinin aynı sınıf dengesi ve satırları taşıdığını doğrula. Sahne anahtarı olmayan H5 dosyaları ile ham listeleri sıra üzerinden birleştirme. Test satırları üzerinde model çağırma. Ayrı bir fiziksel eşleme deneyinin ön kaydı, süresi ve maliyet sınırı çalıştırılmadan önce kaydedilecek.

[Run, 23.00 UTC] [Yerel kimlik kontrolü](evidence/scan_priors_20261220/overlap.py) ve [çıktı](evidence/scan_priors_20261220/overlap.json). Önceki scan-development-20261219 ağacının result/preparation/scan_development_20261219/sources/ dizininde yayımlanmış dört kaynak listesi ve iki H5 özeti doğrulandı. Sıralı tam XYZ baytlarına göre 2.309 ve 581 farklı bulut, ortak bulut yok. En düşük normalleştirilmiş kovaryans spektrumu uzaklığı 0,00010416. 60 ve 120 eğitim satırı arasında ortak satır yok, her sınıftan 4 ve 8 örnek. Ham listelerde 2.315 ve 587 ayrı dosya, ortak 230 sahne. İki H5'te de yalnız data, label ve mask var. Nokta sayısı veya açı değişmiş kopyaları ve aynı sahneden çekilmiş farklı nesneleri bu taramayla dışlayamayız. Ham listelerdeki 306 sahnelik 1.083 eğitim adayı H5 satırlarıyla güvenilir şekilde eşleştirilemedi. Sınıflandırıcıların aynı eğitim nesnelerini görmüş olması olası. Bu deney geliştirme bulgusu olarak kalacak.

## 23.02 UTC · Kayıtlı önsel karşılaştırması

[User report/Plan] Kullanıcının kesintisiz devam talebi kapsamında [önceki faz](scan_adapt_20261220.md) doğrulandıktan sonra aynı tta-scan-adapt-a100-20261219-r1, gpu-a100-s-usc1b0-2n0bcl189f5p, boot 6a32a600-3068-4ca9-a586-60a618a742aa. Araştırma dalı research/scan-pca-20261219. 20261219T230200Z_scan_priors. Aynı ortamda ikinci faz için hazırlık, ölçüm ve arşiv dahil 30–70 dk, yaklaşık 4,8–11,2 CU. Önceki aşamanın 01.20 UTC ve 25 CU sınırı yalnız o aşamaya ait. İkinci aşama başlangıçtan en fazla 90 dk veya 14,4 CU. İki faz toplamı 20 Aralık 02.45 UTC, 38 CU (başlangıç 460,53) veya tarife >10 CU/saat sınırında dur. Başlamadan kalan bütçeyi ve tahsisi doğrula. Donanım, boot, ortam, veri, SHA, model durumu, referans, ortak gözlem, zamanlama veya sonluluk hatasında dur. %20 boş bellek şartı. CLI kesilirse önce envanter, boot, süreç ve Drive özetleri. Aynı çalışanı tekrar açma. Yalnız eksikleri tamamla ve başarısız girişimleri ayrıca koru. GPU kapatma izni verilmedi.

[Plan] Test edilecek soru, ilk difüzyon gürültüsünü sıfırladığımızda LION'un yerel gizil uzay yolunun XYZ'ye göre gürültü dışı taramalarda doğru kaybını azaltıp azaltmadığı. Aynı anda yeni yerel ağırlığı kullanma. [Tarihsel 64 nesnelik kontrol](submit_controls_20261217.md) farklı başlık ve başlangıç kullanmıştı. Burada 60 ve ayrı 120 OBJ_BG eğitim satırı, hazırlığı önceden yapılmış şiddet 5 ve özgün koşullar. 56 blok. 1.680 nesne ve koşul çifti. Önceki 3 ayrı eğitim ZIP'i ve c5a3fe82 makbuzu. Eğitilmiş durumlar sabit. Mevcut üç sınıflandırıcı ve XYZ, ayrıca cfgs/submit_scan.json içindeki ilk iki durum özeti ile LION. cfgs/lion_scan_surface_assets.json içindeki 807f6732 ağırlığı ve 9d4a826f yapılandırması, use_ema=False. Etiketler yalnız eşlik ve son sayım için. Önceki 581 nesnede ölçüm yok.

[Plan] B1 geometri ve önceki 32/28 ile 32/24 okuma grupları, tek süreç. En ağır 2.048 noktalı girdide bellek ve süre kontrolü. Her yöntem aynı fiziksel gözlemden başlar. XYZ aynı anahtarla tek sıfır çekimi. Kaynak ve üç geç XYZ skorunun doğal biçimini c5a3fe82 ile eşleştir. LION önceki resmi giriş dönüşümü, gerektiğinde 2.048'e 3 komşulu ara değerleme, aynı kodlanmış durumdan hem VAE giriş çıkış kontrolü hem ek gürültüsü sıfır yerel DDIM. VAE örneklemeli olduğundan üç anahtar, k + 100003 × (0,1,2). Küresel ve yerel gizil örnek ortak. Her anahtarda ayrıca yalnız ara değerleme ve geri çevirme kontrolü. XYZ ve LION N8, %95, τ 0,1. LION'un 1.000 adımlı tablosunda önceden kayıtlı en yakın σ/α ile eşle. t50 yüzey ve 5–30° sabit. t20/10/0 olasılık ortalaması ve son karar ayrı.

[Plan] LION çıktısını tarama eksenlerine geri döndür. Ortak okuma için her bulutu merkezle, en büyük yarıçapa böl, aynı PointNet++ FPS ile gözlemdeki N noktaya örnekle, aynı merkez ve yarıçap kuralını tekrar uygula. Kaynağı ve XYZ'yi de aynı FPS'ten geçir. FPS'nin sıralama ve tekrarlama etkisini ayrı göster. İç hazırlama ve öğrenilmiş modeller farklı kaldığından yorum iki uçtan uca yol arasındadır.

[Plan] Birincil ölçü CurveNet 60 satırda diğer 11 türde LION geç ortalama eksi XYZ geç ortalama, üç VAE çekiminin doğruluğunu eşit ağırlıkla ortala. Bir nesnenin türleri ve tüm çekimleri birlikte, 10.000 çekim, tohum 20261220. %95 alt sınır pozitifse ve daha az kaynak doğrusu kaybediyorsa koruma lehine destek. Ek gürültü giderme iddiası için aynı çekimde LION ile yalnız VAE'yi ayır. Temiz, Rotation, Background, dört gürültü, diğer 14, tüm 15, ayrı 120 ve diğer iki başlığı raporla. 120 panelde 5 bozulma var. Tohumları yeni nesne sayma. Tür veya model bazında yöntem seçme. Tek oturumun sonuçlarından genel önsel üstünlüğü çıkarma.

[Plan] Yeni Drive MyDrive/thesis/result/scan_priors_20261220/ ve yerel result/scanobjectnn_c/scan_priors_20261220/. Her blokta kimlikler, girdi özeti, zaman, tepe, skorlar ve dönüş denetimleri. Önceki deneyle aynı kod, ortam ve arşiv kontrolleri. Yedi standart çıktı, çalıştırılan kaynak ve durum özetlerini sakla. Drive ve indirilen ZIP SHA-256 kontrolü, ham veriden çevrimdışı yeniden sayım.

[Code/Plan, 23.06 UTC] [Çalışan modül](evidence/scan_priors_20261220/priors.py) ve [ortak deney kodu](evidence/scan_adapt_20261220/experiment.py). Çalışacak kaynak 4097ec7710e83386bd2cf887620a3e9a2b7d8416. Paket 5ad9f3a30c739643a4494b795b9d7340c73fbb21954fca2c87ecf0ab04332774. Başlatıcı 8f7152bb4f6b8b0b2e9f6ce69e992296749fb6803e81bca0323b9005090a7aad. Giriş cf16acdccbf20b03175b09c08e24551a042fea7a451155b8fae105008ea5d60e. Aynı A100'e aktarıldı. Yerel kontrolde LION model dosyaları ve yardımcı işlevlerin kaynakları önceki eşli arşivle karşılaştırıldı. İlk paket A ayrı sabitlenmiş olduğundan LION için günlük alanları eklenen ortak deney kodu o paketi değiştirmedi. A arşiv kontrolünden sonra result/preparation/scan_adapt_20261220 içinde colab exec -s tta-scan-adapt-a100-20261219-r1 -f exec_priors.py --timeout 3600. Veri veya kimlik uyuşmazlığı olursa sonuç sayma.

[Run/Plan, 23.56 UTC] İlk fazın 56 bloğu, yerel ve Drive arşivi c549e8dc, beş tablosu ve ayrı SciPy sayımı geçti. Aynı A100 ve boot, iki çekirdek boş, 450,13 CU. Yukarıdaki komut ve 5ad9f3a3 ile ikinci faz. Uzak zaman sınırı başlangıçtan 5.400 sn ve genel 02.45 UTC sınırının erkencisi. İki fazın CU sınırı korunuyor. Üç başlık, interpolasyon ve yalnız kodlayıcı denetimi dahil.

[Run/Code, 20 Aralık 00.04 UTC] Başlangıç 19 Aralık 23.57 UTC, PID 91753/91765/37041/37426. 41.749.512.192/42.405.855.232 bayt boş/toplam, en ağır ısınma sonrası 31.974.686.720 bayt boş. Tepe 5.218,48 MiB. Rotation ilk 32/24 sırasıyla 79,52 ve 60,51 sn. Upsampling 32 için 93,15 sn. Yaklaşık 65–70 dakika daha bekleniyor. CLI 0.8.1 exec zaman aşımı son iletiden itibaren. Uzak süreç süre sınırı ve genel bütçe aynı. XYZ t80/70/60/50/40/30/20/10/0 için LION 67/58/49/40/31/22/13/5/0. σ/α başlangıçta 0,230750 ve 0,231494, dönüşte 0,142537 ve 0,143705, sonda 0,003162 ve 0,010001. Eşleme en yakın yerel adımlarla sınırlı.

[Code] Arşiv başlatıcısının `notes.md` metni ilk deneyin şablonundan kalmış. Başlatıcıyı ölçüm sırasında değiştirme. Bu deneyde `config.json`, çalıştırılan `priors.py`, ham skorların sırası ve aşağıdaki açıklama geçerli. XYZ bir kez, LION ve kontrolleri üç ayrı çekimde. İlk hareket sınırı ve yerel ağırlık yok. Eksik metni orijinal ZIP'e dokunmadan arşive eşlik eden ayrı bir kayıtla düzelt.

## Veri kökeni ve okuma denetimi

[Code/Run] [XYZ ağırlığı](../scripts/run_scan_t50.py#L211) yayımlanan `diffusion_model_transformer_modelnet40.npy`. [LION](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md) ShapeNet all55. [Üç Scan sınıflandırıcısı](gsd_scan_20261219.md) GSDTTA v1.0.0 ağırlıkları, bu deneye ait bir eğitim yapılmadı. Yüklenen model durumlarını [önceki A100 ölçümündeki](evidence/scan_guard_20261220/receipt.json) ilk dört özet ve [LION'un iki özetiyle](../cfgs/submit_scan.json) karşılaştırdık. Durum özetinin eşliği checkpoint'in üretiminde kullanılan tüm örneklerin kimliğini kanıtlamaz. H5 satırları tarama başlıklarının eğitiminde görülmüş olabilir. XYZ ve LION'un eğitim alanı, iç temsil ve girdi dönüşümleri de farklı. Buradan tek başına ModelNet40 kaynak alanı veya mimari etkisi çıkarılamaz.

[Code/Plan, 20 Aralık 00.06 UTC] Girdiler [önceki seçim ve üretim](scan_development_20261219.md) ve [beş ek koşul](scan_corruptions_20261219.md) ile aynı. Sentetik LiDAR yerine koyarak örnekleniyor. FPS ile N çıktı noktası alındığında indekslerin tümü farklı olmayabilir. Önceden kaydedilen FPS kontrolüne ek olarak, 1606 numaralı satırın yüzey uyarısı için Occlusion ve LiDAR'da yalnız bu satırı sayım dışına alarak duyarlılığı hesapla. Bu iki tür tek başına ana sonucu taşıyor mu kontrol et. Tam panel ve başarı koşulları değişmez. Giriş nokta sayısını, seçilen farklı indeks sayısını ve farklı koordinat sayısını birbirine eşitleme.

[Run, 20 Aralık 00.43 UTC] 34 blokta 60 satırın tüm koşulları ve ayrı 120 satırın ilk iki Rotation dilimi tamamlandı. Drive bloklarını indirip özetleri, eski A100 vektörlerini ve yeni veri kimliklerini denetledik. Birincil CurveNet LION eksi XYZ için 660 kararda üç çekimin ortalaması +12 doğru. Kesirli sayımda çok küçük yuvarlama görüldüğünden nesne başına üç çekimin **tam sayı** farklarını da topladık. Aynı 10.000 eşli çekimde toplanan farkın %2,5 ve %97,5 nicelikleri 0 ve 75. 1.980'e bölüp yüzdeye çevrilince [0,00, +3,79] puan. Alt sınır sıfıra eşit. 1.980 yalnız aritmetik payda, bağımsız birim sayısı 60. Eşik ve deney tanımı değişmedi. Tüm arşiv üzerinden tekrar kontrol edilecek.

## İlk 60 eğitim satırı

[Run] Doğru sayıları. İlk iki sütunda aynı kaynağın olağan ve ortak okuma düzenleri yer alıyor. Ortak düzen (`aligned`), merkezleme ve ölçekleme, gözlenen N noktaya FPS ve tekrar merkezleme ve ölçekleme içerir. Diğer dört sütunun hepsinde ortak düzen geçerli. Ara değerleme (`interp`) LION girdisini ve ters dönüşümü ağ kullanmadan uygular. VAE tek kodlama ve çözme yapar. XYZ ve LION t20/10/0 sınıf olasılıklarının ortalamasını kullanır. Kesirler üç çekimdeki doğru sayısının ortalamasıdır. Yeni nesne veya üç çekimin ortak sınıf kararı olarak sayılmadı.

| Başlık | Grup | Karar | Kaynak | Ortak kaynak | Ara değerleme | VAE | XYZ | LION |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CurveNet | Diğer 11 | 660 | 493 | 494 | 500,33 | 503,67 | 481 | 493 |
| DGCNN | Diğer 11 | 660 | 484 | 478 | 494,67 | 489,33 | 474 | 478,67 |
| PointNeXt | Diğer 11 | 660 | 466 | 472 | 466,33 | 466,33 | 447 | 457,67 |
| CurveNet | Dört gürültü | 240 | 143 | 142 | 141,67 | 146,33 | 216 | 199 |
| DGCNN | Dört gürültü | 240 | 168 | 169 | 176 | 175,33 | 203 | 197 |
| PointNeXt | Dört gürültü | 240 | 103 | 99 | 93,67 | 96,67 | 191 | 173,67 |
| CurveNet | Tüm 15 | 900 | 636 | 636 | 642 | 650 | 697 | 692 |
| DGCNN | Tüm 15 | 900 | 652 | 647 | 670,67 | 664,67 | 677 | 675,67 |
| PointNeXt | Tüm 15 | 900 | 569 | 571 | 560 | 563 | 638 | 631,33 |

[Run] Üç başlıkta temiz sonuçlar aynı. Kaynak, ortak kaynak, ara değerleme, VAE ve LION 60/60. XYZ 59/60. CurveNet Rotation'da ortak kaynak 56, VAE 58, XYZ 51, LION 54,67. Background'da sırasıyla 16, 15,33, 21 ve 18,33. Rotation'daki düzelme Background'a taşınmadı.

### Gürültü dışındaki koruma ne kadar güçlü?

[Run] Birincil 11 türde CurveNet ortak kaynak %74,85, XYZ %72,88, LION %74,70. LION eksi XYZ +1,82 [0,00, +3,79] puan. Çekim bazında +1,67, +1,97 ve +1,82. Aynı kaynağa göre XYZ 30 doğru kaybetti, 17 yanlışı düzeltti. LION ortalama 20 doğru kaybetti, 19 yanlışı düzeltti. VAE 8 kayıp ve 17,67 düzeltme verdi. LION'un koruma koşulu sağlandı, pozitif alt sınır koşulu sağlanmadı. Diğer başlıklarda LION eksi XYZ, DGCNN +0,71 [−1,41, +2,88], PointNeXt +1,62 [−0,86, +4,24] puan.

[Run] CurveNet'te 11 türde ara değerleme eksi ortak kaynak +0,96 [−0,30, +2,32], VAE eksi ara değerleme +0,51 [−0,30, +1,31], LION eksi VAE −1,62 [−3,54, +0,05] puan. VAE'nin üzerine eklenen [yerel DDIM yolu](../lion_surface_pm.py#L45) SCD, t50 dönüş ve üç geç çıktının okunmasını da içeriyor. Bu fark tek bir ağ çağrısının etkisini ayırmıyor. Son t0 tek başına XYZ'de 483, LION'da 496 doğru. Üç geç çıkış ile 481 ve 493. Ölçüm sırası ana kararı değiştirmek için kullanılmadı.

[Run] CurveNet'te 15 türde olağan XYZ 692, ortak XYZ 697 doğru. Ortak okuma diğer 11'de XYZ'ye beş doğru ekledi. Bunların üçü LiDAR, biri Occlusion, biri Distortion RBF. Kaynakta aynı 11 türde 493 → 494. LION'u olağan XYZ ile karşılaştırmak, burada aynı düzenle ölçülen 12 doğru farkını 17 gibi gösterirdi. Tüm 15 türde LION eksi ortak XYZ CurveNet −0,56 [−2,52, +1,44], DGCNN −0,15 [−2,19, +1,93], PointNeXt −0,74 [−2,89, +1,44] puan. Üçünde de işaret eksi, aralıklar sıfırı içeriyor.

[Run] Dört gürültü koşulunda LION eksi ortak XYZ CurveNet −7,08 [−12,22, −2,36], DGCNN −2,50 [−7,64, +2,50], PointNeXt −7,22 [−12,08, −2,77]. Bu ana karşılaştırma dışındaki aralıklar betimsel. Çoklu sınama düzeltmesi yok. Dört gürültü ve diğer 11 birlikte sayıldığında CurveNet'te XYZ'nin ortak kaynağa göre +61 doğrusu (+74 − 13) ve LION'un +56 doğrusu (+57 − 1) var. Gürültü grubu toplam farkı taşıyor.

### Ayrı 120 eğitim satırı

[Run, 20 Aralık 00.45 UTC] Rotation'da LION eksi XYZ farkı CurveNet +10,00 [+4,72, +15,83], DGCNN +5,00 [−0,56, +10,83], PointNeXt +8,06 [+2,78, +13,61] puan. CurveNet'te XYZ kaynağın 18 doğrusunu kaybedip dört yanlışı düzeltti. LION yedi kayıp ve beş düzeltme verdi. VAE ortalama 107, LION 106 doğru. Dönüşte daha çok kaynak doğrusunun korunması, kodlama sonrasındaki difüzyonun tek başına kazanç sağladığını göstermiyor.

[Run] Aynı sırada ortak okuma ile doğru sayıları. Buradaki beş tür Rotation ve dört gürültü. Bu arşiv 120 eğitim satırında Background içermiyor. Daha geniş koşul listesi için [tamamlayıcı kayıt](scan_shared_20261220.md).

| Başlık | Grup | Karar | Kaynak | Ortak kaynak | Ara değerleme | VAE | XYZ | LION |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CurveNet | Temiz | 120 | 120 | 120 | 120 | 120 | 119 | 119,33 |
| DGCNN | Temiz | 120 | 120 | 120 | 120 | 119,67 | 119 | 118,67 |
| PointNeXt | Temiz | 120 | 120 | 120 | 120 | 120 | 119 | 119 |
| CurveNet | Rotation | 120 | 108 | 108 | 107,33 | 107 | 94 | 106 |
| DGCNN | Rotation | 120 | 101 | 101 | 103,33 | 103,67 | 97 | 103 |
| PointNeXt | Rotation | 120 | 78 | 81 | 81,67 | 83,67 | 74 | 83,67 |
| CurveNet | Dört gürültü | 480 | 286 | 288 | 286,33 | 289,67 | 432 | 406,67 |
| DGCNN | Dört gürültü | 480 | 346 | 348 | 354 | 355,67 | 427 | 412 |
| PointNeXt | Dört gürültü | 480 | 221 | 209 | 198,33 | 196,67 | 396 | 348,33 |

[Run] Dört gürültüde LION eksi XYZ CurveNet −5,28 [−8,19, −2,50], DGCNN −3,13 [−6,94, +0,69] ve PointNeXt −9,93 [−13,54, −6,46] puan. Beş bozulmada toplam doğru XYZ → LION, 600 kararda sırasıyla 526 → 512,67, 524 → 515 ve 470 → 432. Temizde olağan XYZ CurveNet 120/120. Ortak okuma bir doğru eksiltti. İlk 60 satırın 15 türünde ise beş doğru eklemişti. Tek bir okuma biçimini seçerek iki karşılaştırmanın iyi taraflarını birleştirme.

[Run/Inference] LION eksi VAE, CurveNet dört gürültüde 60 satırda +21,94 [+15,55, +28,75], 120 satırda +24,38 [+19,72, +29,17] puan. 120 Rotation'da −0,83 [−4,44, +2,78] puan. Bu iki dilim birlikte, ek difüzyon yolunun en açık katkısının gürültü giderme olduğunu düşündürüyor. Rotation'da XYZ'den daha iyi görünmek VAE üzerine ek katkı için yeterli kanıt sağlamıyor. Sıfır başlangıç yalnız ek difüzyon gürültüsünü kapatır. VAE'nin posterior çekimi sürer.

### 20 Aralık 01.11 UTC · Tam arşiv denetimi

[Run] [Makbuz](evidence/scan_priors_20261220/receipt.json) · [Eşli etkiler](evidence/scan_priors_20261220/paired.csv) · [Geometri](evidence/scan_priors_20261220/geometry.csv) · [Rotation kararları](evidence/scan_priors_20261220/rotation.csv) · [Özet](evidence/scan_priors_20261220/summary.csv) · [Tür ve çekim bazında](evidence/scan_priors_20261220/per_corruption.csv). Kayıtlı kapsam tamamlandı. Sonuçlardaki `partial` alt küme kapsamıdır. 56/56 blok, 1.680 gözlem, 115.920 skor vektörü. İlk dört görünümde 20.160 kaynak ve XYZ vektörü, 1.680 t50 kararı önceki A100 ile birebir aynı. 23.57–01.11.07 UTC yaklaşık 74 dk, 11,84 CU. Kayıtlı ilk tahminden yaklaşık dört dakika uzun, 90 dakika sınırı içinde. Görülen bakiye 450,13 → 438,16 CU. Blok süresi 4.387,04 sn. Tepe 5.218,48 MiB. 135 girdilik, 34.414.415 baytlık ZIP. Üç çekim aynı gözlemden geldi. Aynı nesne ve koşul için yerel gizil örnek özetleri birbirinden farklı. Tam sayı aralıkları da ham veriden tekrar hesaplandı.

[Run] SHA-256 `a157cb14c382263e3c8e73558b268b88894a7e548baef483a5292980f870e746`. Yerel `result/scanobjectnn_c/scan_priors_20261220/20261219T230200Z_scan_priors.zip`. Drive `MyDrive/thesis/result/scan_priors_20261220/archives/20261219T230200Z_scan_priors_a157cb14c382263e3c8e73558b268b88894a7e548baef483a5292980f870e746.zip`. Her iki arşivin yanında `20261219T230200Z_scan_priors_a157cb14c382263e3c8e73558b268b88894a7e548baef483a5292980f870e746_notes.txt` doğrulandı, SHA-256 `ec51e8d224ac96a8284b36d6f760fbaecb986aa766fc76e0fb0f63f4f4bc8010`. Bu açıklama ZIP içindeki eski notun yöntem ve çekim sayısı hatasını düzeltir. Özgün dosyalar korunuyor.

[Run] 60 satırda LiDAR için FPS'den çıkan N indeksin ortalama farklı indeks oranı kaynakta %51,04, XYZ'de %78,12, ara değerlemede %98,41, VAE ve LION'da %100. Çıktı uzunluğu aynı kalırken nokta tekrarları değişebilir. 1606 numaralı nesneyi çıkardığımızda CurveNet Occlusion'da tüm doğru sayıları aynı. LiDAR'da ortak kaynak 6 → 5 ve XYZ 5 → 4, LION 6,67 olarak kaldı. İki kamera türü tamamen çıkarılırsa 9 türde LION eksi XYZ +2,35 [+0,49, +4,44] puan. Bu, veri üretimindeki uyarıya yönelik ikincil duyarlılıktır. Birincil 11 türdeki güven aralığının alt sınırı sıfır kalıyor.

[Code] [Yeniden sayım](evidence/scan_adapt_20261220/audit.py) için bu ZIP ve [ortak A100 referansı](evidence/scan_guard_20261220/receipt.json) makbuzlardaki konumlarda olmalı. Kökten `SCAN_DEV_PANEL=repeat python -m knowledge.evidence.scan_adapt_20261220.audit priors`. Beş tablonun tümü eşleşti. Bağımsız SciPy sayımında 1.848 tür satırı ve 672 karşılaştırma geçti.

[Decision] LION'u genel varsayılan yapma. Yerel kural ve kısıtlanmamış sıfır başlangıç gibi bu karşılaştırma da geliştirme verisine ait. İlk grupta diğer 11 türdeki koruma artışının güven aralığı sınırda. Geniş bir fayda için aynı nesnede kodlama sonrasındaki kazanımı ve gürültü dışındaki kaynak kayıplarını ayrıca göster. Doğrulanmış sahne eşlemesi veya bağımsız gerçek tarama kanıtı olmadan genelleme iddiası kurma.
