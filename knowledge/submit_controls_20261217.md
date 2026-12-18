# Gönderim öncesi doğrulama deneyleri

**[Run, 18 Aralık 2026] [ModelNet40-C tam tohum 0 sonuçları](#tam-modelnet40-c-sonuçları) · [Scan P3 hata ayrımı](#scan-p3te-doğruyu-koruma-ve-hatayı-düzeltme).** Dört yöntem, üç sınıflandırıcı ve 390 blok arşivlendi. Tohum 1 ve 2 açık.

[Run/Inference, 18 Aralık 2026] 5–30° aralığı ana yöntem olarak kaldı. Tek geçişli eksen kuralı eğik sentetik dönüşlerde faydalı. Gerçek Rotation s5'te anlamlı ek yarar göstermedi. Scan'de aynı Point-MAE okumasıyla LION t50, XYZ t50’yi geçti. Eski LION ve düz CloudFixer'ın gerisinde kaldı. [Önceki doğrulama](publication_confirm_20261217.md).

[Code/Run] Deney dalı `experiment/submit-controls-20261217`, taban c9bcd6c. CLI 0.8.1, A100-SXM4-40GB, Torch 2.1.2+cu121. On hazırlık hücresi ve ek Point2Vec, PointNet++ kontrolleri geçti. Hazırlık makbuzu SHA d20fbf9c5d415b55a86d7bc5276c01b1edf3cc4a1118f24daf12f071fa4f311a. Dönüş ve Scan P3 panellerinde her sekiz girdide bir Drive'a blok ve SHA yazıldı. Yerel arşivler korunuyor. Her tablonun yanındaki arşiv kimliği, kaynak, tam komut, yerel yol ve Drive arşivini içeriyor. CSV çıktılarında doğruluk kesir, farklar yüzde puan. Dönüş ve Scan P3 çalışmaları daha önce incelenmiş benchmarklardan ayrık alt kümeler kullanıyor.

## Dönüş protokolü

[Code] [Ön kayıt](../cfgs/submit_axis.json) c7ca0ea, uygulama 375c470. ModelNet40-C'de önceki iki panelin dışında 64 nesne. Temiz ve Rotation s5 ile z ve x ±60°, (1,1,1) ±45°, (3,2,1) ±45° ve ±60°. Üç tohum 0, 1, 2. D, eksen, F ve move60 kollarının her biri bir yörünge, dokuz denoiser çağrısı ve t20/t10/t0 olasılık ortalaması. B1. Yöntem sırası döndürüldü. F, t50 önerisini doğrudan gözlemden üretir. Move60 hem kabulü hem hareketi 60° ile sınırlar. [Seçim kuralı](../scripts/axis_gate_replay.py) 30° üzerindeki adayda, eksen bileşenlerinin mutlak değerleri toplamı en büyük mutlak bileşenin √3 katını geçerse daha geniş hareketi seçer. Kural nesnenin bozulma kimliği veya etiketini görmez.

[Plan] Önceki örneklemden sonra, yeni etiket sonuçlarına bakmadan her iki başlık için z ve x ±60°’de D’ye göre farkın alt güven sınırının −1 puanı, iki eğik ±45°’de 0 puanı aşması istendi. Başka eksenler ve gerçek Rotation ikincildir.

## Tek geçişli eksen kuralı sonuçları

[Run, 17 Aralık 19.41 UTC] [Açı arşivi, komut ve sürümler](evidence/submit_controls_20261217/axis_receipt.json) · [Özet](evidence/submit_controls_20261217/axis_summary.csv) · [İşaret ve koşul](evidence/submit_controls_20261217/axis_per_corruption.csv) · [Tohum dökümü](evidence/submit_controls_20261217/axis_by_seed.csv) · [Bağımsız denetim](evidence/submit_controls_20261217/axis_audit.py). Süre yaklaşık 43 dk 35 sn, 6,97 CU. İlk serbest/toplam bellek 41.495.756.800 / 42.405.855.232 bayt, raporlanan en yüksek tahsis yaklaşık 356 MiB. Tek geçiş ve önceki D ile move60 çıktıları arasından seçim, 2.304 poz ve 4.608 sınıf kararı için aynı. Ham t20/t10/t0 logitlerinde en büyük mutlak fark da sıfır. Blokların toplam süresi 2.575,11 sn, dört yöntem ve iki başlık dahil 0,895 eşli girdi/sn. Hesap tekrarları `scripts/report_submit_axis.py` ve `axis_audit.py` ile arşiv yolunu argüman alıyor.

[Run] Tabloda doğru sayıları D → tek geçişli eksen. Her hücre iki yön × üç tohum × 64 nesne. Temiz ve gerçek Rotation s5 yalnız üç tohum × 64. Farklar yüzde puan, aralıklar 10.000 nesne çekiminde %95. Son sütun 60° üst sınırına geçen gözlem sayısı.

| Koşul | Point2Vec | DGCNN | Geniş açı |
|---|---|---|---:|
| Temiz | 168 → 168 | 161 → 161 | 0/192 |
| Gerçek Rotation s5 | 121 → 121, 0 | 122 → 123, +0,52 [0, 1,56] | 3/192 |
| z ±60° | 308 → 308, 0 [0, 0] | 207 → 207, 0 [0, 0] | 0/384 |
| x ±60° | 82 → 82, 0 [0, 0] | 60 → 60, 0 [0, 0] | 5/384 |
| (1,1,1) ±45° | 57 → 184, +33,07 [22,92, 44,01] | 76 → 195, +30,99 [20,83, 41,67] | 190/384 |
| (3,2,1) ±45° | 49 → 172, +32,03 [22,40, 42,19] | 59 → 173, +29,69 [19,79, 40,36] | 177/384 |
| (3,2,1) ±60° | 26 → 53, +7,03 [1,82, 13,02] | 34 → 60, +6,77 [2,34, 11,98] | 181/384 |

[Run] D / eksen medyan (p95) milisaniye B1, Point2Vec 247,03 (272,57) / 266,32 (275,51), DGCNN 209,39 (234,66) / 228,99 (237,23). Tek geometriye ilgili sınıflandırıcı ekleniyor. Denetimsiz genişletme z ±60° için doğru sayısını 303 ve 205’e düşürdü. Eksen seçimi bu yeni panelde z'de hiç etkinleşmedi. X'te her başlıkta üç yanlış sınıf başka bir yanlış sınıfa geçti. Hiç doğru cevabı kaybetmedi veya yeni doğru cevap üretmedi.

[Run] (1,1,1) ±45° kalan açı 45,00° → 28,32°, simetrilere daha duyarlı iki yönlü en yakın nokta hatası 0,243 → 0,146 RMS yarıçap. (3,2,1) ±45° açı 44,60° → 29,22°, hata 0,248 → 0,157. Aynı eksenin ±60° sınırında sınıf kazancına rağmen kalan açı 59,86° → 69,53°, hata 0,307 → 0,302. Bu metrik bir nesnenin tam simetri grubunu çıkarmıyor. X ±60° açı 65,83° → 66,26°, hata 0,295 → 0,296.

[Inference] Ön kayıtlı sınıflandırma eşikleri yeni panelde iki başlıkta da geçti. Özellikle eğik ±45° kazancı her üç tohumda tekrarlanıyor. X ve z'de doğruluk farkı olmayan 64 nesne tekrar örneklenince [0, 0] elde edilmesi düşük popülasyon riskini kanıtlamaz. Örneğin 64 bağımsız nesnede hiç kayıp gözlenmese dahi en az bir kayıp yaşayan nesnelerin oranı için tek taraflı %95 binom üst sınırı yaklaşık %4,57. Bu sınır bir yüzde puan eşdeğerlik testi değildir. [Önceki z panelinde](publication_confirm_20261217.md) −2,08 ve −0,26 puan kaldı. İki paneldeki Point2Vec sayıları salt birleşince −8/768, yaklaşık −1,04 puan. İkinci panel ilkinden sonra sabitlendi, birleşim betimleyicidir. Gerçek Rotation s5'te sorun çözülmüş sayılmıyor. Varsayılan D 5–30° korunuyor. Ek sonuçta yeni kural tek geçişli, eğik sentetik dönüşlere özgü çözüm olarak raporlanabilir.

## Eşli Scan P3 protokolü

[Code] [Kilitli panel](../cfgs/submit_scan.json) b698bc1, uygulama eb6ade0. BFTT3D ScanObjectNN-C main_split içinde 581 nesnenin 64’ü. Önceki Point2Vec Scan pilotundan ayrık nesneler. Temiz ve 15 bozulma s5, B1, 0/1/2 tohum, her girdide 100003 × tohum + ID. Aynı dondurulmuş 15 sınıflı Point-MAE kullanıldı. Son okumada Scan koordinatlarında merkez çıkarıldı, en büyük yarıçapa bölündü ve yerel FPS1024 uygulandı. Farklı bulutlarda aynı FPS algoritması farklı indeksler seçebilir. XYZ ve LION'un gerekli iç dönüşümleri korunuyor. İki LION kolu aynı latent, gürültü ve RNG durumundan başlıyor. Birincil farklar tüm 15 türde LION−XYZ ve LION−CF30.

[Run] İlk dağıtımda paket yolu kontrolü araştırma öncesinde durdu. Dizini düzelttikten sonra 35509cfa…81a4 veri arşivi, tüm parçalar, 17 dizi, sınıflandırıcı ve yapılandırma doğrulandı. İlk puanlamada Point-MAE göreli YAML yolunu bulamadı. Önceki 384 geometri bloğu korunarak, bilimsel kaynağı değiştirmeden puanlama alt süreci `/content/3DD-TTA` dizininden yürütüldü. Kaynak SHA-256 ve başarısız girişim günlükleri kayıtlı. Arşiv doğrulaması için `scripts/report_submit_scan.py` ve `scan_audit.py` betiklerine ZIP yolu verilir.

## Scan P3 sonuçları ve yorumu

[Run, 17 Aralık 21.53 UTC / 18 Aralık 00.53 TSİ] [Arşiv kimliği ve komutlar](evidence/submit_controls_20261217/scan_receipt.json) · [Birincil tablo](evidence/submit_controls_20261217/scan_summary.csv) · [Bozulmalar](evidence/submit_controls_20261217/scan_per_corruption.csv) · [Tohum ve süreler](evidence/submit_controls_20261217/scan_by_seed.csv) · [Bağımsız denetim](evidence/submit_controls_20261217/scan_audit.py). Puanlama 20.34.59–21.53.12 UTC. SCANSURF_MODEL_IMPORTS_OK. İlk puanlama bloğunu XYZ ile birlikte indirdik, aynı ham içerik, tohumlar, etiketler, ID’ler ve SHA zinciri doğrulandı. İlk serbest/toplam 39.971.127.296 / 42.405.855.232 bayt. Puanlama 4.599,67 sn blok süresi, 0,668 girdi/sn, yaklaşık 12,5 CU. İlk hazırlık hatasından yeniden sayıma Scan için yaklaşık 2 saat 17 dakika, 21,9 CU. 20261217T180430Z_scan_matched.zip 145.389.120 bayt, SHA 1e86b078ea6955b45b355ac35a05973c90de2d7e94dfbedc3e82c9a2bb1a2730. 384 + 384 blok, 52 özet ve 234 ayrıntı satırı yeniden sayıldı. Drive'dan ayrı indirme birebir eşleşti. Kaynak modelin ham sınıf puanları her nesne ve koşul için üç tohumda aynı. 64 nesne × 15 bozulma × 3 tohum. Temiz 192 okuma ayrı.

| Kol | Doğru / 2.880 | Doğruluk | Tohum 0 / 1 / 2 | Kaynağa göre düzelen / kaybedilen | Medyan ms (p95) |
|---|---:|---:|---|---:|---:|
| Kaynak | 1.095 | %38,02 | 365 / 365 / 365 | 0 / 0 | 21,6 (22,7) |
| CF30 | 1.265 | %43,92 | 420 / 424 / 421 | 293 / 123 | 765,1 (1.140,8) |
| XYZ t50 | 1.019 | %35,38 | 339 / 337 / 343 | 122 / 198 | 249,8 (356,3) |
| LION t50 | 1.115 | %38,72 | 369 / 370 / 376 | 132 / 112 | 724,9 (748,8) |
| Eski LION N8 | 1.150 | %39,93 | 381 / 381 / 388 | 168 / 113 | 706,6 (723,5) |

[Run] B1. XYZ ve CF30 için ayrı ortamlarda ölçülmüş geometri ile ilgili Point-MAE okumaları toplandı. LION için her yönteme aynı kodlama süresi eklendi. Veri aktarımı, başlangıç ve Drive dışarıda. Bu yüzden süreler model bileşen tahminleri. En yüksek tahsis XYZ/CF30 geometri yaklaşık 585,4 MiB, LION t50 ve eski LION 930,4 / 930,6 MiB. Süre ve bellek sınırı iki ortamda aynı kapsamda ölçülmedi.

[Run] Birincil iki karşılaştırma. LION−XYZ **+3,33** [1,08, 5,90] puan, 189 düzelme / 93 kayıp. 15 türün 13’ünde daha çok doğru, Gaussian ve LiDAR istisna. LION−CF30 **−5,21** [−8,68, −1,94] puan, 115 düzelme / 265 kayıp. Rotation'da 75/192 ve 96/192, fark −10,94 [−18,75, −4,17]. Kalan 14 türde −4,80 [−8,18, −1,60]. Sorun sadece Rotation değil. Temizde kaynak 114, CF30 109, XYZ 94, LION 111, eski LION 109 doğru. Yalnız t0'da LION 1.105, XYZ 1.026 doğru, fark +2,74 [0,52, 5,17] puan. T50 LION, eski LION’un **−1,22** [−2,40, −0,14] puan gerisinde. Kaynağa göre +0,69 [−1,67, 3,09] puan. Tüm aralıklar nesne düzeyli, koşul ve tohumları beraber tutan %95 aralıklar. İkincil ölçüler çoklu sınama düzeltmesiz.

[Inference] Ortak son okuma ve üç tohumla LION, XYZ’ye göre farkı azaltıyor. Model ailesi, eğitim verisi, iç örnekleme ve koordinat dönüşümleri birlikte değiştiği için difüzyon ağırlıklarının tek neden olduğunu gösteremiyoruz. Eski LION'a kıyasla temiz sonuç biraz daha yüksek, bozulmalarda her tohumda daha düşük. **Yöntem iki ayrı difüzyon ailesine uygulanabildi** ifadesi destekleniyor. Her difüzyon modeline uygulanabilirlik veya yeni bileşenlerin LION üzerinde genel kazanımı desteklenmiyor. Makalede eski LION ve CF30 da kalmalı. [Tam Scan sonuçları](scan_t50_five_20261201.md) farklı okuma protokolü nedeniyle ayrı. Sıradaki daha güçlü doğrulama, kalan 517 nesneye aynı planı genişletmek, mimariyi sabit tutup yalnız eğitim kaynağını değiştirmek.

## Scan P3’te doğruyu koruma ve hatayı düzeltme

[Run, 18 Aralık 2026 10.13 UTC] [Scan arşivi](evidence/submit_controls_20261217/scan_receipt.json) ve [tohum sayıları](evidence/submit_controls_20261217/scan_by_seed.csv) yeniden doğrulandı. Aynı donmuş Point-MAE, 64 nesne, 15 bozulma, şiddet 5 ve üç tohum. Temiz örnekler dışarıda. Kaynak sınıflandırıcı 2.880 kararın 1.095’ini doğru, 1.785’ini yanlış verdi. LION t50 bunların sırasıyla 983’ünü korudu ve 132’sini düzeltti. Aşağıdaki farkların yönü LION t50 eksi karşılaştırılan yöntem. Her bileşenin paydası 2.880 olduğu için iki değer genel farka toplanır. Köşeli parantezler nominal %95 aralığı verir.

| Karşılaştırma | Kaynak doğruyken net korunan | Tüm kararlara katkı (puan) | Kaynak yanlışken net düzeltilen | Tüm kararlara katkı (puan) |
|---|---:|---:|---:|---:|
| XYZ t50 | +86 | +2,99 [1,67, 4,41] | +10 | +0,35 [−1,28, 2,08] |
| CF30 | +11 | +0,38 [−0,80, 1,63] | −161 | −5,59 [−8,65, −2,81] |
| Eski LION N8 | +1 | +0,03 [−0,76, 0,73] | −36 | −1,25 [−2,12, −0,52] |

[Code] [Sayım betiğinde](evidence/submit_controls_20261217/scan_audit.py) `decisions` dizisinden her kol için 45 × 64 doğruluk matrisi oluşturulur. Kaynak doğruluk maskesi S, LION t50 L, karşılaştırılan kol B olsun. Mevcut `draws` ile `pairs(L & S, B & S, draws)` ve `pairs(L & ~S, B & ~S, draws)` hesaplandı. Her nesnenin tüm bozulma ve tohumları aynı çekimde tutuldu. 10.000 tekrar, tohum 20261217. Bileşenlerin aralık uçları toplanmaz.

[Inference] XYZ’ye göre 96 net ek doğrunun 86’sı kaynağın doğru bildiklerini korumaktan geliyor. CF30’a göre açık, kaynak hatalarını geri kazanmada yoğunlaşıyor. LION t50 kaynağın 1.785 hatasının %7,39’unu, CF30 %16,41’ini düzeltti. Kaynak hatası üzerinden bölme yalnızca sonradan yapılan analizde kullanıldı. Bu ayrım tek başına difüzyon ağırlıklarının etkisini ölçmez. Kalan 517 nesnede aynı karşılaştırmada düzeltme açığı kapanırsa bu önceliği yeniden değerlendir.

## Tam ModelNet40-C sonuçları

[Run, 18 Aralık 2026] **Tohum 0 tamamlandı.** Üç donmuş sınıflandırıcının eşit ağırlıklı ortalamasında mevcut yöntem %73,30, gözlemden PCA öneren kontrol %73,28, 30 adımlı CloudFixer %72,21 ve 10 adımlı CloudFixer %66,87. En belirgin kazanım Point-MAE’de. Aynı deneyde Point2Vec, 30 adımlı CloudFixer ile daha yüksek doğruluk verdi. [Özet](evidence/submit_controls_20261217/full_s0_summary.csv) · [Bozulma bazında sayılar](evidence/submit_controls_20261217/full_s0_per_corruption.csv) · [Eşli analiz](evidence/submit_controls_20261217/full_s0_paired.csv) · [Arşiv ve komutlar](evidence/submit_controls_20261217/full_s0_receipt.json)

### Protokol ve birincil sonuçlar

[Code] [Ön kayıt](../cfgs/submit_full.json) 808e4a6, [yürütücü](../scripts/submit_full.py) ce4e1a2. Şiddet 5, 2.468 özgün nesne × 15 tür, temiz hariç. Her model ve yöntem için 37.020 sınıf kararı. Girdiler, XYZ önseli ve model başına sınıflandırıcı dört kolda aynı. Her bozulmada art arda 25 × 96 ve son 68 kimlik. İlk çalıştırılan kol bloklara göre döndü. Bu benchmark daha önce geliştirme için de kullanıldı.

- **D** güncel yöntem. Sekiz ters güncelleme, dokuz gürültü giderici çağrısı, K80, τ=0,1 ve %95 seçici Chamfer. t50’de temiz tahminden PCA önerisi, 5–30° sınırı, gözlemin yüzey normalleriyle onay. t20, t10 ve t0 sınıf olasılıklarının eşit ortalaması (PM).
- **F** aynı yörünge ve onay kuralları içinde t50’de PCA önerisini başlangıç gözleminden hesaplar. F de difüzyon kullanır. D ve F her ID için aynı gürültüyle başlar.
- **CF30 / CF10** yerelde çalıştırılan, tek oylu CloudFixer. 30 veya 10 güncelleme. Her iki kol aynı blok tohumuyla başlar. Son sınıflandırma çekimi dört kolda ortak. CloudFixer toplu optimizasyon kullandığı için B96 sonuçları B1 ve daha önceki farklı grup düzenlerinden ayrı tutuldu.

| Model | D doğru / 37.020 | D (%) | F (%) | CF30 (%) | CF10 (%) | D − CF30 (puan) | D − CF10 (puan) | D − F (puan) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Point-MAE | 26.566 | 71,76 | 71,76 | 68,23 | 61,08 | +3,53 [3,03, 4,03] | +10,69 [10,10, 11,29] | 0,000 [−0,057, 0,059] |
| Point2Vec | 28.211 | 76,20 | 76,19 | 77,11 | 71,18 | −0,91 [−1,28, −0,52] | +5,03 [4,51, 5,55] | +0,016 [−0,032, 0,065] |
| DGCNN | 26.628 | 71,93 | 71,90 | 71,29 | 68,37 | +0,64 [0,23, 1,06] | +3,56 [3,15, 3,98] | +0,030 [−0,019, 0,078] |

[Run] Parantezler nesne düzeyinde 10.000 eşli yeniden örneklemeden gelen nominal %95 aralıklar. Bir nesnenin tüm bozulmaları birlikte tutuldu. Aşağıdaki ikincil ortalamalarda aynı nesnenin farklı sınıflandırıcı sonuçları da birlikte tutuldu. Çekim tohumu 20261217. Aralıklar tek deney tohumuna koşullu, çoklu karşılaştırma düzeltmesi yok. Üç modeldeki 111.060 kararı bağımsız nesne gibi saymadık.

[Run/Inference] Üç model toplamında D ve CF30 için 81.405 ve 80.198 doğru. Fark +1,09 [0,78, 1,40] puan. Point-MAE tek başına +1.306 doğru, Point2Vec −336 ve DGCNN +237. Point-MAE çıkarıldığında fark −0,13 [−0,45, 0,18] puan. Bu duyarlılık hesabı sonradan yapıldı. CF10’a karşı üç model ortalaması +6,43 [6,04, 6,82] puan. Aynı D yörüngesinde PM, gerçek t0’a göre +0,55 [0,45, 0,65] puan. Point-MAE, Point2Vec ve DGCNN’de sırasıyla +0,88 / +0,29 / +0,47 puan. Bu son kıyas ek iki sınıflandırma çağrısı içerir.

[Run] İkincil duyarlılık hesabında aynı ID’leri içeren 26 işlem grubu, bütün bozulmalar ve modeller birlikte kalacak biçimde yeniden örneklendi. Son grubun 68 nesnesi gerçek büyüklüğüyle ağırlıklandırıldı. D − CF30 için %95 aralık [0,83, 1,33], D − CF10 için [6,07, 6,76], D − F için [−0,030, 0,059] puan. Bu hesap farklı grup boyutları veya yeni çıkarım tohumlarının etkisini ölçmez.

### Dönüş ve diğer bozulmalar

| Model | Rotation D / CF30 (%) | Rotation D − CF30 | Diğer 14 D − CF30 | Background D − CF30 | D’nin CF30’u geçtiği tür |
|---|---:|---:|---:|---:|---:|
| Point-MAE | 58,87 / 54,66 | +4,21 [2,07, 6,36] | +3,48 [2,99, 3,97] | −14,71 | 14/15 |
| Point2Vec | 64,87 / 69,21 | −4,34 [−6,32, −2,35] | −0,66 [−1,03, −0,29] | −9,81 | 7/15 |
| DGCNN | 70,30 / 76,54 | −6,24 [−8,02, −4,46] | +1,13 [0,72, 1,55] | −10,98 | 10/15 |

[Run] Rotation’da üç modelin ortalama D − CF30 farkı −2,12 puan. Diğer 14 türde +1,32 puan. Background üç modelin de en büyük kaybı. Cutout’ta farklar +8,27 / +2,71 / +11,30, LiDAR’da +5,67 / +2,43 / +3,65 puan. D, CF10’u 45 model × bozulma hücresinin 43’ünde geçti. DGCNN Shear ve Distortion istisnalar. [Grafik kaynağı](evidence/submit_controls_20261217/plot_full.py)

![İki CloudFixer bütçesine göre işaretli doğruluk farkları](evidence/submit_controls_20261217/full_s0.png)

### PCA önerisinin kaynağı

[Run] [Uygulanan dönüşler ve karar değişiklikleri](evidence/submit_controls_20261217/full_s0_pose.csv). D ve F'nin Rotation'daki 2.468 girdinin 1.481'inde ikisi de dönmedi, 840'ında ikisi de döndü. Yalnız D 76, yalnız F 71 girdide döndü. D toplam 916/2.468 (%37,12) Rotation girdisine, diğer 14 türde 527/34.552 (%1,53) girdiye dönüş uyguladı. Her iki yöntemin de dönüş uygulamadığı 35.461 girdide üç modelin kararları birebir eşleşti. 5–30° sınırı uygulanan düzeltmenin açısıdır. Bu sayıdan girişin gerçek dönüşü veya geriye kalan fiziksel açı çıkarılamaz.

[Run/Inference] D, F’ye göre Rotation’da yalnız D'nin döndüğü örneklerde net +37 / +33 / +28, yalnız F'nin döndüklerinde −31 / −27 / −20, ikisinin de döndüklerinde −8 / −3 / −3 doğru verdi. Toplamı −2 / +3 / +5. Tüm bozulmalarda net 0 / +6 / +11. Üç başlık birlikte 162 düzelen, 145 bozulan karar ve +0,015 [−0,027, 0,058] puan. İki yaklaşım farklı örneklerde işe yarıyor. t50 tahmininden öneri üretmenin gerekliliği gösterilmedi. Eşdeğerlik için önceden bir sınır belirlenmedi. Bu karşılaştırma yüzey onayını iki kolda da koruduğu için onayın katkısı [ayrı D − B deneyinden](publication_confirm_20261217.md) değerlendirilmeli.

### Süre ve bellek

[Run] Aynı A100 sınıfında CUDA eşzamanlı süreler. Blokların geometri ve ilgili tek sınıflandırıcı süreleri toplanıp 37.020’ye bölündü. Birimler ms/girdi. Üç sınıflandırıcı ortak geometriden okundu. Bu değerler tek nesnenin bekleme süresini ölçmez. Ortam kurulumu, veri yükleme, ısınma, arşiv ve Drive aktarımı dışarıda.

| Model | D | F | CF30 | CF10 | CF30 süresi / D süresi | D’nin CF10’a ek süresi |
|---|---:|---:|---:|---:|---:|---:|
| Point-MAE | 94,30 | 94,20 | 255,28 | 87,54 | 2,71× | %7,72 |
| Point2Vec | 85,33 | 85,22 | 252,27 | 84,54 | 2,96× | %0,92 |
| DGCNN | 87,52 | 87,42 | 253,00 | 85,27 | 2,89× | %2,64 |

[Run/Inference] Yalnız geometri D 83,82, F 83,71, CF30 251,77 ve CF10 84,04 ms/girdi. D’nin üç okuması eklendiğinde CF10 biraz daha hızlı. Önceki B1 hız sıralaması B96’ya taşınmıyor. Tepe PyTorch tahsisi D 27.366, F 27.366, CF30 ve CF10 27.372 MiB. Ortak süreçteki modeller ve geçici tensörler dahil. Tek başına model bellek maliyeti olarak kullanılmamalı.

### Arşiv, kesinti ve yeniden üretim

[Code/Run] Deney dalı `experiment/submit-controls-20261217`, taban c9bcd6c. İlk `20261217T181440Z_full_s0` denemesi Point-MAE FPS içe aktarımı eksik olduğu için kalibrasyonda durdu. Bu deneme araştırma bloğu üretmedi. Özgün dosyanın SHA-256 kontrolünden sonra eksik `pointnet2_utils` bağı bellekte eklendi ve yerel FPS indeksleriyle karşılaştırıldı. Başarılı paket ce4e1a2, CloudFixer kaynak sürümü f043e244, veri manifesti `be2fa5aa47414af425d5196497d6d50925f35883076355c20d5181f25cd59f79`. Ağırlıklar, kod ve veri kimlikleri [planda](../cfgs/submit_full.json), arşivde ve Drive’daki `MyDrive/thesis/result/submit_controls_20261217/full_deployment_r2/science.zip` içinde. 65 paket girdisi ve Drive kopyası doğrulandı.

[Run] `20261217T215645Z_full_s0`, Colab CLI 0.8.1, NVIDIA A100-SXM4-40GB, Python 3.10.14, Torch 2.1.2+cu121, CUDA 12.1, NumPy 1.24.4. Background ve Upsampling birlikte kalibre edildi. B96 en hızlı kararlı boyut, 1,058 eşli girdi/sn ve 27.372 MiB tepe. B128 bellek sınırına takıldı. Çalışma sırasında önce istemci bağlantısı, sonra ilk VM kayboldu. Bir ara A100 Drive onayı beklerken kapandı ve araştırma bloğu üretmedi. Kullanıcının açtığı A100’de on hücre, ortam ve B96 tekrar doğrulandı. İlk A100’de 127 blok (12.080 girdi), ikincide 263 yeni blok (24.940 girdi). İkinci yürütmede ilk 127 blok Drive’dan geri okundu. [Arşiv makbuzundaki](evidence/submit_controls_20261217/full_s0_receipt.json) ön yedek ile 127/127 eski blok eşleşti. Arşiv 85.195.492 bayt, SHA-256 `c6c93a515d985b5939f207e7e6e5262e774f3f575a795bf64089088801f00ef6`. 18 Aralık 12.03.36 UTC’de yerel ve Drive kopyaları bayt düzeyinde aynı. 390 özgün blok, 27 özet ve 153 ayrıntı satırı yeniden sayıldı.

[Run] Son oturumda kurulum ve doğrulamayla 06.32.04–12.03.36 UTC, yaklaşık 5 saat 32 dk. Bakiye 90,29’dan 12.03.52’de 37,53 CU’ya indi. Tam panelin devamı ve aktarımı 4 saat 22 dk 51 sn, tarifeyle yaklaşık 42,01 CU. Her iki makinedeki dört yöntemin ham geometri ve üç sınıflandırıcı süreleri toplamı 20.184,52 sn. Deney ve kurulum dışı beklemeleri model sürelerine eklemedik. Aynı hız ve 9,59 CU/saatle tek bir ek geçişin yalnız ölçülen hesap kısmı yaklaşık 53,77 CU tutar. Kalan bakiyeyle ve bu oturumun 13.32.04 UTC çalışma sınırı içinde ikinci tam tohuma başlanmadı.

[Code] ZIP ve aynı adlı `.sha256` dosyasını aynı dizine koyun. [Birincil sayım](../scripts/report_submit_full.py) ve [bağımsız PM ve çekim denetimi](evidence/submit_controls_20261217/full_audit.py) için aşağıdaki komutlar proje kökünde çalışır. Yerel PyTorch 2.15.0 CPU çekimleri farklıydı. Özgün PyTorch 2.1.2 ile 390/390 bloğun t20/t10/t0 sınıflandırma tohumları doğrulandı. GPU gürültüsü yeniden üretilmedi.

```bash
archive=result/modelnet40_c/submit_controls_20261217/20261217T215645Z_full_s0.zip
python scripts/report_submit_full.py "$archive"
python knowledge/evidence/submit_controls_20261217/full_audit.py "$archive"
python knowledge/evidence/submit_controls_20261217/full_audit.py "$archive" --paired
```

### Gönderim kararı ve devam

[Inference/Open] **Makalenin ana sonucu hız ve doğruluk dengesi olabilir.** CF30’a göre üç modelde daha kısa süre, ikisinde daha yüksek doğruluk var. CF10’a göre üçünde de doğruluk daha yüksek, süre biraz uzun. t50’den PCA önerisinin benzersiz üstünlüğü, bütün mimarilerde liderlik ve difüzyon modelinden bağımsız genel kazanç için kanıt yetersiz. [15 Aralık değerlendirmesindeki](publication_readiness_20261215.md) eksik Point-MAE CF30 karşılaştırması bu protokolde tamamlandı. Tarihsel dört model ortalaması farklı modeller, tohumlar ve grup düzeni içeriyor.

1. Önce aynı B96 ve dört kolla tohum 1 ve 2’yi ayrı çalışma kimliklerinde tamamla. Her tohumda model bazında farkları ve üç tohumun ortalama ± standart sapmasını ver. D − F için tekrarlanan bir yarar görülmezse gözlemden önerilen daha basit F’yi tartış. Şimdilik D 5–30° referansını koru.
2. Background için CF30’un düzelttiği hatalar ve D’nin bozduğu doğrular üzerinde, kaynağın korunduğu ayrı bir doğrulama kümesinde mekanizmayı incele. Geniş açı kuralını yalnız daha büyük bir nesne kümesinde z ±60° zarar sınırı ve eğik ±60° kalan açı birlikte desteklerse ana yönteme al.
3. Eşli Scan P3’ü kalan 517 nesneye genişlet. Kaynak hatalarının geri kazanımını ve doğru kararların korunmasını ayrı ölç. LION ve XYZ farkını ağırlıklara bağlamak için mimari ve örneklemeyi sabit tutan bir karşılaştırma gerekir.

### Dönüş uygulanan ve uygulanmayan örnekler

[Run, 18 Aralık 2026] [Tohum 0 arşivindeki](evidence/submit_controls_20261217/full_s0_receipt.json) Rotation ve Background için sonradan yapılan eşli sayım. D’nin gerçekten uyguladığı dönüşe göre ayırdık. Net sütunu yalnız D’nin doğru bildiği örnek sayısından yalnız CF30’un doğru bildiği örnek sayısını çıkarır. Son iki sütun yalnızca CF30 doğru ve D yanlış olan alt kümede hesaplandı.

| Tür | D döndü mü? | N | Model | D doğru, CF30 yanlış | CF30 doğru, D yanlış | Net | F doğru | CF10 yanlış |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Rotation | Evet | 916 | Point-MAE | 377 | 12 | +365 | 1 | 8 |
| Rotation | Hayır | 1.552 | Point-MAE | 40 | 301 | −261 | 11 | 228 |
| Rotation | Evet | 916 | Point2Vec | 235 | 18 | +217 | 1 | 12 |
| Rotation | Hayır | 1.552 | Point2Vec | 23 | 347 | −324 | 16 | 246 |
| Rotation | Evet | 916 | DGCNN | 131 | 25 | +106 | 5 | 13 |
| Rotation | Hayır | 1.552 | DGCNN | 47 | 307 | −260 | 10 | 169 |
| Background | Evet | 15 | Point-MAE | 2 | 1 | +1 | 0 | 1 |
| Background | Hayır | 2.453 | Point-MAE | 70 | 434 | −364 | 0 | 407 |
| Background | Evet | 15 | Point2Vec | 0 | 4 | −4 | 0 | 2 |
| Background | Hayır | 2.453 | Point2Vec | 79 | 317 | −238 | 0 | 244 |
| Background | Evet | 15 | DGCNN | 0 | 3 | −3 | 0 | 2 |
| Background | Hayır | 2.453 | DGCNN | 149 | 417 | −268 | 0 | 318 |

[Code] [Bağımsız sayımdaki](evidence/submit_controls_20261217/full_audit.py) `audit` fonksiyonunda `groups`, `moved` ve `correct` oluştuktan sonra aşağıdaki işlem tabloyu verir. `moved` için eşik 0,001°. D ve F’nin her ikisi de dönüş uygulamadığında tahminler eşleşiyor. İki satırın toplamı her model ve tür için [tam sayımdaki](evidence/submit_controls_20261217/full_s0_per_corruption.csv) `fixes` ve `losses` değerlerini veriyor.

```python
for group in ('rotation_5', 'background_5'):
    for h, head in enumerate(HEADS):
        for applied in (True, False):
            mask = groups[group] & (moved[:, 0] == applied)
            cf30, d, cf10, f = correct[mask, h].T
            win, loss = d & ~cf30, cf30 & ~d
            print(group, applied, len(d), head, win.sum(), loss.sum(),
                  win.sum() - loss.sum(), (loss & f).sum(), (loss & ~cf10).sum())
```

[Inference] Rotation’da D’nin döndüğü grupta üç modelde de CF30’a göre net kazanç, dönmediği grupta net kayıp var. İkinci grupta CF30’un doğru, D’nin yanlış bildiği 301 / 347 / 307 örnekten F ancak 11 / 16 / 10’unu doğru bildi. Öneriyi gözlemden almak bu açık için zayıf bir çözüm. Grupları yöntem seçtiği için aynı örneği döndürmenin nedensel etkisi bu farklardan çıkarılamaz. Reddedilen adayların açıları bu arşivde yok.

[Inference/Open] Background’da D’nin dönmediği gruptaki kayıp baskın. Dönüş uygulanan ve uygulanmayan örnekler birlikte sayıldığında, CF30 doğru ve D yanlış iken CF10 da 408/435, 246/321 ve 320/420 kez yanlış. Model sırası Point-MAE, Point2Vec, DGCNN. İleride aynı veri ve tohumlarla düzeltme bütçesini ve kaynak doğrularını korumayı ayrı ölç. Kaynak sınıflandırıcının işlenmemiş girdideki çıktısı bu dört kolda yok. Bu sonuçlarla kaç kaynak hatasının düzeldiği bilinemez.

[Plan] 5–30° aralığını koru. Sonraki açı deneyinde aday bulunmaması, açı sınırı, yüzey reddi ve kabul sayılarını ayrı kaydet. Aynı girdiyi aynı gürültüyle hem 5–30° hem de önceden belirlenen geniş sınırla değerlendir. Yalnız bu kuralın değiştirdiği kararları ve tüm paneldeki toplam etkiyi birlikte ver. Etiketleri karar mekanizmasına verme.
