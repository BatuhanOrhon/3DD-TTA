# Gönderim öncesi doğrulama deneyleri

[Run/Inference, 18 Aralık 2026] 5–30° aralığı ana yöntem olarak kaldı. Tek geçişli eksen kuralı eğik sentetik dönüşlerde faydalı. Gerçek Rotation s5'te anlamlı ek yarar göstermedi. Scan'de aynı Point-MAE okumasıyla LION t50, XYZ t50’yi geçti. Eski LION ve düz CloudFixer'ın gerisinde kaldı. [Önceki doğrulama](publication_confirm_20261217.md).

[Code/Run] Deney dalı `experiment/submit-controls-20261217`, taban c9bcd6c. CLI 0.8.1, A100-SXM4-40GB, Torch 2.1.2+cu121. On hazırlık hücresi ve ek Point2Vec, PointNet++ kontrolleri geçti. Hazırlık makbuzu SHA d20fbf9c5d415b55a86d7bc5276c01b1edf3cc4a1118f24daf12f071fa4f311a. Her sekiz girdide bir Drive'a blok ve SHA yazıldı. Yerel arşivler korunuyor. Her tablonun yanındaki arşiv kimliği, kaynak, tam komut, yerel yol ve Drive arşivini içeriyor. CSV çıktılarında doğruluk kesir, farklar yüzde puan. Her iki çalışma da daha önce incelenmiş benchmarklardan ayrık alt kümeler kullanıyor.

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
