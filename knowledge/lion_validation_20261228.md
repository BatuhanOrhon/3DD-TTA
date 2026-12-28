# Yerel LION doğrulaması · üç küme, üç tohum

**[Run/Inference] 28 Aralık 2026.** P8 PM, aynı nesnelerdeki yerel N5 son kararını üç kümede de 2 puandan fazla geçti. Sekiz adımda aynı PM kararıyla gradyanlı G8'e göre B1 süreleri %48,6–48,9 kısaldı. Scan'de doğruluk farkının alt ucu −0,399 puan. Bu nedenle üç kümenin tümünde −0,30 puanlık kayıp sınırını sağlayabildiğimizi söyleyemiyoruz.

[Kaynak kontrolü](lion_source_20261228.md) · [Skorlar ve tohumlar](evidence/lion_paper_20261226/validation_20261228/scores.csv) · [Eşli farklar](evidence/lion_paper_20261226/validation_20261228/effects.csv) · [Tür ve tohum sayımları](evidence/lion_paper_20261226/validation_20261228/conditions.csv) · [Süreler](evidence/lion_paper_20261226/validation_20261228/timing.csv)

## Ana tablo

[Run] Dondurulmuş Point-MAE. Her sütun kendi içinde aynı 128 nesne, aynı 15 bozulma, şiddet 5 ve üç çekim. Küme başına 5.760 bozuk karar. Temiz için 384 karar. Bağımsız örnekleme birimi nesne. ModelNet ve Scan'de eğitimden ayrılmış satırlar, ShapeNet'te önceden seçilmiş test satırları. [Tam kaynak tablosunun](lion_source_20261228.md#sonuç-ve-karar) örnekleminden farklı.

| Koşul | ModelNet40 | ScanObjectNN | ShapeNet |
|---|---:|---:|---:|
| Ham kaynak, % | 54,27 | 44,17 | 55,73 |
| Yerel N5 son, % | 61,39 | 46,98 | 60,42 |
| N5 PM, % | 62,36 | 47,93 | 60,69 |
| G8 PM, gradyanlı SCD, % | 63,56 | 50,03 | 63,30 |
| F8 PM, sabit katsayı, % | 63,54 | 50,19 | 63,35 |
| U8 PM, düzeltmesiz, % | 62,55 | 47,69 | 62,12 |
| P8 son, % | 62,40 | 48,13 | 62,05 |
| P8 son buluttan 4 FPS, % | 62,90 | 48,19 | 62,33 |
| **P8 PM, proksimal SCD, %** | **63,77** | **50,02** | **63,37** |
| **P8 PM − N5 son, puan [%95]** | **+2,38 [1,51, 3,30]** | **+3,04 [1,96, 4,15]** | **+2,95 [2,00, 3,92]** |
| N5'e göre düzelen / bozulan | 256 / 119 | 258 / 83 | 259 / 89 |
| P8 PM − G8 PM, puan [%95] | +0,208 [−0,295, 0,694] | −0,017 [−0,399, 0,365] | +0,069 [−0,295, 0,434] |
| G8'e göre düzelen / bozulan | 79 / 67 | 50 / 51 | 60 / 56 |
| B1 süre azalması, N5 sona göre | %9,45 | %9,32 | %9,78 |
| B1 süre azalması, G8 PM'ye göre | %48,72 | %48,63 | %48,94 |
| B16 süre azalması, G8 PM'ye göre | %48,36 | %47,86 | %48,43 |
| Temiz kaynak → P8 PM, % | 96,09 → 93,49 | 89,06 → 89,06 | 91,41 → 87,76 |

[Run] Tohum 0 / 1 / 2 için P8 PM eksi N5 son farkları ModelNet'te +1,98 / +2,08 / +3,07, Scan'de +2,92 / +3,18 / +3,02, ShapeNet'te +3,80 / +2,40 / +2,66 puan. P8 PM doğruluğunun tohumlar arasındaki örnek standart sapması sırasıyla 0,25 / 0,21 / 0,60 puan. G8 PM'ye göre net farklar +12, −1 ve +4 doğru. İki kümede alt sınır −0,295139. −0,30 eşiğine sadece 0,004861 puan var. [Ek sayım](evidence/lion_paper_20261226/validation_20261228/sensitivity.csv) 128 nesnenin tam sayılı net fark dağılımını 128 kez bağımsız çekme hesabıyla birleştirdi. Üç G8 alt sınırı da aynı kaldı. Bu kontrol yalnız 10.000 çekimdeki Monte Carlo belirsizliğini ele alıyor. Örneklem veya tohum belirsizliğini azaltmıyor.

## Kazancın hangi kısmı düzeltmeden geliyor?

[Run] Aynı P8 yörüngesinde PM, yalnız son çıktıyı okumaya göre ve son buluttan dört farklı FPS başlangıcını ortalamaya göre her kümede daha iyi. FPS kontrolünde dört sınıflandırıcı okuması var. Dört farklı ara geometri üretmenin decoder maliyeti ayrı. F8 ve P8 aynı eşleşme ve kırpma kuralını kullanıyor. Yörüngeler ayrıldıktan sonra fiilî komşular farklı olabilir.

| P8 PM eksi kontrol, puan [%95] | ModelNet40 | ScanObjectNN | ShapeNet |
|---|---:|---:|---:|
| P8 son | +1,37 [0,78, 1,98] | +1,89 [1,09, 2,74] | +1,32 [0,71, 1,94] |
| P8 son buluttan 4 FPS | +0,87 [0,35, 1,44] | +1,82 [1,02, 2,69] | +1,04 [0,43, 1,68] |
| U8 PM | +1,22 [0,57, 1,89] | +2,33 [1,27, 3,42] | +1,25 [0,63, 1,91] |
| F8 PM | +0,23 [−0,12, 0,57] | −0,17 [−0,52, 0,17] | +0,02 [−0,31, 0,35] |
| N5 PM | +1,41 [0,71, 2,14] | +2,08 [1,20, 3,04] | +2,67 [1,81, 3,59] |

[Inference] Düzeltme ve yörünge boyunca oylama için ayrı destek var. Eşleşme sayısına bağlı paydanın sabit katsayıya göre ek yararı gösterilemedi. G8 PM de N5 son kararı +2,17 / +3,06 / +2,88 puan geçiyor. Bu nedenle ilk satırlardaki toplam yöntem kazancını yalnız proksimal formüle bağlayamayız. Yalnız son karara bakınca ModelNet'te P8 son − G8 son −0,56 [−1,08, −0,05] puan. Ana sonuç PM ile sınırlı.

### Bozulmalar ve temiz nesneler

[Run/Inference] [Sonuçlar açıldıktan sonra yapılan ayrım](evidence/lion_paper_20261226/validation_20261228/groups.csv). İlk beş tür Uniform, Gaussian, Background, Impulse ve Upsampling. Bunlarda N5 sona göre net katkı ModelNet 113/137, Scan 152/175, ShapeNet 169/170. Üç kümenin toplam 482 net ek doğrusunun 434'ü (%90,0) bu grupta. Aşağıdaki paydalar satır × tohum × tür. Bu gruplama çıkarımda kullanılmadı. Çoklu kıyaslar için düzeltme yok.

| P8 PM − N5 son, puan [%95] | ModelNet40 | ScanObjectNN | ShapeNet |
|---|---:|---:|---:|
| İlk beş tür, 1.920 karar | +5,89 [4,01, 7,86] | +7,92 [5,47, 10,47] | +8,80 [6,56, 11,20] |
| Diğer on tür, 3.840 karar | +0,63 [−0,21, 1,48] | +0,60 [−0,21, 1,54] | +0,03 [−0,76, 0,83] |
| Bunlardan Occlusion ve LiDAR, 768 karar | 0,00 [−1,04, 1,04] | 0,00 [−0,78, 0,78] | +1,30 [−0,13, 2,86] |

[Run] Shear'da hem N5 sona hem kaynağa göre üç kümede de net kayıp var. N5'e karşı −17 / −4 / −2, kaynağa karşı −8 / −12 / −14 doğru. Scan Background'da N5'e göre +16 doğru, kaynağa göre −21. Temiz P8 PM eksi kaynak −2,60 [−6,51, 1,04], 0,00 [−4,17, 3,91], −3,65 [−7,55, 0,00] puan. Düzelen / bozulan sayıları 6 / 16, 14 / 14 ve 3 / 17. Temiz performansın korunduğu sonucunu çıkarmıyoruz.

[Inference/Open] Kısmi gözlemdeki en açık yerel sorun, ShapeNet Occlusion ve LiDAR'da P8 PM eksi G8 PM −0,91 [−1,56, −0,26] puan. Aynı iki türde U8 PM'ye göre fark −0,39 [−1,69, 0,91]. Üç kümede ortak bir zarar veya yönlü eşleşme kaynaklı bir neden saptanmadı. Bu iki türün ShapeNet'teki yedi net kaybını tamamen gidermek 15 türde yalnız +0,12 puan eder. Bu aşamada yeni yöntem açmıyoruz. Gelecekte karşılıklı destek sınanırsa aynı tutulan eşleşme sayısıyla tek yön, çift yön ve rastgele azaltma kontrolleri gerekir.


## Gecikme, bellek ve SCD

[Run] İki T4'ten eşit sayıda ölçüm. Süreler ms. Tek nesnedeki B1, 15 tür × 6 ayrı nesne. B16, 15 tür × iki ayrı blok. Her yöntem ve kümede 90 B1 ve 30 B16 süre ölçümü. p50 ve p95 bir partinin gecikmesi. B16 örnek başı, parti ortalamasının 16'ya bölümü. Bellek her koşulda görülen en yüksek PyTorch tahsisi. Eşleşme, geri yayılım ve güncelleme toplamı SCD sütununda. Bu bölümlerin süreleri aynı girişlerle ayrı bir geçişte ölçüldü.

| Küme | B | Karar | Ortalama | p50 | p95 | Örnek başı | MiB | SCD | Geri yayılım |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| ModelNet | 1 | N5 son | 1025,32 | 1029,86 | 1064,42 | 1025,32 | 1157,31 | 557,16 | 551,55 |
| ModelNet | 1 | G8 PM | 1810,45 | 1812,57 | 1877,51 | 1810,45 | 1157,43 | 886,76 | 877,08 |
| ModelNet | 1 | P8 PM | 928,44 | 923,39 | 978,17 | 928,44 | 947,26 | 11,20 | 0,00 |
| ModelNet | 16 | N5 son | 8964,50 | 8966,71 | 9380,13 | 560,28 | 7603,51 | 4704,05 | 4694,95 |
| ModelNet | 16 | G8 PM | 15531,71 | 15518,63 | 16254,61 | 970,73 | 7932,00 | 7533,07 | 7518,33 |
| ModelNet | 16 | P8 PM | 8021,03 | 8019,99 | 8329,39 | 501,31 | 6105,31 | 15,32 | 0,00 |
| Scan | 1 | N5 son | 1020,89 | 1023,38 | 1057,43 | 1020,89 | 1157,28 | 556,06 | 550,46 |
| Scan | 1 | G8 PM | 1802,09 | 1808,87 | 1863,23 | 1802,09 | 1157,40 | 886,00 | 876,34 |
| Scan | 1 | P8 PM | 925,75 | 925,74 | 970,07 | 925,75 | 959,32 | 11,15 | 0,00 |
| Scan | 16 | N5 son | 9026,70 | 9005,93 | 9457,64 | 564,17 | 7603,48 | 4720,06 | 4710,82 |
| Scan | 16 | G8 PM | 15721,71 | 15706,14 | 16512,99 | 982,61 | 7931,98 | 7569,26 | 7554,47 |
| Scan | 16 | P8 PM | 8198,02 | 8186,01 | 8562,38 | 512,38 | 6298,67 | 15,97 | 0,00 |
| ShapeNet | 1 | N5 son | 1023,05 | 1029,13 | 1059,96 | 1023,05 | 1157,32 | 557,93 | 552,13 |
| ShapeNet | 1 | G8 PM | 1807,74 | 1810,17 | 1875,50 | 1807,74 | 1157,44 | 887,79 | 878,02 |
| ShapeNet | 1 | P8 PM | 923,01 | 920,65 | 959,22 | 923,01 | 947,27 | 11,43 | 0,00 |
| ShapeNet | 16 | N5 son | 8967,57 | 8949,29 | 9385,00 | 560,47 | 7603,52 | 4717,93 | 4708,87 |
| ShapeNet | 16 | G8 PM | 15546,35 | 15545,20 | 16229,28 | 971,65 | 7932,02 | 7553,87 | 7539,36 |
| ShapeNet | 16 | P8 PM | 8017,88 | 8013,45 | 8327,89 | 501,12 | 6105,32 | 15,49 | 0,00 |

[Run] Her B1 ve B16 profilinde denoiser / decoder / sınıflandırıcı / geri yayılım çağrı sayıları N5 son için 5 / 1 / 1 / 5, G8 PM için 8 / 4 / 4 / 8, P8 PM için 8 / 4 / 4 / 0. B1'de G8'in 876–878 ms geri yayılımı kalktı. SCD süresi B1'de %98,71–98,74, B16'da %99,79–99,80 azaldı. N5 sona karşı uçtan uca B16 tasarrufu sırasıyla %10,52 / %9,18 / %10,59. Bu sonuçlar T4'e özgü. [Ayrı kart sonuçları](evidence/lion_paper_20261226/validation_20261228/timing.csv) da aynı yönde.

[Run/Open] Aynı saklanmış skorlardan GPU ve CPU kararları 5.130/5.130 aynı. Yeni hesapla zamanlanan geçiş ve ayrı CUDA ölçümü arasında 5/5.130 karar değişti. B16 süre geçişi ile eşli üretim geçişi arasında 3/4.320 değişiklik var. Bunlar ayrı çıkarımlar. Tam deterministik çalışma savı yok. Ana doğruluklar her zaman önceden belirlenen eşli bloklardan. Üç tohumda yerel kaynağın kendi kararlarında değişiklik yok. ShapeNet'te tam kaynak ile 128 satırın 16 koşul × üç tekrardaki 6.144 ham okumasının en büyük mutlak logit farkı 0.

## Yayın değerlendirmesi

[Inference] [ICHORA 2027 değerlendirmesini](lion_adaptive_pm_20261227.md#ichora-2027-için-ara-hakem-değerlendirmesi) yöntem ve bulgular açısından güçlendiren iki sonuç var. N5'e göre hedef üç ayrı panelde de geçildi. Aynı N ve PM ile iki farklı parti boyutunda süre yaklaşık yarıya indi. [Hakem formundaki](https://ichoracongress.com/review_form.pdf) yöntem, bulgu ve özgünlük başlıklarına göre değerlendirmem **büyük düzeltme**. Bu bir iç değerlendirme. Eşikler çalışmaya ait.

- [Inference] En güçlü sav, LION'un yerel temiz tahminindeki kırpılmış SCD düzeltmesini DDIM'e taşımanın, denoiser geri yayılımını kaldırarak bu donanımda süreyi kısaltması. [Öncüller](lion_gradient_free_prior_20261227.md) nedeniyle PM, proksimal çözüm veya gradyansız Chamfer için tek başına yenilik iddiası yok. G8 ile P8'de stil güncellemesi de değişiyor. [Önceki stil kontrolü](lion_backprop_20261227.md) ayrı kanıt olarak kalıyor.
- [Open] Eşit bütçede doğruluğun korunması Scan'de belirsiz. Sabit katsayının üzerine katkı, temiz performansın korunması ve özgün 3DD-TTA'yı geçtiği iddiası desteklenmedi. Bunları metinde sınırlamak gerekir.
- [Plan] Öncelik sabit G8 ve P8'i daha büyük, önceden ayrılmış bir Scan panelinde tekrar ölçmek. Sonra üç kümede kilitli tam karşılaştırma, temiz kayıp ve alt grupların ayrı raporlanması. Eski tam testler ve ShapeNet'in kaynak ölçümünde görülmüş satırları açıkça işaretle. Hangi yönde olursa olsun yeni kanıt karşısında aynı eşiği koru.


## Çıkarım öncesi karar

[User report/Plan] 28 Aralık 2026. [Devir talimatı](plans/lion_handoff_20261228.md) ve [kaynak teslimi](lion_source_20261228.md) sonrasında aynı `research/lion-paper-20261226` dalında devam. Kaynak sonuçları `4d41efd0250d3e37550cfda66ccab095f76430ba` ile `origin/thesis-integration` üzerine alındı. Yazarların bildirilen kaynağıyla tam eşlik sağlanmadığı için kıyaslar aynı yerel girdilerle sınırlı. 3DD-TTA'nın basılı toplamına karşı başarı iddiası kurulamaz. P8 PM ayarları bu ölçümlere göre değiştirilmedi.

[Code] [Dışlamalar ve kimlikler](evidence/lion_paper_20261226/source_20261228/reserved.json) kaynak çıkarımından önce `23d61fd` ile ayrıldı. [Hazır 128'lik paneller](evidence/lion_paper_20261226/validation_20261228/prepared.json) `f111f1d`. ModelNet40 ve ScanObjectNN OBJ_BG eğitim girdileri, ShapeNet-C hazır pakette test satırları. Etiketler yerelde. Üç panelin sınıf dağılımı farklı. ShapeNet-C kaynak ölçümü tüm satırları gördü. ModelNet ve Scan'de daha önce tam test yapıldı. Bu karşılaştırma düzey 1 genişletilmiş pilot. Özgün nesne, ön eğitim, sahne veya CAD bağımsızlığı iddiası yok. [Kaynak raporundaki Open3D uyarısı ve seyrek kamera örnekleri](lion_source_20261228.md#doğrulama-için-ayrılan-girişler) korunuyor.

[Code/Plan] [Kayıt](evidence/lion_paper_20261226/validation_20261228/registration.json) · [Paket](evidence/lion_paper_20261226/validation_20261228/pack.py) · [İşçi](evidence/lion_paper_20261226/validation_20261228/worker.py). 27 Aralık'taki doğrulanmış pilot betiği ve çalışma ZIP'i temel alındı. Point-MAE, LION all55 raw, eval, EMA kapalı. Beş yörünge. Yerel N5 gradyan γ=η=0,01, G8 γ=0,03 ve η=0,003, P8 τ=0,1, aynı eşleşme kuralıyla sabit katsayı F8, düzeltmesiz U8. SCD p=0,95. Background dahil tüm 15 türde sabit adım, şiddet 5. Temiz ayrı. Adaylara etiket, tür veya kamera bilgisi verilmez. Aynı blokta kodlanmış stil, yerel latent ve gürültü korunur. Sıra dönüşümlü. Tohum 0, 1, 2 için çekim anahtarı 100.000 × tohum + sıfır tabanlı blok başlangıcı. Her N'de tüm kollar aynı çekimi kullanır.

[Plan] Her yörüngede son karar, olasılık ortalaması PM (N5 için 2/3/4/son, N8 için 2/4/6/son) ve aynı son buluttan dört FPS kararının olasılık ortalaması. 3 küme × 16 koşul × 128 nesne × 3 tohum = 18.432 eşli örnek. Kaynağın üç aynı okumasını bağımsız veri sayma. Tekrarlar nesne içinde tutulur. Fark, düzelen/bozulan kararlar, tür ve tohum sonuçları, 10.000 eşli bootstrap %95 aralık (20261226). Eşit tür ve tohum ağırlığı. Ana hedef her kümede P8 PM eksi N5 son yaklaşık +2 puan ve alt uç >0. G8 PM'e karşı eşit sekiz adımda B1 süre azalması ≥%15 ve doğruluk alt ucu >−0,30 puan. Diğer farklar tanısal. Ortak başarı için her küme ayrı koşulu sağlamalı. Yeni yöntem veya ayar taraması yok.

[Plan] Süreler her kümede, kart başına B1 için üç ayrı nesne (0–2 ve 16–18), B16 için bir farklı blok (0–15 ve 16–31), 15 bozulma. B1'de toplam 90, B16'da 30 parti/kol/küme. N5 son, G8 PM ve P8 PM. Isınma hariç. Her uçtan uca ölçümde baştan hazırlama, kodlama, örnekleme, çözme, sınıflandırma ve karar. CUDA senkronizasyonlu duvar saati, parti başına ortalama ve p50/p95, örnek başına süre, en yüksek tahsis edilmiş MiB. Ayrı geçişte CUDA olayları ve ileri çağrı kancaları. Denoiser, decoder, Point-MAE çağrıları, SCD eşleşmesi, geri yayılım ve güncelleme. SCD toplamı son üç sürenin toplamı. Ana tasarruf 100 × (1 − ortalama P8 / ortalama G8). Tekrarlı FPS kontrolünün maliyeti zamanlanan PM'ye eklenmez.

## GPU aşaması ve durma kuralları

[User report/Run/Plan] Kullanıcının devir yetkisi. Kaggle CLI 2.2.6, 07.59 UTC kalan kota 47,23/60 saat. Özel `batuhanorhon1/lion-validation-inputs-20261228` sürüm 1, 87.396.435 baytlık üç etiketsiz dosya hazır. Eski iki özel kaynaktan sadece dört ağırlık. Yerel kök `result/preparation/lion_validation_20261228/`. `batuhanorhon1/lion-validation-20261228` özel çevrimdışı betik, tek oturumda iki T4, dönüşümlü B16 bloklar. Başka oturum ve Colab kullanılmaz. 27 Aralık'taki ardışık 186 B16 blokta ortalama 48,62 s. Kart başına 576 blok yaklaşık 7,78 saat. Fazladan FPS kararları, iki boyutta zamanlama ve izler, kurulum ile kuyruk dışında 9–10,5 kota saati tahmini. Ek ücretli kaynak yok.

[Plan] Her kartın ilk iki B16 bloğuyla 574 kalan blok + 4.600 s için tahmin yap. 39.600 s yumuşak sınıra sığmazsa veya ilk tepe bellek cihazın %75'ini aşarsa o işçiyi durdur. Sert sınır 41.400 s. SHA-256, kimlik, duyarlık, iki T4, sayısal sonluluk, CUDA, sayaç veya durum özetleri başarısız olursa ilgili işi geçersiz say. Eksik sonucun maliyetini doğrulukla değiş tokuş etme. Her kartta her küme için 48 eşli, 15 B1 ve 15 B16 makbuzu. Tohum ve koşul başına 64'lü çıktıların her biri ayrı kaydedilir. İki işçi çıkar çıkmaz betik sonlanır. CLI ile kapanış ve kota doğrulanır. Puanlama sırasında GPU tutulmaz.

[Plan] Kesintide sürüm durumunu kontrol et. Çıktıları sürüm bazında indir. 468 makbuz, iki sıfır çıkış, girdi ve betik SHA-256, kimlikler, iki kart etkinliği, bağımsız sayım ve arşiv kontrolü olmadan tam sonuç ilan etme. Sorunu incelemeden yeniden gönderme. Kısmi bilimsel kayıtları koru. Yalnız eksik birimleri aynı koşullarda kurtar. Ortam değişirse ayrı raporla, zamanları farklı cihazlardan birleştirme.

```sh
B=result/preparation/lion_validation_20261228
kaggle kernels push -p "$B/science" --accelerator NvidiaTeslaT4 --timeout 41400
```

## Gerçekleşen koşu ve denetim

[Run] `research/lion-paper-20261226` ön kayıt ve paket `ddb37fe`, puanlayıcı `b7c14d7`. 28 Aralık 08.02 UTC'de Kaggle'a verilen `batuhanorhon1/lion-validation-20261228/1` özel ve çevrimdışı. 09.06 UTC'de iki T4 çalıştı. 3.375 örnekte ortalama kullanım %91,03 ve %98,45, iki kart birlikte etkin %92,24. İki kartta ilk iki blok sonrası kalan süre 31.627 ve 34.282 saniye öngörüldü. Tepe 7.932,4 MiB. [İşçi ve ortam kaydı](evidence/lion_paper_20261226/validation_20261228/report.json). Çalışma süresi 34.391 s (9 sa 33 dk). Kalan kota 47,23 → 37,68 saat. Önceki kaynak işi dahil toplam 9,78 kota saati. Colab kullanılmadı.

[Run] 18.36 UTC'de 465/468 bloktan sonra CLI oturumunun erişimi kesildi. İki işçinin başarıyla çıkmasıyla betik 18.39 UTC civarında sona erdi. Mevcut OAuth oturumu Kaggle SDK ile yenilendi. 18.54'te CLI üzerinden COMPLETE ve kalan kota, kalıcı günlükte iki sıfır çıkış ile son üç LiDAR kaydı doğrulandı. Yeni GPU gönderimi yok. 19.02 UTC'de 944 ham dosya indirildi. Kaggle'ın geri verdiği betiğin SHA-256 değeri, özel girdi listesi ve kayıt eşleşti. 468 makbuz ve 468 ayrı NPZ doğrulandı.

[Run] [İki kez NumPy sayımı](evidence/lion_paper_20261226/validation_20261228/score.py) bayt düzeyinde aynı. [Bağımsız PyTorch sayımı](evidence/lion_paper_20261226/validation_20261228/recount.py) 18.432 eşli girdiyi, tür ve tohum başına 144 satırı, 96 doğruluk, 114 fark ve 18 birleşik zaman satırını doğruladı. [Ek ayrımlar](evidence/lion_paper_20261226/validation_20261228/diagnostics.py) sonradan hesaplandı. Birincil sonuç veya seçim kuralı değişmedi.

[Run] [SHA-256 ve arşivler](evidence/lion_paper_20261226/validation_20261228/accepted.json). Ham iş `result/preparation/lion_validation_20261228/raw1/` ve `raw1.zip`. Dosya listesi `files1.json`, zaman blokları `analysis1/timing_blocks.csv`. Standart teslimler `result/{modelnet40_c,scanobjectnn_c,shapenet_c}/lion_paper/20261228-080207_lion-validation-20261228/` ve kardeş ZIP'leri. Ortak kodlamalı doğruluk çalışmasını yöntemlere maliyet olarak paylaştırmadık. Zamanlar ayrı `timing.csv` içinde. Yerel etiketler, ham skorlar, modeller ve geçici kontroller Git dışında.

[Run] Yerel denetimde ilgili LION, kaynak sınıflandırıcı, Scan üretimi, örnekleme, yörünge ve makbuz testlerinden 133 test ile 11 alt test geçti. Eski yeniden kodlama denetiminde Git dışındaki `pilot_extracted` arşivine bağlı bir test atlandı. Scan üretim testlerinde eski betiğin kaçış dizisiyle ilgili beş sözdizimi uyarısı görüldü.

### Arşivden tekrarlama

[Code] `panels.py` için ModelNet eğitim ZIP'i `dgcnn-gate-20261220` çalışma ağacında. Scan eğitim H5 ve PyGeM dizini `scan-development-20261219` ağacında. `SH`, `P` ve `X` yolları [kaynak tarifindekiyle](lion_source_20261228.md#tekrar) aynı. Mevcut üç doğrulanmış paketi ve kayıtları koru. Hazırlama satırları yalnız yeni boş bir hedefte üretimin kaydıdır. Tamamlanmış GPU işini yeniden gönderme.

```sh
export PYTHONPATH=.
P=result/preparation/lion_paper_20261226
PY=$P/venv/bin/python
T=result/preparation/lion_pilot3_20261227
B=result/preparation/lion_validation_20261228
V=knowledge/evidence/lion_paper_20261226/validation_20261228
# M="$R/dgcnn-gate-20261220/result/preparation/dgcnn_gate_20261220/modelnet40_ply_hdf5_2048.zip"
# PYTHONPATH=".:$X/deformation/PyGeM" "$P/train-env/bin/python" "$V/panels.py" "$B" "$M" "$X/sources/training_objectdataset.h5" "$SH"
# "$PY" "$V/pack.py" "$B" "$T"
OUT=$(mktemp -d "$B/verify.XXXXXX")
"$PY" "$V/score.py" "$B" "$B/raw1" "$OUT/check"
"$PY" "$V/recount.py" "$B" "$B/raw1" "$OUT/check"
"$PY" "$V/diagnostics.py" "$B" "$B/raw1" "$OUT/check"
diff -rq "$B/analysis1" "$OUT/check"
```
