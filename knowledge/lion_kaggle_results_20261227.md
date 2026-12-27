# LION’da Proximal SCD ve Probability Mean ne kazandırıyor?

27 Aralık 2026 · [Ön kayıt](lion_paper_protocol_20261226.md) · [Arşiv ve literatür](lion_paper_20261226.md) · [Deney kaydı](lion_kaggle_20261226.md) · [Tablolar](evidence/lion_paper_20261226/t4_20261227/)

**[Run/Inference] En güçlü bulgu, aynı sekiz adımda ve aynı dört okumada süre kazancı.** Point-MAE'de gradyanlı SCD + PM'ye göre proksimal SCD + PM tek girdide ModelNet40-C'de %49,32, ScanObjectNN-C'de %49,11 daha az zaman aldı. Doğruluk farkları +0,31 ve +0,47 puan. Alt sınırlar −0,25 ve −0,11 puan. Bu kontrol önceden belirlenen hız ve doğruluk kaybı sınırlarını iki kümede de geçti. Çokluğa göre değişen proksimal paydanın ayrıca üstünlük sağladığını gösteremedik.

**[Inference] Birincil beş adımlı karşılaştırma ortak eşiği geçmedi.** Proksimal PM, yerel 3DD-TTA'nın son kararına göre dört hücrenin üçünde açık artış verdi. ModelNet40-C ve Point-MAE'de yalnız +0,14 puan ve alt sınır −0,50. Uygulama adayı olarak proksimal N8 + PM, aynı yerel N5'e karşı dört hücrede de +1,39 ile +3,08 puan kazandırdı. Bu son kıyasta adım sayısı da değişti.

[Run] Her kümede eğitimden seçilmiş 80 nesne, 15 bozulmanın tamamı, şiddet 5, üç tohum, temiz örnekler ayrı. **Geliştirme sonucu.** Standart testte üstünlük veya yayımlanmış 3DD-TTA rakamlarının tekrarı iddia edilmiyor. ModelNet ve Scan kısaltmaları bu iki geliştirme panelini gösterir.

![Dört eşli kıyasta doğruluk farkları ve yüzde 95 güven aralıkları. Eşit N5'te üç, farklı bütçelerde dört hücrenin aralığı sıfırın üzerinde. N8'de iki tarafa da PM uygulanınca dört aralık sıfırı kapsıyor.](evidence/lion_paper_20261226/t4_20261227/figure.png)

## 1. Aynı beş adımda yerel 3DD-TTA'ya karşı

[Run] T5 yerel gradyanlı SCD'nin son kararı, P5 PM proksimal yörüngenin dört okuması. Doğruluk yüzde, farklar yüzde puan, köşeli parantezler %95 nesne bootstrap aralığı. D/B, adayın düzelttiği ve bozduğu karar sayısı. Tohum sütunları 0/1/2 farkları ve örnek standart sapması. Temiz farkı son sütunda, 15 türe katılmadı.

| Küme ve model | T5 | P5 PM | Fark [%95] | D/B | Tohumlar | SS | Temiz farkı [%95] |
|---|---:|---:|---:|---:|---:|---:|---:|
| ModelNet Point-MAE | 53,14 | 53,28 | +0,14 [−0,50 … 0,75] | 77/72 | +0,25 / −0,17 / +0,33 | 0,27 | +0,83 [−0,83 … 2,50] |
| ModelNet DGCNN | 58,86 | 60,03 | +1,17 [0,33 … 2,00] | 144/102 | +0,50 / +2,17 / +0,83 | 0,88 | +0,83 [−2,08 … 3,75] |
| Scan Point-MAE | 41,17 | 42,61 | +1,44 [0,67 … 2,33] | 75/23 | +1,75 / +1,08 / +1,50 | 0,34 | +2,08 [0,00 … 4,17] |
| Scan DGCNN | 41,25 | 42,64 | +1,39 [0,39 … 2,47] | 157/107 | +0,42 / +1,58 / +2,17 | 0,89 | +5,00 [2,08 … 8,33] |

[Run/Inference] Güçlü doğruluk iddiası için aynı adım sayısında dört hücrenin her birinde en az +1,00 puan ve pozitif alt sınır aradık. Hız ölçütü iki kümede Point-MAE için B1 süresinin en az %15 azalması ve doğruluk alt sınırının −0,30 puanın üstünde kalmasıydı. N5'te iki ölçüt de ModelNet Point-MAE nedeniyle karşılanmadı. Bu hücrede yedi türde artış, ikisinde eşitlik, altısında kayıp var. Net beş ek doğru kararın beşi de Background farkına denk geliyor. Diğer 14 türün toplamı sıfır. Özel N35 kaldırıldığı halde ortak üstünlük çıkmadı.

[Run] ModelNet DGCNN'de 11 türde artış ve dört türde düşüş var. Scan Point-MAE'de 11 türde artış ve dört türde düşüş, net 52 doğrunun 18'i Impulse. Scan DGCNN'de on türde artış, dört eşitlik, bir düşüş. Ek kazançlar Gaussian'da 14, Cutout'ta 11, Distortion'da altı kayıp. Her türün paydası 240.

## 2. Güncellemeyi ve okumayı ayırma

[Run] Her hücre adayın referansa göre eşli farkıdır. İlk dört satır PM ile kendi son kararını karşılaştırır. Sonraki satırlar aynı okuma kuralıyla güncellemeyi değiştirir. N8 gradyanlı yol ayarlanmış kontroldür. [Doğru sayıları ve tüm tek okumalar](evidence/lion_paper_20261226/t4_20261227/scores.csv) ile [eşli okuma farkları](evidence/lion_paper_20261226/t4_20261227/readouts.csv) ayrıca verildi.

| Fark, puan [%95] | ModelNet Point-MAE | ModelNet DGCNN | Scan Point-MAE | Scan DGCNN |
|---|---:|---:|---:|---:|
| N5 gradyan, PM − son | +0,78 [0,25 … 1,31] | +1,31 [0,56 … 2,11] | +0,75 [0,22 … 1,31] | +1,19 [0,42 … 2,03] |
| N5 proksimal, PM − son | +0,61 [−0,14 … 1,39] | +1,42 [0,61 … 2,28] | +0,03 [−0,39 … 0,44] | +0,78 [0,03 … 1,53] |
| N8 gradyan, PM − son | +1,31 [0,67 … 1,94] | +0,50 [−0,61 … 1,58] | +0,92 [−0,03 … 1,94] | +1,00 [0,14 … 1,89] |
| N8 proksimal, PM − son | +1,86 [1,14 … 2,64] | +0,44 [−0,42 … 1,36] | +1,31 [0,44 … 2,28] | +0,97 [−0,06 … 2,03] |
| N5 proksimal − gradyan, son | −0,47 [−1,22 … 0,28] | −0,25 [−1,19 … 0,64] | +1,42 [0,69 … 2,22] | +0,61 [−0,44 … 1,72] |
| N5 proksimal − gradyan, PM | −0,64 [−1,22 … −0,08] | −0,14 [−0,78 … 0,50] | +0,69 [0,11 … 1,31] | +0,19 [−0,64 … 1,08] |
| N8 proksimal − gradyan, son | −0,25 [−0,92 … 0,39] | +0,14 [−0,89 … 1,17] | +0,08 [−0,50 … 0,61] | +0,14 [−0,86 … 1,17] |
| N8 proksimal − gradyan, PM | +0,31 [−0,25 … 0,86] | +0,08 [−0,56 … 0,69] | +0,47 [−0,11 … 1,06] | +0,11 [−0,61 … 0,86] |
| N8 proksimal PM − gradyan son | +1,61 [0,92 … 2,31] | +0,58 [−0,53 … 1,61] | +1,39 [0,53 … 2,28] | +1,11 [0,14 … 2,14] |

[Inference] **En genel okuma kazancı gradyanlı N5 üzerinde.** PM eklemek dört hücrede de doğruluğu artırdı, bütün alt sınırlar pozitif. B1 süresi yaklaşık %25 uzadı. N5'te PM sabit tutulunca proksimal güncellemenin Point-MAE etkisi ModelNet'te negatif, Scan'de pozitif. Scan Point-MAE'de proksimal N5'in son kararı tek başına +1,42 puan, üzerine PM yalnız +0,03 puan verdi. ModelNet'te bu iki fark −0,47 ve +0,61. Aynı paket iki kümede farklı nedenlerle çalışıyor.

[Run/Inference] N8'de gradyanlı son karara karşı ModelNet DGCNN'in +0,58 puanı belirsiz. İki yönteme de PM uygulanınca tüm aralıklar sıfırı kapsıyor. N8 proksimalde logit ortalaması eksi PM sırasıyla −0,06, −0,25, −0,17, +0,31 puan. LM'ye geçmek için tutarlı kanıt yok.

### İki faktörün ana etkileri ve etkileşim

[Code] Güncelleme etkisi proksimal eksi gradyan farkının iki okuma düzeyindeki ortalaması. Okuma etkisi PM eksi son farkının iki güncellemedeki ortalaması. Etkileşim, proksimal yoldaki PM kazancı eksi gradyanlı yoldaki PM kazancı.

| Fark, puan [%95] | ModelNet Point-MAE | ModelNet DGCNN | Scan Point-MAE | Scan DGCNN |
|---|---:|---:|---:|---:|
| N5 güncelleme | −0,56 [−1,12 … −0,03] | −0,19 [−0,81 … 0,39] | +1,06 [0,44 … 1,74] | +0,40 [−0,43 … 1,32] |
| N5 okuma | +0,69 [0,18 … 1,24] | +1,36 [0,76 … 1,99] | +0,39 [0,00 … 0,81] | +0,99 [0,38 … 1,64] |
| N5 etkileşim | −0,17 [−0,94 … 0,58] | +0,11 [−0,92 … 1,17] | −0,72 [−1,25 … −0,22] | −0,42 [−1,28 … 0,47] |
| N8 güncelleme | +0,03 [−0,44 … 0,50] | +0,11 [−0,57 … 0,81] | +0,28 [−0,21 … 0,75] | +0,12 [−0,58 … 0,85] |
| N8 okuma | +1,58 [0,99 … 2,19] | +0,47 [−0,40 … 1,35] | +1,11 [0,26 … 2,07] | +0,99 [0,21 … 1,78] |
| N8 etkileşim | +0,56 [−0,17 … 1,28] | −0,06 [−1,03 … 0,94] | +0,39 [−0,20 … 1,00] | −0,03 [−1,11 … 1,06] |

[Inference] N8'de proksimal yola özgü bir PM kazancı gösterilemedi. N5'te Scan Point-MAE etkileşimi negatif. İki parçanın bağımsız katkıları her koşulda toplanamaz.

## 3. Dört kararı yörüngeden mi, son buluttan mı almalı?

[Run] **Ön kayıtlı mekanizma sorusu.** Proksimal N8'in 2/4/6/son okumaları ile aynı son buluttan dört farklı FPS başlangıcı karşılaştırıldı. Her ikisinde dört sınıflandırma var. Düzeltilmiş son bulutun ilk okuması ortak.

| Küme ve model | FPS4 | PM | Fark [%95] | D/B | Tohumlar | SS | Temiz farkı [%95] |
|---|---:|---:|---:|---:|---:|---:|---:|
| ModelNet Point-MAE | 54,67 | 56,22 | +1,56 [0,69 … 2,47] | 94/38 | +1,08 / +1,42 / +2,17 | 0,55 | +0,00 [−1,67 … 1,67] |
| ModelNet DGCNN | 60,64 | 60,50 | −0,14 [−1,03 … 0,75] | 90/95 | −0,08 / +0,33 / −0,67 | 0,50 | −1,25 [−4,58 … 1,26] |
| Scan Point-MAE | 42,67 | 43,81 | +1,14 [0,25 … 2,11] | 82/41 | +1,33 / +1,42 / +0,67 | 0,41 | −0,42 [−2,92 … 1,67] |
| Scan DGCNN | 42,14 | 42,64 | +0,50 [−0,61 … 1,67] | 109/91 | +0,58 / +0,42 / +0,50 | 0,08 | +1,25 [−0,83 … 3,33] |

[Run/Inference] Point-MAE'de iki kümede de PM önde. ModelNet'te 13 türde artış, birinde eşitlik, birinde düşüş var. Scan'de beş türde artış, üç eşitlik ve yedi düşüş var. Gaussian ve Uniform ayrı ayrı 21 ek doğru üretiyor, kalan 13 türün neti −1. DGCNN'in iki aralığı da sıfırı içeriyor. Bu yüzden farklı zamanlardan okuma avantajının bütün mimarilere ve bozulmalara yayıldığı söylenemez. PM, FPS4'e göre B1'de %23,13 ve %23,12, B16'da %27,34 ve %26,63 daha uzun sürdü.

## 4. Çokluğa bağlı düzeltme gerekli mi?

[Run] N8 ve PM sabit. Sabit adım her adımda aynı komşu seçme ve kırpma kuralını kullanıyor. İki serbest yörüngenin komşuları sonraki adımlarda ayrılabilir. Ayrıca proksimal yolun her durumunda aynı indeks ve maskelerde alternatif sabit adım hesaplandı.

| Fark, puan [%95] | ModelNet Point-MAE | ModelNet DGCNN | Scan Point-MAE | Scan DGCNN |
|---|---:|---:|---:|---:|
| Proksimal − sabit | +0,00 [−0,50 … 0,47] | +0,14 [−0,47 … 0,72] | +0,17 [−0,17 … 0,53] | +0,22 [−0,39 … 0,86] |
| Proksimal − düzeltmesiz | +0,64 [−0,22 … 1,53] | +1,19 [0,44 … 1,92] | +2,39 [1,31 … 3,53] | +1,25 [0,25 … 2,33] |
| Proksimal − yalnız yerel türev | +0,03 [−0,56 … 0,58] | +0,36 [−0,33 … 1,03] | +0,31 [−0,11 … 0,78] | +0,11 [−0,58 … 0,81] |
| Stil sabit − tam gradyan | +0,22 [−0,08 … 0,53] | −0,39 [−0,92 … 0,14] | +0,14 [−0,19 … 0,47] | +0,06 [−0,58 … 0,67] |

[Run] [Sabit eşleşmeli alt problemde](lion_paper_20261226.md#düzeltme-hangi-problemi-çözüyor) iki adım çokluk 2'de örtüşür. Bozulmuş girdilerde 225 blok × 8 adım üzerinden çokluğu 2'den farklı noktaların ortalama payı ModelNet'te %77,11 ve Scan'de %80,65. En büyük çokluk 85 ve 63. Blok-adım çiftlerinin 468 ve 1.168'inde en az bir noktada 14 aşıldı. Aynı eşleşmede iki güncellemenin ortalama RMS farkı 0,001158 ve 0,001346, proksimal hareketin ortalama RMS'i 0,008007 ve 0,008037.

[Inference] Sabit ve proksimal düzeltmeler geometrik olarak ayrılıyor. PM doğruluğunda tüm farklar 0 ile +0,22 puan arasında ve tüm aralıklar sıfırı içeriyor. ModelNet Point-MAE'de 40 düzelen ve 40 bozulan karar birbirini götürüyor. Hiç düzeltme yapmamaya göre üç hücrede olumlu kanıt var. Bunun ne kadarının çokluğa göre ölçeklemeden geldiği belirsiz.

## 5. Süre kazancı nereden geliyor?

[Run] **Shape Latent güncellemesini kapatmak tek başına hız kazandırmadı.** Kontrol, ilk şekil latentinden türetilen koşullayıcı stili sabit bırakır. Decoder tüm kollarda özgün şekil latentini görür. Aşağıda her satırdaki yüzde, o satırın ilk yöntemine göre süre azalmasıdır. Her karşılaştırmada N8 ve PM aynıdır. Negatif değer, sürenin uzadığını gösterir.

| Değişiklik | ModelNet B1 | ModelNet B16 | Scan B1 | Scan B16 |
|---|---:|---:|---:|---:|
| Stil adımını kapat, türevini hesapla | −0,04 | −0,07 | ≈0,00 | −0,03 |
| Stil türevini de kaldır | +1,90 | +1,05 | +1,79 | +1,35 |
| Yerel geri yayılım yerine proksimal düzeltme | +48,80 | +48,76 | +48,43 | +46,66 |
| Yerel geri yayılım yerine sabit düzeltme | +48,56 | +48,75 | +48,29 | +46,62 |
| Sabit adım → proksimal adım | +0,45 | +0,02 | +0,28 | +0,07 |
| Düzeltmesiz → proksimal adım | −0,87 | −0,13 | −0,80 | −0,05 |

[Run/Inference] B1'de tam pilot gradyanından proksimal yola geçiş ModelNet'te 894,08 ms ve Scan'de 900,29 ms kazandırdı. Bunun 860,76 ve 867,75 ms'lik bölümü, stil zaten sabitken ve türevi kapalıyken gerçekleşti. Bu son geçişte denoiser üzerinden yerel geri yayılım kalkıyor, düzeltme kuralı ve DDIM'e aktarımı da değişiyor. **B1’de ölçülen toplam süre farkının yaklaşık %96’sı bu geçişte ortaya çıktı.** B16'da karşılıkları %98,01 ve %97,21. Bunlar ardışık uygulama farkları. Geri yayılımın tek başına maliyeti ayrıca ölçülmedi. Sabit adım da neredeyse aynı hızda. Çokluk paydasına özgü hız kazancı savunulamaz.

[Run] İlk zaman tahminleri yalnız Upsampling ısınmasına dayanıyordu. Aşağıda ısınma hariç her bozulmanın ilk örneği veya ilk 16 örneği kullanıldı. Yalnız Point-MAE, tohum 0, üç dönen sıra. Yeni ön işleme, kodlama, önsel, yönlendirme, decoder, FPS, sınıflandırma ve karar dahil. CUDA eşzamanlandı, dosya yazımı hariç. **B1 tek örnek gecikmesi, B16 toplam sürenin 16'ya bölümü.** Her sütunda 15 tür ortalamalarının üç tekrarı üzerinden ms/girdi ± örnek standart sapması ve en yüksek tahsis edilmiş tensör belleği (MiB) veriliyor. Tekrarlar yeni nesneler veya bağımsız tohumlar sağlamaz.

| Yöntem | ModelNet B1 | ModelNet B16 | Scan B1 | Scan B16 |
|---|---:|---:|---:|---:|
| N5 gradyan son | 1009,81 ± 1,57 / 1166 | 578,18 ± 0,71 / 7612 | 1029,84 ± 0,83 / 1166 | 564,09 ± 0,43 / 7612 |
| N5 proksimal son | 464,04 ± 1,31 / 956 | 268,89 ± 0,35 / 6112 | 475,04 ± 1,72 / 968 | 272,28 ± 0,19 / 6305 |
| N5 gradyan PM | 1264,95 ± 1,99 / 1166 | 703,71 ± 2,85 / 7940 | 1289,71 ± 0,87 / 1166 | 697,83 ± 0,19 / 7940 |
| N5 proksimal PM | 718,86 ± 5,75 / 956 | 394,06 ± 0,84 / 6114 | 736,96 ± 4,10 / 968 | 406,62 ± 0,29 / 6307 |
| N8 gradyan son | 1527,83 ± 2,49 / 1166 | 874,64 ± 0,93 / 7612 | 1552,69 ± 6,02 / 1166 | 850,06 ± 0,31 / 7612 |
| N8 proksimal son | 646,94 ± 4,10 / 956 | 379,59 ± 0,44 / 6112 | 663,42 ± 3,81 / 968 | 383,57 ± 0,33 / 6305 |
| N8 gradyan PM | 1782,42 ± 2,64 / 1166 | 996,14 ± 1,29 / 7940 | 1815,66 ± 5,35 / 1166 | 984,55 ± 0,97 / 7940 |
| N8 pilot tam PM | 1797,33 ± 3,99 / 1166 | 996,29 ± 1,68 / 7941 | 1824,31 ± 5,86 / 1166 | 983,98 ± 0,93 / 7941 |
| N8 stil sabit PM | 1798,12 ± 2,35 / 1166 | 996,95 ± 1,78 / 7941 | 1824,37 ± 4,64 / 1166 | 984,23 ± 0,93 / 7941 |
| N8 yerel türev PM | 1764,01 ± 2,93 / 1084 | 986,52 ± 2,04 / 6494 | 1791,77 ± 5,42 / 1084 | 970,96 ± 0,48 / 6494 |
| N8 sabit adım PM | 907,33 ± 3,56 / 956 | 505,62 ± 0,76 / 6114 | 926,58 ± 5,33 / 968 | 518,32 ± 0,19 / 6307 |
| N8 proksimal PM | 903,25 ± 1,66 / 956 | 505,54 ± 0,57 / 6114 | 924,02 ± 6,04 / 968 | 517,94 ± 0,11 / 6307 |
| N8 düzeltmesiz PM | 895,48 ± 1,04 / 956 | 504,89 ± 0,75 / 6111 | 916,68 ± 0,86 / 968 | 517,70 ± 0,19 / 6305 |
| N8 proksimal FPS4 | 733,60 ± 2,91 / 956 | 397,01 ± 0,88 / 6112 | 750,50 ± 3,51 / 968 | 409,01 ± 0,10 / 6305 |

[Code] CSV'de N5 son ve PM yolları `T5`, `P5`, `T5_PM`, `P5_PM`. N8 gradyan son ve PM `T8`, `gradient`, proksimal son ve PM `prox_terminal`, `cheap`. Mekanizma kontrolleri `full`, `style_frozen`, `local_only`, `fixed`, `unguided` ve `terminal4`. Aynı ayarlı `gradient` ve `full` iki kod yolu. Birincisi yerel 3DD-TTA akışını, ikincisi stil kontrolleriyle aynı örnekleyiciyi kullanır.

| Referans → aday, süre azalması (%) | ModelNet B1 | ModelNet B16 | Scan B1 | Scan B16 |
|---|---:|---:|---:|---:|
| N5 gradyan son → N5 proksimal PM | +28,81 | +31,84 | +28,44 | +27,92 |
| N5 gradyan son → N5 proksimal son | +54,05 | +53,49 | +53,87 | +51,73 |
| N5 gradyan PM → N5 proksimal PM | +43,17 | +44,00 | +42,86 | +41,73 |
| N8 gradyan son → N8 proksimal PM | +40,88 | +42,20 | +40,49 | +39,07 |
| N8 gradyan son → N8 proksimal son | +57,66 | +56,60 | +57,27 | +54,88 |
| N8 gradyan PM → N8 proksimal PM | +49,32 | +49,25 | +49,11 | +47,39 |
| N5 gradyan son → N8 proksimal PM | +10,55 | +12,56 | +10,28 | +8,18 |

[Inference] N8'de Point-MAE için hem son karara hem aynı PM'ye karşı hız ve doğruluk alt sınırı koşulları sağlandı. N5'te ModelNet Point-MAE alt sınırı tek son okumaya karşı −0,50, eşit PM'ye karşı −1,22 puan. Daha kısa süre, bu riski gidermez.

## 6. Pratik seçim ve makale kararı

[Run] **Farklı adım bütçeleri.** Yerel N5 son kararından proksimal N8 + PM'ye geçince adım sayısı, başlangıç gürültü düzeyi, yönlendirme ve okuma birlikte değişir. Aşağıdaki kıyas, bu geliştirme panelinde ölçülen toplam farkı gösterir.

| Küme ve model | T5 | P8 PM | Fark [%95] | D/B | Tohumlar | SS | Temiz farkı [%95] |
|---|---:|---:|---:|---:|---:|---:|---:|
| ModelNet Point-MAE | 53,14 | 56,22 | +3,08 [2,00 … 4,19] | 177/66 | +3,08 / +2,67 / +3,50 | 0,42 | +0,83 [−1,25 … 3,33] |
| ModelNet DGCNN | 58,86 | 60,50 | +1,64 [0,06 … 3,22] | 206/147 | +1,75 / +1,83 / +1,33 | 0,27 | +0,00 [−4,58 … 4,17] |
| Scan Point-MAE | 41,17 | 43,81 | +2,64 [1,22 … 4,22] | 153/58 | +2,67 / +3,17 / +2,08 | 0,54 | +0,42 [−2,50 … 2,92] |
| Scan DGCNN | 41,25 | 42,64 | +1,39 [0,14 … 2,69] | 211/161 | +1,25 / +1,42 / +1,50 | 0,13 | +3,75 [0,83 … 7,08] |

[Run] Her üç tohumda dört hücrenin tamamında fark pozitif. B1'de %10,55 ve %10,28 azalma var, %15 sınırı aşılmadı. ModelNet DGCNN'de 59 net ek doğrunun 43'ü Impulse. Scan Point-MAE'de 95 net ek doğrunun 79'u Gaussian, Impulse ve Uniform toplamı. Background'da sırasıyla +12, +3, +7 ve −8 net karar var. Bu tür başına özel işlem seçilmedi.

[Inference] **Önerilen iddia.** LION'un yerel temsilinde, tahmin edilmiş gürültüyü sabit tutan ve denoiser geri yayılımını kaldıran SCD güncellemesi, aynı sekiz adımlı dört okumalı gradyanlı akışa göre Point-MAE geliştirme deneylerinde tek örnek süresini yaklaşık yarıya indirdi. Proksimal kapalı form, eşleşme ve kırpma maskeleri sabitken karesel alt problemi çözüyor. Sabit adıma göre ek sınıflandırma katkısı belirsiz. PM'nin aynı sayıda son bulut okumasına karşı avantajı Point-MAE'de gözlendi. DGCNN'e genellemek için kanıt yetersiz.

[Inference] Ayrı makalenin odağı bu verimlilik ve mekanizma karşılaştırması olmalı. [GSD esinli spektral ekler](lion_next_tests_20261226.md#3-hangi-eski-yöntem-geri-dönmeli) için tutarlı ek kazanç bulunmamıştı. Bu koşuda GSD, CloudFixer XYZ, sıfır gürültü ve PCA kullanılmadı. İki çalışmanın ortak veri, sınıflandırıcı ve tez altyapısı açıklanmalı. SCD, proksimal cebir ve olasılık ortalaması için [öncelik sınırları](lion_paper_20261226.md) sürüyor. Mevcut geliştirme sonuçları tek başına bağımsız yöntem makalesini göndermek için yeterli görünmüyor.

[Open] Bir sonraki doğrulama için tek adayı N8, τ=0,1, p=0,95, 2/4/6/son PM olarak sabit tut. Asgari kontroller aynı N8 gradyan PM, aynı N8 sabit adım PM, dört son FPS ve pratik N5 son karar. Etkileşimleri incelemek için dört okumadan son kararı da say. Daha önce bakılmamış nesnelerde, mümkünse eğitimle örtüşmeyen bir bölümde sınanmalı. Daha önce taranmış standart testlerde yapılacak karşılaştırma keşif geçmişiyle açıklanmalı. İki kümenin herhangi birinde Point-MAE B1 tasarrufu %15'in altında veya doğruluk alt ucu −0,30 puan ve altındaysa eşit N8 hız savı bırakılır. Yeni bir GPU çalışması başlatılmadı.

## 7. Sayısal denetim ve sınırlar

[Run] İlk temiz blok tekrarında 512 nihai kararda değişim yok. 1.664 tekil görünümden birinde sınıf değişti. En büyük mutlak logit farkı 2,590. Temiz dahil bütün bloklarda aynı ayarlı `full` ve `gradient` yollarında 15.360 PM kararının 32'si, 61.440 görünümün 169'u farklı. `local_only` ve `style_frozen` arasında 29 PM kararı ve 175 görünüm farklı. Bu iki kontrolün en büyük mutlak logit farkları 7,672 ve 11,581. Bu nedenle bazı küçük farklar sayısal oynaklıkla karışabilir. CUDA'da birebir tekrarlanabilirlik sağlanmadı.

[Run] 2.688 zamanlama satırında 22.848 GPU kararının tamamı saklanan logitlerden CPU float64 ile doğrulandı. İki ana karşılaştırma, iki başlık ve iki koşul grubu her iki kümede ayrı bir CPU sayımıyla da tekrarlandı. 16 eşli fark, aralık ve düzelen/bozulan sayıları uydu. Aynı kayıtlar üzerinde PyTorch float32 ve float64 ile hesaplanan 46.080 ortalama kararında değişiklik olmadı. Bu kontrol yeni bir model çalıştırması sayılmaz. İki ayrı yerel analizde on CSV ve rapor bayt düzeyinde eşleşti.

## 8. Yöntem ve yeniden sayım

[Code/Run] Çalışma ağacı `3DD-TTA-worktrees/lion-paper-20261226`, dal `research/lion-paper-20261226`. [r2 ön kaydı](lion_paper_protocol_20261226.md), [işletim ve GPU kullanımı](lion_kaggle_20261226.md), [girdiler](evidence/lion_paper_20261226/kaggle_inputs.json) ve [Kaggle sürümleri](evidence/lion_paper_20261226/kaggle_submission.json). Çalıştırıcı `6a07f72`, kabul `fb9baf3`, puanlama `bf69d7f`. Kaggle v1 özel, çevrimdışı, iki T4. ModelNet40-C daima kart 0, ScanObjectNN-C kart 1. Kümeler arasında donanım etkisi ayrıştırılamaz. Karşılaştırmalar aynı kartta.

[Code] [Eğitim panelleri](evidence/lion_paper_20261226/panel.json) 20261226 seçimiyle önceki kayıtlı geliştirme kimlikleri dışlanarak oluşturuldu. ModelNet40'ta 40 sınıftan ikişer, ScanObjectNN'de 15 sınıftan beş veya altışar nesne var. Bozulma üretim tohumu 20261219. Occlusion ve LiDAR için eğitim noktalarından yaklaşık yüzey kullanıldı. Kaynak modeller eğitim nesnelerini görmüş olabilir. Şiddet 5'te 15 türün her biri 1/15 ağırlıklı. Temiz koşul ayrı. Bozulma kimliği, etiket veya değerlendirme sonucu yöntem seçimine girmedi. N35 kullanılmadı.

[Code] [Çalıştırıcı](../scripts/run_lion_paper.py) B16'da her blok için bir kez kodlama yapar. Dokuz yörüngede aynı `z₀`, `h₀`, gürültü ve hazırlık sonrası RNG geri yüklenir, durum özetleri kontrol edilir. EMA kapalı LION all55, DDIM100 son N, son alfa 1, kırpma 0,95, ilk şekil latentiyle decoder. Yerel 3DD-TTA N5'te γ=η=0,01. Gradyanlı N8'de γ=0,03 ve η=0,003. Proksimal τ=0,1. N5 PM, 2/3/4 ve düzeltilmiş son tahmini kullanır. N8 PM, 2/4/6 ve son tahmini kullanır. İlk üç okuma o adımın düzeltmesi öncesinde. PM sınıf olasılıklarından, LM logitlerden eşit ortalama alır. FPS4 aynı son bulutta bir ortak ve üç farklı başlangıçla örneklenmiş noktalardan olasılık ortalaması alır.

[Run] İlk doğruluk bloğunda her yörünge için 5 veya 8 önsel, dört decoder ve iki sınıflandırıcının her birinde yedi çağrı doğrulandı. Ortak son karar bir kez saklandı. Gerçek kullanımda tek karar için bir decoder ve bir sınıflandırma, PM için dört ve dört, FPS4 için bir ve dört çağrı gerekir. İki başlık aynı geometrilerden beslendi.

[Code] Her başlık ve yörünge için 80 × 15 × 3 = 3.600 bozulmuş, 80 × 3 = 240 temiz karar. Tohumlar 0, 1, 2. Ayrı nesne sayısı küme başına 80. Eşli %95 aralıklar aynı nesnenin bütün bozulmalarını ve tohumlarını birlikte taşıyan 10.000 bootstrap örneğinin %2,5 ve %97,5 yüzdelikleri, tohum 20261226. Çoklu karşılaştırma düzeltmesi uygulanmadı. Düzelen ve bozulan sayıları karar sayısıdır. Yalnız iki ana karşılaştırma öncelikli. Sıfırı içeren aralık eşdeğerliği göstermez.

[Run] Tek seferlik tam teslim `result/preparation/lion_paper_20261226/kaggle/delivery-submission/raw/` içinde. Her iki veri kümesinin ayrı yerel arşivi `result/{modelnet40_c,scanobjectnn_c}/lion_paper_20261226/lion-dev-20261226-t4/` ve aynı adlı ZIP. Ortak günlük ve GPU ölçümleri iki arşivde de bulunuyor. [Teslim özeti](evidence/lion_paper_20261226/t4_20261227/archives.json) ve [tablo özetleri](evidence/lion_paper_20261226/t4_20261227/report.json) bu kopyaları bir kez sayar. Yalnız toplulaştırılmış kanıt Git'te. Yerelde Python 3.12.10 ve NumPy 1.26.4 ile, GPU açmadan ve boş çıktı dizinini kullanarak yeniden ürettik.

```sh
P=result/preparation/lion_paper_20261226
D=$P/kaggle/delivery-submission
export PATH="$PWD/$P/venv/bin:$PATH"
python scripts/check_lion_kaggle.py "$D/raw"
tmp=$(mktemp -d)
python scripts/report_lion_kaggle.py "$D/raw" "$tmp/recount"
diff -rq "$D/analysis" "$tmp/recount"
```

[Code] [Doğruluk ve yedi okuma](evidence/lion_paper_20261226/t4_20261227/scores.csv), [koşul sayıları](evidence/lion_paper_20261226/t4_20261227/conditions.csv), [eşli etkiler](evidence/lion_paper_20261226/t4_20261227/effects.csv), [koşul farkları](evidence/lion_paper_20261226/t4_20261227/condition_effects.csv), [okuma farkları](evidence/lion_paper_20261226/t4_20261227/readouts.csv), [süreler](evidence/lion_paper_20261226/t4_20261227/timing.csv) ve [ilk blok](evidence/lion_paper_20261226/t4_20261227/audit.csv). `scores.csv` içinde `order` sütunu her sayının karşılığını tanımlar. Blok başına `timing_blocks.csv`, `parity.csv` ve `shadow.csv` yerelde `$D/analysis/` içinde.
