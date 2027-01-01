# XYZ gürültüsü, eşleşme sayısı ve proksimal SCD · 1 Ocak 2027 UTC

[Ön kayıt](plans/drn_kaggle_20270101.md) · [Önceki kaynak denetimi](drn_review_20270101.md) · [Deney kayıtları ve tekrar](evidence/drn_kaggle_20270101/README.md) · [Deney kodu](../scripts/drn_kaggle_20270101/)

**[Decision] Kontrolü koru.** A1 ModelNet40'ta kazanıp Scan'de kaybetti. A2 ve A3 de iki alanda ortak başarı koşulunu geçmedi. Tür bilgisini maskelemeden çıkarmak 880/880 kararı korudu. Tekilleştirme sonrası ölçek değişikliği Scan'de kayıp yarattı.

[Code] Taban 3625eb6. Ana geliştirme pilotu 40 ModelNet40 ve 15 ScanObjectNN eğitim nesnesi. 15 bozulma, şiddet 5, temiz ölçüm ayrı. Yönlü kesim deneyi önceki 40/45/32 eğitim panelinde. Her durum B1, tek dondurulmuş XYZ önseli, tek t0 okuması. T60 sekiz geçiş ve t0 ile dokuz önsel çağrısı, önselden geri yayılım yok. CloudFixer kontrolleri giriş ve rotasyonu optimize ediyor. İki sayısal CF30 ölçümünde aynı rastgele tohum kullanılıyor. Tahmin fonksiyonları sınıf etiketlerini almıyor. Yalnız tarihsel okuyucuya tür bilgisi veriliyor. Tüm aralıklar aynı nesnedeki bozulmaları ve çekimleri bir arada tutan 10.000 eşli yeniden örneklemenin %2,5–97,5 yüzdelikleri. Çoklu karşılaştırma düzeltmesi yok. Başarı genellemesi veya bağımsız doğrulama yapılamaz.

## Yönlü yarı kesim ve ileri eşleşme sınırı

[Run] [Kaggle half v1](https://www.kaggle.com/code/batuhanorhon1/drn-half-20270101) · [makbuz](evidence/drn_kaggle_20270101/half.json) · [alan sonuçları](evidence/drn_kaggle_20270101/half_summary.csv) · [eşli farklar](evidence/drn_kaggle_20270101/half_paired.csv). 19df350. Toplam altı blok, 117 nesne, 1.606 sınıf kararı. İki T4 üzerinde kurulum dahil 665 saniye. Aynı yönlü yarı kesim, aynı M gözlem, M ek nokta, aynı iki çekim, poz kapalı, önce toplam satır sayısına sonra 1.024 noktaya FPS ve 1.024 satırlı sınıflandırıcı girdisi. SHREC Point-MAE, diğer iki alan DGCNN. Aşağıda ek satırlarda Gauss aynı kalırken ileri K'yi ⌊0,95·2M⌋'den ⌊0,95·M⌋'ye düşürmenin etkisi veriliyor. Ters eşleme sayısı değişmedi.

| Gözlem durumu | H azalması, % [GA] | F artışı, 1-NN birimi [GA] | Doğruluk farkı, puan [GA] |
|---|---:|---:|---:|
| Kilitli | 0,395 [0,343, 0,453] | 0,236 [0,230, 0,243] | −0,35 [−3,85, 3,14] |
| Serbest | 0,295 [0,221, 0,374] | 0,216 [0,209, 0,223] | +0,98 [−2,58, 4,50] |

[Run] H saklı yüzeyden tüm çıktıya ortalama uzaklık. F serbest noktalardan tam temiz şekle ortalama uzaklık. İkisi de küçükken daha iyi. H kilitli kolda 114/117, serbest kolda 91/117 nesnede azaldı. **F her iki kolda da 117/117 nesnede arttı.** Kilitli kolda sınıflandırma değişimleri sırasıyla −1,25 / +3,33 / −3,13 puan. K sınırı ve ek Gauss birlikte, sınırsız ve sıfır başlangıcına göre H'yi %1,506 azalttı, F'yi 0,485 artırdı. Sıfır gürültüdeki K etkisi çıkarıldığında kilitli etkileşim H'de +0,344 yüzde puan ek azalma, F'de +0,096 ek artış. Sınıf etkileşimi +0,19 [−4,29, +4,78] puan.

[Run] [31 Aralık tekrar kontrolü](evidence/drn_kaggle_20270101/half_replay.csv). Dört sınırsız kolda 117 × 4 nesne başına çekim ortalamalı doğrulukların tamamı eski T4 arşiviyle eşleşti. Geometri bit düzeyinde özdeş değildi. En büyük alan-kol ortalama mutlak H farkı 0,002616. Kilitli ek Gauss eksi sıfır, H'de %1,116 azalmayı yeniden verdi. Aynı tekil 512 satırlı XYZ sonucunu sınıflandırıcıda FPS yerine iki kez okumak ModelNet'te 9/40 → 20/40, Scan'de 26/45 → 22/45 verdi.

[Inference] Ön kayıtlı %5 H eşiği geçilmedi. Üretilen noktaların doğruluğu da kaybedildi. İleri terimi gözlem sayısıyla sınırlamak serbest noktaların yüzeyden uzaklaşmasını artırdı. Bu yönlü kesim üzerinde bir tamamlama çözümü olarak kabul edilmedi. Gerçek LiDAR'da görünmeyen temiz yüzey karşılığı bulunmadığından bu geometri sonucunu o koşula genellemiyoruz.

## Okuyucu ve sıra

[Run] [CPU denetimi](evidence/drn_kaggle_20270101/reader_cpu.csv). k=8 sonrasında toplam 880 girdide türden bağımsız 10⁻⁴ maske ile her türe kopya kontrolü uygulanan yazar okuyucusu aynı çıktıyı verdi. Tarihsel türe göre seçime kıyasla bir temiz Scan girdisi değişti. Tekil ölçeğe geçmek 112, eşiği 10⁻⁶'ya daraltmak ayrıca dört girdide hazırlığı değiştirdi. Bir girişin değişmesi sınıf kararının değiştiği anlamına gelmez.

[Run] Çapa sırası değişince dengeli ek tohumlar ve karşılık gelen gürültü 10/10 örnekte birebir korundu. Beş tam uzunluklu örnekte aynı sıra ile poz kapalı sıfır kontrolü bit eş. Geri sıralanmış nihai bulutta 10 örneğin ikisinde en az bir satır 10⁻⁴'ten çok değişti. ModelNet40 temiz 189'da 111, Scan LiDAR 44'te 26 satır. En büyük fark 0,03805. Tam permütasyon değişmezliği doğrulanamadı. Test hazır gözlemden başlıyor. FPS veya PCA içermiyor. Bu sınama farkın tüm nedenlerini ayrıştırmıyor.

[Run] [Kaggle control v1](https://www.kaggle.com/code/batuhanorhon1/drn-control-20270101) · [makbuz](evidence/drn_kaggle_20270101/control.json) · [özet](evidence/drn_kaggle_20270101/summary.csv) · [eşli farklar](evidence/drn_kaggle_20270101/paired.csv). abac320, 64 blok, 11.440 karar kaydı, 2 T4, kurulum dahil 2.420 saniye. Değişmeyen tensörlerin yinelenen sonuçları dahil. 15 bozulmada paydalar 600 ve 225. Tekil maske ile ölçekleme farklı işlemler.

| Yöntem | ModelNet40 / Scan doğruluk, % | Temiz, % | ModelNet40 / Scan ortalama ms |
|---|---:|---:|---:|
| Geçmiş A0, k=8 kapalı | 68,67 / 76,89 | 92,5 / 100 | yalnız değişen girdiler |
| k=8, poz kapalı | 71,17 / 80,89 | 92,5 / 100 | 523 / 519 |
| k=8, t52, A0 | 72,17 / 81,33 | 92,5 / 100 | 519 / 513 |
| Aynı, koşul adı olmadan maske | 72,17 / 81,33 | 92,5 / 100 | özdeşler paylaşıldı |
| Aynı, ayrıca tekil ölçek | 72,00 / 79,56 | 92,5 / 100 | yalnız değişen girdiler |
| CF9 | 64,67 / 73,78 | 95 / 100 | 521 / 518 |
| CF30 ilk | 68,50 / 77,78 | 92,5 / 93,33 | 1.685 / 1.676 |
| CF30 tekrar | 68,17 / 77,78 | 95 / 93,33 | 1.686 / 1.676 |
| CF30 tekil ölçek | 68,17 / 77,78 | 92,5 / 93,33 | yalnız değişen girdiler |

[Run/Inference] Yalnız türden bağımsız maskeye geçişte 880/880 sınıf kararı aynı kaldı. Tekil ölçeklemeyi de ekleyince değişen sınıf sayısı 15 / 7. Doğruluk farkı −0,17 [−0,67, +0,33] ve −1,78 [−3,11, −0,44] puan. Net kayıp ModelNet40 Density_inc −1, Scan Density_inc −2 ve LiDAR −2. Filtre kapalıyken de toplam fark aynı. Eşiği 10⁻⁶ yapmak bu koşullarda ek sınıf farkı üretmedi. Yöntemleri tür bilgisinden arındırmak için kör maske savunulabilir. Tekil ölçek varsayılanı bu pilotta desteklenmedi. Temiz ve bozuklar birlikte aynı tohumla iki CF30 ölçümünde 42 / 14 tahmin farklı. Temiz ve 15 türün tümünü saydık. İki sırayı ayrı tutuyoruz.

[Run] A0 eksi CF30 ilk ölçümde +3,67 [0,00, 7,50] / +3,56 [0,00, 7,11], tekrarda +4,00 [0,33, 8,00] / +3,56 [−0,44, 7,56] puan. Yaklaşık 3,25× / 3,27× hız mevcut kontrolün aynı donanımda iki ortalama süresinin oranı. Yeni katkı için başarı sayılamaz. 30 Aralık L4 koşusundaki ~235 ms değeri farklı ortamda ölçüldü.

[Run] [L4 karşılaştırması](evidence/drn_kaggle_20270101/l4_replay.csv). 880 kimlik, sınıf ve k=8 tutma maskesi eşleşti. T52'nin hareket kararı tüm örneklerde aynı. İki poz seçeneğinde de ModelNet40'da 3 oy değişti (net −2), Scan'de 4 (net +3). Ortamlar arası sayısal eşlik tam sağlanmadı. Şekil, PCA, hassasiyet ve sınıflandırıcı adımlarından hangisinin değişen oyları açıkladığı tek başına bu çıktılardan belirlenemez. Ana karşılaştırmada aynı Kaggle işindeki eşli kontroller kullanıldı.

## A2 · Taze gürültü, tekrarlama ve yalnız artık küçültme

[Run] [Kaggle transport v1](https://www.kaggle.com/code/batuhanorhon1/drn-transport-20270101) · [makbuz](evidence/drn_kaggle_20270101/transport.json). 45318b1, 64 blok, 14.080 karar, iki T4, 3.217 saniye. Poz kapalı kör maske kontrolünün 15 tür doğruluğu %71,17 / %80,89. Aşağıdaki farklarda birincil aday (ζ₀=0,8, p=2) iki eşli Gaussian çekiminin ortalamasıdır. İlk geçişte yenileme var. `r=σ/α` oranı kullanıldı. Her deney tek t0 sınıf kararı.

| Kıyas | ModelNet40, puan [GA] | Scan, puan [GA] |
|---|---:|---:|
| Taze − deterministik, poz kapalı | −1,67 [−4,00, +0,58] | −11,78 [−20,67, −4,67] |
| Taze − deterministik, t52 açık | −1,83 [−4,08, +0,33] | −12,44 [−21,33, −5,11] |
| Taze − aynı ξ tekrarı, poz kapalı | +25,25 [+18,17, +32,58] | +30,22 [+16,89, +42,67] |
| Taze − yalnız ε küçültme, poz kapalı | −0,83 [−3,08, +1,33] | −3,78 [−9,78, +2,44] |

[Run] Altı ζ₀,p çiftinin hiçbiri iki alanda referansı geçmedi. Scan'de taze birincil aday temiz −16,67 puan, bozulmalarda 14 tür kayıp, Occlusion eşit. Aynı girdi için aynı ξ'yi her adım kullanmak %44,25 / %38,89 verdi. Tam yenileme %70,17 / %56,00. Son iki geçişi deterministik yapınca %68,83 / %68,89. Tek çekimli karşılaştırmaların ilk çekim eşleri ayrıca [eşli tabloda](evidence/drn_kaggle_20270101/paired.csv). Deneyler CF30'daki optimizasyon adımlarının yerine geçmiyor.

[Inference] Bağımsız çekimler tekrar edilen tek vektörden daha iyi sonuç verdi. Deterministik zincir daha yüksek doğruluk sundu. Taze gürültünün ek yararı gösterilemedi. Küçük pilotta Scan'in temiz girdilerinde de doğruluk düştü. Görülen sınıf kaybından yüzey geometrisine ilişkin nedensel ölçüm çıkarılamaz. A2 ilerlemedi.

## Eşleşme merkezini aşan satırlara özel deney

[Run] [Kaggle impact v1](https://www.kaggle.com/code/batuhanorhon1/drn-impact-20270101) · [makbuz](evidence/drn_kaggle_20270101/impact.json) · [tür ve adım sayıları](evidence/drn_kaggle_20270101/degree.csv). c5b56d0, 64 blok, 2.640 kayıt, kurulum dahil 311 saniye. A2 kontrolünün derece sayımları görüldükten sonra tasarlanmış ek tanı. İşlerin kontrol tahminleri, derece ve aşma sayıları eşleşti.

[Run] Önceki CPU pilotu 120 zincir, ağırlıkla LiDAR ve Cutout idi. Burada aynı k=8, t52 yüzey onaylı ve kör maskeli kontrolde 880 girdi ve 7.254.944 satır-adım incelendi. Hedefler sabitken güncelleme eşleşme merkezine olan yolun d/12'sini alır. d>12 durumlarında merkezden öteye gidilen mesafe, açık adım uzunluğunun (1−12/d) katıdır. 17 girdideki 68 satır-adımın tamamında bu mesafe 10⁻⁶'yı aştı. ModelNet40'ta 13 Upsampling, 5 Distortion RBF, 28 Occlusion. Scan'de 13 Upsampling ve 9 Occlusion. En yüksek derece 28, en büyük aşma mesafesi 0,11684 standartlaştırılmış koordinat birimi. LiDAR ve Cutout'ta hiç görülmedi.

[Run/Inference] Her bir ilk aşmadan itibaren tüm eşleşmeler yeniden hesaplandı. Yalnız d>12 satırlarında (i) adımı tam merkezde durdurma, (ii) τ=0,1 proksimal kullanma ayrı denendi. Kalan 863 girdide yol aynı olduğundan kontrol paylaşıldı. Her iki müdahale de ModelNet40 Occlusion'da iki sınıf tahminini değiştirdi. İkisinde de yanlış karar yine yanlıştı. Scan'de değişen tahmin yok. 880 girdi içinde doğru/yanlış geçişi sıfır. Bu daha geniş ölçüm 120 izlik CPU sonucunun kapsamını genişletiyor. Aşma gerçekleşebiliyor. Bu pilotta tek başına giderilmesinin gözlenen doğruluk kayıplarını açıkladığına dair kanıt yok.

## A1 · Ek satırlara başlangıç gürültüsü

[Run] [Kaggle geometry v1](https://www.kaggle.com/code/batuhanorhon1/drn-geometry-20270101) · [makbuz](evidence/drn_kaggle_20270101/geometry.json) · [tür sonuçları](evidence/drn_kaggle_20270101/per_corruption.csv). 45318b1, 64 blok, 17.600 kayıt. A1 ve A3 birlikte iki T4 üzerinde 2.383 saniye. 10⁻⁶ tekilleştirme, tekil ölçekleme, M adet gözlemden dengeli yerel tohumlama, N=max(M,1024). İleri ve ters K=⌊0,95 M⌋. Çapalar başlangıçta gürültüsüz, sonrasında serbest. Önselin her iki gruba uyguladığı düzeltmeler sürüyor. t52 kolu yalnız gözlenen kısmı poz önerisi ve yüzey onayına alıyor. Nominal tek örnekte bir yol, iki çekimli sonuçlarda iki ayrı yolun karar doğruluklarının ortalaması.

| Poz kapalı kol | ModelNet40, % | Scan, % |
|---|---:|---:|
| Kör maske, önceki ölçek | 71,17 | 80,89 |
| Yalnız ileri K sınırı | 71,33 | 80,00 |
| Tekil ölçek ve sıkıştırma, ek satır yok | 70,83 | 79,11 |
| Yalnız son okumadan önce çoğaltma | 71,17 | 78,67 |
| Yerel kopya, gürültü yok, K toplamdan | 73,33 | 79,11 |
| Yerel kopya, gürültü yok, K gözlemden | 73,50 | 77,33 |
| Ek satırlarda Gauss, K toplamdan, ilk çekim | 74,33 | 80,00 |
| Ek satırlarda Gauss, K gözlemden, iki çekim | 73,83 | 79,11 |
| Tüm satırlara eş toplam enerjili gürültü, ilk çekim | 74,67 | 79,11 |
| Küresel kabuk, ilk çekim | 66,67 | 76,44 |

[Run/Inference] Birincil aday eksi poz kapalı kontrol **+2,67 [1,25, 4,25] / −1,78 [−3,56, −0,22]** puan. Temiz farklar sıfır. ModelNet40'ta iki çekim de 443/600. Scan'de 179 ve 177/225. ModelNet40'ta net +16'nın dağılımı Cutout +7, Density +7, LiDAR +2. Scan'de Cutout −3, Density +2, Density_inc −0,5 ve LiDAR −2,5. Yalnız aynı K ile ek gürültüyü kapatan kontrol ModelNet40'ta zaten net +14 getirdi. Gürültünün ek etkisi +0,33 [−0,50, +1,33] / +1,78 [−0,44, +4,00]. İlk çekimde aynı Gauss ile K'yi daraltma etkisi −0,50 / −0,44 puan. Eş toplam enerjili izotropik seçeneğe karşı ilk çekim −0,83 / +0,44 puan. Sonuçlar başlı başına ek satır kapasitesini, gürültü seçimini ve eşleşme sayısını ayırmanın önemini gösteriyor.

[Run] T52 açık karşılaştırmada %74,83 / %79,33. Kontrole göre +2,67 / −2,00 puan. İlk CF30 ölçümüne göre +6,33 [2,17, 10,58] / +1,56 [−1,11, +4,00] puan. Bu son kıyas iki bütün sistemi kapsar. A1’in tekilleştirmesi ve ilave satırları standart CF30 yolunda yok. Kazancın A1'e atfı için ilgili kıyas aynı işteki t52 kontrolüdür. A1 kriteri geçmedi.

## A3 · Proksimal, Cauchy, çokluk ve tavlama

[Run] Bütün satırlar üzerinde K aynı kalırken sabit τ=0,1 proksimal, Cauchy (c=2), çokluk (β=0,5) ve τ=0,1(r_t/r₆₀)^q adımları. h, geçerli noktalar üzerinde medyan 1-NN uzaklığı. Poz kapalı 15 tür doğruluğu sırasıyla aşağıda.

| Güncelleme | ModelNet40, % | Scan, % |
|---|---:|---:|
| Açık adım | 71,17 | 80,89 |
| Sabit proksimal | 71,67 | 77,33 |
| Cauchy | 71,83 | 77,78 |
| Ayrıca çokluk, q=0 | 71,50 | 77,33 |
| Ayrıca çokluk, q=0,5 | 71,50 | 76,44 |
| Ayrıca çokluk, q=1 | 70,67 | 74,67 |

[Run/Inference] Birincil q=0,5 eksi açık kontrol +0,33 [−1,50, +2,33] / −4,44 [−9,33, −0,44] puan. Temiz −2,50 / 0. T52 açıkken de değişim +0,33 / −4,44. Sabit proksimale göre −0,17 / −0,89. Güncellemenin sabit eşleşmedeki matematiksel kararlılığı bu panellerde sınıf faydasını garanti etmedi.

## Karar ve maliyet

[Run/Decision] [İlerleme koşulları](evidence/drn_kaggle_20270101/gates.csv) ve [tekrar oyları](evidence/drn_kaggle_20270101/parity.csv). Ana işlerde kontrol oyları tüm 880 girdide aynı. Beş özel Kaggle işi, 262 veri bloğu, 47.366 sonuç kaydı. Isınma hariç 30.868 sınıflandırıcı çağrısı ve 16.498 aynı girdiden tekrar kullanılan kayıt. Bildirilen iş süreleri toplam 8.997 saniye, yaklaşık 2 saat 30 dakika. İki T4 aynı anda, ayrı işler kısmen eşzamanlı. Bu toplam, duvar saati veya hizmetin fatura/kota ölçümü olarak kullanılamaz.

[Inference] T52 yüzey onaylı, sıfır başlangıçlı, k=8 filtreli kontrol korunuyor. Türe bağlı maske hazırlığına kör eşdeğer eklemek makul bir protokol düzeltmesi. Mevcut üretim yolu ve tez referansı değiştirilmedi. Üç birincil aday da ortak başarı eşiğini geçemedi. A4, 80+105 ek eğitim nesnesi, LION aktarımı, ayrılmış doğrulama ve resmî test açılmadı. SHREC yalnız yönlü kesim deneyine girdi. Üç tam bozulma panelinde üstünlük veya birleştirilmiş yöntem sonucu iddia edilmez.
