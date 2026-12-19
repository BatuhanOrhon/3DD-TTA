# Gönderim öncesi 12 deney ve hakem değerlendirmesi

[User report/Plan, 19 Aralık] [P1–P5’in güncel sırası](plans/submission_20261218.md) önceliklidir. Önce [ScanObjectNN-C tanısı](scan_mechanisms_20261219.md), dört yeni PointDA yönü nihai sürümde, P1 en son. Aşağıdaki kararlar 18 Aralık verisini anlatır.

18 Aralık 2026 · İncelenen sürüm `origin/thesis-integration@52c7da2` · [Deney planı ve karar ölçütleri](plans/submission_20261218.md) · [15 Aralık’taki özgünlük değerlendirmesi](publication_readiness_20261215.md)

**[Inference] Yazıma başlayalım, ana yöntemi şimdilik 5–30° ile sabitleyelim.** En savunulabilir katkı, nokta bulutunu düzeltirken hatalı poz önerilerini gözlenen yüzeyle elemek. Maliyet açısından güçlü sonuç, üç donmuş sınıflandırıcıda 30 adımlık yerel CloudFixer’a göre belirgin hız kazanımı ve 10 adımlık sürüme göre daha yüksek doğruluk. Seçici bir ana konferans veya dergi için kalan en önemli eksikler tam testte iki ek tohum, yayın protokolüne yakın tek örnekli kontrol ve geliştirmeden ayrılmış doğrulama.

## Kapsam ve ölçümler

[Code/Run] Bu kayıt 15–18 Aralık’taki dört pilotu, beş L4 panelini ve gönderim öncesi üç deneyi kapsıyor. Son kullanıcı A100’ü on ikinci deneyin son 263 bloğunu çalıştırdı. Diğer sonuçlar önceki oturumlardan. Bu incelemede yeni GPU çalıştırılmadı. On iki yerel ZIP’in SHA-256 kimliği, iç bütünlüğü, 4.590 NPZ bloğunun ayrı imzaları, yapılandırma ve iki sonuç tablosunun çalışma kimlikleri doğrulandı. On iki deneyin özet ve bozulma tabloları yerel PyTorch 2.1.2 ortamında ham bloklardan yeniden üretildi. Arşivdeki CSV’lerle birebir eşleşti. Son üç deneyin knowledge tabloları da satır satır eşleşti.

[Run] ModelNet için üç farklı 64’lük örneklemde 192, Scan için iki örneklemde 128 farklı kimlik var. L4’te iki sınıflandırıcı aynı 64 ModelNet nesnesini kullandı. Tekrarlanan tohumlar ve bozulmalar örnek sayısını artırmaz. Tam test küçük panellerin nesnelerini de içeriyor. Bu ayrımlar aynı benchmark içindeki tekrarları ölçer. Daha önce görülmemiş test verisi gereksinimi sürüyor.

[Code] **D** mevcut XYZ yöntemi. Sekiz ters güncelleme, dokuz gürültü giderici çağrısı. t50’deki temiz tahminden esas bileşen analizi (PCA) ile dönüş önerisi çıkar. Açı ve kararlılık kontrolleri geçerse başlangıç gözleminin iki yüzey grubunda da uyum artışı aranır. Onaylanan dönüş zincire taşınır. Sonuç t20, t10 ve t0 sınıf olasılıklarının ortalamasıdır (PM). Dönüş kararında sınıflandırıcı sorgusu yoktur. Son kararda üç okuma vardır. **F** yalnız PCA önerisini başlangıç gözleminden üretir. F de t50’de düzeltme yapar ve difüzyon kullanır. **CF9, CF10 ve CF30** yerel, tek oylu CloudFixer’ın güncelleme sayılarıdır. B1 tek girdi, B96 en çok 96 girdilik blok demektir. Tablolardaki farklar yüzde puandır.

## 1–4 · A100 pilotları

[Run] [Yöntemler, grafikler ve dört arşiv](publication_pilots_20261217.md). Point2Vec, B1, tohum 0/1/2. Temel panellerde 64 × 15 × 3 = 2.880 bozuk karar, 192 temiz karar ayrı. Aşağıda panel başına bulgular veriliyor.

| Test | Soru | Sonuç ve karara etkisi |
|---|---|---|
| 1. ModelNet40-C temel | Dönüş, yüzey denetimi ve okuma ayrı ayrı yararlı mı? | D %75,00, CF30 %75,21, kosinüs düzenli CF30 %75,31, CF10 %68,37. D / CF10 / CF30 medyanı 240,4 / 264,5 / 750,9 ms. Dönüşsüz A’ya göre +0,97 puan, Rotation’da +15,63, diğer 14’te −0,07. |
| 2. ModelNet40-C açı | Alt ve üst sınırlar neyi değiştiriyor? | Hazır Rotation şiddet 1–5’te D − A sırasıyla 0 / 0 / +3,13 / +7,29 / +15,63. Alt sınırı 0° yapmak doğru sayısını değiştirmedi. 20° üst sınırı s5’te 29 doğru kaybettirdi. Açıyı 60°’ye açmak sentetik çapraz 45°’de +31,25, gürültülü karşılığında +32,81, z 60°’de −6,77 puan. |
| 3. Scan, ModelNet40 ağırlığı | Gözlem bilgisini korumak yararlı mı? | Girdi %54,34, A %42,33, D %42,36, τ=0,2 %48,26, D ve girdi olasılıklarını eşit karıştırınca %53,99. CF9 %45,24, CF30 %55,63, CF30 ile aynı karışım %58,92. |
| 4. Scan, ShapeNet ağırlığı | Aynı XYZ yapısında sadece ağırlık değişimi yeterli mi? | Girdi %54,34, A %39,72, D %40,24, τ=0,2 %44,86, karışım %51,53. CF9 %43,89, CF30 %54,44, karışım %59,03. D − CF30 farkındaki değişim −0,94 [−5,56, +3,65]. |

[Run/Inference] İlk testte yüzey kontrolü kaldırılmış B’ye göre D, Rotation dışındaki 14 türde +3,16 [1,56, 5,06] puan kazandı. Bu türlerde B’nin kabul ettiği 757 önerinin 739’u elendi. Temizde D ve A 182/192, B 178/192 doğru. Normalleri t50’den alan C’ye göre D +0,28, aynı dönüşü yalnız çıktıda uygulayan E’ye göre +0,42, F’ye göre 0,00. Üç zaman okuması, tek son okumaya göre +0,56 ve üç terminal oyuna göre +0,24 puan. Son iki farkın aralığı sıfırı içerdi. Scan’de temiz doğruluk %93,23’ten D ile %60,94 ve %58,33’e düştü. Ağırlık değişikliği tek başına yeterli görünmüyor.

## 5–9 · L4 üzerinde farklı nesnelerle doğrulama

[Run] [Beş panelin deney kaydı](publication_confirm_20261217.md) · [Arşiv dizini](evidence/publication_confirm_20261217/archive_index.json). İkinci 64 nesne ve üç tohum, B1, toplam 1.320 blok ve tekrarlar dahil 10.560 değerlendirme.

| Test | Sonuç |
|---|---|
| 5. Point2Vec temel | D %78,06, CF30 %78,33, CF10 %74,97. D − A +1,04. Diğer 14’te D − B +2,27. D − F +0,03. Temizde çerçevelenmiş girdi 183/192, D 180/192. |
| 6. Point2Vec dengeli süre | Background, Upsampling ve Rotation’da yöntem sırası değiştirildi. D %73,78 ve 272,6 ms, CF9 %55,21 ve 261,5 ms, CF10 %65,10 ve 288,6 ms, CF30 %81,08 ve 826,3 ms. Bu sadece üç türün sonucu. |
| 7. Point2Vec çift yön | Her nesneyi her iki işaretle döndürünce doğrudan 60° genişleme z ±60°’de −9,38 puan. Kayıttan eksen seçimiyle −2,08’e indi. Çapraz ±45°’de +29,69 puan kaldı. |
| 8. DGCNN temel | D %76,18, CF30 %75,24, CF10 %73,85. D − A +0,35. Diğer 14’te D − B +1,64. D − F 0,00. Temizde çerçevelenmiş girdi ve D 186/192. D / CF9 / CF10 / CF30 medyanı 227,9 / 245,8 / 271,9 / 800,5 ms. |
| 9. DGCNN çift yön | z ±60° kaybı −5,47’den eksen seçimiyle −0,26’ya indi. Çapraz ±45° kazancı +32,03 puan. |

[Inference] D, iki modelde de A’ya göre yalnız Rotation’da net doğru artırdı. B ile karşılaştırma başka bir soruyu yanıtlıyor. Yüzey kontrolü, dönüşün gereksiz olduğu örneklerde denetimsiz PCA’nın zararını azalttı. D’nin üç terminal oyuna göre farkı +0,52 ve −0,03 puan. İki aralık da sıfırı içerdi. CF30 ile B1 farklarında da eşdeğerlik gösterilmedi. A100 ve L4 süreleri ayrı tutulmalı.

## 10–12 · Gönderim öncesi A100 deneyleri

### 10. Eksen kararını tek geçişte çalıştırdık

[Run] [Dönüş deneyi](submit_controls_20261217.md#tek-geçişli-eksen-kuralı-sonuçları). Önceki iki panelden ayrık 64 nesne ve üç tohum. İki kayıt arasından seçim yapan önceki hesapla tek geçişteki 2.304 poz ile 4.608 sınıf kararı ve ham puanlar birebir eşleşti. Point2Vec / DGCNN için farklar şöyle.

| Koşul | Eksen kuralı − D | Ne öğrendik? |
|---|---:|---|
| Temiz ve x, z ±60° | 0 / 0 | Yeni örneklemde önceki z kaybı tekrarlanmadı. z için geniş kural hiç devreye girmedi. |
| (1,1,1) ±45° | +33,07 / +30,99 | Ortalama kalan geometrik açı 45,00°’den 28,32°’ye indi. |
| (3,2,1) ±45° | +32,03 / +29,69 | Kalan açı 44,60°’den 29,22°’ye indi. |
| (3,2,1) ±60° | +7,03 / +6,77 | Kalan açı 59,86°’den 69,53°’ye çıktı. |
| ModelNet40-C Rotation şiddet 5 | 0 / +0,52 | 192 girdinin üçünde geniş kural çalıştı. |

[Inference] Tek geçiş doğru uygulanıyor. Buna rağmen geometrik doğruluk ve sınıflandırma aynı yönde hareket etmeyebiliyor. Eksen kuralını eğik ±45° ile sınırlı bir ek bulgu olarak raporla. B1 medyan süresi Point2Vec’te 247,03 → 266,32 ms, DGCNN’de 209,39 → 228,99 ms. 5–30° uygulanan tek düzeltmenin sınırıdır. Benchmarkın bozulma açısı olarak okunamaz.

### 11. ScanObjectNN-C üzerinde eşli Point-MAE ve LION deneyi

[Run] [Scan P3 ve hata ayrımı](submit_controls_20261217.md#scan-p3-sonuçları-ve-yorumu). 581 nesnenin önceki Point2Vec pilotundan ayrık 64’ü, üç tohum, şiddet 5. Dondurulmuş Point-MAE, son koordinat düzeni ve FPS1024 kuralı ortak. Her yöntem için 2.880 bozuk ve 192 temiz karar var.

| Yöntem | Bozuk doğru | Doğruluk | Kaynak hatası düzeldi | Kaynak doğrusu kaybedildi | Temiz doğru |
|---|---:|---:|---:|---:|---:|
| Kaynak | 1.095 | %38,02 | 0 | 0 | 114 |
| XYZ t50 | 1.019 | %35,38 | 122 | 198 | 94 |
| LION t50 | 1.115 | %38,72 | 132 | 112 | 111 |
| Eski LION N8 | 1.150 | %39,93 | 168 | 113 | 109 |
| Yerel CF30 | 1.265 | %43,92 | 293 | 123 | 109 |

[Run/Inference] LION t50 − XYZ +3,33 [1,08, 5,90] puan. 96 ek doğrunun 86’sı doğruyu korumadan, 10’u hatayı düzeltmeden geldi. LION t50 − CF30 −5,21 [−8,68, −1,94], eski LION’a göre −1,22 [−2,40, −0,14]. CF30, 1.785 kaynak hatasının 293’ünü, LION t50 132’sini düzeltti. LION t50’nin XYZ’den iyi olması tek başına ağırlık etkisini ispatlamıyor. Mimari, iç koordinatlar ve örnekleme de değişiyor. Modelden bağımsız kazanç iddiası yerine iki ailede uygulama gösterimini, beş satırı birlikte vererek savunabiliriz.

### 12. Tam ModelNet40-C, şiddet 5, tohum 0

[Run] [Deney, hata tablosu ve süreler](submit_controls_20261217.md#tam-modelnet40-c-sonuçları) · [15 bozulmanın grafiği](evidence/submit_controls_20261217/full_s0.png). 2.468 nesne × 15 tür, yöntem ve sınıflandırıcı başına 37.020 karar. Bu tam seri yalnız şiddet 5’i kapsıyor. Temiz girdiler ve diğer şiddetler hariç. Üç model aynı geometriyi kullanıyor. Aralıklar 10.000 eşli nesne çekiminin nominal %95 aralıkları. Tek tohuma koşullular. Aynı nesnenin bozulma ve sınıflandırıcı kararları birlikte örneklendi.

| Model | D | F | CF30 | CF10 | D − CF30 | CF30 süresi / D süresi |
|---|---:|---:|---:|---:|---:|---:|
| Point-MAE | %71,76 | %71,76 | %68,23 | %61,08 | +3,53 [3,03, 4,03] | 2,71× |
| Point2Vec | %76,20 | %76,19 | %77,11 | %71,18 | −0,91 [−1,28, −0,52] | 2,96× |
| DGCNN | %71,93 | %71,90 | %71,29 | %68,37 | +0,64 [0,23, 1,06] | 2,89× |
| Eşit ağırlıklı ortalama | %73,30 | %73,28 | %72,21 | %66,87 | +1,09 [0,78, 1,40] | — |

- [Run] D, CF30’a göre toplam +1.207 doğru. Point-MAE tek başına +1.306, Point2Vec −336, DGCNN +237. Point-MAE çıkarılırsa −0,13 [−0,45, +0,18] puan. CF10’a karşı +6,43 [6,04, 6,82] ve 45 hücrenin 43’ünde daha yüksek doğruluk. B96’da D, CF10’dan %0,92–7,72 daha uzun sürdü. Bu süreler toplam blok süresinin girdilere bölünmüş halidir.
- [Run] D − F farkı net 17/111.060, +0,015 [−0,027, +0,058] puan. Aynı yörüngede üç okuma, son adıma karşı +0,55 [0,45, 0,65] puan getirdi. Ek iki sınıflandırma çağrısı var. Önerinin t50’den gelmesinin özgün faydası veya istatistiksel eşdeğerlik gösterilmedi.
- [Run] Rotation’da D − CF30 farkları +4,21 / −4,34 / −6,24. Diğer 14’te +3,48 / −0,66 / +1,13. Background’da −14,71 / −9,81 / −10,98. Cutout’ta +8,27 / +2,71 / +11,30. LiDAR’da +5,67 / +2,43 / +3,65. Sıra Point-MAE, Point2Vec, DGCNN.
- [Run] [Dönüş uygulanan 916 girdide](submit_controls_20261217.md#dönüş-uygulanan-ve-uygulanmayan-örnekler) CF30’a göre +365 / +217 / +106 net doğru. Kalan 1.552 girdide −261 / −324 / −260. Bu grupları yöntemin kararları belirledi. Buradan reddedilen bütün adayları kabul etmenin yararlı olacağı sonucu çıkmıyor. Background’da 2.468 girdinin 15’ine dönüş uygulandı.

[Run] İlk Scan pilotunun 382 bloğu, sonraki eşli Scan’in 384 geometri bloğu ve tam karşılaştırmanın ilk 127 bloğu farklı kesintilerden sonra korundu. Drive yolu ve paket listesi hataları araştırma başlamadan, Point-MAE’nin eksik FPS içe aktarımı kalibrasyonda, Scan’in YAML yolu puanlamada düzeltildi. On hücreli kurulum, veri ve ağırlık denetimleri geçti. B128 belleğe sığmadı. B96 yeniden doğrulandı. Tam testte 127 eski ve 263 yeni blokla 390/390’a ulaşıldı. 85.195.492 baytlık [arşiv](evidence/submit_controls_20261217/full_s0_receipt.json) Drive kopyasıyla birebir eşleşti. İlgili 19 yazılım testi geçti. GPU gürültüsü yeniden üretilmedi.

## Yeni arşiv sayımı · Açıyı genişletmek ne kadar yardımcı olur?

[Run] Tam B96 arşivinde reddedilen teklif açıları ve işlenmemiş kaynak kararları yok. Bunları kaydeden **1, 5 ve 8 numaralı B1 panellerini** yeniden saydık. Her satır 64 nesne × üç tohum. Hipotezler sonuçları gördükten sonra kuruldu. Bu alt grup sayıları betimleyici. İki L4 satırı aynı nesneleri paylaşıyor. İkincil analizler için verilen nesne bazlı %95 aralıklarda çoklu karşılaştırma düzeltmesi yok.

**Rotation şiddet 5.** Geniş kabul kolu (`gate60`) 5–60° teklif kabul eder, hareketi 30° ile sınırlar. Eksen kuralından ve 60° hareket kolundan ayrıdır. İlk dört sayısal sütun bir öncekinin alt kümesidir. Son sütun D’nin tüm yanlışlarını kapsar.

| B1 paneli | CF30 doğru, D yanlış | Öneri >30° | Yeni kabul | Bu alt kümede düzelen | Tüm 192’de düzelen / kayıp |
|---|---:|---:|---:|---:|---:|
| Point2Vec pilot | 36 | 16 | 1 | 1 | 4 / 0 |
| Point2Vec doğrulama | 30 | 20 | 7 | 7 | 16 / 0 |
| DGCNN doğrulama | 36 | 24 | 4 | 4 | 6 / 0 |

[Run/Inference] Örneğin Point2Vec doğrulamasında 30 kaybın 20’sinin önerisi 30° üzerindeydi. Yalnız sınırı genişletmek bu 20 teklifin yedisini kurtardı. Yeni kol CF30’un da yanlış bildiği dokuz örneği daha düzeltti. Toplam 16 ek doğru bu yüzden yediden büyük. 15 türde geniş kabulün D’ye net etkisi sırasıyla +0,42 [0,10, 0,83], +0,59 [0,17, 1,08] ve +0,21 [−0,03, 0,52] puan. Ancak çift yönlü z ±60° panelinde aynı kural Point2Vec’te 297 → 262, DGCNN’de 227 → 208 doğruya düştü. En fazla 30° hareket etmek de tek başına yeterli koruma sağlamıyor. Bir önerinin 30°’yi aşması, yalnız bu nedenle reddedildiği anlamına gelmez. Özdeğer farkı, iki parça uyumu ve yüzey onayı da devrededir.

**Background şiddet 5.** Kaynak, girişin ortak koordinat düzenindeki uyarlamasız sınıflandırmasıdır (`frame`). Son iki sütun D − CF30 yönündedir. Toplamları doğru sayısı farkını verir.

| B1 paneli | Kaynak doğru | D doğru | CF30 doğru | Kaynak doğrularını koruma farkı | Kaynak hatalarını düzeltme farkı |
|---|---:|---:|---:|---:|---:|
| Point2Vec pilot | 62 | 112 | 130 | −4 | −14 |
| Point2Vec doğrulama | 92 | 125 | 149 | −4 | −20 |
| DGCNN doğrulama | 60 | 85 | 101 | 0 | −16 |

[Inference] Üç panelde de açık ağırlıkla kaynak hatalarını düzeltmede. Point2Vec doğrulamasında D 44, CF30 64 kaynak hatasını düzeltti. Kaynağın doğru bildiklerinden D 81’ini, CF30 85’ini korudu. Bu nedenle Background’da yalnız korumaya odaklanan bir değişiklik yetersiz kalabilir. Sonucu tam B96’ya taşımadan önce aynı kaynak çıktısını o protokolde ölçmek gerekir.

## Yayın kararı

[Paper/Code/Inference] [3DD-TTA, §3.3](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=5) seçici Chamfer’ı, [CloudFixer, §4](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf) difüzyonla yönlendirilen geometrik uyarlamayı kullanıyor. [CanDO ön baskısı, §3–4](https://arxiv.org/html/2610.34850v1) sınıflandırıcı güvenini farklı dönüşlerde sorgulayarak poz arıyor. [Bileşenlerin kaynakları](publication_readiness_20261215.md#3-ne-kadar-özgün) ve önceki PCA çalışmaları açıkça belirtilmeli. Bizde ayırt edici karar, başlangıç yüzeyinin uyumunu ölçerek tek bir poz değişikliğini kabul etmek veya reddetmek ve kabulü difüzyon boyunca taşımak. En iyi doğrulanan parça yüzey kararı. Zincire taşıma tek küçük deneyle sınırlı. t50’nin öneri kaynağı olarak gerekliliği belirsiz. Özgünlüğü artımlı görüyorum. Kod ve metin benzerliği hakkında bir denetim yapılmadı.

[Paper/Run/Open] [CloudFixer Tablo 1, s. 9](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=9) B1 Point2Vec için ortalama %78,23 ve Rotation %81,04 veriyor. [Tarihsel yerel B1, tohum 2](cloudfixer_point2vec_full_results_20261120.md) ortalamada %77,24 ve [Rotation’da %69,49](cloudfixer_surfacefull_gpu_20261124.md). Rotation’da 11,55 puan yeniden üretim açığı var. [Ek Tablo I3, s. 8](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf#page=8) B1 Point-MAE için %67,97 veriyor. B96’da yöntemleri kendi aralarında eşli raporla. Yayın değerlerini farklı protokoldeki bir hücreye yerleştirme. B1 çalışmasındaki farklar sürerse kapsamı yerel tekrar ile sınırla.

[Run] Bu oturumda yeniden çalıştırılmayan tarihsel bulgular da görünür kalmalı.

- [Dört mimarili eski seri](publication_readiness_20261215.md) D %74,63, önceki SCD + PM %73,65, CF %74,87. Üç mimari ve B96 ile alınan yeni ortalama farklı modeli, tohumu ve gruplamayı içeriyor. Önceki karşılaştırma sürüm artışı gibi yorumlanamaz.
- [581 Scan nesnesinin tek tohumlu arşivi](publication_confirm_20261217.md#4-scanobjectnn-c-ve-lion) Point-MAE’de XYZ %31,62, LION t50 %36,41, eski LION %37,61, yerel CF %40,39. LION − XYZ t0’da +4,69, PM’de +4,78 puan. Önceki beş modelde XYZ %42,86 ve CF %50,10. Yeni 64’lük panel farklı okuma ve örnekleme içeriyor.
- [PointDA-10 → ScanNet](pointda_plain_cf_20261202.md) DGCNN, tohum 2, ortak standartlaştırma. ModelNet kaynağında D / CF30 / uyarlamasız %50,14 / %52,23 / %52,97. ShapeNet kaynağında %44,43 / %42,85 / %44,88. İkinci yönde 28 net ek doğrunun 23’ü sandalyede. İki yönde de kaynak daha yüksek. ScanNet ve ScanObjectNN-C ayrı görevler. ScanObjectNN-C’deki CF sonuçları yerel ölçümlerimiz.

[Inference] Odaklanmış bir çalıştay metni hazırlanabilir. Seçici bir yöntem makalesinde birincil iddia için aynı hesap bütçesinde doğruluk veya önceden seçilmiş doğruluk toleransı içinde hız kazanımı, bağımsız yüzey kontrolü ve tohum değişkenliği gösterilmeli. Yeni veri üzerinde B’ye göre koruma kaybolursa veya D’nin faydası yalnız tek sınıflandırıcıda kalırsa başlığı ve kapsamı daralt. Geniş açı ve LION sonuçları sınırları gösteren ek bölümde değerli.

## Kanıt ve tekrar sayımı

[Code/Run] Bilimsel kod sırasıyla `2efd972`, `9680764` ve `8a7c5bf`, `375c470`, `eb6ade0`, `ce4e1a2`. On iki ZIP aşağıdaki dizinlerde. Uygun çalışma ağacında aç. Ham arşivlerin yanında aynı adlı `.sha256` dosyası gerekli.

| Ağaç / dal | Yerel sonuç yolu |
|---|---|
| `experiment/publication-tests-20261215` | `result/modelnet40_c/publication_tests_20261215/{modelnet40_base_pilot,modelnet40_angles_pilot}.zip` ve `result/scanobjectnn_c/publication_tests_20261215/{modelnet40_base_pilot,shapenet_base_pilot}.zip` |
| `experiment/reviewer-confirm-20261217` | `result/modelnet40_c/publication_confirm_l4_20261217_r2/pose/modelnet40_base_confirm.zip`, aynı r2 altında `controls/point2vec/modelnet40_{signed,timing}_confirm.zip` ve `result/modelnet40_c/publication_confirm_l4_20261217_r3/controls/dgcnn/modelnet40_{base,signed}_confirm.zip` |
| `experiment/submit-controls-20261217` | `result/modelnet40_c/submit_controls_20261217/{20261217T180039Z_axis_a100,20261217T215645Z_full_s0}.zip` ve `result/scanobjectnn_c/submit_controls_20261217/20261217T180430Z_scan_matched.zip` |

[Code] Yeni iki tabloyu yeniden üretmek için proje kökünde Python’a sırasıyla ModelNet40 temel pilotu, L4 r2 Point2Vec temel ve L4 r3 DGCNN temel ZIP yollarını ver. `python - "$PILOT" "$P2V" "$DGCNN"` ile standart girdiden çalıştır. [Mevcut doğrulayıcı](../scripts/report_publication_tests.py) önce her panelin ham kararlarını, etiketlerini, tohumlarını ve tablolarını doğrular.

```python
from pathlib import Path
import io, sys
from zipfile import ZipFile
import numpy as np
from scripts.report_publication_tests import verify

for path in map(Path, sys.argv[1:]):
    cfg, data, _ = verify(path)
    assert cfg['task'] == 'pose' and cfg['panel'] == 'base'
    print(cfg['run_id'])
    def hits(condition, key):
        return np.concatenate([data[condition, s][key] for s in cfg['seeds']])
    src, d, cf = [hits('background_5', k) for k in ('frame', 'D', 'CF')]
    keep = (src & d).sum() - (src & cf).sum()
    fix = (~src & d).sum() - (~src & cf).sum()
    assert keep + fix == d.sum() - cf.sum()
    print('Background', src.sum(), d.sum(), cf.sum(), keep, fix)
    d, cf, g = [hits('rotation_5', k) for k in ('D', 'CF', 'gate60')]
    rows = []
    with ZipFile(path) as z:
        for s in cfg['seeds']:
            for i in range(0, len(cfg['ids']), cfg['block']):
                name = f'rotation_5_s{s}_b{i:03d}.npz'
                with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as b:
                    assert b['ids'].tolist() == cfg['ids'][i:i+cfg['block']]
                    rows.append((b['proposal'], b['reason']))
    a, r = map(np.concatenate, zip(*rows))
    current, wider = [r[:, cfg['arms'].index(k)] for k in ('D', 'gate60')]
    new = (current != 'accepted') & (wider == 'accepted')
    loss = cf & ~d
    assert len(d) == 192 and np.array_equal(g[~new], d[~new])
    assert np.all((a[new] > 30) & (a[new] <= 60))
    print('Rotation', loss.sum(), (loss & (a > 30)).sum(), (loss & new).sum(),
          (loss & g).sum(), (g & ~d).sum(), (d & ~g).sum())
```
