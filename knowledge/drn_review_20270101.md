# XYZ başlangıç gürültüsü ve DRN-PnP denetimi · 1 Ocak 2027

**[Run, devam]** [Kaggle deneyleri](drn_kaggle_20270101.md) 120 CPU yörüngesinden sonra 880 girdide 17 yüksek dereceli örnek buldu. Yalnız bu durumları düzelten iki kontrolün doğruluk farkı sıfır. Aşağıdaki karar ilk CPU çalışmasının kapsamını koruyor.

**Karar.** [Code/Run/Inference] Altı başlıkta doğrulanmış uygulama ayrıntıları var. Bunların deneylerdeki kayıplara yol açtığı gösterilmemiş. En güçlü iki iddia doğrudan sınanabildi. Sıfır başlangıcında kopyalar ilk SCD adımında ayrışıyor. İncelenen geliştirme pilotunda açık adımın eşleşme merkezini aşacağı derece hiç görülmedi. Protokol düzeltmesi olarak bozulma adından bağımsız bir okuyucu yerinde. Yöntem sorusu olarak ek noktaların gözleme ne ölçüde bağlanması gerektiği açık.

[Code] Raporun tabanı `research/antigravity-20270101` ve `origin/thesis-integration` aynı `c360e89c957b587d37ef37d96017bfd807f22607` sürümündeydi. Denetim dalı `research/drn-review-20270101`. 31 Aralık ve 1 Ocak tarihli iki pilotu aşağıda kendi sürümleriyle ele aldım. [30 Aralık kontrolü](xyz_session_20261230.md) koşullu k=8, T60, sıfır ek gürültü, sekiz ters geçiş, %95 SCD, t52 yüzey onaylı PCA ve tek t0 kararı. [Tez referansı](current_baseline.md) ayrı. Yöntem, ağırlıklar ve kabul ölçütleri değişmedi.

## 1. Kopyalar ne zaman ayrışıyor?

[Code] [Asıl okuyucu](evidence/xyz_joint_classify_20261226/inference.py#L65) ModelNet40 ve Scan için yazarın [ModelNet40C kodunu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L278-L310) çağırıyor. [ShapeNet uyarlaması](../scripts/shapenet_inference.py#L90-L112) aynı mantığı izliyor. Occlusion, LiDAR ve Density_inc için kare uzaklık < 10⁻⁸, yani mesafe < 10⁻⁴ kullanılıyor. Önerideki 10⁻⁶ yüz kat daha dar. [Ölçekleme](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/utils/pc_utils.py#L574-L584) maskeyi hesaba katmadan tüm satırlar üzerinde. Tür adı hazırlığı etkiliyor. Sınıf etiketi kullanıldığı veya bunun skorları yükselttiği sonucuna varılamaz. [28 Aralık SOR2 denetimi](xyz_next_20261228.md#L29) bu bağımlılığı zaten kaydetmişti.

[Run] [Yeni sayım](evidence/drn_review_20270101/counts.csv) eğitimden daha önce kullanılan 120 + 120 geliştirme nesnesi × 16 koşulu kapsıyor. Her hücredeki payda 120. Tablodaki farklı koordinat sayısı ham dizinin tam eşitliğine dayanıyor. [Çift çalışmasındaki](evidence/xyz_pairs_20261227/pairs.py#L6-L27) `valid_min/max`, maske sonrası tek kalan satır sayısıdır. Aynı niceliği her zaman ölçmezler.

| Koşul | Ham satır | ModelNet40 farklı | Scan farklı | En az bir tam kopya olan bulut, MN / Scan |
|---|---:|---:|---:|---:|
| Temiz | 1.024 | 1.024 | 1.018–1.024 | 0 / 2 |
| Cutout | 724 | 724 | 721–724 | 0 / 2 |
| Density | 649 | 649 | 646–649 | 0 / 2 |
| Density_inc | 1.024 | 929–961 | 927–962 | 120 / 120 |
| Occlusion | 1.024 | 591–1.024 | 384–1.024 | 1 / 1 |
| LiDAR | **768** | 26–423 | 55–426 | 120 / 120 |

[Run/Inference] Tüm satırlar ve tekil satırlar üzerinden hesaplanan merkezlerin uzaklığı, ham bulutun eksen ortalamaları çıkarıldıktan sonraki ortak standart sapmasına bölündü. LiDAR medyanı 0,0414 / 0,0387. Occlusion medyanı iki alanda da sıfır. Tekilleştirme, fiziksel nesnenin doğru merkezini garanti etmiyor. Örtülme görünür yüzeyin merkezini değiştirebilir. k=8 sonrası 1.024'ün altına düşen farklı koordinat sayısı Impulse için 2 / 16, Background için 12 / 74 bulutta görüldü. Tersine, Occlusion için 119 / 117 bulutta en az 1.024 nokta kaldı. A1'in hangi türlerde çalışacağı varsayımı bu nedenle tutmuyor. [SHREC eğitiminde](evidence/xyz_repair_20261226/shape_receipt.json) temiz girdi 2.048, Cutout 1.748 satır.

[Code] [12 katmanlı ağın](cloudfixer_denoiser_transfer_audit_20261112.md) nokta başına sıra kodu yok. [Yazarın φ fonksiyonu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/diffusion.py#L300-L307) tüm satırları alıyor. Özdeş anahtarların toplam dikkat kütlesi o küme içindeki tek anahtarın kütlesinin katıdır. Kopyalar silinirse softmax paydası da değişir. İdeal aritmetikte özdeş satırlar ağ içinde özdeş kalır. [Ters en yakın komşu](../cloudfixer_diffusion.py#L41-L51) eşit mesafede yalnız ilk satırı seçer. [Güncelleme](evidence/cf9_components_20261223/geometry.py#L18-L25) ters katkıyı yalnız o satıra ekler. İleri kırpma sınırındaki bağlar da farklı çözülebilir. **Bağ kırma simetriyi bozabilir.** Örneğin tek eksende tahmin (0,0,20), gözlem (1,10), %95 kırpma ile ilk iki tahmin açık adımda (1/6,1/12), [proksimalde](../pointcloud_proximal.py#L5-L16) (1/6,1/11) olur. [Çalışan karşı örnek](evidence/drn_review_20270101/check.py).

[Run] [Yeni CPU izi](evidence/drn_review_20270101/trace.csv) dondurulmuş önsel ve özgün [surface](evidence/xyz_r5_20261230/pose_live.py#L165) yoluyla üretildi. LiDAR ve Cutout'ta 40 + 15 pilotun tümü, ayrıca alan başına ilk kimlikte beş koşul. Her tam kopyayı kendi grubunun ilk satırıyla aynı zamanda karşılaştırdım. Ayrışma eşiği standartlaştırılmış koordinatlarda Öklid uzaklığı > 10⁻⁴. Sınıflandırıcı çağrılmadı.

| LiDAR, 55 girdi | Ayrışma görülen bulut | İlk temsilcisinden ayrılan kopya |
|---|---:|---:|
| İlk temiz tahmin, SCD öncesi | 0 / 55 | 0 / 21.370 |
| İlk SCD sonrası | 55 / 55 | 15.157 / 21.370 (%70,93) |
| t0, FPS öncesi | 55 / 55 | 18.232 / 21.370 (%85,32) |

[Run/Inference] LiDAR'da tam farklı koordinat medyanı 398'den 635'e çıktı. En seyrek örnekte 26'dan 105'e çıktı. İlk temsilciden uzaklaşan başka kopyalar kendi aralarında aynı kalabilir. Cutout'ta 55/55 girdi baştan 724 farklı koordinattı. Ayrışma, eksik yüzeyin doğru tamamlandığı veya sınıf doğruluğunun arttığı anlamına gelmez.

[Run] [Eski tam test CSV'sinden](evidence/paired_final_20261220/modelnet_per_corruption.csv) `D − XYZ_PM` DGCNN net doğruları +427, Cutout +229, LiDAR +224, kalan 13 tür −26. [Bu eşleme](paired_final_20261220.md#L15) tohum 0, T80, t50 PCA, proksimal adım ve PM 20/10/0. Mevcut A0 başka bir protokol. [T60, poz ve filtre kapalı, tek t0 geliştirme karşılaştırmasında](evidence/xyz_l4_20261228/legacy_pairs.csv) tam Gauss ile sıfır arasındaki net doğru farkı ModelNet40 / Scan sırasıyla Cutout için +8 / −9, LiDAR için +1 / 0 oldu. 15 tür ortalamasındaki fark −1,83 / −6,06 puan. Bu satırlar kopyaların nedensel payını ölçmüyor.

## 2. Diğer beş teşhisin doğruluk payı

### 1.2 · İleri SCD sayısı doğrulanıyor, çökme çıkarımı doğrulanmıyor

[Code/Inference] [Eşleme kodunda](../cloudfixer_diffusion.py#L41-L51) ileri yön tahmin satırlarının, ters yön geçerli gözlemlerin %95'ini aşağı yuvarlıyor. 1.024 / 200 için 972 / 190 doğru. Gerçek pilot LiDAR'ında 768 satırdan **729** ileri eşleşme tutuldu. Bir satırın seçilmesi, hedef konuma taşınacağını göstermez. Tek ileri kenarda açık adım mesafenin 1/12'sini kapatır. 200 tekil gözlem, yüzeyin %20'sinin görüldüğünü de göstermez. Seyrek tam yüzey ve sık örneklenmiş tek yüz aynı sayıyı verebilir.

[Code/Run] [obs_only](evidence/xyz_repair_20261226/worker.py#L23-L65) sıfır başlangıcında ileri terimi tamamen kapatıyor. [ModelNet40](evidence/xyz_repair_20261226/modelnet_per_corruption.csv) ve [Scan](evidence/xyz_repair_20261226/scan_per_corruption.csv) için sekiz, [SHREC](evidence/xyz_repair_20261226/shapenet_per_corruption.csv) için yedi bozulma ve ayrıca temiz satırlar var. 15 tür iddiası hatalı. Ters eşleşme tek başına da kopya ayırabilir. Aynı önselde kısmi ileri kırpma bu deneyde ölçülmedi.

### 1.3 · Çiftlerde doygunluk gerçek, yorumun bir bölümü yanlış

- [Code/Run] [unit_std](evidence/xyz_joint_classify_20261226/inference.py#L66) tüm satırların koordinat başına ikinci momentini sayısal toleransla bire getirir. [geometry](evidence/xyz_pairs_20261227/pairs.py#L6-L31) yalnız maskeden geçen ve orada bir kez bulunan koordinatları kullanır. Okuyucu bir temsilci bıraktıysa o satır kalabilir. ModelNet40 LiDAR'da hesaplanan tekil moment 0,941–1,056 aralığında. [Tek katsayının en az 0,999 olduğu oranlar](evidence/xyz_pairs_20261227/geometry.csv) 1.692/1.800 ve 1.697/1.800. Her girdide özdeşlik iddiası yanlış.
- [Code/Inference] Eşleşmeleri bozuk geometride yeniden seçmek sabit çiftler için türetilen varyans yorumunu zayıflatıyor. Kodun bağıl enerjisi seçilen çiftlerde ortalama kare mesafenin **altıda biri**. 1-NN için evrensel 30 kat sabiti çıkarılamaz. İç boyut, ölçek, yoğunluk, karşılıklılık ve kırpma etkili. [T4 tanılarında](evidence/xyz_pairs_20261227/t4/receipt.json) t80'de (σ/α)² ≈ 0,05325. Bağıl enerji medyanı 0,00207 / 0,00105, temiz referansa mutlak fark medyanı 0,00068 / 0,00039.
- [Run] Ortalama bağıl katsayı **yalnız 15 bozulmada 0,99645 / 0,99077**. Rapordaki 0,9965 / 0,9913 temiz girdiler eklenince elde ediliyor. Karşılıklı çift kapsamı 0,5865 / 0,6072 uygun satırlar üzerinden. Tüm satırlarda girdi başına ortalama 0,5627 / 0,5829. Kalanlara 0,5 çarpanı veriliyor. T4'te toplam norm oranı %77,15 / %78,86.
- [Run/Inference] [Scan'de çift eksi sıfır](evidence/xyz_pairs_20261227/t4/scan_paired.csv) −4,78 [−7,17, −2,44] puan. Eş normlu izotropik kontrole göre **+0,17 [−1,39, +1,72]**. Eşleşmeyen satırların katsayısını tek başına değiştiren bir karşılaştırma yok. Kaybı doğrudan 0,5'e bağlayamayız.

### 1.4 · DDIM'deki katsayı neyi ölçüyor?

[Code/Inference] T60'ta sıfır başlangıcı, ilk geçişte dönüş yok, $r_t=\sigma_t/\alpha_t$ ve $\Delta=\tilde x_0-\hat x_0$. [Kod](../cloudfixer_diffusion.py#L123-L164) tam olarak şu eşitliği veriyor.

$$
\frac{z_{52}}{\alpha_{52}}=y-(1-r_{52}/r_{60})(y-\hat x_0)+\Delta .
$$

[Run] [Yüklenen EMA çizelgesinde](evidence/drn_review_20270101/schedule.txt) σ oranı 0,86750, r oranı **0,86436**. Ağın ilk düzeltmesinin %13,56'sı artı SCD düzeltmesi uygulanıyor. $y-\hat x_0$ ağın tahmin ettiği farktır. Temiz gerçek şekil bilinmediğinde bunun ne kadarının gerçek bozulma olduğu bilinmez. Kusursuz tahminde bile ara zamanda artığın bir kısmını korumak [DDIM, Denklem 12](https://openreview.net/pdf?id=St1giarCHLP#page=5) ile uyumludur. Sonraki adımda ağ yeniden çağrılır. İlk vektörün sekiz adım boyunca tekrar edildiği ya da yörüngenin her adımda dağılım dışı olduğu sonucu çıkmaz.

[Run] [CF30 faktöriyel deneyi](evidence/xyz_r5_20261230/20261230T110424Z_xyz_factors5_live.csv) üç zaman kuralı ortalamasında her turda yeni gürültüye +4,00 / +7,26 puan veriyor. Bu [30 optimizasyon turuna](evidence/xyz_r5_20261230/factorial.py) ait. XYZ'deki ağ çıktısı ile dışarıdan üretilen rastgele vektör farklı nicelikler.

### 1.5 · Gürültü genliği ve V

[Code/Inference] [29 Aralık sürekli genlik](evidence/xyz_next_20261228/adaptive.py#L39) V'yi, [30 Aralık ayrık seçim](evidence/xyz_r5_20261230/adaptive_live.py#L40-L55) kalibre edilmiş yerel düzlem artığını kullanıyor. İlki V'nin hesaplanması için ağ çağrısı gerektiriyor. İkincisinde k=8 kalibrasyonu başarısız, k=16 tek ölçek kullanılmış. Bağımsız eklemeli gürültüyü hedef varyansa tamamlamada küçük s için daha çok gürültü vermek doğru yöndür. Çarpan 0,5, nicemleme ve heterojen bozulmalar nedeniyle tam varyans eşliği beklenmez. Temiz sınıf kararını korumak farklı bir hedef.

[Run] [Scan, 225 bozuk girdi](evidence/xyz_r5_20261230/20261230T102739Z_xyz_budget5_detail.json) için t ve genliği beraber seçen `joint` 201 kez, yalnız genliği seçen `amount` 212 kez 0,5 verdi. [T60 sıfıra göre](evidence/xyz_r5_20261230/20261230T102739Z_xyz_budget5_live.csv) ilki 181−179 = **+2**, ikincisi 170−179 = **−9** net doğru. 201 sayısı hasar kanıtı olamaz. [V stres denetiminde](xyz_next_20261228.md#L316) yapay tek taraflı kesimde 17/40 ve 14/15, 30° dönüşte 16/40 ve 9/15 **sekiz geçiş** seçildi. Bu, standart Cutout ölçümü veya fiziksel yüksek gürültü sınıfı değildir. [Wang vd., Denklem 15](https://arxiv.org/html/2509.14560v1#S4.SS3) öğrenilen skor normunu, [buradaki vekil](evidence/xyz_next_20261228/sampling.py#L46-L58) ise maskeli düzeltme uzunluğunu kullanıyor.

### 1.6 · Zaman seçici, LION ve açık adım

[Code/Run] [Seçici](evidence/xyz_time_20261227/selector.py#L14-L49) M'yi doğrudan vermiyor. Eğitimde aynı örneğin üç koluna aynı M atanıyor. [Bilinen altı türde %56,41 / %55,83](evidence/xyz_time_20261227/fit_audit.csv) gerçek temiz–bozuk kontrolüne ait. Üretilmiş–bozuk birincil karşılık %59,11 / %68,23. Scan'deki 183/225, eşiğe ulaşılamadığında t80'e dönme sayısı. [Sabit t120'de](xyz_time_20261227.md#L57) Scan tam %46,67, sıfır %63,11. Uzun başlangıçta tam Gauss da kaybediyor. M'yi ekleme ve aynı gürültüyle zaman seçme etkileri ayrıştırılmadı.

[Run] [LION arşivindeki](evidence/xyz_lion_20261227/t4/receipt.json) %99,17 / %96,89 **ortak modun iki uçta toplam kırpılma oranı**. Alt ve üst sayılar sırasıyla 180 ve 415 (600), 80 ve 138 (225). İki farklı uç var. Ortalama ortak katsayı 0,697 / 0,630, bağıl katsayı 0,998 / 0,997. [Kod](evidence/xyz_lion_20261227/latent.py#L19-L44) ilk üç kanalı değiştiriyor. Tek sabite çökme veya normalizasyon eksikliğinin tek neden olduğu gösterilmedi.

[Code/Run] Açık güncellemede toplam derece $d_i=k_i^{fwd}+n_i$ ise eşleşme merkezine alınan yol $d_i/12$. Derece 12 olduğunda adım tam merkezde biter. **Derece 12’yi aştığında** adım merkezi geçer. Sabit merkez ve eşleşmede 12 < d < 24 için hata yön değiştirerek azalır. Tek adımlık bu özellik değişen zincirde salınım kanıtı vermez. [Önceki matematik notu](proximal_scd_origin_20261223.md#L41) aynı eşiği veriyor. Yeni 120 CPU izinde 738.368 satır-adımda en büyük derece 12, aşan 0. Bu sayı diğer takvim veya tüm girdiler için üst sınır sayılmaz. [26 Aralık proksimal kolları](evidence/xyz_repair_20261226/worker.py#L47-L78) ve [29 Aralık alternatifleri](evidence/xyz_next_20261228/scd.py) nedeniyle bütün koşuların açık adım kullandığı iddiası da hatalı.

## 3. Raporun tarih aralığından sonraki en yakın deneyler

[Run] Buradaki iki sonuç `c360e89` sonrasındaki `research/xyz-contribution-audit-20261226` dalından. İkisi de görülen eğitim nesneleri üzerinde keşif düzeyinde. Aşağıdaki yollar o çalışma ağacına göre verildi. Tam DRN-PnP'nin sonucu olarak kullanılamazlar.

**31 Aralık, ek noktalarda Gauss.** [Code/Run] `69d62a3:knowledge/xyz_completion_20261231.md` ile `scripts/xyz_completion_20261231/sampler.py`. M gözlem ve M ek satırın ilk durumu $[\alpha y,\alpha y+\sigma\varepsilon]$. Gözlemi kilitleyen ve serbest bırakan kollar, deterministik eşleri, SCD açık ve kapalı ölçüldü. T60, poz kapalı, iki Gauss çekimi. 40 ModelNet40, 45 Scan ve 32 SHREC eğitim nesnesi. Yönlü yarı kesimde ilk iki alanda 512 → 1.024, SHREC'te 1.024 → 2.048. Gözlem başına bir serbest kopya var. İleri SCD hâlâ 2M üzerinden. A1'in tam birleşimi burada yok.

[Run] H saklı noktalardan bütün çıktıya, F yalnız ek noktalardan temiz şekle en yakın mesafe. İkisi de temiz şeklin medyan komşu mesafesi cinsinden. Küçük değer iyi. Aşağıdaki sayılar yönlü yarı kesmede aynı kilit ve SCD koşulunda **ek Gauss eksi sıfır** karşılaştırmasıdır.

| Gözlem | H azalması, MN / Scan / SHREC | F artışı | Net doğru farkı, çekim ortalaması |
|---|---|---|---|
| Kilitli, ön kayıtlı | %1,20 / %1,07 / %1,08 | 0,230 / 0,358 / 0,159 | −1 / −1 / +1,5 |
| Serbest, ek tanı | %3,23 / %2,63 / %3,16 | 0,228 / 0,364 / 0,153 | 0 / −2,5 / −1 |

[Run/Inference] Kilitli kolda H 117/117 nesnede azaldı. Eş alan kazancı **%1,116 [0,983, 1,274]**. Ön kayıtlı %5 eşiği aşılmadı. F 113/117 nesnede büyüdü. Serbest kolda da F 113/117 nesnede büyüdü. Görünmeyen bölgeye yaklaşmak, üretilen noktaların gerçek yüzeye yaklaşmasını garanti etmedi. Kamera deneyinde bu saklı hedef yok. H ve F kamera veya gerçek LiDAR sonucu olarak yorumlanamaz. Sabit 512 satırlı yönlü ModelNet örneğinde aynı A çıktısını 1.024'e FPS ile taşımak yerine her satırı ikilemek doğru sayısını 9/40'tan 20/40'a çıkardı. Bu, sınıflandırıcı girişinin ayrıca kontrol edilmesi gerektiğini gösteriyor.

**1 Ocak, taze ve tekrarlanan DDIM gürültüsü.** [Code/Run] `36004a7:knowledge/xyz_noise15_20270101.md` ile `scripts/xyz_noise15_20270101/sample.py`. Her alandan sekiz eğitim nesnesi, 15 bozulma, üç çekim, ham B1, t52 PCA ve tek t0. Altı iç geçişte (52→45 ile 15→8 arasında) tüm satırlarda η=0,25. İlk geçiş deterministik. Dokuz çağrılı sıfır %71,389, taze %70,000, tekrar %69,259. Eş alan makro15'te taze eksi sıfır **−1,389 [−3,426, +0,648]**, taze eksi tekrar **+0,741 [−0,648, +2,222]** puan. 8.832 oyluk arşivde sınıf doğruluğu alanlarını kontrol ettim. Bu üç ortalamayı ve iki aralığı kayıtlı panel sırasıyla yeniden hesapladım. 10.000 eşli nesne bootstrap, tohum 20270101. Bu karşılaştırma, t60→52'de başlatılan merkezlenmiş ve tavlanmış A2'yi açık bırakıyor. CF30'daki etkiyi XYZ için doğrulamıyor.

## 4. DRN-PnP'nin matematiksel ve deneysel sınırları

**A1 · Gözlem ve ek noktalar.** [Inference] Bilinen bir satır seçme matrisi için boş kalan indisler çekirdek uzayını temsil edebilir. Burada operatör bilinmiyor. İlk indisler atansa da tüm tahmin satırları hareket ediyor. En küçük K ileri kalıntıyı seçmek, gözlem indislerini seçme garantisi vermiyor. Ek satır ileri seçime de ters eşleşmeye de girebilir. Kapsanmayan tekil gözlemler kalabilir. Bu nedenle öneriyi *gözlemlerle başlatılan ve eklenen noktalar* olarak anlatmak daha doğru. K sayısını azaltmak, eşleşme kimliklerini sınırlandırmak ve toplam çekim kuvvetini azaltmak ayrı müdahaleler.

[Code/Inference] 1.024 eşiği de karışıklık yaratıyor. [ModelNet FPS ile 1.024'e dönerken Scan değişken uzunluğu alıyor](evidence/xyz_joint_classify_20261226/inference.py#L150-L168). A1 noktaları hem önsele hem başlığa ekliyor. SHREC Cutout'ta 1.024 eşiği bu boşluğu görmüyor. [PCA](../cloudfixer_rotation.py#L47-L59) geçerli indekslerden iki yarı oluşturuyor, [yüzey onayı](../cloudfixer_rotation.py#L102-L124) gözlem olarak verilen tensörün tüm satırlarını kullanıyor. Yapay başlangıç noktaları yüzey kanıtına karışmamalı. Gözlem, ağ durumu ve başlık okumasının ayrı tarif edilmesi gerekir.

**A2 · Gürültü karışımı.** [Inference] Etkin ε'yi yeniden hesaplayan varyantta düzeltme katsayısının $\alpha_s-\alpha_t\sigma_s/\sigma_t$ olması doğru. Eski ε ile doğrudan katsayı $\alpha_s$. Büyük katsayının daha iyi olacağı kanıtlanmıyor. Bir sonraki durumun yeni gürültü koşullu kovaryansı
$$
\sigma_s^2\zeta_t\left(I_N-\mathbf1\mathbf1^\top/N\right)\otimes I_3 .
$$
[Code/Inference] Bu matris merkez yönünde sıfır, her koordinatın varyans çarpanı $1-1/N$. [Yazar uygulamasında](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/diffusion.py#L676-L683) açıklama satırına rağmen `torch.randn` dönüyor. Üstelik düzeltilmiş tahmin temiz veri dağılımından örnek olarak gösterilmedi. Dolayısıyla eğitim marjinaline dönüş, hata büzülmesi ve tek yörüngede bağımsız çekimlerin birbirini ortalaması garanti edilemez. Merkezleme yalnız yeni rastgele terimin doğrudan merkez kaymasını sıfırlar.

[Code] Yüklü çizelgede σ₀ ≈ 0,003162. Önerilen ζ son geçişte bile pozitif. t0 bir ağ okuması, t0 sonrasında geçiş yok. Son geçişlerin gerçekten deterministik olması istenirse ilgili adımlarda ζ açıkça sıfırlanmalı. İlk geçişi değiştirmek t52'deki poz kararını da değiştirebilir. Akış şemasındaki σ oranı ile denklemin σ/α oranı aynı değil.

**A3 · Ağırlıklı proksimal.** [Inference] Sabit eşler, sabit ve negatif olmayan ağırlıklar, $c s_t>0$ ve $\tau_t\geq0$ koşullarında verilen kesir doğru. O adımda tahmin ile atanmış hedeflerin dışbükey birleşimidir. Bir kez ağırlık sabitlemek tüm Cauchy ve yeniden eşleme problemini çözmez. Çokluğa göre zayıflatma itme kuvveti üretmez. Aykırı bir küme kendi yakın tahminini bulursa kalıntısı küçük kalır. [Şiddet 5 üreticisinde](../datasets_mate/create_corrupted_dataset.py#L451-L459) Background, 1.024'e 51 satır ekler. Filtre öncesi oran 51/1.075 = %4,74. Eşleşme kırpması en uzak çiftleri çıkarır, aykırı kimliklerini bilmez. q=0 durumunda τ sabittir. c ve τ₀ önceden belirlenmeden protokol tekrarlanamaz.

## 5. Kaynak ve özgünlük denetimi

| Birincil kaynak | Değerlendirme |
|---|---|
| [Zhou vd., PVD, ICCV 2021, §3.2](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhou_3D_Shape_Generation_and_Completion_Through_Point-Voxel_Diffusion_ICCV_2021_paper.pdf#page=4) | [Paper] Gözlenen kısmı sabit tutup yalnız eksik serbest noktalara difüzyon uyguluyor. Önemli bir öncül. Koşullu eğitim ile donmuş koşulsuz önselin test zamanı kullanımı ayrılmalı. |
| [Cheng vd., NSDS, IJCAI 2023, §4.2, Denklem 11 ve Algoritma 1](https://www.ijcai.org/proceedings/2023/0069.pdf#page=4) | [Paper] Doğru bildiri 69. [68](https://www.ijcai.org/proceedings/2023/68) nöron bölütleme çalışması. NSDS her gözlem için tahmindeki en yakın noktayı seçerek dinamik operatör kuruyor. Tamamlama modeli y=Ax. [DDNM ve DDNM+](https://arxiv.org/abs/2212.00490) içinde basit menzil formülü gürültüsüz duruma ait, artı sürüm gürültülü gözlemi de ele alıyor. |
| [Zhang vd., ICCV 2025, s. 3](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Distilling_Diffusion_Models_to_Efficient_3D_LiDAR_Scene_Completion_ICCV_2025_paper.pdf#page=3) | [Paper] Eksik LiDAR taramasını çoğaltıp gürültüleyerek başlatma da önceden kullanılmış. Sahne tamamlama ile nesne sınıflandırma hedefleri farklı. |
| [Zhu vd., DiffPIR, CVPR Workshops 2023, Algoritma 1, Denklem 13–15](https://openaccess.thecvf.com/content/CVPR2023W/NTIRE/papers/Zhu_Denoising_Diffusion_Models_for_Plug-and-Play_Image_Restoration_CVPRW_2023_paper.pdf#page=4) | [Paper] Etkin ε ve ζ karışımı doğru aktarılmış. H ve gürültü seviyesi biliniyor. Analitik çözüm yoksa birinci derece yaklaşım da sunuluyor. |
| [Zhang vd., DAPS, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Improving_Diffusion_Inverse_Problem_Solving_with_Decoupled_Noise_Annealing_CVPR_2025_paper.pdf#page=4) ve [Ek A.1](https://arxiv.org/html/2407.01521v2#A1.SS1) | [Paper] ICLR atfı hatalı. Temiz-uzay koşullu örneklemesi önemli. Langevin seçeneklerden biri. ζ=1 yalnız yeniden gürültüleme benzerliği sağlar. |
| [Xu vd., Restart, §4.2, Teorem 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/f2543511e5f4d4764857f9ad833a977d-Paper-Conference.pdf) ve [Wu vd., PnP-DM, Algoritma 1](https://arxiv.org/html/2405.18782v2) | [Paper/Inference] Restart'ın ileri sıçrama ve geri çözüm döngüsü için dağılım hata sınırı ile PnP-DM'in koşullu örnekleme hedefi, önerilen tek yörüngeye doğrudan aktarılamaz. |
| [Wu vd., DCD, NeurIPS 2021, s. 3–4](https://proceedings.neurips.cc/paper_files/paper/2021/file/f3bd5ad57c8389a8a1a541a76be463bf-Paper.pdf#page=4) ve [PointDPS v1, ek S1–S2](https://arxiv.org/html/2612.24048v1) | [Paper] DCD eşleşme çokluğunu dikkate alan ölçüt. PointDPS ekinde Chamfer içeren ADMM karşılaştırmaları var. A3'ün tek yönlü kuvvet azaltması DCD'den esinli. [Yerel sabit eşleşme çözümü](proximal_scd_origin_20261223.md) de zaten mevcut. |

[Inference/Open] Taramada ölçüt olarak 3B tamamlama, aynı koordinatları çoğaltarak başlatma, ters geçişte stokastik güncelleme ve denetimsiz veri tutarlılığı kullanıldı. Tam kombinasyonun ilk olduğunu belgeleyen kapsamlı bir sistematik tarama yapılmadı. Savunulabilir soru, donmuş bir XYZ önselinde ek satırlarla gözlem eşleşmelerini seçici biçimde bağlamanın **eş nokta sayısı ve eş gürültü enerjisinde** fayda sağlayıp sağlamadığıdır.

## 6. Hangi deney karar değiştirir?

1. **Okuyucuyu ayır.** Eski okuyucu, aynı 10⁻⁴ eşiğiyle türden bağımsız maske ve yalnız tekil gözlemlerden ölçekleme ayrı kollar olsun. CF30 ve XYZ'ye aynı gerçek gözlem temsilini ver. Önce ham, sonra ortak k=8. Yönteme tür veya türe bağlı rastgelelik anahtarı vermeden aynı çekimleri eşle.
2. **Önceki 2M pilotunu tamamla.** Aynı gözlem, aynı ek satırlar, aynı başlık örneklemesi ve poz kapalıyken iki faktörü çaprazla. Ek satırlarda sıfır / Gauss ve ileri kırpmada %95 × toplam / %95 × gözlem. Gözlemlerin zincir boyunca kilit durumunu sabit tut. Satır eklemeyen kontrol, yalnız başlıkta dengeli çoğaltma ve eş enerjili izotropik gürültü ile farkı ayrıştır. H ve F'yi birlikte, doğruluğu ayrıca ölç. Kamera için gerçek saklı yüzey yoksa o metriği boş bırak.
3. **A2 ve A3'ü ayrı tut.** A2'de aynı ζ için taze, tekrar ve yalnız ε küçültme kontrolleri kullan. Erken gürültünün PCA kararını değiştirmesini poz kapalı veya ortak kararla denetle. A3'te standart proksimal, yalnız Cauchy, ardından çokluk ve tavlama etkilerini ayır. Eşleşme derecesi, büyük kalıntı ağırlığı, ön işleme dahil B1 süre ve bellek kaydı tut.
4. **Ölçütleri kilitle.** 40 + 15 pilotta tek temiz hata 2,50 / 6,67 puan. Tek çekimde ≤1 puan sınırı net bir kayba bile izin vermiyor. Çoklu aday seçiminin ardından aynı nesne bootstrap'ı bağımsız doğrulama sağlamaz. 80 / 105 de önceki deneylerde görülmüş geliştirme verisi. Tohumları ve 15 bozulmayı nesne içinde tut. Üçüncü alan için ayrı eğitim planı gerekir. CF9 eş çağrı, CF30 sistem kontrolü, iki sayısal CF30 tekrarı ayrı. [Geliştirme sınırı](plans/xyz_handoff_20261230.md) korunur.

[Open] Bit eşliği sadece aynı sıra, maske, ölçek, tensör düzeni ve güncelleme korununca anlamlı. Permütasyon sınamasında nokta ve rastgele vektörler birlikte taşınmalı, çıktı ters sırada toleransla ve küme olarak karşılaştırılmalı. FPS, eşit uzaklıklar ve PCA'nın satır tabanlı yarıları özel durumlar. A1 ile satır sayısı, dolayısıyla dikkat maliyeti değişiyor. [237 / 235 ms](evidence/xyz_r5_20261230/20261230T094611Z_xyz_direction5_live.csv) mevcut L4 kontrolüne ait. Dokuz önsel çağrısı korunabilir. Yeni yöntemin 240 ms, üç kat hız ve her alanda +2–3 puanı ölçülmedi.

[Run] [Yeniden üretim, imzalar ve kapsam](evidence/drn_review_20270101/README.md). Bu incelemede GPU, resmî test veya ayrılmış 120 + 120 kullanılmadı. Yalnız arşivlenmiş eski test toplamlarına başvuruldu. Bu çalışma A1–A4 uygulaması veya yeni sınıf başarısı ölçümü içermiyor.
