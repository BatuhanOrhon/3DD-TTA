# Proximal SCD ve yüzey onaylı PCA ne kadar özgün?

22 Aralık 2026 · [Güncel D](current_baseline.md) · [PM için atıf kararı ve ölçüm](gsd_trajectory_attribution_20261025.md) · [Hız ve doğruluk](adapter_accuracy_speed_20261222.md)

**[Inference]** Hakemin en güçlü itirazı, iki ana bileşenin de bilinen parçaların doğal uygulaması olması. SCD'nin kaynağı doğrudan 3DD-TTA. Sabit eşleşmeler için yazdığımız güncelleme, standart kuadratik proksimal çözümün özel hali. PCA'daki 24 seçenek ve kimliğe yakınlık ölçütü Li vd. ile özellikle yakın. Mevcut kanıtla en güçlü iddia, küçük bir dönüş önerisinin bozuk gözlemdeki yüzeylerle sınanmasının, gereksiz düzeltmeleri ne kadar önlediği. Yeni kayıp, yeni genel çözücü, ilk PCA kanonikleştirme veya tüm açılara dayanıklılık iddiaları desteklenmiyor.

| İddia | [Inference] Özgünlük riski | Yazıda savunulabilir sınır |
|---|---|---|
| Seçici Chamfer'ı biz geliştirdik | Çok yüksek | Dastmalchi vd. kaybını ve kod kökenini açıkça kaynaklandır. |
| Sabit komşulukta kapalı çözüm yeni bir matematiksel yöntem | Çok yüksek | Bilinen çözümün iki yönlü, kırpılmış ve tekrarlı eşleşmelere uygulanışını türet. |
| Denoiser geri yayılımı olmadan XYZ düzeltmesi | Orta–yüksek | Uygulama kararı olarak sun. Aynı önselde maliyet ve hata etkisini ayrı ölç. |
| 24 PCA çerçevesi içinden en küçük dönüşü seçme | Yüksek | Li vd. Denklem 5 ile aynı sıralama cebirini ve referans farkını belirt. |
| Dönüşü sınırlandırma, gözlemde iki yama grubuyla sınama ve kabul edilirse zincire taşıma | Orta | İncelenen kaynaklarda aynı karar dizisine rastlanmadı. Ayrı bileşenlerin dayanakları ve olumsuz kontroller aşağıda. |
| t50 tahmini PCA için zorunlu | Yüksek deneysel risk | Doğrudan gözlemden öneri üreten F ile fark çok küçük. F de dönüşü t50'de uyguluyor. |

## 1. Proximal SCD

### Kaynaklar ve eşleşme derecesi

| [Paper] Öncül | Ortak işlem ve [Code/Inference] fark |
|---|---|
| [Dastmalchi vd., 3DD-TTA, WACV 2025, §3.3, Denklem 11 ve Algoritma 1](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=5) | **Doğrudan yöntem kaynağı.** İki yönde en küçük karesel en yakın komşu mesafelerini tutuyor. Yerel ve şekil latentlerini gradyanla yönlendiriyor. D temiz XYZ'de eşleşmeleri bir alt adım için donduruyor. Denklem 11'deki küme büyüklüğüne bölme ile bizdeki toplamın ölçeği farklı. |
| [Chetverikov vd., Trimmed ICP](https://www.sciencedirect.com/science/article/pii/S0262885604001179) ve [Zhang vd., Fast and Robust ICP, s. 3, Denklem 1–4](https://arxiv.org/pdf/2007.07627#page=3) | İlki küçük artıkların tutulmasını, ikincisi sabit komşulukla orijinal amacı üstten sınırlayan bir yardımcı problem kurmayı açıklıyor. ICP tek bir rijit hareket çözüyor. Biz her noktayı kendi temiz tahminine bağlayarak ayrı güncelliyoruz. |
| [Parikh ve Boyd, Proximal Algorithms, §6.1.1](https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf#page=55) ve [Zhu vd., DiffPIR, CVPRW 2023, Denklem 10b](https://openaccess.thecvf.com/content/CVPR2023W/NTIRE/papers/Zhu_Denoising_Diffusion_Models_for_Plug-and-Play_Image_Restoration_CVPRW_2023_paper.pdf#page=4) | Kuadratik proksimal formül ve difüzyonda önsel ile gözleme sadakati dönüşümlü uygulama yerleşik. DiffPIR görüntü operatörüyle çalışıyor. Burada eşleşmeler geometriden kuruluyor. |
| [Shtanchaev vd., Guess & Guide v1, §3 ve Ek B.2, Remark B.4](https://arxiv.org/html/2603.07860v1) · [aynı çalışmanın Spin v3 sürümü](https://arxiv.org/abs/2603.07860v3) | **Belgelenmiş esin kaynağı.** Temiz tahminde gözlem tutarlılığı, doğrusal operatör için kapalı çözüm ve gürültü bilgisiyle geri dönüş. Bizde her adımda XYZ eşleşmesi ve deterministik taşıma var. Seyrek zamanlama ve stokastik yeniden gürültüleme aktarılmadı. [Proje geçmişi](lion_integration_originality_audit_20261108.md) |
| [Shim vd., CloudFixer, ECCV 2024, §4.2](https://arxiv.org/html/2407.16193v1) ve [Song vd., DDIM, Denklem 12](https://arxiv.org/abs/2010.02502) | D, CloudFixer'ın eğitilmiş XYZ önselini kullanıyor. CloudFixer'ın ileri gürültüleme altında hedef üretip parametreli dönüşü ve kaymaları optimize eden yordamından ayrılıyor. Ters geçişteki deterministik yeniden birleştirme DDIM ile ilişkili. |
| [Oh vd., PointDPS, 15 Aralık 2026 ön baskısı, Denklem 9, Tablo 4 ve ek](https://arxiv.org/html/2612.24048v1) | Yakın tarihli 3B ters problem çalışması. Ana yöntem enerji uzaklığıyla gradyan yönlendirmesi kullanıyor. Chamfer bir karşılaştırma kolu. Ekteki ADMM-TV'de Chamfer'lı güncelleme iç gradyan adımlarıyla yaklaşık çözülüyor. Görev geometrik geri kazanım. Sabit kırpılmış eşleşmelerin kullanıldığı bu tezdeki kapalı çözüm raporlanmıyor. 21 Kasım tarihli XYZ kodundan (`ab88723`) sonra duyuruldu. İlgili çalışma olarak anılmalı. |

### Neyi tam çözüyoruz?

[Code] [Komşu ve maske seçimi](../cloudfixer_diffusion.py#L37-L80), [kapalı çözüm](../pointcloud_proximal.py#L5-L16), [zincire aktarım](../cloudfixer_diffusion.py#L134-L169). Her temiz tahminde ileri yönde tüm adaylar, ters yönde geçerli gözlem noktaları alınır. İki yönde de en küçük karesel mesafelerin %95'i aşağı yuvarlanarak tutulur. Aynı çift iki yönde seçilirse iki kez sayılır. Eşleşmeler sonraki zamanda yeniden hesaplanır.

[Code/Inference] Temiz tahmin $q_i$, gözlem $r_j$, iki yönden gelen eşleşme çokluğu $m_{ij}$, $n_i=\sum_j m_{ij}$ ve $s_i=\sum_j m_{ij}r_j$ olsun. Sabit eşleşmelerle çözülen problem ve sonucu

$$
\min_z \tfrac12\sum_i\|z_i-q_i\|^2+
\tfrac{\tau}{2}\sum_{ij}m_{ij}\|z_i-r_j\|^2,
\qquad z_i^*=\frac{q_i+\tau s_i}{1+\tau n_i}.
$$

Her eşleşme için birim matristen ilgili satırı seçen $H$ ve eşleşmiş gözlemleri dizen $b$ ile normal denklem $(I+\tau H^T H)z=q+\tau H^T b$ olur. $H^T H$ köşegeni $n_i$ değerleridir. Dolayısıyla genel doğrusal proksimal çözüm doğrudan bu ifadeye indirgenir. Eşleşmesi kalmayan nokta değişmez. Aynı işlem, sabit çiftler için yarım karesel toplamın gradyanından $\tau/(1+\tau n_i)$ katsayılı tek adımla da yazılabilir. Bu eşdeğerlik ağ üzerinden geri yayılım gerektirmez.

[Inference] **Tam çözümün sınırı** sabit çiftli yardımcı problemdir. Eşleşmeleri ve kırpma maskelerini de konuma göre değiştiren problemin küresel optimumu kanıtlanmıyor. Sabit eşleşmeler ilk konumda en ucuz seçeneklerden oluştuğu için yalnız bu alt adımda, yeniden eşleşmiş kırpılmış toplam eski değeri aşamaz. Bu yerel özellik sonraki difüzyon adımı, sınıflandırma doğruluğu veya yön başına ayrı ortalama alan `trimmed_scd` için bir garanti vermez. $\tau=0{,}1$ toplam ölçeğiyle birlikte raporlanmalı.

[Open] Kazancın ne kadarı çözücüden geliyor? Aynı XYZ ağı, aynı gürültü ve adım sayısı, aynı poz ve PM ile düzeltmesiz sürüm, iki yönlü aynı maskelerde tek sabit katsayılı adım ve kapalı çözüm karşılaştırılmalı. Eşdeğer nokta başı katsayı yalnız sayısal doğrulama kontrolüdür. Fark kaybolursa özgün katkı iddiası uygulama ve maliyetle sınırlanır. CF30 ile toplam sistem farkı çözücünün tekil etkisini ölçmüyor.

## 2. Yüzey onaylı PCA

| [Paper] Kaynak | [Code/Inference] Benzerlik ve atıf gerekçesi |
|---|---|
| [Xiao vd., PCA ve çerçeve belirsizliği](https://arxiv.org/abs/1910.08901) ve [Puny vd., Frame Averaging, ICLR 2022, s. 5](https://arxiv.org/pdf/2110.03336#page=5) | Özvektör işaretleri birden fazla çerçeve üretir. Bu eserler birden çok çerçeveden özellik veya ağ çıktısı birleştirir. D tek bir küçük hareketi dener. Rotasyon değişmezliği garantisi yok. |
| [Feiran Li vd., ICCV 2021, §3–4 ve §6.1 Denklem 5](https://openaccess.thecvf.com/content/ICCV2021/papers/Li_A_Closer_Look_at_Rotation-Invariant_Deep_Point_Cloud_Analysis_ICCV_2021_paper.pdf#page=7) | **En yakın matematiksel eşleşme.** 24 sağ elli çerçeve aynı aileden. Ana yöntem öğrenilmiş poz seçici kullanır. Denklem 5'teki ayrı tanı deneyinde adaydan hizalı temiz referansa göreli dönüşün kimliğe uzaklığı küçültülür. Biz mevcut eksenleri referans alarak önerilen hareketin kendisini küçük tutuyoruz. |
| [Hoppe vd., §3.2](https://hhoppe.com/recon.pdf) ve [Weinmann vd., Tablo 1](https://isprs-annals.copernicus.org/articles/II-3/181/2014/isprsannals-II-3-181-2014.pdf#page=3) | Yerel normal, en küçük özdeğere karşılık gelen özvektörden bulunur. Düzlemsellik katsayısı da aynı kaynaktaki özdeğer sırası gözetildiğinde Weinmann vd. ile aynıdır. Artan özdeğerlerle $(\lambda_2-\lambda_1)/\lambda_3$ kullanıyoruz. |
| [Straub vd., CVPR 2014, §3](https://jstraub.github.io/download/straub2014mmf.pdf#page=3), [Ghanem vd., CVPR 2015](https://openaccess.thecvf.com/content_cvpr_2015/papers/Ghanem_Robust_Manhattan_Frame_2015_CVPR_paper.pdf#page=3) | Normallerin birbirine dik eksenlere uyumu Manhattan çerçevesi literatüründe var. Biz önceden belirlenmiş tek hareketin gözlemdeki etkisini sınıyoruz. |
| [CanDO, Park ve Park, §3–5 ve Tablo 1](https://arxiv.org/html/2610.34850v1), [Chowdhury vd., Ek N, Tablo 22](https://arxiv.org/html/2611.03952v1) | Testte PCA ile duruş düzeltmenin doğrudan örnekleri. CanDO güven sorgularıyla CMA-ES araması yapıyor ve PCA ile PCA + güven kontrolleri veriyor. Diğer çalışma üçüncü momentle işaret belirleyip girdi PCA'sını test ediyor. D dönme kararında sınıflandırıcıyı sorgulamıyor. Sınıflandırma için sonradan üç çağrı yapıyor. |

### Yüzey puanı neyi ayırt edebilir?

[Code] [Aday üretimi ve ön kontroller](../cloudfixer_rotation.py#L32-L124) t50'de SCD öncesi temiz tahminden bir PCA çerçevesi çıkarıyor. 24 sağ elli işaret ve eksen sıralaması içinde iz en yüksek olan seçiliyor. $R\in SO(3)$ için $\|R-I\|_F^2=6-2\,\mathrm{tr}(R)$. Bu yüzden aynı aday dönüşler verildiğinde Li vd. Denklem 5'teki uzaklık ve maksimum iz aynı sıralamayı verir. Kullanılan dönüşler farklı referanslardan geldiği için seçilen fiziksel hareketler farklılaşabilir.

[Code] En küçük bitişik özdeğer farkı en büyük özdeğerin %5'inden azsa, açı 5°–30° dışında kalırsa veya iki nokta yarısının önerileri 10°'den fazla ayrışırsa hareket reddediliyor. [Yüzey sınaması](evidence/cloudfixer_rotation_refocus_20261122/frame_check.py#L25-L54) başlangıç gözlemindeki en çok 256 merkez için 16 komşudan normal üretiyor. İki yama grubunda da kimliğe göre ağırlıklı puan artışı 0,015'i aşmalı. Dönüş kabul edilirse SCD uygulanmış geometri, gürültü tahmini ve sonraki adımların gözlem referansı [birlikte döndürülüyor](../cloudfixer_diffusion.py#L139-L161).

**[Code/Inference] Yüzey denetimi 24 poz arasından seçim yapamaz.** Birim satır normali $n$ için puan $s(n,R)=\max_j |(nR)_j|^2$. Her işaretli permütasyon $P$ için $s(n,RP)=s(n,R)$. Koordinatların sırası ve işareti değişince en büyük mutlak değer korunur. Ağırlıklı ortalama ve iki grup da bu özelliği korur. Hangi eksenin hangi yöne bakacağını küçük açı varsayımı belirler. Yüzey denetimi yalnızca o üç dik eksenin gözleme kimlikten daha uygun olup olmadığını ölçer. Bu yüzden simetrik nesnelerde, eğik yüzeylerde veya büyük dönmelerde doğru semantik yönün bulunduğu ileri sürülemez.

[Run] [CPU denetimi](evidence/pm_geometry_cost_20261222/geometry.py) 32 sentetik nokta çifti, 64'er nokta, NumPy tohumu 20261222, float64. Her denemede 24 çerçevede puan yayılımı 0, yüzey kararı aynı. 32 bulutun 9'unda kabul gerçekleşti. Yukarıdaki doğrudan doğrusal çözümle `correct` arasındaki en büyük mutlak fark $4{,}44\times10^{-16}$. Bunlar cebir ve kod kontrolleri. Sınıflandırma deneyi yapılmadı.

### Katkıyı hangi deney taşıyor?

| [Run] ModelNet40-C, şiddet 5 | D ile karşılaştırma | [Inference] Sonuç |
|---|---|---|
| [Ayrı 64 nesne, üç tohum](publication_confirm_20261217.md), Point2Vec / DGCNN | Yüzey denetimi çıkarılınca (B) Rotation dışındaki 14 türde D avantajı +2,27 / +1,64 puan. Dönüşsüz A'ya karşı aynı 14 türde iki ağda da net fark 0. | En iyi desteklenen etki gereksiz düzeltmeleri önleme. B'ye karşı kazanç ile A'ya karşı kazanç farklı sorular. |
| [Point2Vec pilotu](publication_pilots_20261217.md), farklı 64 nesne, üç tohum | Aynı dönüşün yalnız çıktıya uygulandığı E'ye göre D +0,42 [+0,07, +0,80] puan. | Zincire taşıma için sınırlı olumlu kanıt. |
| [Tam test, B96, tohum 0](submit_controls_20261217.md#pca-önerisinin-kaynağı), 2.468 nesne, üç ağ | D eksi F ortalama +0,015 [−0,027, +0,058] puan. Rotation'da D 916/2.468 örneği, diğer türlerde 527/34.552 girdiyi döndürdü. | PCA'yı t50 tahmininden çıkarmanın üstünlüğü gösterilmedi. F, PCA'yı gözlemden çıkarıp dönüşü yine t50'de uyguluyor. Eşdeğerlik kanıtı da yok. |

[Inference] İlgili kaynaklarla birlikte makalede şu ifade kullanılabilir.

> We apply a closed-form update to a frozen, bidirectionally trimmed Chamfer surrogate at each reverse step. We evaluate a small PCA rotation against local surface normals of the observation and propagate accepted rotations through the remaining trajectory. Our ablations assess how this check limits unnecessary rotations.

[Open] Yüzeyin kendi katkısını çürütecek güçlü kontrol, aynı sayıda hareket kabul eden yalnız açı/özdeğer temelli bir kuralın ayrık veride aynı korumayı göstermesi. Aynı nesnelerin iki yarısından veya iki görüntüsünden türetilen kontroller istatistiksel olarak bağımsız kabul edilmemeli. [Kasım köken incelemesi ve kod karşılaştırması](cloudfixer_surface_attribution_20261128.md) tarihsel dayanağı koruyor.

## İncelemenin kapsamı

[Paper/Code/Open] 22 Aralık 2026'da CVF, arXiv tam metinleri, yazar PDF'leri, önceki [CloudFixer atıf taraması](evidence/cloudfixer_frozen_20261222/search.md) ve yerel geçmiş birlikte okundu. Aramalarda “trimmed Chamfer proximal fixed correspondences”, “point cloud inverse problems diffusion Chamfer”, “PCA 24 canonical poses closest to identity”, “Manhattan frame surface normal alignment” ve “point cloud test-time pose canonicalization” kullanıldı. Yöntem, denklem ve bileşen deneyleri düzeyinde incelenen doğrudan kaynaklar tablolarda. Benzerlik, fikrin tarihsel olarak nereden alındığını tek başına göstermez. Aynı kırpılmış operatörü veya aynı poz kabul dizisini kullanan daha erken bir tam metin bulunursa katkı sınırı yeniden daraltılmalı.

[Code/Run] İnceleme tabanı `349a74b`. Yüzey kodu `f44dc30`, öneri geçmişi `7304679`. Deney kimlikleri ve arşiv yolları [tekrar sayımı notunda](evidence/pm_geometry_cost_20261222/README.md). Bu incelemede çıkarım kodu, ayarlar ve eşikler değişmedi.

## 23 Aralık 2026 · Eşit hareket sayısı için yeni kanıt

[Run/Inference/Open] [Yedi arşivin tekrar hesabı](publication_risk_20261223.md#3-yüzey-onayının-ne-kazandırdığını-ayıran-yeni-sınama) yukarıdaki açık sorunun ilk kısmını yanıtlıyor. Üç temel panelde kabul sayısı ve 5°'lik açı aralıkları eşitlendiğinde D önde. Bozulma türü de eşitlendiğinde fark +0,06 ile +0,16 puana iniyor ve üç aralık da sıfırı kapsıyor. Bu kontroller D'nin kabul sayılarını sonradan kullanıyor. Ayrı geliştirme verisinde ayarlanmış, test kotası veya tür bilgisi kullanmayan açı ve kararlılık kontrolü hâlâ gerekli. [Hız değerlendirmesi](publication_risk_20261223.md#2-hız-kazancının-kaynağı) proksimal SCD'nin tekil etkisini güncel XYZ'de açık bırakıyor.
