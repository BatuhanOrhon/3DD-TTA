# 3B test zamanı uyarlamasında başlangıç gürültüsünü nasıl seçelim?

[Güncelleme, 28 Aralık 2026] [Yöntem sınamaları](xyz_session_20261227.md#oturum-kararı) ve [sabit genlik, şiddet, poz ve LION sonuçları](xyz_l4_20261228.md). Aşağıdaki araştırma önerilerinden komşu çiftleri ve önsel yönü iki alandaki basit sabitleri birlikte geçemedi. Bu sonuç yalnız projede sınanan uygulamalar için geçerli.

27 Aralık 2026 · ModelNet40, ScanObjectNN ve ShapeNet-C · XYZ ve LION için araştırma kararı

**Önerim, makalenin ana sorusunu başlangıç durumunun seçimi üzerine kurmak.** Bozulmuş bir nokta bulutunda hangi geometrik bilgiyi koruyup hangisine ne kadar rastgelelik eklemeliyiz? Hedef, sınıfı ve bozulma türünü bilmeden aynı kuralı hem doğrudan XYZ’de hem LION’ın yerel gizil uzayında çalıştırmak. SCD’yi sabit tutup başlangıçta kullandığımız bilginin ilk düzeltmede kullanıldığında da aynı yararı sağlayıp sağlamadığını sınayabiliriz. Yüzey onaylı PCA için ayrı bir gereklilik deneyi öneriyorum.

**En önemli bulgu** sıfır başlangıcın veri kümesine göre yön değiştirmesi. Yeni çevrimdışı deneyde temiz kaynak yüzeylerinin istatistiğiyle gürültü miktarını seçmek de iki alanda en iyi sabit ayarı geçmedi. İlk yeni model deneyinde gürültünün yakın noktaları birbirine göre nasıl hareket ettirdiğini değiştirmeye değer.

[Paper] yayın veya ön baskı, [Code] uygulama, [Run] ölçüm, [Inference] yorum, [Plan] önerilen deney, [Open] henüz yanıtlanmayan soru. Her fark yüzde puandır.

**[Güncelleme]** [Onaylanan deney sırası ve Discriminator-Guided Adaptive Diffusion kod incelemesi](plans/xyz_noise_initialization_20261227.md) bu taramanın ardından eklendi.

## 1. Sıfır başlangıç hangi bilgiyi verdi?

[Code] [XYZ örnekleyicisinde](../cloudfixer_diffusion.py) ve [geliştirme deneyinde](evidence/xyz_joint_classify_20261226/inference.py) gözlem *y* ile başlangıç durumunun ilişkisi

$$z_t=\alpha_t y+\sigma_t\rho\,\varepsilon, \qquad \varepsilon\sim\mathcal N(0,I).$$

Tam gürültüde bile gözlem korunuyor. Sıfırda yalnızca eklenen rastgele terim kalkıyor ve başlangıç, gözlemi temiz kabul eden ileri çekirdeğin koşullu ortalaması oluyor. Girişteki gerçek bozulma hâlâ var. Ayrıca ağ hâlâ *t* zamanını görüyor. Bu seçim, *t*’yi sıfıra çekmekten, ters örneklemeyi deterministik yapmaktan ve DDIM inversion’dan farklı. Ağın beklediği gürültü düzeyi ile aldığı durum arasında fark oluşabilir.

[Run] **Aynı DGCNN geliştirme nesneleri**, her alanda eğitimden 120 nesne × 15 tür, şiddet 5, temiz hariç. L4 üzerinde t80/500 başlangıç, 8 ters güncelleme, 9 gürültü giderici çağrısı, %95 seçici Chamfer, dondurulmuş eşleşmede sabit 0,1 / 1,2 gradyan adımı, t50 yüzey onaylı PCA ve tek t0 kararı. Yarım ve tam aynı Gauss çekimini paylaşıyor. [Deney kaydı](xyz_joint_classify_20261226.md) · [Ana karşılaştırmalar](evidence/xyz_joint_classify_20261226/noise.csv)

| Başlangıç | ModelNet40 | ScanObjectNN |
|---|---:|---:|
| Uyarlamasız, hizalı DGCNN | %59,50 | %72,39 |
| Tam Gauss, ρ = 1 | %68,11 | %62,39 |
| Yarım Gauss, ρ = 0,5 | **%69,50** | %69,61 |
| Sıfır, ρ = 0 | %68,50 | **%71,22** |
| Sıfır eksi tam, eşli %95 aralık | +0,39 [−1,50 … +2,17] | +8,83 [+5,61 … +12,00] |
| Sıfır eksi yarım | −1,00 [−2,17 … +0,11] | +1,61 [+0,17 … +3,06] |

[Inference] Scan’de tam Gauss’un kaybı büyük. En iyi uyarlama bile bu panelde hizalı kaynağın 1,17 puan gerisinde. ModelNet’te yarım önde görünüyor, sıfırla arasındaki belirsizlik kesin bir tercih için geniş. ModelNet Cutout’ta tam, yarım, sıfır sırasıyla 78, 71, 65 doğru. Rotation’da 83, 91, 92 doğru. Scan Cutout’ta ise 98, 97, 103 doğru. Aynı bozulma adından ortak kural çıkarmak güç.

[Run] **Daha önce incelenmiş standart testler**, farklı protokol, proksimal SCD ve üç okumanın olasılık ortalaması (PM), eşli D kontrolü, tohum 0. [ModelNet40-C farkları](evidence/paired_final_20261220/modelnet_paired.csv) · [ScanObjectNN-C farkları](evidence/paired_final_20261220/scan_paired.csv) · [Ayrıntılar](paired_final_20261220.md)

| Sıfır eksi tam Gauss | ModelNet40-C, 2.468 × 15 | ScanObjectNN-C, 581 × 15 |
|---|---:|---:|
| DGCNN | −1,15 [−1,62 … −0,68] | +6,24 [+4,75 … +7,75] |
| CurveNet | −0,68 [−1,19 … −0,18] | +7,13 [+5,61 … +8,62] |

[Run] ModelNet40-C DGCNN’de tam Gauss’un net 427 ek doğrusunun 229’u Cutout ve 224’ü LiDAR’dan geliyor. Kalan 13 tür birlikte sıfır lehine 26 doğru. Bu iki eski test, seçim için daha önce görülmüştü. Yeni yöntem için bağımsız doğrulama olarak kullanılmamalı.

## 2. Yeni çevrimdışı deney

[Run] Arşivde her girdi için üç başlangıcın da tahmini var. Bu sayede her girdide yalnız seçilen başlangıcın sonucunu sayabildim. Yeni çıkarım çalıştırmadım. Eğitim verisinden ayrılmış doğrulama kimliklerine ve yeni test nesnelerine dokunmadım. [Hesap, seçim kuralı ve tekrar komutları](evidence/xyz_noise_20261227/README.md) · [Sayılar ve aralıklar](evidence/xyz_noise_20261227/selection.csv)

1. Bir noktayı ve en yakın 16 komşusunu al. Yerel kovaryansın en küçük özdeğerini toplam özdeğere böl. Düz bir yüzeyde oran küçüktür. Bulutun özeti tüm noktaların medyanı.
2. Aynı nesneyi çıkarıp sınıflandırıcının eğitim kümesindeki diğer 119 temiz nesneye göre bu özetin yüzdeliğini bul. Yüksek yüzdelikte daha az ek gürültü kullan. Katsayıyı 1 eksi yüzdeliğe en yakın 0, 0,5 veya 1 seç. Burada yüzdelik 0–1 ölçeğinde.
3. Sınıf etiketine, bozulma adına ve ağın tahminine bakmadan seç. Aynı kuralla, Scan için yalnız 120 temiz ModelNet nesnesinden kalibrasyonu da ölç.

| t50 onaylı PCA | ModelNet40 | ScanObjectNN |
|---|---:|---:|
| Kendi temiz eğitim verisiyle seçim | %69,06 (1.243) | %70,39 (1.267) |
| Sıfıra fark, %95 aralık | +0,56 [−0,44 … +1,56] | −0,83 [−2,39 … +0,61] |
| Yarıma fark | −0,44 [−1,28 … +0,39] | +0,78 [−0,56 … +2,11] |
| Her türde aynı sayıda seçimi rastgele dağıtınca beklenen | %68,75 | %69,46 |
| Temizde seçim / sıfır | %91,67 / %91,67 | %94,17 / %95,00 |
| PCA kapalıyken seçim / sıfır | %68,11 / %67,72 | %70,00 / %71,00 |
| Her türde etiketlere bakıp üç sabit ayardan en iyisini seçince | %70,56 (1.270) | %71,50 (1.287) |
| Son satırın en iyi sabit ayara farkı | +1,06 | +0,28 |

[Run] Scan’de kalibrasyonu yalnız ModelNet’ten alınca tam gürültü seçimi 342’den 695’e çıktı. Başarı %68,61, sıfırdan −2,61 [−4,56 … −0,72] puan. Burada değişen temiz referans istatistiği. Sınıflandırıcı ve diffusion ağırlıkları sabit.

[Inference] Yerel yüzey değişimi gerçek kenar, örnekleme yoğunluğu ve sensör özelliklerini de yansıtıyor. Bu ölçüm bir gürültü varyansı tahmini olarak doğrulanmadı. 16 komşu ilk kontrol için seçildi, tarama yapılmadı. Mevcut kuralı elemek makul.

[Inference] Son iki satır **uygulanabilir bir yöntem sunmuyor**. Tüm etiketleri kullanarak her bozulma türü için tek genlik seçilse bile Scan’de en iyi sabit ayara göre yalnız 5 ek doğru var. ModelNet’te 19 ek doğru var. Bu hesap yalnızca ölçülen üç sabit ayar, gerçekleşen çekim ve tür başına tek seçim için geçerli. Örnek bazlı seçim, sürekli genlik, yönlü gürültü veya yeni guidance için üst sınır oluşturmaz. CloudFixer’a göre farkı da ölçmez.

## 3. Literatür hangi iddiaları sınırlıyor?

[Paper/Inference] 27 Aralık 2026’da arXiv tam metin araması, CVF, ECCV ve OpenReview birincil kaynakları üzerinden konuyla ilişkili çalışmaları inceledim. Arama kavramları arasında *3D point cloud test-time adaptation*, *noise-level guidance*, *initial noise optimization*, *source-dependent prior*, *distortion-adaptive inversion*, *warm start* ve *point cloud denoising* var. Aşağıdaki tablolar mekanizma benzerliğine göre seçildi. ArXiv bağlantılarında incelenen metin esas alındı. Bu tarama dağınık bir literatürde ilk olma güvencesi vermez.

### Doğrudan uyarlama ve nokta bulutları

| Çalışma ve dayanak | Bulguyla bağlantı | Bizim deneyimizdeki karşılığı |
|---|---|---|
| [3DD-TTA, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf), §3.3, Alg. 1 satır 4–11, eş. 9–12 | LION yerel latent noktalarına Gauss ekliyor ve SCD ile yönlendiriyor. | Sabit SCD referansı. Başlangıç değişkeninin LION’a taşınacağı yer açık. |
| [CloudFixer, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=6), §4.2, eş. 1 ve [Tablo 6](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=12) | Her güncellemede dönüştürülen girdi yeniden gürültüleniyor. Ortak dönüş ve nokta kaymaları denoiser hedefine yaklaştırılıyor. Zaman aralığı ve dönüş parametrizasyonu sonucu etkiliyor. | Standart CF9 ve CF30 korunmalı. Yalnız ilk adımı değiştirmek ile her sorguyu değiştirmek ayrı deneyler. |
| [DDA, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Gao_Back_to_the_Source_Diffusion-Driven_Adaptation_To_Test-Time_Corruption_CVPR_2023_paper.pdf), §3.2, Alg. 1, Şekil 5 | Girdi ara zamanda bozuluyor, ters zincirde düşük frekanslı içerik korunuyor. Şekil 5’teki reverse+guidance kolu rastgele gürültüden başlıyor. | O kol, bizim ölçeklenmiş gözlemle başlayan sıfır kontrolümüzle aynı deney sayılmaz. |
| [GDA, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Tsai_GDA_Generalized_Diffusion_for_Robust_Test-time_Adaptation_CVPR_2024_paper.pdf), Şekil 2, Alg. 1, eş. 5 | Yapı, stil, marjinal entropi ve güvenle seçim kullanıyor. | Sınıflandırıcıdan bağımsız bir yöntem hedeflersek entropi, güvenle geri dönüş ve çoklu okumayı ilk karşılaştırmanın dışında tutmak gerekir. |
| [Discriminator-Guided Adaptive Diffusion](https://arxiv.org/html/2604.23636), §3.2–3.3, Şekil 2 | Görüntü TTA’da kaynak benzeri üretilmiş görüntüler ve hedeften eğitilen ayırt edici model, her girdide ileri sürecin ne zaman duracağını belirliyor. | “Örneğe göre gürültü miktarı seçtik” geniş bir yenilik iddiası olur. Sabit zamanda kovaryansı değiştirmek ile zamanı öğrenmek ayrıca karşılaştırılmalı. |
| [GSDTTA](https://arxiv.org/html/2507.18225), §3.1–3.2 | Nokta bulutunun düşük frekanslı graf bileşenlerini öğrenilebilir biçimde değiştiriyor. | Sadece frekans ayrıştırması yenilik sayılmaz. Başlangıçta sıfır ortalamalı rastgeleliğin dağılımını seçmek ayrı bir hipotez. |
| [TTAD](https://arxiv.org/html/2610.27410), §3.3–3.4 | Nokta bulutu temizlemede artıklar üzerinden örnek bazlı gürültü modeli kurup ağırlıkları kontrastif kayıpla güncelliyor. | Artıktan gürültü tahmininin 3B öncülü. Burada dondurulmuş ağla sınıflandırma başarısını ölçeceğiz. |
| [ADPro](https://arxiv.org/pdf/2508.06266#page=4), §III-D | Robot eylem difüzyonunda iki bulutu kaba kaydederek geriye doğru sürece bir poz başlangıcı veriyor. | Nokta bulutundan göreve bağlı başlangıç çıkarma fikri mevcut. Bizde hizalanacak ikinci bir hedef bulut yok. |
| [PointDPS](https://arxiv.org/html/2612.24048), yöntem, eş. 6–10 | Bilinen ölçüm işlemiyle 3B ters problem çözüyor. Ayrık eşleşmeleri geri geçişte sabit tutuyor ve enerji uzaklığı kullanıyor. | SCD’ye alternatif bir kontrol olabilir. Bizde gerçek bozulma operatörü bilinmiyor. Üreticinin kamerasını veya maskesini yönteme vermemeliyiz. |

### Başlangıç gürültüsünü yönlendiren çalışmalar

| Çalışma ve dayanak | Uyguladığı işlem | Taşıma kararı |
|---|---|---|
| **[Noise-Level Diffusion Guidance](https://arxiv.org/html/2509.13936)**, §III-A/B, Alg. 1 | Koşullu ve koşulsuz tahminlerin veya güçlü ve zayıf modellerin farkıyla ilk gürültüyü değiştiriyor. Büyüklüğü ve dağılımdan uzaklaşmayı kontrol ediyor. | Yön için en yakın öncüllerden biri. Bizim koşulsuz XYZ ağında hazır bir koşullu–koşulsuz çift yok. Yönü gözlemden üretip aynı normda rastgele ve ters yönle sınamak gerekiyor. |
| **[A Noise Is Worth Diffusion Guidance, ICLR 2026](https://openreview.net/pdf/4819b810dfae41720eb127cbf60abd572bbb17ab.pdf)**, Şekil 2, [§3.1–3.3](https://arxiv.org/html/2412.03895) | NoiseRefine yönlendirilmiş üretimin etkisini başlangıç gürültüsüne taşıyan küçük bir dönüştürücü eğitiyor. | Kaynakta öğrenilen başlangıç ayrı bir araştırma kolu olabilir. Eğitim maliyeti, öğretmen ve veri erişimi açıkça raporlanmalı. |
| [InitNO, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Guo_InitNO_Boosting_Text-to-Image_Diffusion_Models_via_Initial_Noise_Optimization_CVPR_2024_paper.pdf#page=5), §4.1–4.2, eş. 8–9, Alg. 1 | Metin-görüntü üretiminde dikkat hataları ile normal dağılımdan sapmayı birlikte kullanarak gürültü dağılımını optimize ediyor. | Etiketsiz geometri kaybıyla benzer optimizasyon düşünülebilir. Ek ağ geçişi ve geri yayılımı dokuz çağrılı yöntemle aynı maliyet sayamayız. |
| **[PriorGrad, ICLR 2022](https://openreview.net/pdf/0e602657a19a26315b3e07434feb9b84217302e6.pdf)**, §3.1, Alg. 1–2 | Koşuldan veriye özgü Gauss parametreleri hesaplıyor. Eğitim ve örnekleme bu önselle uyumlu. | Kovaryansı veriden seçmenin açık öncülü. Mevcut izotropik ağırlıklara yalnız çıkarımda müdahalenin geçerliliği ayrıca sınanmalı. |
| [SCP-Diff, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04623.pdf#page=7), §4.1–4.2 | Referans latentlerden uzamsal ve kategorik istatistikler derliyor, maske ile birleştiriyor ve örneklediği latente gürültü ekliyor. | Nokta sırası görüntü pikseli gibi sabit değil. Kaynakta nokta indisine veya gerçek sınıfa göre ortalama almak uygun olmaz. |
| [Come-Closer-Diffuse-Faster, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Chung_Come-Closer-Diffuse-Faster_Accelerating_Conditional_Diffusion_Models_for_Inverse_Problems_Through_Stochastic_CVPR_2022_paper.pdf), §3.1, eş. 12–13 | İyi bir ilk tahmini ara zamana taşıyıp kısa ters zincir çalıştırıyor. | Gözlemi önce düzelten bir kontrol gerekli. Deterministik başlangıç kaymasının ön işlemle eşdeğerliğini aşağıda gösteriyorum. |
| [DMID](https://arxiv.org/html/2307.03992), §4.2 ve Şekil 4 · [Adapt and Diffuse](https://arxiv.org/html/2309.06642), §3.1–3.2 | İlki gözlemdeki gürültüyü uygun zamanla eşleştiriyor. İkincisi öğrenilen bozulma şiddetiyle örnekleme derinliğini ayarlıyor. | Zaten gürültülü girdiye ek varyans vermenin etkisini test et. Gaussian varsayımı kısmi görünüm veya dönüşte güvenilir olmayabilir. |
| [Shortcut Sampling, IJCAI 2024](https://arxiv.org/html/2305.16965), §3.2, eş. 11–12 · [ReGuidance](https://arxiv.org/html/2506.10955), §2.2, Alg. 1 | İlki tersine kodlama sırasında öngörülen gürültüye kontrollü rastgelelik katıyor. İkincisi aday çözümü olasılık akışının tersiyle kodlayıp yönlendirilmiş örnekleme başlatıyor. | Tek adımlı ve birkaç adımlı inversion iyi referanslar. Gerçek ek çağrı sayısını dahil et. |
| [There and Back Again, ICLR 2026](https://openreview.net/pdf/6046e5d85eb5463afb99b5d0158e43386373cb25.pdf), §3.3–4 · [TINDER](https://arxiv.org/html/2610.37290), §IV-B, eş. 6–7 | İlki DDIM inversion çıktısında yapısal kalıntı gösteriyor. İkincisi videoda bozulmayı geri taşımamak için tersine kodlanan gürültüyü frekansa bağlı Gauss ile karıştırıyor. | Inversion bozulmayı koruyabilir. Düzgün ve bozuk bölgeleri ayırma fikri için yakın karşılaştırma. |
| [FreeInit](https://arxiv.org/html/2312.07537), §4, eş. 9–10 · [Spatially Adaptive Noise Injection](https://arxiv.org/html/2609.18466), §3.2–3.4 | FreeInit ilk gürültünün düşük frekansını tekrarlı biçimde yeniliyor. SANI ters adımlarda piksel bazında varyans seçiyor. | Yapılı gürültü ve yerel varyans için öncüller. Başlangıç ile her adımda müdahaleyi ayır. Nokta indeksine göre 1B Fourier dönüşümü uygun olmaz. |

[Inference] Taradığım çalışmalarda şu bileşimi birebir doğrulayamadım. Donmuş XYZ ve LION’da kısa zinciri koruyarak, etiketsiz kaynak istatistikleriyle gözlemdeki geometrik bileşenlere ayrı başlangıç varyansı ayırmak ve aynı enerjili izotropik gürültüyle karşılaştırmak. Bu bir araştırma boşluğu adayı. Tek başına “sıfır”, “başlangıç gürültüsünü optimize etmek”, “kaynağa göre kovaryans” veya “gürültüyü yönlendirmek” için ilk olma iddiası savunulamaz.

## 4. Hangi yeni yöntemi önce denerdim?

### İlk aday — yakın noktaların birlikte ve birbirine göre hareketini ayrı ayarlamak

[Plan] İki komşu nokta bir masanın düz yüzeyinde olsun. İkisini de 1 mm yukarı taşımak aralarındaki mesafeyi korur. Birini 1 mm yukarı, diğerini 1 mm aşağı taşımak yüzeyde yeni bir pürüz oluşturabilir. İki müdahalenin toplam enerjisi aynı. Tek bir gürültü katsayısı bu farkı kontrol etmiyor.

**En küçük uygulanabilir deney** iki bileşeni kullanır.

1. Her alanı modelin kendi birimlerinde işle. Gözlem üzerinde birbirini tek en yakın komşu olarak seçen geçerli noktaları çiftle. Tam eşit mesafelerde keyfî sıra seçmekten kaçın. Dolgu ve tekrarları geçerli çift sayma.
2. Her çiftin birlikte hareketini toplam, birbirine göre hareketini fark bileşeni olarak yaz. Toplamı ve farkı √2’ye böl. Bu, tersinir ve uzunluk koruyan iki noktalı bir dönüşüm. Eşleşmemiş noktalar için sabit kontrolle aynı katsayıyı kullan ve kapsama oranını kaydet.
3. Temiz kaynak eğitiminde her bileşenin koordinat başına ortalama kare büyüklüğünü kaydet. Aynı merkezleme, ölçek, geçerli nokta sayısı ve eşleme kuralını kullan. Nokta sayısı uyuşmuyorsa eşit sayıda temiz örnekleme kontrolü yap. Temiz referans bulunmayan durumda sonuçları ayrı göster.
4. Girdide de bu iki büyüklüğü ölç. Temiz referanstan zaten daha yüksek enerji taşıyan bileşene daha az rastgelelik ver. Her çift için toplam ve fark gürültülerini ayrı çekip ters dönüşümle noktalara dağıt. İlk durumdan sonra mevcut SCD ve zaman çizelgesini değiştirme.

[Inference] Bir bileşende (*b*) gözlemin ortalama karesi $e_b(y)$, kaynak değeri $m_b$ olsun. Aynı noktalar ve çiftler sabitken, bağımsız standart normal ekleme için beklenen ikinci moment $\alpha_t^2 e_b(y)+\sigma_t^2\rho_b^2$ olur. Temiz girdiye standart ileri gürültü eklenseydi hedef $\alpha_t^2m_b+\sigma_t^2$ olurdu. İlk sınanacak kural bu iki ifadeyi izin verilen aralıkta yaklaştırır.

$$
\rho_b^2=\operatorname{clip}_{[0,1]}\left(1+\frac{\alpha_t^2}{\sigma_t^2}\,[m_b-e_b(y)]\right), \qquad \sigma_t>0 .
$$

Örneğin fark bileşeninde fazladan enerji standart gürültü bütçesinin %75’ini karşılıyorsa o bileşenin standart sapması yarıya iner. İki bileşenin katsayısı eşitse işlem izotropik başlangıca indirgenir. İkisi sıfırsa eşleşen noktalara ek gürültü gelmez.

**Sınır** Bu hesap ikinci momenti hedefler. Temiz örneklerin koşullu dağılımını, gerçek sensör varyansını veya sınıfı belirlemez. Farkın geometrik biçimden, yoğunluktan ya da yanlış eşleşmeden kaynaklanması mümkün. Özellikle nokta sayısı ve ölçekle korelasyonu, çift kapsamını, iki katsayının sürekli eşit kalıp kalmadığını ve kırpılma oranını ölç. Gürültü toplam enerjiyi artırabilir. Fazladan bozulmayı kendi başına silemez. Kural çoğu girdide aynı sabit ayara çöküyorsa bu kolu ilerletme.

[Plan] **Belirleyici kontrol** aynı çift ve rastgele çekimde, toplam ek gürültü normu örnek başına eşleştirilmiş izotropik gürültü. Ek olarak çift üyelerini rastgele karıştırıp aynı katsayıları koru ve bütün buluta tek katsayı veren ikinci moment kontrolünü ekle. Böylece iyileşmenin yalnızca daha az gürültüden veya çift geometrisinden gelip gelmediği anlaşılır. Sıfır normda sıfır kullan. Kaynak etiketlerini, kaynak sınıf kararını ve hedef verinin toplu istatistiklerini kullanma. Bu sürüm temiz kaynakta önceden kalibrasyon gerektirir. Kaynak verisine hiç erişilmediği iddiası uygun olmaz.

### İkinci aday — kaynağın gürültü gidericisinden yön almak

[Plan] Bu adayın ham kaynak örneğine ihtiyacı yok. Dondurulmuş önseli sıfır başlangıçta bir kere sorgula. İlk temiz tahmin ile girdi arasındaki farkı al.

$$
q=\frac{\alpha_t y-\sigma_t\hat\varepsilon_\theta(\alpha_t y,t)}{\alpha_t},
\qquad d=q-y .
$$

İlk durumda $\alpha_t(y+\lambda d)$ ile yeniden başlat. Aynı miktarda ters yönü ve eş normlu rastgele yönü de dene. Örneğin $\lambda=1/2$ başlangıçta girdiyle önsel tahmininin orta noktasını verir. Bu ilk referans değeri, optimize edilmiş bir sonuç değildir. Daha güçlü bir kontrol olarak kısa DDIM inversion eklenebilir. Çok adımlı inversion maliyeti ayrı gösterilir.

[Inference] İşaret önemli. $\alpha_t d=-\sigma_t\hat\varepsilon_\theta$ olduğundan, önselin temiz tahminine yaklaşma yönü tahmin edilen gürültünün eksisidir. Artı işaret gözlemin gürültüsünü geri kodlama yönündedir. Bir adımlık işlem tam inversion değildir. Gerçek semantik yön veya doğru sınıf garantisi yoktur.

**Özgünlük denetimi** $\alpha_t y+\sigma_t\mu(y)=\alpha_t[y+(\sigma_t/\alpha_t)\mu(y)]$. Sabit ve deterministik bir “yönlü gürültü” eklemek, SCD referansı *y* korunuyorsa aynı başlangıç ön düzeltmesiyle birebir yazılabilir. İkisine farklı katkı adı vermemeliyiz. Ayrıca aynı *d* bilgisini, başlangıcı değiştirmeden ilk temiz tahmine uygulayan tek adımlı guidance kontrolü gerekli. Yeniden sorgulama 9 çağrıyı 10’a çıkarır. Kendi 10 çağrılı sıfır kontrolüne ve 1+8 çağrılı eş bütçeye ayrı bak. İlk düzeltme aynı kazancı daha düşük maliyetle sağlıyorsa makalenin odağını guidance’a çevir.

### İki farklı modele taşımak

| Akış | Müdahale yeri | Sabit kalacaklar |
|---|---|---|
| Bizim kısa XYZ zinciri | [Örnekleyici](../cloudfixer_diffusion.py), satır 122–123. *y* doğrudan normalize edilmiş nokta bulutu. | t80, 8 güncelleme, t0, gradyanlı SCD. İlk eleme sırasında poz kapalı. |
| LION ve 3DD-TTA | [Yerel latent hazırlama](../tta.py), satır 117–146. 2.048 × 4 yerel temsilde ilk üç kanal taşıyıcı koordinat. | Yalnız bu üç kanalda aynı kural. Dördüncü kanalın çekimini, VAE örneğini ve stili eşle. Tüm kanalları sıfırlamayı ayrıca denetle. Kalibrasyonu LION uzayında yeniden ölç. |
| Standart CloudFixer | [Yazar uygulaması](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L97-L183), satır 135–168. Her yineleme yeni *t* ve yeni Gauss çekiyor. | Özgün CF9 ve CF30 karşılaştırıcı kalır. Ek deneyde yalnız ilk sorguyu değiştirmek ile her yinelemede giriş gürültüsünü değiştirmeyi ayrı raporla. |

[Inference] XYZ zinciri ile aynı ağırlıkları kullanan CloudFixer bağımsız bir ikinci diffusion ailesi sayılmaz. İki sınıflandırıcıyla aynı denoiser’ı kullanmak da bu iddiayı doğrulamaz. LION’da aktarım gösterilirse “iki 3B diffusion yaklaşımında” denebilir. Görüntü modelleri veya bütün diffusion TTA yöntemleri için daha kapsamlı doğrulama gerekir.

## 5. CloudFixer’ın dönüşü yüzey onaylı PCA’nın yerini alabilir mi?

**Evet, karşılaştırmak gerekli.** Ancak SCD’nin çözümü ve pozun kestirimi iki ayrı tercihtir.

[Code/Run] Bizde sabit adımlı [gradyan](evidence/cf9_components_20261223/geometry.py) eşleşmeleri dondurup temiz tahminin XYZ koordinatlarını doğrudan güncelliyor. Proksimal sürüm aynı eşleşmelere göre adımı ölçekliyor. İkisi de XYZ ağından geri yayılım yapmıyor. [Daha önceki tam ScanObjectNN-C DGCNN ablation’ında](xyz_contributions_20261226.md) PM sabitken gradyan %58,34 ve 264,08 ms, proksimal %58,28 ve 266,16 ms verdi. Proksimal eksi gradyan −0,06 [−0,42 … +0,32] puan. İlk kontrollü deneyde sabit gradyanı seçmek makul. Bu veri, gradyanın doğruluk üstünlüğünü kanıtlamıyor ve LION’daki farklı maliyetleri açıklamıyor.

[Paper/Code] [CloudFixer §4.2](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=6) ve [yazar kodu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L97-L183) her nesne için $(y+\Delta)R$ kullanıyor. Dönüş iki 3B vektörle temsil ediliyor ve ortonormalleştiriliyor. Dondurulmuş denoiser yeni hedefi üretiyor. Adamax, simetrik Chamfer ve nokta kaymalarına uygulanan ağırlıklı ceza üzerinden hem dönüşü hem kalıcı kaymaları optimize ediyor. [Bizdeki yazar ayarları](../scripts/run_cloudfixer_point2vec.py) dönüş öğrenme oranı 0,02, kayma 0,2, normalize zaman aralığı [0,02, 0,12). Ağdan geri yayılım gerekmiyor. Proksimal SCD açıkken de yalnız dönüş parametresine türev alınabilir.

[Paper] [CloudFixer Tablo 6](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=12) altı türde özgün yöntemin ortalamasını %75,79, afin dönüşlü sürümü %72,59 ve “No Parameterization” sürümünü %70,85 veriyor. Rotation değerleri sırasıyla %81,04, %66,05 ve %49,79. Bunlar bizim dokuz çağrılı zincirde tek başına dönüşün katkısını ölçmüyor. O tabloda PCA kıyası da yok.

[Code] [Yüzey onaylı PCA](../cloudfixer_rotation.py) t50’de temiz tahminden eksen öneriyor. Özdeğer ayrımı, 5°–30° açı ve iki alt örneklemde 10° tutarlılık denetiminden sonra gözlemin yüzey normalleriyle mevcut duruşu ve öneriyi kıyaslıyor. [Zincirde](../cloudfixer_diffusion.py) kabul edilen dönüş SCD güncellemesinden sonra temiz tahmine, tahmin edilen gürültüye ve referansa birlikte uygulanıyor. [Önceki Kabsch deneylerinde](cloudfixer_rotation_refocus_20261122.md) sabit ve kademeli hedefler denenmişti. Bu deneyler aynı t50 noktasında Adamax ile 6B dönüşü ve onaylı PCA’yı doğrudan karşılaştırmıyor.

### PCA’nın mevcut katkısı

[Run] Sıfır başlangıç, gradyanlı SCD, tek t0 kararı. Yüzey onaylı PCA eksi poz kapalı. İlk iki satır L4 geliştirme, son satır daha önce görülen ShapeNet-C test alt kümesi, T4 ve 55 sınıflı Point-MAE. Bu 64 nesne 21 sınıfı kapsıyor. Aralıklar eşli %95. [ModelNet](evidence/xyz_joint_classify_20261226/modelnet_paired.csv) · [Scan](evidence/xyz_joint_classify_20261226/scan_paired.csv) · [ShapeNet](evidence/xyz_transfer_20261226/shapenet_pca_paired.csv)

| Panel | 15 tür | Rotation | Diğer 14 | Diğer 14’te düzelen / bozulan |
|---|---:|---:|---:|---:|
| ModelNet40, 120 | +0,78 [+0,28 … +1,33] | +11,67 [+5,83 … +17,50] | 0,00 | 3 / 3 |
| ScanObjectNN, 120 | +0,22 [−0,50 … +0,94] | +3,33 [0,00 … +7,50] | 0,00 | 11 / 11 |
| ShapeNet-C, 64 | +0,52 [−0,21 … +1,15] | +7,81 [−1,56 … +17,19] | 0,00 | 1 / 1 |

[Inference] Üç panelde de diğer 14 türün toplam net değişimi sıfır. Tek tek nesnelerin tahminleri değişti. Bu sonuç yalnız belirtilen üç koşul için geçerli. Onaysız PCA’ya göre yüzey kontrolü ModelNet ve Scan’de +2,56 ve +2,67 puan kazandırıyor. [Önceki eşit müdahale sayısı kontrolünde](evidence/xyz_joint_classify_20261226/selection.csv) aynı sayıda rastgele dönüş kabulünün beklentisine göre fark +0,37 ve +0,72 puana iniyor. Bir kısmı az müdahalenin yararı olabilir. PCA kapalı kıyası bu yüzden belirleyici.

### Dönüşü ayıran deney

[Plan] Önce aynı t50 durumunu paylaş. İlk üç kolun uyumlu arşivini kullan. Yeni kolun diğerleriyle aynı durumdan başladığını ara tensörlerle doğrula. Rastgele başlangıçları eşle, PM kapalı olsun. Birincil sıfır başlangıç, ardından seçilen yeni başlangıçla etkileşimi kontrol et.

| Kol | t50’de yapılan işlem | Ayırdığı etki |
|---|---|---|
| A | Kimlik dönüşü | Dönüşe gerek var mı? |
| B | Mevcut PCA, yüzey denetimi kapalı | Eksen önerisi tek başına ne yapıyor? |
| C | Mevcut yüzey onaylı PCA | Yanlış müdahaleleri ne kadar engelliyor? |
| D | Sadece 6B dönüş, t50 hedefi sabit, nokta kayması kapalı | CloudFixer’dan uyarlanan dönüş C’yi geçiyor mu? |
| E | D’nin aynı önerisine mevcut yüzey onayı | Yüzey kontrolü PCA’dan bağımsız fayda veriyor mu? |

[Plan] D’de t50’de elde edilen SCD öncesi $q$ sabit hedef. Kimlikten başlayarak sadece $R$ için $CD(y_{ref}R,\operatorname{stopgrad}(q))$ küçült. İki tarafı birlikte döndürmek Chamfer’ı değiştirmeyeceği için hedefi dondurmak önemli. İlk kontrol tek gerçek Adamax adımı, 0,02 öğrenme oranı, ısınma yok. Ardından aynı hedefe birkaç iç adım veya her ters adımda yenilenen hedef ayrı maliyet kontrolü olsun. Tek küçük güncelleme çok az döndürürse bununla 6B parametrizasyonu eleme. Açı dağılımını ve hesap süresini raporla. Nihai dönüşü bütün kollarda aynı anda aynı tensörlere uygula.

[Plan] Bu bir uyarlama. Eksiksiz CloudFixer hem R hem Δ hem de rastgele zaman kullanıyor. Standart CF9 ve CF30 dış karşılaştırıcılar. Gerekirse ayrıca özgün CF9 içinde yalnız R’yi kapatarak Δ sabit kurallıyken dönüşün kendi sistemindeki etkisini ölç. Yeni R koluna gürültü giderici çağrısı ekleme. İç Chamfer ve optimizasyon sayısını, tek nesne gecikmesini ve belleği ayrıca ölç.

[Inference] D, C ile karşılaştırılabilir doğrulukta ve daha basitse PCA’yı ana yöntemden çıkarabiliriz. E, D’yi bağımsız doğrulamada geçerse yüzey denetimi PCA dışına taşınabilir. C yalnız Rotation’da kazanıyorsa bağımsız poz bileşeni olarak raporla. Aynı nesnelerde eşdeğerlik için önceden anlamlı kayıp sınırı belirle. Aralığın sıfırı içermesi tek başına eşdeğerlik sağlamaz.

## 6. Öncelik ve karar ölçütleri

1. **Önce başlangıç.** Kullanılmış eğitim geliştirme nesnelerinde DGCNN, poz kapalı ve okuma t0. Sıfır, yarım, tam Gauss, yeni iki bileşenli dağılım, aynı enerjili izotropik ve karıştırılmış çift kontrolü. Mevcut temel koşulları yalnız girdiler, ağırlıklar, tohum, ön işleme ve kod aynıysa tekrar kullan. Gerekli yeni çekimlerde 0, 1, 2 ortak tohum. Pozitif sonuçta komşuluk ve kaynak örneklem büyüklüğüne duyarlılığı ölç.
2. **Sonra başlangıç ile guidance’ı ayır.** İlk tahminden yön, ters yön, eş normlu rastgele yön, tek düzeltme ve kısa inversion. Aynı çağrılı ve gerçek gecikmeli iki ayrı maliyet kıyası. Ek bilgiye rağmen yön faydasızsa o kolu bırak.
3. **Dönüş karşılaştırmasını tamamla.** Yukarıdaki A–E, her koşulda 15 tür, Rotation, diğer 14 ve temiz ayrı. Kabul oranı, açı dağılımı, yanlış düzeltme, yönü bilinen bağımsız rastgele döndürmelerde dönüş hatası. Simetrik şekiller için eşdeğer yönleri gözet. Üretici kodundan türetilen sabit ters kamera açısını kullanma. Bozulma adı yalnız raporlamada kullanılsın.
4. **Aktarımı kilitle.** Adayı önceden seçip aynı kuralı LION’ın yerel latentinde, ikinci sınıflandırıcıda ve iki alanın ayrılmış 120’şer eğitim nesnesinde sına. Şiddet 1–5, temiz ve farklı bozulma üreticisi kontrolü. Geliştirme sırasında etiketler yalnız ölçüm ve açıkça kayıtlı model seçimi için kullanılabilir. Doğrulama sonuçlarıyla yeniden ayar yapma. ShapeNet’te incelenen 64 nesneyi dışarıda bırakan, daha geniş, sınıfları kapsayan yeni değerlendirme gerekir.
5. **Makale kararını çift karşılaştırmayla ver.** Birincil top-1 farkı aynı zincirde en iyi önceden sabitlenmiş basit başlangıca ve eş enerjili izotropik kontrole karşı. Sistem hedefi ise CF30’a karşı 15 tür ortalamasında her kümede +2–3 puan. Temiz kayıp toleransı, birincil karşılaştırmalar, çoklu sınama düzeltmesi ve anlamlı sayılacak hız farkı önceden sabitlensin. Nesne kimliğini koruyan eşli aralıkları, tohumlar arası dağılımı ve her kümenin sonucunu ayrı ver. 120 nesnede aralıklar genişse kararı genişletilmiş örnekleme bırak.

[Run/Open] [Önceki eşit filtreli karşılaştırmada](xyz_karsilastirma_20261227.md) tek yönlü XYZ PM eksi CF30, ModelNet’te +0,11, Scan’de −0,17, ShapeNet’te ShapeNet önseliyle −1,56 ve ModelNet önseliyle +1,35 puan. ShapeNet’te kıyasın önsele göre değişimi +2,92 [−0,10 … +6,56]. Bu satırlar ayrı bir yöntem ve protokol. Yeni başlangıcın başarısı olarak okunamaz. Her aşamada aynı ön işleme sahip kaynak, CF9 ve CF30 kıyasını koru.

**Yayın için kararım** Bugün eldeki sonuçların desteklediği gözlem, ek Gauss gürültüsünün etkisinin alana ve bozulmaya göre değiştiği. Önerilen katkı, bu farkın bir kısmını hedef sınıfı bilmeden, kaynak geometrisi veya önsel tahmininden yararlanarak gidermek. Eş enerji ve aktarım deneyleri bunu desteklemezse genel başlangıç iddiası bırakılmalı.

---

[Code/Run] Kayıt tabanı `research/xyz-contribution-audit-20261226@ec77414`. Ortak dal `origin/thesis-integration@fc76dd0` içindeki LION sonuçları ayrıca kontrol edildi. Bu inceleme o çalışmanın ayarlarını değiştirmedi. Çevrimdışı deneyle ilgili ham konumlar, kimlikler, tohumlar ve doğrulama komutları [tekrar kaydında](evidence/xyz_noise_20261227/README.md). Yeni model deneyi veya GPU çalıştırması yapılmadı.
