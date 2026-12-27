# Proksimal SCD'nin kaynağı ve özgünlük sınırı

**[Paper/Code, 27 Aralık 2026] [Gradyansız Chamfer kullanımları ve en yakın noktasal öncül](lion_gradient_free_prior_20261227.md)** · Saha ve Yue CD tabanlı türevsiz arama, I-Scene kırpılmış CD ile seçim, Quach vd. ise iki yönlü komşulardan tek tek noktaları güncelleme kullanıyor. Bu kaynaklar geniş öncelik iddiasını dışlıyor. Aşağıdaki köken incelemesinde önerilen dar kapsam korunuyor.

[Inference, 23 Aralık 2026] **Tezde yöntem katkısı olarak sunardım.** Kaynakları doğrulanabilen katkı, her ters adımda temiz tahmin üzerinden seçilen iki yönlü kırpılmış komşulukları sabitlemek, tüm eşleşmelerin çokluğunu hesaba katarak nokta başına düzeltme yapmak ve düzeltilen tahmini sonraki difüzyon durumuna taşımaktır. SCD'nin kendisi, genel proksimal çözüm ve difüzyonda ölçüme bağlı düzeltme literatürde bulunuyor. İlk olma, yeni bir genel çözücü ve değişken eşleşmeli SCD'nin küresel proksimalini tam çözme iddialarının kanıtı yok.

## Tarihsel esin kaynağı

[Code/Paper] 31 Ekim'de [global şekil latentinde farklı bir kuadratik düzeltme](shape_latent_proximal_results_20261031.md) denendi. Kırpılmış nokta eşleşmelerine ilişkin doğrudan tasarım kaydı [7 Kasım adayları, satır 31 ve 43–54](guidance_lion_candidates_20261107.md#L31). 7 Kasım'da LION uygulaması (0b6faeb), [8 Kasım yöntem denetiminin 4. bölümü](lion_integration_originality_audit_20261108.md#L78) ve ardından [XYZ uygulaması](../cloudfixer_diffusion.py#L69) mevcut. XYZ zinciri 14 Kasım 04dfce7, bütünleştirme 21 Kasım ab88723. İki ayrı yöntem kaynağı var.

- [Paper] [3DD-TTA, §3.3, Denklem 11 ve Algoritma 1](https://arxiv.org/html/2411.14495v1) her iki yönde en düşük karesel en yakın komşu uzaklıklarını alıyor. Yerel latent ve şekil latentinde gradyanla yönlendiriyor. Denklem 11 yönleri kendi küme büyüklüklerine bölüyor. [Bizim kodumuz](../pointcloud_proximal.py#L5-L16) tutulan kenarları eşit ağırlıklı topluyor. İki yöndeki geçerli nokta sayısı farklıysa bu ayrımı tek bir τ ile ortadan kaldırmak genelde mümkün değil.
- [Paper] [Guess & Guide v1, §3, Ek B.2, Corollary B.3 ve Remark B.4](https://arxiv.org/html/2603.07860v1) görüntüde bilinen ölçüm operatörünün karesel artık terimini \( \|y-\mathcal A(x)\|_2^2/(2\sigma_y^2) \) temiz tahmine yakınlıkla birlikte çözüyor. Doğrusal operatörde kapalı çözümü var. Bu makaleden gelen fikir temiz tahmini veriyle tutarlı hale getirmek. Chamfer eşlemelerini bozuk gözlemden kurmak projedeki uyarlama. Kayıt bu makalenin ilk sürümünü işaret ediyor.

## Literatürde doğrudan Chamfer ile yakın örnekler

[Paper/Inference] 23 Aralık taramasında tam metinlerde Chamfer distance, proximal operator/map/step, ADMM, point cloud inverse problems, registration, diffusion ve data consistency birlikte arandı. Seçili kaynaklar aşağıda. İncelenenlerle sınırlı bu tarama, evrensel bir öncelik kanıtı sağlamaz.

| Çalışma | Yönteme yakınlığı |
|---|---|
| [Bouzeid vd., IEEE SSP 2025, §2.2–2.3, Denklem 6–7 ve Algoritma 1](https://www.tesa.prd.fr/documents/26/article_ssp.pdf#page=2) | Daha erken bir 3B örnek. İki nokta bulutunu kaydederken çift yönlü Chamfer veri terimi ile gürültü giderici önselini birleştiriyor. Noktalarda açık gradyan, dönüşümde Gauss–Newton kullanıyor. Bu çalışma, aynı eşleşmeler üzerinde sabit gradyan kontrolü yapma gerekçesini güçlendiriyor. |
| [PointDPS v1, ek, S1–S2](https://arxiv.org/html/2612.24048v1) | **Doğrudan Chamfer veri terimi var.** ADMM-TV kontrolünde x alt problemine beş gradyan adımı uygulanıyor. PnP-ADMM'de Chamfer içeren x alt problemine Newton-CG, düzenlileştirici tarafına çift taraflı filtre uygulanıyor. Standart x=z ayrıştırmasında veri adımı proksimal biçimde yorumlanabilir. Ana yöntem Energy Distance kullanıyor. Bu kontrollerde kırpılmış çiftleri dondurarak bizim noktasal çözümümüzü kullandıklarını görmedim. İlk sürüm 15 Aralık 2026, projenin Kasım kaydından sonra. |
| [CloudFixer, §4.2](https://arxiv.org/html/2407.16193v1) | Difüzyonun ürettiği hedefe Chamfer ile yaklaşırken dönüş ve yer değiştirmeleri optimize ediyor. Yer değiştirme cezası da var. Genel olarak düzenlileştirilmiş Chamfer veya denoiser üzerinden geri yayılımı kaldırma iddiası zaten zayıf. |
| [Fast and Robust ICP, s. 3](https://arxiv.org/pdf/2007.07627#page=3) | Eşleşmeleri sabitleyerek üstten sınırlama fikrini açıklıyor. Rijit hareketi ortak çözüyor. |
| [DiffPIR, Denklem 10b, 12b ve §3.2](https://arxiv.org/pdf/2305.08995#page=4) ve [Parikh ve Boyd, §6.1.1](https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf#page=55) | Difüzyonda gözleme sadakat alt adımı ve kuadratik problemin standart çözümü. Bunları ilgili çalışma olarak kaydetmek uygun. Tarihsel esin kaynağını 7 Kasım kaydı belirliyor. |

## Tam olarak hangi problemi çözüyoruz?

[Code/Inference] [Komşu seçimi](../cloudfixer_diffusion.py#L37-L80) her ters güncellemede adaylardan geçerli gözleme, sonra gözlemden adaylara en yakın komşuları seçiyor. Her yönde en küçük %95 aşağı yuvarlanıyor. İki yönde seçilen aynı çift iki kez sayılıyor. \(E\) bu çoklu küme, \(q\) o andaki temiz tahmin, \(r\) gözlem. Sabit \(E\) için çözülen problem

\[
\min_z\ \tfrac12\|z-q\|^2+\tfrac{\tau}{2}\sum_{(i,j)\in E}\|z_i-r_j\|^2.
\]

\(n_i\) noktaya bağlı kenar sayısı ve \(s_i\) eşleşen gözlem koordinatları toplamıysa

\[
z_i=\frac{q_i+\tau s_i}{1+\tau n_i}
   =q_i+\frac{\tau}{1+\tau n_i}(s_i-n_i q_i).
\]

[Inference] Tek açık gradyan adımıyla fark, adım katsayısının eşleşme sayısına bağlı olması. Eşleşmesiz nokta korunur. \(n_i>0\) ise gözlem merkezine doğru gidilen oran \(\tau n_i/(1+\tau n_i)\), her sonlu çoklukta birin altındadır. Sabit adım kontrolünde \(\eta=0.1/1.2\) seçildi. İki kenarda iki güncelleme aynı, 12 kenarda açık adım merkeze gider, daha fazlasında merkezi aşabilir. Bu durum tek başına sınıflandırma kazancı göstermez.

[Run] [CPU testi](evidence/cf9_components_20261223/test_components.py) tek boyutlu bir örneği XYZ'ye gömüyor. \(q=(0,1,2)\), \(r=(2,14,15)\), \(\tau=0.1\), yön başına iki kenar. Sabit çift çözümü \(z=(0,12/11,38/13)\). Çiftleri yeniden seçen tam amaç bu noktada 6,690327. \(z'=(0,7/6,3)\) için 6,683333 elde ediliyor. Dolayısıyla ilk çözüm genel durumda tüm eşleşmeleri yeniden seçen amacın küresel minimumunu vermiyor. [Önceki 200 sentetik denetimle](guidance_lion_candidates_20261107.md#L52) uyumlu daha dar özellik, o temiz düzeltme sırasında sabit üst sınırın ve yeniden eşlenen kırpılmış toplamın artmaması. Sonraki gürültü durumu ve sınıf başarısı için garanti yok.

## Deneyden hangi sonucu çıkarabiliriz?

[Plan] [Ön kayıt](cf9_components_20261223.md). Sıfır XYZ PM ile düzeltmesiz kolun farkı gözleme bağlanmanın etkisini, sabit adımla farkı çokluğa duyarlı katsayının ek etkisini ölçer. Eşdeğer uyarlamalı gradyanı ayrı bir yöntem gibi saymayız. Bu protokolde sonraki t50 önerileri de değişebilir. Dolayısıyla tam zincir üzerindeki toplam etki ölçülür. Kontrol için tek bir katsayı kullanıldığından tüm açık gradyan algoritmaları hakkında çıkarım yapılmaz. PCA, yüzey onayı, terminal okuma, CF9 ve CF30 karşılaştırmalarının her biri ayrı soruları yanıtlar.

[Inference] Tez için önerilen ifade
“3DD-TTA'nın seçici Chamfer eşleşmelerini her temiz tahminde yeniden kuruyoruz. İki yönde tutulan çiftleri bir adım boyunca sabitleyip karşılık gelen kuadratik alt problemi her nokta için kapalı biçimde çözüyoruz. Eşleşme çokluğuna bağlı bu düzeltmeyi, denoiser üzerinden geri yayılım gerektirmeden ters XYZ difüzyonuna aktarıyoruz.”
