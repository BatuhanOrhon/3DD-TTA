# Proksimal SCD, yüzey onayı ve geç PM için yayın kararı

23 Aralık 2026 · [İncelenen D ve güncel çalışma referansı](current_baseline.md) · [Yedi arşivin tekrar hesabı](evidence/publication_risk_20261223/README.md) · [Sayısal sonuçlar](evidence/publication_risk_20261223/panels.csv)

**[Inference] Yazıma devam edilebilir. Mevcut hâliyle yeni bir çözücü ve genel hız liderliği iddiasıyla göndermeyi önermiyorum.** İncelediğim kaynaklarda D'nin tüm karar dizisini aynen kullanan daha önceki bir çalışma saptamadım. Buna rağmen bilinen bileşenlerin kolayca bir araya getirildiği yönünde ciddi hakem riski var. En güçlü araştırma sorusu, az sayıda difüzyon çağrısı varken hangi girdilerde poz düzeltmesinin yararlı olduğunu ve doğruluk karşılığında ne kadar süre harcandığını ölçmek. ModelNet40-C deneyleri bu soruya kısmi bir yanıt veriyor. Gerçek taramalara genelleme ve kazancı yalnızca proksimal adıma bağlama açık kalıyor.

[Paper/Inference] Bir yayın yeri belirlenmedi. [NeurIPS 2026 özgünlük ölçütleri](https://neurips.cc/Conferences/2026/ReviewerGuidelines) mevcut yöntemlerden yeni içgörü veya verimlilik sonucunu da değerli buluyor. [CVPR 2027 hakem eğitimi](https://cvpr.thecvf.com/Conferences/2027/ReviewerTrainingMaterial) anlamlı deneysel katkıyı değerlendiriyor. [WACV 2027](https://wacv.thecvf.com/Conferences/2027/ReviewerGuidelines) algoritma çalışmalarında yöntem yeniliğini, uygulama çalışmalarında ise sistem ve uygulama alanındaki yenilik ile karşılaştırmayı ayrıca arıyor. Bunlar değerlendirme örnekleri. Yalnızca makale türünü değiştirerek özgünlük açığı kapanmaz. Bu not kabul olasılığı tahmini içermiyor.

## 1. Hangi iddia nerede kırılıyor?

| Makaledeki olası iddia | [Paper/Code] En yakın dayanak | [Inference] Risk ve düzeltme |
|---|---|---|
| Yeni seçici Chamfer kaybı ve yeni genel proksimal çözücü | [Dastmalchi vd., 3DD-TTA, Denklem 11](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf#page=5), [Parikh ve Boyd §6.1.1](https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf#page=55), [Guess & Guide v1 Ek B.2, Not B.4](https://arxiv.org/html/2603.07860v1) | **Çok yüksek.** SCD ve karesel proksimal çözümün kökenlerini yaz. Katkı, iki yönün tekrar sayılarını hesaba katan ucuz güncellemenin sabit bütçeli XYZ zincirinde sınanması olabilir. |
| İlk PCA kanonikleştirmesi veya 24 pozu yüzey normalleriyle çözme | [F. Li vd., ICCV 2021, Denklem 5](https://openaccess.thecvf.com/content/ICCV2021/papers/Li_A_Closer_Look_at_Rotation-Invariant_Deep_Point_Cloud_Analysis_ICCV_2021_paper.pdf#page=7) ve [CanDO](https://arxiv.org/html/2610.34850v1) | **Yüksek.** Li'de temiz referansla kurulan karşılaştırmanın sıralama cebiri yakın. D bir küçük dönüş öneriyor. İşaret ve eksen sırası değişse de yüzey puanı aynı kalır. Görevi tek bir öneriyi kabul veya ret. |
| Yeni olasılık ortalaması | [DDA §3.3](https://openaccess.thecvf.com/content/CVPR2023/papers/Gao_Back_to_the_Source_Diffusion-Driven_Adaptation_To_Test-Time_Corruption_CVPR_2023_paper.pdf#page=5), CloudFixer Voting, TEDM, Li vd. (2025), Wang vd. için [atıf ve karşılaştırma notu](gsd_trajectory_attribution_20261025.md) | **Yüksek.** DDA giriş ile düzeltilmiş girdiyi, D tek zincirde t20/t10/t0 olasılıklarını ortalar. Ortak ilkeyi kaynaklandır. Bağımsız bir PM buluşu iddiasını çıkar. |
| İlk kez difüzyon modelinden gradyan geçirmeden hızlanma | [CloudFixer §5, Şekil 5](https://arxiv.org/html/2407.16193v1) ve [yazar kodu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L136-L167) | **Çok yüksek.** CloudFixer da gürültü gidericiden geri yayılım yapmıyor. D'nin ayırıcı tercihi dönüş ve nokta kaymalarını o yöntemle yinelemeli optimize etmek yerine temiz koordinat tahminini doğrudan güncellemesi. |
| Gözlemdeki yerel yüzeyler hangi girdide küçük bir dönüşün yararlı olacağını gösteriyor | [Öneri, denetim, aktarım](geometry_originality_20261222.md) ve aşağıdaki yeni kontroller | **Orta, sınırları belirtilirse.** Az sayıda döndürme ve açı dağılımını kontrol ettik. Aynı bozulma ve açı içinde nesneye özgü üstünlük zayıf. Ayrı testte basit bir kuralı geçmesi gerekir. |

[Code/Inference] [Türetim ve sayısal kontrol](geometry_originality_20261222.md) en kritik matematiksel itirazı da yanıtlıyor. Aynı eşleşmelerde bir noktanın güncellemesi `(q + τs)/(1 + τn)`. Burada n iki yönün toplam eşleşme çokluğu, s karşı noktaların çoklukla toplamı. Bu ifade aynı karesel toplam için `τ/(1 + τn)` katsayılı tek gradyan adımına eşit. Çözüm yalnızca sabit eşleşmeler ve kırpma maskeleriyle tam. Eşdeğer iki uygulamanın aynı sonucu vermesi beklenir. Küresel optimum, zincirin yakınsaması veya sınıflandırma garantisi çıkmaz.

[Paper/Open] Önceki [CloudFixer atıf taraması](cloudfixer_frozen_review_20261222.md) ve [geometri karşılaştırmasına](geometry_originality_20261222.md) ek olarak 23 Aralık'ta “CloudFixer few steps”, “proximal Chamfer fixed correspondences”, “PCA surface normals rotation correction ModelNet40-C” ve difüzyonla nokta bulutu onarımı yeniden arandı. [PointDPS](https://arxiv.org/html/2612.24048v1) ters problemde enerji uzaklığı ve Chamfer karşılaştırması içeriyor. [Chowdhury vd., Ek N](https://arxiv.org/html/2611.03952v1) PCA ile poz düzeltmesi için ayrıca ilgili. [GeoCurv-TTT](https://neurips.cc/virtual/2026/poster/154164) için yalnız konferans özeti doğrulanabildi. Özette geometriye dayalı eğitim ve çevrimiçi uyarlama var. Bu çalışmayı birebir eşleşme veya hız kanıtı olarak saymadım. Tam eşleşme bulunmamış olması öncelik ispatı sağlamaz.

## 2. Hız kazancının kaynağı

**[Run] Proksimal yönlendirme lehine en iyi doğrudan kanıt önceki LION deneyidir.** [Ortak adım sayılı çalışma](lion_guidance_uniform_horizon_results_20261108.md) ve [sayısal kayıt](evidence/lion_guidance_speed_20261107/uniform_all15_final_20261108.json), `9daf8c1`, `result/modelnet40_c/lion_guidance_speed/analysis/20261108T1711Z_common_horizon_all15/`. ModelNet40-C şiddet 5, 15 tür, 37.020 girdi, Point-MAE, B128, tohum 0. Her iki N8 kolunda da 2, 4, 6 ve son adımda PM var.

| LION yapılandırması | Doğruluk | GPU eşzamanlı toplam süre / girdi |
|---|---:|---:|
| Gradyanlı SCD, N8, γ=0,03 ve η=0,003 | %63,7358 | 148,30 ms |
| Proksimal yol, N8, τ=0,1 | %63,7223 | 107,26 ms |
| Daha kısa kontrol, N5, yalnız son çıktı | %61,4452 | 80,38 ms |

[Run/Inference] Aynı N8'de **%27,67 daha kısa süre** ve −0,014 [−0,181, +0,154] puan. Önceden tanımlı −0,3 puan toleransı karşılandı. Burada stil gradyanı da kalkıyor. Bu sonuç [yönlendirme değişikliğinin tamamına](lion_guidance_macro14_results_20261108.md) ait. N5 terminale göre ise proksimal N8 daha uzun sürüyor. LION gizil uzayı, dört okuma ve bu toplu işlem süreleri güncel XYZ'nin hızlanma oranı olarak kullanılamaz.

### Güncel XYZ yönteminde çağrı bütçesi

[Code/Run] D, K80'den sekiz ters güncelleme ve son okuma dahil **dokuz gürültü giderici çağrısı**, %95 iki yönlü SCD, τ=0,1, tek t50 önerisi ve üç sınıflandırıcı çağrısı kullanır. CF9/10/30 tek oylu yerel CloudFixer'ın güncelleme sayılarını gösterir. CF9 ile gürültü giderici çağrıları eşit, sınıflandırıcı çağrıları ve güncelleme kuralları farklı. [B1 arşivlerindeki](evidence/publication_risk_20261223/panels.csv) süreler temiz örnekler hariç her panelin aritmetik ortalaması. [Önceki medyanlardan](publication_confirm_20261217.md) farklı bir özet. İlk iki panelde sabit sıra, son ikisinde dönen sıra kullanıldı. Birim ms/girdi. Farklar D eksi kontrol, yüzde puan.

| Panel | D | CF30 | CF30 / D | D − CF30 | CF10 | D − CF10 | CF9 | D − CF9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A100 Point2Vec, 15 tür | 251,66 | 779,45 | 3,10× | −0,21 | 274,12 | +6,63 | — | — |
| L4 Point2Vec, 15 tür | 282,95 | 877,48 | 3,10× | −0,28 | 305,04 | +3,09 | — | — |
| L4 DGCNN, 15 tür | 251,31 | 868,15 | 3,45× | +0,94 | 295,05 | +2,33 | 266,57 | +3,82 |
| L4 Point2Vec, yalnız 3 tür | 386,34 | 1.202,22 | 3,11× | −7,29 | 412,47 | +8,68 | 372,96 | +18,58 |

[Run/Inference] DGCNN'de CF30 ile D arası 616,84 ms. CloudFixer'ın kendi adım sayısını 30'dan 9'a düşürünce 601,58 ms tasarruf ediliyor. Toplam süre farkının **%97,53'ü** bu değişiklikle kapanıyor. Kullanılan oran `(CF30 − CF9)/(CF30 − D)`. D, CF9'a göre %5,73 daha kısa sürüyor ve +3,82 [+1,60, +6,35] puan sağlıyor. Point2Vec'in üç türünde ise D, CF9'dan %3,59 uzun sürüyor. Farkın ne kadarının daha kısa bir CloudFixer çalıştırılarak da elde edildiğini görüyoruz. Bu hesap proksimal SCD'nin nedensel payını vermiyor. CF9'un tek başına çağrı azaltarak kaybettiği doğruluk önemli. Üç temel panelde D − CF30 aralıkları sıfırı içeriyor. Eşdeğerlik gösterilmedi.

[Run] [A100, B96, tohum 0 tam kontrolü](submit_controls_20261217.md#süre-ve-bellek), `ce4e1a2`, `result/modelnet40_c/submit_controls_20261217/20261217T215645Z_full_s0.zip`. 37.020 girdide CF30 / D oranı 2,71–2,96×. CF10'a göre D **%0,92–7,72 daha uzun** sürerken Point-MAE / Point2Vec / DGCNN doğruluğu +10,69 / +5,03 / +3,56 puan yüksek. Yalnız geometri ölçümünde D 83,82 ve CF10 84,04 ms/girdi. Ek okumalar toplam süre sıralamasını değiştiriyor. B96 değeri tek girdi gecikmesi olarak raporlanmamalı. [Uni-Adapter ve benzerleri](adapter_accuracy_speed_20261222.md) farklı ön eğitim, GPU ve geçmiş örnekler kullanıyor. Tüm TTA veya difüzyon yöntemleri arasında hız liderliği sonucuna ulaşılamaz.

## 3. Yüzey onayının ne kazandırdığını ayıran yeni sınama

[Code/Run] [Tekrar hesabı](evidence/publication_risk_20261223/README.md) yedi doğrulanmış arşivdeki 17.664 kararı kapsıyor. Aynı 128 nesne tekrar kullanılıyor. A dönüşsüz, B aynı özdeğer aralığı, açı ve iki yarının tutarlılığı denetimleriyle dönüşü uyguluyor. D ek olarak yüzey onayı istiyor. Tüm kayıtlarda D'nin poz matrisi ve üç zamandaki sınıf çıktıları kabulde B, rette A ile tam eşleşti. Böylece B'nin adayları arasından farklı seçimlerin sonuçları yeni bir ağ çalıştırmadan hesaplanabiliyor.

[Run] **Düşük hareket sayısı tek başına sonucu açıklıyor mu?** Her tohumda D kadar dönüşe izin verip 5°'lik her açı aralığındaki hareket sayısını da eşitledik. Ardından B'nin bu gruplarındaki adaylar arasından rastgele seçimin beklenen doğruluğunu hesapladık. Son sütunda bozulma kimliğini de eşitledik. Tüm farklar D eksi ilgili kontrol, yüzde puan. Parantezler nesne düzeyinde 10.000 eşli yeniden örneklemenin nominal %95 aralıkları.

| B1, 15 tür, 2.880 karar/panel | D / B hareket | D − A | D − B | Sayı ve açı eşit | Sayı, açı ve tür eşit |
|---|---:|---:|---:|---:|---:|
| Point2Vec A100, pilot | 70 / 824 | +0,97 | +3,13 | +1,02 [+0,58, +1,44] | +0,16 [−0,09, +0,41] |
| Point2Vec L4, ayrı 64 nesne | 89 / 880 | +1,04 | +2,12 | +1,01 [+0,55, +1,46] | +0,09 [−0,02, +0,21] |
| DGCNN L4, aynı ikinci grup | 89 / 880 | +0,35 | +1,56 | +0,53 [+0,25, +0,82] | +0,06 [−0,04, +0,20] |

- **[Inference] Sayı ve açı yetmiyor.** En küçük veya en büyük açıları önce seçmek de üç panelde D'nin 0,38–1,25 puan gerisinde. Yüzey onayının faydası yalnızca daha seyrek dönmekle açıklanmıyor.
- **[Run/Inference] Tür bilgisi farkı büyük ölçüde kapatıyor.** Türü ve açıyı birlikte eşleyince üç aralık da sıfırı içeriyor. Böyle gruplarda D'nin yalnız 43/70, 52/89 ve 52/89 hareketi için reddedilmiş başka bir B adayı var. Seyrek grupların etkisi ve örnek sayısı nedeniyle koşul içinde eşdeğerlik sonucu çıkmaz.
- **[Run] Türü bilen basit bir teşhis kontrolü** yalnız Rotation'da B'yi, diğer 14 türde A'yı uyguladı. D bu kontrolü 2.880 tahminde sırasıyla yalnız 3, 0 ve 1 net doğru ile geçti. L4'te D, Rotation'da B'nin 60 önerisinden 56'sını, diğer 14 türde 820 öneriden 33'ünü kabul etti. D'ye bozulma adı verilmiyor. Kontrolün kendisi bu bilgiye eriştiğinden uygulanabilir bir rakip sayılmaz.
- **[Run] Bilinen dönüşler sınırı gösteriyor.** 24 kontrollü dönüşte sayı ve açı eşit seçime karşı D +1,39 [+0,51, +2,28] puan, CF30'a karşı −3,56 [−5,71, −1,28]. İki işaretli 30°/45°/60° koşullarında sayı ve açı eşit seçime fark Point2Vec +0,04 [−0,11, +0,20], DGCNN −0,01 [−0,12, +0,09]. Geniş açılarda istikrarlı fayda gösterilmedi.
- **[Run] Daha basit bir öneri kaynağı güçlü rakip.** [Tam B96 deneyinde](submit_controls_20261217.md#pca-önerisinin-kaynağı) D ile PCA'yı gözlemden hesaplayıp t50'de uygulayan F arasındaki üç ağ ortalama farkı +0,015 [−0,027, +0,058] puan. PCA önerisi için t50'deki temiz tahmini kullanmanın ek faydası gösterilemedi. F de aynı yüzey denetimini yapıyor. Dönüşün zincire aktarımını kaldıran E'ye karşı üç B1 temel panelde kazanç sırasıyla +0,42, +0,24 ve +0,07 puan.

[Inference/Open] En iyi desteklenen yorum, yüzey onayının bozulma adı verilmeden uygun olmayan müdahaleleri engellemesi. Her bozulma içinde doğru nesneyi seçtiğini veya genel bir poz çözümü olduğunu söylemek şu aşamada güçlü bir iddia olur. Sonuçlar görüldükten sonra kurulan bu kontrollerin hareket kotaları D'den geliyor. Yeni bir doğrulama kümesi veya bağımsız üç tekrar gibi sunulmamalı.

## 4. Yayına daha büyük engel olabilecek iki sorun

**[Run] Aynı yöntemin iki veri kümesinde tutarlılığı.** [Tam eşli deney](adapter_accuracy_speed_20261222.md) ve [yeniden sayılan tablo](evidence/pm_geometry_cost_20261222/full.csv) iki sınıflandırıcı, tohum 0 ve 15'er tür içeriyor. Yerel tamamlanmış kayıt `7118875`, [kaynak yolları](evidence/pm_geometry_cost_20261222/README.md). Karşılaştırma her veri ve modelde kendi tek oylu CF30'una göre. Bu satırlar yukarıdaki pilotun veya B96'nın devamı olarak birleştirilmedi.

| Yöntem eksi CF30, yüzde puan | ModelNet DGCNN | ModelNet CurveNet | Scan DGCNN | Scan CurveNet |
|---|---:|---:|---:|---:|
| D, gürültülü başlangıç | +0,52 | −1,10 | −5,47 | −6,41 |
| Sıfır başlangıç, geç PM | −0,63 | −1,78 | +0,77 | +0,71 |
| Koşullu XYZ t0 + LION G | −2,04 | −2,73 | +1,06 | +1,27 |

[Inference] D operasyonel referans. [Son karşılaştırmanın planında](plans/finish_20261220.md) birincil değerlendirme DGCNN'de koşullu yönteme ait. Scan +1,06 [+0,09, +2,05] iken ModelNet −2,04 [−2,41, −1,64]. D'nin ModelNet DGCNN'de temiz veri farkı alt sınırı da −1,013 ile −1 puan ölçütünü kaçırdı. Veri kümesini gördükten sonra yöntem değiştirip ortak bir galibiyet yazılamaz. Ek üç Scan ağı ayrı kapsamda kalıyor. Tamamlanmamış beş ağlı ModelNet sonuçları bu karara dahil edilmedi.

**[Code/Run/Open] Geliştirme sırasında test sonuçları görüldü.** [Veri kullanımı incelemesi, §5](scan_publication_audit_20261219.md#5-modelnet40-c-test-verisi-nerede-kullanıldı) tam ve kısmi ModelNet40-C ölçümlerinin kararları etkilediğini belgeliyor. İncelenen yol test etiketiyle ağırlık güncellemesi veya her nesnede doğru etikete göre seçim göstermiyor. Ancak bu geçmiş, son tekrarın hiç görülmemiş test üzerindeki bağımsız doğrulama gibi yazılmasına engel. Kaynak önselin eğitim ve kayıt seçimi de belgelenebildiği ölçüde açıklanmalı. Tohum değiştirmek geçmiş veri erişimini ortadan kaldırmaz.

## 5. Makalede yapılacak düzeltmeler ve karar sınırı

1. **[Inference] İddiaları bugün daralt.** PM, seçici kayıp, proksimal cebir ve PCA için yukarıdaki atıfları yöntem içinde kullan. [DDA tipi giriş + t0 kontrolünü](gsd_trajectory_attribution_20261025.md), yüzey denetimsiz B'yi, dönüşsüz A'yı ve gözlemden PCA alan F'yi göster. Özette CF30'a karşı hızın yanına CF9/10'a karşı doğruluğu ve ölçüm koşullarını koy. Scan düşüşünü ana tabloda tut.
2. **[Open] Çözücüye özgü bir katkı isteniyorsa aynı XYZ yolunda tek değişkenli karşılaştırma yap.** Sabit girdi, başlangıç, model, gürültü, zamanlar, PCA ve PM ile düzeltmesiz yol, aynı eşleşme kuralında sabit katsayılı açık gradyan adımı ve proksimal adımı karşılaştır. Katsayıları önce ayrı geliştirme verisinde kilitle. Eşdeğer nokta başı adım sayısal sağlamlık kontrolüdür. Her kolda dokuz çağrı ile B1 ortalama, medyan, p95 ve toplu verimi ayrı raporla. Doğruluk veya maliyet kazanımı kalmazsa özgün çözücü iddiasını bırak.
3. **[Open] Yüzeyin ayırt edici değerini hedef bilgi kullanmadan sına.** Geliştirme verisinde yalnız açı, özdeğer aralığı ve iki yarının tutarlılığıyla çalışan basit bir kontrolün kabul oranını ayarla. Testte kota, etiket ve bozulma kimliği kullanma. A/B/D/F ile aynı örneklerde fayda, zarar, hareket oranı, Rotation, kalan 14 tür ve büyük açıları ayrı ver. Basit kontrol aynı korumayı tekrarlarsa yüzey bileşenini bağımsız yenilik diye öne çıkarma.
4. **[Open] Genelleme iddiası için kilitli bir değerlendirme ekle.** Tek aday ve kabul sınırları sonuçlar açılmadan yazılsın. Daha önce yöntem seçiminde kullanılmamış nesne kimlikleri veya dış veri öncelikli. Aynı nesnelere yeni bozulma eklemek yalnız bozulma aktarımını sınar. Aynı kaynak, önsel, giriş, GPU ve çalışma düzeninde CF9/10/30 ile eşli karşılaştır, temiz kaybı ve nesne düzeyinde aralıkları yayımla. Yeni veri yoksa kapsamı mevcut kıyasların tekrar analiziyle sınırla.

**[Inference] Önerilen ana ifade.** Donmuş bir nokta bulutu sınıflandırıcısında, kısa bir XYZ difüzyon zincirine gözlem yüzeyleriyle denetlenen tek bir poz düzeltmesi ekledik. ModelNet40-C deneylerimizde bu denetim gereksiz dönüşleri azalttı. Aynı sayıda difüzyon çağrısı kullanan DGCNN karşılaştırmasında kısa CloudFixer'a göre doğruluk arttı. Etki veri dağılımına bağlı kaldı ve gürültülü başlangıç kullanan yöntem ScanObjectNN-C'de CF30'un gerisinde kaldı.

[Decision] Bu denetim yöntem, eşik, birincil karşılaştırma veya Colab oturumu değiştirmedi. Önceki yöntem taramasını yeniden açma kararı alınmadı. Yeni GPU deneyi yapılmadan bu üç açık sınama yapılmış gibi raporlanmamalı.
