# LION’da hangi yöntemler iki veri kümesine taşındı?

**[Run/Inference] 27 Aralık 2026 · [Geliştirme testi ve seçim](lion_kaggle_results_20261227.md)** · Tek çizelgeli N5 ve N8 kontrolleri tamamlandı. Farklı bütçeli N8 proksimal PM ile N5 son karar arasında dört olumlu fark var. Ortak hız iddiasını destekleyen kontrol iki tarafta da N8 ve PM kullanıyor.

**[User report/Code] Güncelleme** · [Sabit adım kararı ve yeniden sayım](lion_uniform_20261226.md) ile [r2 protokolü](lion_paper_protocol_20261226.md) bu metindeki deney önerilerinin yerini aldı. Background 15 tür içinde kalır. Yeni özel 5/35 ve 8/35, geniş zaman, yoğun N35 ve erken çıkış denemeleri yok. Ana sınama beşer, ikinci sınama sekizer adım. Aşağıdaki eski bulgular ve değerlendirme gerekçeleri tarihsel olarak saklandı.

26 Aralık 2026 · [Ana makale incelemesi](lion_paper_20261226.md) · [72 satırlık yeni eşli sayım](evidence/lion_paper_20261226/coverage.csv) · [Yeniden üretim](evidence/lion_paper_20261226/README.md) · [Önceki geliştirme protokolü](lion_paper_protocol_20261226.md)

**[Inference] Kısa yanıt**

Tek bir çizelgeyle, bozulma türünü bilmeden, iki veri kümesinde de yerel 3DD-TTA 5/35’i açık farkla geçen bir proksimal yöntem henüz doğrulanmadı. İki güçlü bulgu birbirini tamamlıyor.

1. **Tek çizelgeyle en güçlü aday proksimal SCD + dört okumalı PM.** Her girdide beş adımlı 3DD-TTA’ya karşı tam testte sekiz karşılaştırmanın sekizinde artış var. Yerel 5/35’e karşı tam B32 karşılaştırmalarında artış dört, düşüş iki. Her iki veri kümesinde artan tek mimari PointNeXt. Scan’deki farkın aralığı sıfırı içeriyor.
2. **Tarihsel olarak iki kümede de daha yüksek doğruluğa ulaşan aile ayarlanmış gradyanlı SCD + PM.** DGCNN ve CurveNet’te 140’ar nesne ve tek ortak tohumda +2,00 ile +2,81 puan. Bu yöntem Background için 35 adım kullandı. Bu bilginin olmadığı bir uygulamaya doğrudan taşınamaz. Aynı nesnelerde kısa proksimal yönteme döndüğümüzde özellikle ModelNet40-C’de bu kazanç kayboluyor.

[Inference] Öncelik, bu iki bulgunun aynı yöntemde birleşip birleşmediğini sınamak. İki ayrı deneyin kazanımlarını toplamadım. Hız iddiası için de doğrudan 5/35 ve tek N5 ölçümleri gerekiyor. Aşağıdaki yeni sayımda model çalıştırılmadı, seçim kuralı denenmedi, testten eşik öğrenilmedi.

## 1. Referans değişince karar değişiyor

[Code] [Yerel 3DD-TTA](../tta.py) SCD için denoiser üzerinden yerel ve koşullayıcı stil gradyanlarını alır. Çözücü son bulutu ilk şekil latenti ile açar. Tarihsel **5/35**, Background'da 35, diğer 14 türde 5 adım ve yalnız son okumadır. **Tek N5** bütün türlerde 5 adım ve son okumadır. İkisinde de γ=η=0,01. **Proksimal N8 + PM** bütün türlerde 8 adım, τ=0,1, p=0,95 ve 2/4/6/son olasılık ortalamasıdır. Son kararda sekizinci düzeltme uygulanmıştır. PM dört farklı sınıflandırıcının oylaması değildir.

[Run] Tam test, 15 tür, şiddet 5, tohum 0, B32. Tablodaki farklar **proksimal N8 + PM eksi sütundaki referans**, yüzde puan. Birinci fark aynı N8 yörüngesinden. Diğerleri aynı nesnelerin ayrı koşularından. Son sütun, 5/35’e karşı ek doğru sayılarının Background dışı 14 türe ve Background’a dağılımı.

| Küme ve başlık | Kendi sonuna göre | Tek N5’e göre | 5/35’e göre [%95] | Diğer 14 / Background |
|---|---:|---:|---|---:|
| ModelNet Point-MAE | +1,35 | +2,15 | — | — |
| ModelNet DGCNN | +0,89 | +0,70 | −1,65 [−2,03, −1,26] | +370 / −979 |
| ModelNet CurveNet | +0,93 | +1,18 | −1,39 [−1,80, −0,98] | +467 / −983 |
| ModelNet PointNeXt | +1,59 | +2,16 | +2,33 [1,92, 2,75] | +641 / +223 |
| Scan Point-MAE | +1,26 | +2,21 | — | — |
| Scan DGCNN | +1,43 | +2,29 | +1,90 [1,06, 2,78] | +185 / −19 |
| Scan CurveNet | +1,10 | +2,03 | +1,06 [0,32, 1,80] | +209 / −117 |
| Scan PointNeXt | +0,45 | +1,51 | +0,40 [−0,37, 1,17] | +73 / −38 |

[Run] [Kasım arşivleri](fulltest_n5_proximal_n8_results_20261114.md), [okuma ve N5 farkları](evidence/lion_paper_20261226/paired.csv) ve [5/35 eşleştirmeleri](evidence/lion_paper_20261226/history.csv). ModelNet40-C için 2.468 × 15, ScanObjectNN-C için 581 × 15 karar. Tek N5’e karşı sekiz aralığın alt sınırı da pozitif. 5/35 ile karşılaştırılabilen altı satırın **Background dışı 14 tür ortalaması** pozitif ve aralıklar sıfırın üstünde. Bu, 14 türün her birinde kazanıldığı anlamına gelmez. Background ana sonuçta tutulur.

[Run/Open] B32 tam testte Point-MAE için kayıtlı eşli 5/35 sonucu eksik. [28 Ekim paneli](guidance_component_sensitivity_results_20261028.md) ile aynı 140’ar kimlikte tek ortak tohumla ModelNet −0,57 [−1,86, +0,76], Scan +1,19 [−0,10, +2,57]. Tam ModelNet B128’de −0,132 [−0,454, +0,186] puan. [Eylül kayıtları](evidence/lion_paper_20261226/september.csv) üç tohumlu toplamlardır. Tam Scan Point-MAE boşluğunu kapatmaz. [Kaynak ağırlıkları ve veri sürümleri](papers/3dd_tta.md) yüzünden yerel karşılaştırma doğrudan makale tablosunu aşma kanıtı sağlamaz. [Scan DGCNN ağırlığına](scan_dgcnn_checkpoint_audit_20261030.md) özellikle dikkat edilmeli.

### Aynı nesnelerde eski gradyanlı yöntem ne kadar iyiydi?

[Run] [31 Ekim aktarımı](chamfer_depth_transfer_results_20261031.md). Ekimdeki 140’ar nesneye 5/35 ve Kasım proksimal N8 sonuçlarını **aynı kimliklerle** yeniden eşledim. Her satır 2.100 karar. Ortak çıkarım tohumu 0. Gradyanlı 8/35, γ=0,03 ve η=0,003 kullanır. 35 adımda PM 9/18/27/son, diğer türlerde 2/4/6/son. Aşağıdaki her iki farkın referansı aynı yerel 5/35. Aralıklar [bu sayımda](evidence/lion_paper_20261226/coverage.csv) aynı bootstrap çekimleriyle hesaplandı. Eski analizdeki farklı bootstrap tohumu bazı uçları değiştiriyor.

| Küme ve başlık | Gradyanlı 8/35 PM, puan [%95] | Tek proksimal N8 PM, puan [%95] |
|---|---:|---:|
| ModelNet DGCNN | +2,81 [1,19, 4,43] | −0,29 [−1,81, 1,29] |
| ModelNet CurveNet | +2,29 [0,67, 3,86] | +0,19 [−1,43, 1,76] |
| ModelNet PointNeXt | +3,10 [1,43, 4,81] | +4,67 [3,00, 6,33] |
| Scan DGCNN | +2,00 [0,43, 3,57] | +2,14 [0,62, 3,71] |
| Scan CurveNet | +2,24 [0,86, 3,67] | +0,81 [−0,76, 2,43] |
| Scan PointNeXt | 0,00 [−1,62, 1,57] | −0,24 [−1,67, 1,19] |

[Inference] Gradyanlı 8/35 ile ayrı üç tohumda **8/8** kazanım bildiren önceki tablonun kontrolü 10/30, güncellenmiş stil ve farklı son alfa kullanan C + PM idi. Buradaki karşılaştırmada özgün 5/35 için yalnız tek ortak tohum var. 28 ve 31 Ekim panelleri ayrı. Bunlar Kasım tam testinin alt kümeleri olduğundan bağımsız doğrulama sayılmıyor.

## 2. Dört okumanın gerçekten gördüğü doğru sınıflar

[Run] Yeni tanı, **3DD-TTA’nın doğru bildiği fakat proksimal PM’nin kaybettiği** kararlarda dört tekil sınıf tahmininin herhangi birinin doğru olup olmadığını sayar. Tablodaki son iki sütun yalnız PM ve dört tekil kararın birden yanıldığı kayıplarda sayıldı. Kaynak, eski [uyarlamasız sınıflandırıcı](gsd_multibackbone_source_results_20261018.md). GSD, [eski LION tabanlı spektral yöntem](gsd_multibackbone_final_findings_20261019.md) ve PM. İkisi farklı koşulardan geliyor, sayıları toplanamaz.

| Tam testte yalnız Background | 5/35’e göre kayıp | Tekil okumalarda da doğru yok | Bunların kaçında kaynak doğru? | Bunların kaçında GSD + PM doğru? |
|---|---:|---:|---:|---:|
| ModelNet DGCNN | 1.058 | 971 | 34 | 712 |
| ModelNet CurveNet | 1.058 | 987 | 9 | 718 |
| ModelNet PointNeXt | 276 | 173 | 122 | 100 |
| Scan DGCNN | 99 | 72 | 14 | 38 |
| Scan CurveNet | 151 | 138 | 4 | 90 |
| Scan PointNeXt | 102 | 75 | 14 | 39 |

[Inference] ModelNet DGCNN’de 2.468 Background örneğinin 390’ında PM doğru. PM yanlışken tekil kararlardan birinin doğru olduğu yalnız 126 örnek daha var. **Her nesnede doğru kararı bilen bir seçici bile**, yalnız bu beş sınıf kararından seçiyorsa en fazla 516/2.468 (%20,91) doğruya ulaşır. 5/35’te 1.369/2.468 (%55,47). CurveNet için aynı hesap 360 + 92 = 452 (%18,31), karşısında 1.343 (%54,42). Bu üst sınır yalnız bu ayrık kararlar ve bu tür içindir. Yeni bir olasılık birleşimi, yeni FPS, yeni bir geometri veya başka türlerdeki kazanımlar için üst sınır oluşturmaz.

[Run] **GSD’nin doğru bildiği bu örnekler spektral terimi geri eklemek için yeterli mi?** [28 Ekim’in eşli 10/30 kollarında](guidance_component_sensitivity_results_20261028.md) aynı nesne, aynı önbellek, γ=η=0,01 ve aynı PM var. Tek ortak tohum 0. Aşağıdaki payda yine 5/35’in doğru bildiği, kısa proksimal yörüngenin beş kararında da doğru çıkmayan Background örnekleri.

| Başlık | ModelNet kayıp | Yalnız SCD / SCD + spektral doğru | Scan kayıp | Yalnız SCD / SCD + spektral doğru |
|---|---:|---:|---:|---:|
| Point-MAE | 41 | 27 / 26 | 15 | 5 / 6 |
| DGCNN | 53 | 38 / 41 | 18 | 11 / 12 |
| CurveNet | 56 | 40 / 42 | 39 | 24 / 26 |
| PointNeXt | 8 | 5 / 3 | 12 | 4 / 4 |

[Inference] Sade SCD ile de bu zor örneklerin bir bölümü doğru sınıflanıyor. Bu seçilmiş hata grubundaki fark, bütün veriye eklenecek bir kazanç değildir. [Tüm örnekleri kapsayan üç tohumlu karşılaştırma](evidence/lion_paper_20261226/gsd.csv) belirleyici. Kısa proksimal yol ile eski GSD yolu arasında süre, gürültü düzeyi, başlangıç latenti, adım, güncelleme, stil ve son okuma değişebiliyor. Dolayısıyla **daha geniş zaman aralığı** test edilmeye değer bir hipotez. Nedenselliği doğrulanmadı.

## 3. Hangi eski yöntem geri dönmeli?

[Run/Inference] Aşağıdaki deneylerin her biri **kendi** kontrolüne karşı okunmalı. Ayrı kazanımlar aynı sistemde ölçülmedi. Özellikle 10/30 deneyine yapılan bir eklemenin proksimal N8 ile etkileşimi bilinmiyor.

| Geçmiş aday | Doğrudan kanıt | Sonraki karar |
|---|---|---|
| [Özgün N5 üstüne PM](chamfer_depth_tuning_results_20261030.md) | ModelNet Point-MAE, 256 nesne, üç tohum. 5/35 terminal %65,79, aynı yörüngede PM %66,51. +0,72 [0,33, 1,11] puan. Ayarlanmış 8/35 PM %68,74. | **Geri al.** Proksimal ve PM katkılarını ayıran en ucuz ve en önemli kontrol. İki kümede aynı adım bütçesiyle sınanmalı. |
| [Daha uzun çizelge ve kısaltılmış yörünge](lion_guidance_all15_results_20261108.md) | ModelNet Point-MAE B128 proksimal 8/35 PM %65,73, yerel 5/35 %63,85. +1,875 puan, %14,59 uzun süre. [Eski yönlendirmesiz 5–25 taraması](gsd_step_count_evidence_20261011.md) tekdüze bir iyileşme göstermedi. | **Zaman aralığını yeniden incele.** Eski özel 35 kuralı yalnız tanısal karşılaştırma. |
| [Marjinal entropi H ve simetrik KL](chamfer_guidance_variants_results_20261030.md) | 140’ar nesne ve üç tohum, 10/30 C + PM’ye göre dört başlığın ortalamasında H, ModelNet +0,325 [0,079, 0,571], Scan +0,083 [−0,107, 0,278]. KL +0,163 ve −0,052. İki türde H süresi +%7,43 ve +%8,16. [Scan CurveNet öğretmeni](scan_curvenet_entropy_followup_20261030.md) +0,238 [−0,159, 0,635]. | **Yedekte tut.** Entropi seçicisi ile H gradyanı farklı. H, decoder ve başlıktan geri yayılım getiriyor. İlk hız deneyine katma. |
| [GSD esinli spektral ek](guidance_component_confirmation_results_20261025.md) ve [duyarlılık](guidance_component_sensitivity_results_20261028.md) | Sabit PM ile iki dengeli panelde −0,171 [−0,365, 0,040] ve −0,052 [−0,234, 0,125]. [Point-MAE’de](pointmae_guidance_comparison_recheck_20261030.md) ilk geliştirme aşamasındaki terminal +0,857 PM’de sıfırlandı. Ayarlanmış C’nin 28 Ekim sayısal hatası korunuyor. | Tarihsel kontrol olarak tut. Eşli C ile fark göstermeden graf maliyetini geri getirme. |
| [Stil gradyan projeksiyonu](gsd_accuracy_branch_audit_20261007.md), [spektral stil](scdh_spectralz_results_20261101.md), [M100 karışımı](gsd_lowband_quarter_comparison_r6_20261108.md) | PCGrad tarzı P_PC dört türde +0,846 puandan tam 15’te +0,037’ye indi. Spektral stil 3.777/5.760, normal SCD 3.778. M100 pilot +2,50, 448 nesnede −0,179 puan. | ModelNet’ten Scan’e geçiş gerekçesi zayıf. M100 için önceki kapatma kararını koru. |
| [Seyrek gradyan ve yoğunluk ağırlığı](chamfer_guidance_methods_results_20261031.md) | Seyrek gradyan 10/30’da −1,36 ve −0,97 puan. İki türde yaklaşık %21 kısa süre. Ağırlıklı SCD −0,73 ve −0,50. | Aynı ağırlığı geri getirme. Sadece geri yayılım atlama ile DDIM’in zaman noktalarını değiştirmeyi ayır. |
| [Karma güncelleme, özellik eşleştirmesi, sınıfla onarım](lion_guidance_pilot_results_20261107.md) | İki türde karma, seyrek, proksimal ve stil kapalı kollar 22/32. Özellik kolu 22/32, geçmiş kararla onarım 48/64 ile kendi kontrolüne eşit. Tekrar testlerinde sorun var. | Küçük pilot kararsız. Proksimal yolun gradyanlıya karşı kaybı başka deneyde tekrarlanırsa yalnız o zaman karma kolu aç. |
| [Temiz z tanısı](shape_latent_oracle_results_20261031.md), [yenileme](shape_latent_refresh_results_20261031.md), [küresel proksimal](shape_latent_proximal_results_20261031.md), [koşullu](shape_latent_conditional_results_20261031.md) ve [stil güncellemesi](shape_latent_tta_results_20261031.md) | Temiz z ile sabit h +4,06 puan, testte erişilemez. Ortalama yenileme +0,83 [−0,52, 2,19]. Küresel proxy 59/128, özgün 58/128. Güncellenen stili decoder’a vermek −0,21 puan. | Şekil bilgisinin önemi ile ulaşılabilir güncellemeyi ayır. Orijinal z ile decode et. Gerçek stil gradyanı maliyetini ayrıca ölç. |
| [Yeniden kodlama](lion_reencode_results_20261101.md) ve [ikinci derinlik](lion_reencode_depth_results_20261101.md) | Aynı ilk PM’ye karşı ikinci N3 −2,50, N5 −3,96, N8 −5,21 puan. İlk ve ikinci kararın birleşimi de geride. | İkinci tam yörünge ekleme. |
| [Fiziksel spektral](decoded_physical_accuracy_20261104.md), [graf ve güvenilirlik](gsd_comprehensive_results_20261106.md) | Canlı sıfır kontrol 315/480, tam fiziksel 313, H8 fiziksel 312. Native tekrar ve yön sınamaları sınırlı. | Yalnız geometrik hatanın azalması sınıflandırma artışı sayılmıyor. |
| [Minimum entropi ve ağırlıklı ortalama](gsd_trajectory_implementation_20261011.md), [LM](evidence/lion_paper_20261226/paired.csv), [alternatif FPS](gsd_sampling_consistency_20261011.md) | Tarihsel ModelNet GSD 15 türde minimum entropi %65,05, PM %65,16. 14 türde entropi ağırlıklı %65,73, eşit %65,76. Proksimal N8’de LM − PM −0,135 ile +0,069 puan. Eşit dört son FPS pilotu iki modelde ters yönlü. | Eşit PM ve eşit bütçe kontrolü kalsın. Önceden önerilmiş [erken çıkış](gsd_trajectory_selection_20261011.md) yalnız hız adayı. |
| [Aralık LION okuması](lion_scan_surface_pm_20261202.md) ve [posterior ortalaması](scan_mean_20261220.md) | Aralıkta [ModelNet](lion_surface_pm_20261202.md) artarken Scan düştü. Ayrı 384 eğitim nesnesinde CurveNet ortalamalı eksi örneklemeli −0,07 [−0,44, 0,30]. | Çizelge, poz ve okuma değişiklikleri beraber. Bu kıyaslardan bağımsız katkı çıkarma. Koşullu XYZ + LION kayıtları bu incelemede aday değil. |

### Süre hedefinin doğru referansı

[Run] [ModelNet40-C, Point-MAE, B128, sabit 15 tür](lion_guidance_uniform_horizon_results_20261108.md), [süreler](evidence/lion_paper_20261226/timing.csv). Tek N5 80,38, 5/35 104,45, gradyanlı N8 PM 148,30 ve proksimal N8 PM 107,26 ms/girdi. Proksimal yol gradyanlı N8 PM’den %27,67 kısa, yerel 5/35’ten %2,69 uzun ve tek N5’ten %33,44 uzun. Tüm farkı çokluk paydasına atfetme. 5/35’i süre açısından yakalamak için bu ölçümde yaklaşık 2,81 ms/girdi, tek N5’i yakalamak için 26,88 ms/girdi kısaltma gerekirdi. Bunlar B1 için hedef veya ölçüm değildir. [Küçük terminal pilotunda](terminal_logit_pilot_results_20261110.md) proksimal N5 ve N8 terminal süreleri sırasıyla %32,12 ve %35,38 daha kısaydı. Aynı karşılaştırmalarda doğruluk −1,04 ve −1,88 puan düştü. Yerel tekrar kontrolünün 55/80 denemesi başarısızdı.

[Code/Run] [7 Kasım B2 kaydı](lion_guidance_pilot_results_20261107.md) 8 geri yayılımlı tam tekrar 18,676 sn, stil sabit 18,682 sn, geri yayılımsız proksimal 9,785 sn. Ortak kodlama hariç. [Pilotta](../lion_guidance_pilot.py) stil sabit kalsa bile türevi hesaplanıyor. [Hazırlanmış çalıştırıcının](../scripts/run_lion_paper.py) `frozen` kolu da [özgün akışta](../tta.py) η=0 veriyor. Bu kontrol stilin değişip değişmediğini sınar. Yalnız stil türevinin maliyetini ayırmak için ek bir kontrol gerekiyor.

## 4. Önceki test planı (r2 ile değişti)

**[Open] Bu bir sonraki deney önerisi.** Önceki ön kayıttaki ana mekanizma karşılaştırması korunuyor. Aşağıdaki geniş zaman aralığı, ek kontroller, karar ölçütleri ve hız seçenekleri bu incelemeden sonra önerildi. Henüz çalıştırılmadı. Önceki kilitli paketin bunları desteklediği varsayılmamalı.

### A. Aynı adım sayısında proksimal düzeltme ve PM

[Open] [Hazır eğitim paneli](evidence/lion_paper_20261226/panel.json) her kümede 80 nesne, şiddet 5, 15 tür ve temiz ayrı. İki kümede toplam 2.560 girdi ve 0/1/2 tohumlarıyla kol başına 7.680 olay. Önce Point-MAE, aynı geometrilerde DGCNN. Yeni ayar, eşik ve kaynak-model seçimi için önceki test kayıtlarına dönme. Girdilerin bir kısmını kaynak modeller eğitimde görmüş olabilir.

| Öncelik | Yörünge ve kural | Ayırdığı etki |
|---|---|---|
| 1 | Tek N5 gradyanlı SCD, γ=η=0,01 ve aynı N5 proksimal SCD, τ=0,1. İkisinde de 2/3/4/son, son ve PM’yi ayrı say. | 2×2 karşılaştırma. Adım sayısını ve gürültü düzeyini değiştirmeden PM etkisi, proksimal geçiş ve etkileşim. |
| 1 | Özgün 5/35 terminal kontrolü ayrı. 35’in 9/18/27/son okumalarını da kaydet. | Yerel referansla doğrudan doğruluk. Özel çizelge yalnız tarihsel referansın değerlendirmesinde. Tek N5 ayrıca kalır. |
| 1 | Tek N8’de gradyanlı SCD, stil adımı sıfır gradyan, stil türevi kapalı gradyan, düzeltmesiz, eşleşmelerde sabit adım ve proksimal. 2/4/6/son. | Geri yayılımın, şekil bilgisinin ve yerel çokluk paydasının katkısı. Stili sabit iki kolda aynı stile koşullandır. Sadece ikincide stil türevini hiç oluşturma. |
| 1 | Proksimal N8 PM eksi son buluttan dört farklı FPS olasılık oyu. | Önceki birincil mekanizma sorusu. Dörder başlık çalıştırması, dört ve bir decoder çağrısı. Aynı sınıflandırma sayısı eşit süre garantisi vermez. |

[Code/Open] N5 için [var olan çeyrek adımlar](../scripts/eval_chamfer_depth.py) 2/3/4. Mevcut [proksimal pilotta](../lion_guidance_pilot.py) N5 yalnız terminale açık. Önce bu ek okumaların son sonucu ve RNG’yi değiştirmediğini doğrula. N8 için gradyan oranları 0,03/0,003. Sabit kontrol katsayısı 0,1/1,2. Her adımda aynı temiz tahmin ve tutulan kenarlar üzerinde sabit ve proksimal düzeltmeleri ayrıca karşılaştır. Serbest ilerleyen kolların komşulukları sonraki adımlarda doğal olarak değişebilir. η=0 ile gerçek stil türevi kapalı kolların yerel güncellemelerini ve çıktısını tekrar sapmasına karşı sınamadan hızı yorumlama.

[Open] Her nesnenin aynı giriş hazırlığını, ilk z ve h latentlerini, standart normal ε ve RNG durumunu bütün kollarda paylaş. Farklı başlangıç zamanında aynı ε farklı gürültülü durum üretir. Ağırlık, FPS, decoder stili, kırpma p=0,95 ve PM sıcaklığı 1 aynı. İstatistik için kayıtlı skorları kullan. Zaman ölçerken her yöntem taze kodlama ile tek başına çalışır. Özellikle terminalin süresine ara okuma ekleme.

### B. Geometrinin nerede kaybedildiğini sınama

[Open] **En yüksek öncelikli yeni hipotez**, pahalı 35 güncellemeye ihtiyaç olup olmadığını sekiz denoiser çağrısıyla sınamak. [Önceki derinlik çalışmasında](chamfer_depth_tuning_results_20261030.md) başlangıç gürültüsü ve çağrı sayısı birlikte değişmişti. Şu üç yörüngeyi yalnız geliştirme girdilerinde, her girdiye aynı çizelgeyi vererek karşılaştır. Bozulma adı, dosya yolu, sınıf etiketi ve asıl nokta sayısı seçim girdisi olamaz.

| Proksimal kol | DDIM zamanları | PM'deki ilk üç temiz tahmin | Soru |
|---|---|---|---|
| Kısa N8 | 70, 60, 50, 40, 30, 20, 10, 0 | 60, 40, 20 | A aşamasında ölçülecek. Başlangıçlar eşleşirse o sonucu yeniden kullan. |
| Geniş N8 | 340, 260, 210, 170, 120, 80, 40, 0 | 260, 170, 80 | Aynı sekiz çağrıda daha geniş zaman aralığı faydalı mı? Başlangıç ve aralıklar birlikte değişiyor. |
| Yoğun N35 | 340, 330, …, 10, 0 | 260, 170, 80 | Başlangıç ve okuma zamanları geniş N8 ile aynı. Ara geçişler ve düzeltme sayısı artıyor. |

[Open] Üçünde de dördüncü okuma son düzeltme sonrası. Bu tanıda gradyan kullanılmıyor. Geniş N8 zamanları, N35’te okunan 9, 18 ve 27. adımları korumak için bu planda seçildi. Atlamalı geçişte DDIM önceki örneği **ve** düzeltme çarpanı gerçek sıradaki zamanın alfasını kullanmalı. Mevcut sabit `t−10` varsayımı geçersiz. Önce normal 10 aralığında eşlik, sıfır düzeltmede orijinal DDIM ve son alfa 1 denetlenmeli. Yalnız zaman listesini değiştirmek yeterli olmaz.

[Open] İlk tanı için iki eğitim panelinin sabit rastgele sırasındaki ilk 16’şar nesne, bütün 15 tür ve temiz, tohum 0. Geniş ve yoğun kol için işlenecek toplam örnek ve adım sayısının çarpımı 512 × (8 + 35) = 22.016. Toplu çalıştırma daha az ağ çağrısı gerektirir. Önceki A koşusuyla gerçekten eşlenmiş aynı başlangıçlar yoksa kısa N8’i de aynı blokta al. Küçük panelde başarı ilan etme. Teknik hata yoksa geniş N8’i tam geliştirme panelinde ölç. Yoğun N35 yalnız tanı için. Daha geniş çizelge diğer bozulmalarda veya temizde doğruluğu düşürüyorsa genel iyileşme ilan etme. Bu aşamada gerçek türü bilen yönlendirmeye dönme.

### C. Eklentiler için koşullar

- **Süre sınırı kaçıyorsa** [eski erken çıkış fikrini](gsd_trajectory_selection_20261011.md) önce eğitimde saklanan skorlarla sına. Basit kontrol, 2. ve 4. adımlarda aynı sınıf seçildiyse o iki olasılığın ortalamasıyla çıkmak, yoksa dörtlü PM’yi tamamlamak. Sadece geçmiş kararlar kullanılabilir. Erken çıkışta yeniden sınıflandırma ve gruplanmış işlemlerde kalan örneklerin birleştirilmesi dahil gerçek süre ölçülmeden süre kazancı bildirme.
- **Yoğun N35 toparlıyor ama geniş N8 toparlamıyorsa** daha yüksek gürültü tek başına yetmiyor olabilir. İlk ek karşılaştırma geniş N8 üzerinde [1/4/7. adımlarda gradyanlı, kalanlarda proksimal](lion_guidance_pilot_results_20261107.md) güncelleme ve aynı üç adım dışında düzeltmesiz kontrol. Ancak gradyanlı kolun geliştirmede bir faydası varsa çalıştır. Bu kontrol ek geri yayılımın bedeliyle değerlendirilir.
- **İki kümede de kazanım eksik ve süre payı varsa** H’yi tek ekleme olarak sınamak mümkün. Aynı iki ara okumada bozuk girdinin sabit sınıflandırıcı olasılığıyla ortak marjinal entropi, aynı kolda H=0 kontrolü. Yeni N8 akışında gradyanın nereye aktığı ve katsayının nasıl ölçeklendiği kaydedilmeden 10/30 sonucunu aktarma. GSD, ağırlıklı SCD ve H’yi birlikte açma.
- **Doğrulama** için seçilen tek ayarı bağımsız eğitim nesnelerine kilitle. Özellikle DGCNN ve CurveNet’teki eski olumlu sinyali ve PointNeXt’teki ters Background davranışını aynı ayarla sınamak için CurveNet ve PointNeXt’i de ekle. Ana çift Point-MAE ve DGCNN kalır. Son testte önceki maruziyeti bildir, başlık değiştirme veya ikinci kez ayar seçme.

### Geçiş ölçütleri

[Inference/Open] “Bariz” için önerilen pratik eşik, [önceki +1–2 puan hedefi](gsd_accuracy_branch_audit_20261007.md) ve [eski hız ölçütünden](lion_guidance_speed_20261107.md) alındı. Kullanıcı tarafından bu çalışma için belirlenmiş yeni bir eşik yok. Geliştirmeden sonra yalnız **bir** aday ve ana hedef seçilsin. Doğrulamadan sonra hedef değiştirilmesin.

- **Doğruluk hedefi.** Her iki kümede ve iki ana başlıkta 5/35 terminale karşı en az +1,00 yüzde puan ve eşli %95 nesne aralığının alt ucu 0’ın üstünde. Tek N5’e karşı sonuç ayrıca verilir. Her başlık için temiz ve bozuk ayrı. Temiz kaybı veya büyük tür kaybını ortalamaya gizleme.
- **Hız hedefi.** Point-MAE’de her iki kümede aynı donanımda ilan edilen çalışma biçiminde en az %15 daha kısa süre ve doğruluk farkının alt ucu −0,30 puanın üzerinde. Birincil B1, B16 ayrı. İkisinde de eşik geçilmedikçe ikisini kapsayan sav kurma. Karşılaştırılan kontrolü açıkça adlandır. Yalnız gradyanlı N8’e üstünlük, 3DD-TTA’yı geçme hedefini karşılamaz.
- **Güvenilirlik.** Başlık ve küme başına 15 tür makro ortalaması, düzeltilen/bozulan kararlar, üç tohum ve örnek standart sapması. Aynı kimliğin bütün tür ve tohumları birlikte 10.000 kez örneklenir. Koşullu aralıklar, bağımsız yeniden eğitim belirsizliği içermez. B1’de medyan ve p95, B16’da ms/girdi ve verim, ayrı tepe bellek ve model çağrıları. Isınmadan sonra dönen sırayla en az üç zaman tekrarı. Tekrarlanabilirlik başarısızlıkları ve eksik hücreler görünür kalır.
- **Kaynak sınırı.** Bu metin bilimsel test planıdır. [Önceki kaynak ve tahsis sınırları](lion_paper_protocol_20261226.md) eski kapsam içindi. Yeni kollar için süre, CU, durma ve kurtarma kaydı gerçek donanım ve son kodla çalıştırmadan önce yenilenmeli. Bu inceleme yalnız yerel CPU sayımıdır. GPU, Drive ve XYZ çalışmasında değişiklik yok.
