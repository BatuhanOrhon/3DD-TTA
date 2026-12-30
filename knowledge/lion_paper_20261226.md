**[User report/Run/Open, 30 Aralık 2026] [LION N8 tam testinin durdurulması](lion_n8_20261230.md)** · ShapeNet-C ilk dört türde P8 PM %62,00, varsayılan katsayılı yerel 3DD-TTA N8 son %59,11. Dört türün sonuçları 15 türe genellenemez. Upsampling kısmi. Yeni tam işler gönderilmedi. İkinci işin iptali doğrulandı. Upsampling'de 2.816 kısmi karar korundu. Eğitimden ayrılmış panelleri testten ayrı tut.

# LION ile 3B test zamanı adaptasyonu

**[Run/Inference] 28 Aralık 2026 · [Üç tohum, aynı beş yörünge ve süreler](lion_validation_20261228.md)** · Ayrılmış 128'er nesnede yerel N5 son karara göre +2,38 / +3,04 / +2,95 puan. Önceki 64'lük pilotu tarihsel olarak koru. G8 PM'ye göre B1 süre azalması %48,6–48,9. Scan'de doğruluğun 0,30 puan içinde kaldığı gösterilemedi. P8 PM, U8 PM ve P8 son-bulut FPS4'ü üç kümede de geçti. F8 PM ile farklar belirsiz. Temiz kaynağa göre ModelNet −2,60 ve ShapeNet −3,65 puan. Ortak doğruluk savı yerel N5 karşılaştırmasına ait. Öncelik, daha büyük bir Scan örnekleminde G8 farkını sınamak.

**[Run/Inference] 28 Aralık 2026 · [Uyarlamasız kaynak ve eşli deney kararı](lion_source_20261228.md)** · ShapeNet-C %56,55, ScanObjectNN-C %34,08. Eski pilotun ShapeNet ile farkının 19,50 puanı sınıf paylarından. Scan'de 2.048 − 1.024 Gaussian 5 farkı −1,32 [−2,58, −0,06]. Yayınla kaynak eşliği açık. 128'er yeni satır ve sabit yerel referanslar kullanılacak. Kaynak GPU işi kapandı.

**[User report/Run/Plan] 28 Aralık 2026 · [Oturum devri ve deney sırası](plans/lion_handoff_20261228.md)** · Üç Kaggle çalışmasının 23 sonuç dosyası, dört model dosyası ve üç pilot paketi doğrulandı. [Önceki pilotlar](lion_pilot3_20261227.md) ile ShapeNet-C'de bilinen iki kontrol satırından toplam 130 farklı kimlik sonraki LION doğrulamasından ayrılacak. Tam uyarlamasız kaynak ölçümü 10.261 satırın tümünü kapsayacak. Yeni çıkarım yapılmadı.

**[Code/Run/Open] 28 Aralık 2026 · [Fork öncesi veri akışı, toplu sonuçlar ve açık kontroller](lion_fork_audit_20261228.md)** · Aynı dizilerde eski ve yeni koordinat işlemleri iki CPU çalıştırmasında eşleşti. Scan'in kaynak açığı 27,42 puan. ShapeNet'te 10.261 nesne için geometri denetlendi, LION doğruluğu hâlâ 64 nesnelik pilotla sınırlı. Önce uyarlamasız sınıflandırıcı ve veri üretimini karşılaştır.

**[Run/Inference] 27 Aralık 2026 · [Adaptive Early PM, eşlenmiş kontroller ve ICHORA](lion_adaptive_pm_20261227.md)** · Üç kümede 32 nesneli T4 pilotu tamamlandı. Sabit altı adıma göre ortalama süre %42–49 azaldı, ShapeNet'te net beş doğru kayıp var. Doğruluk hedefi geçilmedi. [Genişletilmiş özgünlük taraması](lion_gradient_free_prior_20261227.md) Quach vd. Denklem 3 ve açık uygulamayı ayırıyor. Makalenin ana bulgusu için doğrudan geri yayılım profilini kullan.

**[Run/Inference] 27 Aralık 2026 · [Üç kümede pilot tamamlandı](lion_pilot3_20261227.md)** · N5 son kararına göre +0,83 / +3,85 / +1,77 puan. Üç kümenin ortalaması +2,15, önceden seçilen ayrı başarı ölçütünü yalnız Scan geçti. G8 PM'ye kıyasla geri yayılım sayısı 8 → 0, uçtan uca süre yaklaşık %48,5 azaldı. Stil sabitken de kazanç korunuyor. İlk doğrudan profil, erken çıkış, sabit katsayı ve yayın kararı eklendi.

**[User report/Run/Inference] 27 Aralık 2026 · [Geri yayılımsız SCD](lion_backprop_20261227.md)** · Aynı N8, T4 ve B1'de Point-MAE süresi tek son kararda %57,66 ve %57,27, eşit PM ile %49,32 ve %49,11 azaldı. Son kararın doğruluk aralıkları geniş. Proksimal paydanın marjinal etkisi ayrı bir soru.

**[Run/Inference] 27 Aralık 2026 · [Önceki yöntemlerin denetimi ve ICHORA](lion_legacy_20261227.md)** · Sabit adım ve proksimal düzeltme yakın. Eski entropi yöntemleri PM'ye genel üstünlük sağlamadı. 2/4/6 okumaları Point-MAE için keşif adayı. Birincil yöntem ve deney kaydı korunuyor.

**[Run/Inference] 27 Aralık 2026 · [Geliştirme sonuçları ve makale kararı](lion_kaggle_results_20261227.md)** · İki kümede eşit N8 ve dört okumada proksimal yolun Point-MAE B1 süresi yaklaşık %49 azaldı. Yalnız stili sabitlemek bu kazancı açıklamıyor. Proksimal adımın sabit adıma göre ayrı doğruluk üstünlüğü belirsiz. N5 ortak doğruluk eşiği geçilmedi. Aşağıdaki çalışmalar arşiv, literatür ve deney öncesi öngörülerdir.

**[User report/Run/Open] 26 Aralık LION kararı** · [15 türde sabit adım, N35 etkisi ve iki bütçede testler](lion_uniform_20261226.md). 5/35 arşivi tarihsel. İki kümede N5’e karşı N8 + PM ve eşit N’deki kıyaslar ayrı. [r2 ön kaydı](lion_paper_protocol_20261226.md) güncel kontrol listesidir.

**[Run/Open] 26 Aralık arşiv incelemesi** · [İki kümede ortak kazanç, eski adayların elemesi ve test planı](lion_next_tests_20261226.md). Geçmiş 5/35’in doğru bildiği kayıplar aynı nesnelerde incelendi. [Ek tablo](evidence/lion_paper_20261226/coverage.csv) 28 ve 31 Ekim alt panellerini ve tam testi ayırıyor. Önceki GPU hazırlığı aynen duruyor.

26 Aralık 2026 · [Protokol ve kaynak sınırları](lion_paper_protocol_20261226.md) · [Yeniden üretim ve tüm tablolar](evidence/lion_paper_20261226/README.md)

**[Inference] Proksimal N8 + PM, tek çizelge kullanan hızlı LION adayı.** Aynı N8 ve dört okumada gradyanlı yöntemin süresini ModelNet40-C ve Point-MAE için B128'de %27,67 azalttı. Doğruluk farkı −0,014 puan. **Yayımlanmış 3DD-TTA'yı iki veri kümesinde geçtiğimizi gösteremedik.** Aynı B128 deneyinde 3DD-TTA'nın yerel 5/35 kontrolü hem 0,132 puan daha yüksek hem de %2,6 kadar daha kısa sürdü. ScanObjectNN-C'de aynı hız kontrolü eksik.

[Run] En tutarlı tek bileşen etkisi, her yöntemin **kendi son kararına** karşı aynı yörüngenin dört olasılık okumasını birleştirmek. İki veri kümesi ve dört modelde proksimal N8'e +0,45 ile +1,59 puan ekledi. Yedi aralık sıfırın üstünde. Buna karşılık aynı sınıflandırıcı bütçesiyle son buluttan dört örnekleme yapılan küçük deney iki modelde ters yönlü. Geçmiş spektral deneyler de PM kazanımını tek başına spektral yönlendirmeye bağlamayı desteklemiyor.

[Open] Ayrı bir makale için en iyi araştırma sorusu, **yerel gizil noktalardaki eşleşme çokluğunun geri yayılımsız düzeltmeyi ne zaman kararlı tuttuğu ve ara kararların son adımdaki kaybı ne ölçüde telafi ettiği**. İki veri kümesinde sabit adım ve eşit oylama kontrolleri tamamlanana kadar bağımsız yöntem üstünlüğü iddiasını bekletiyorum.

## İddia ve çürütücü kontrol

Aşağıdaki tabloda PM, Probability Mean yani sınıf olasılıklarının ortalaması. LM, logitlerin ortalaması. Tek yörünge okumasının öncülleri [Gao vd., DDA §3.3](https://arxiv.org/html/2207.03442), [Shim vd., CloudFixer Voting](https://arxiv.org/html/2407.16193v1), [Rosnati vd., TEDM §4, Denklem 9](https://proceedings.mlr.press/v225/rosnati23a/rosnati23a.pdf#page=5), [Li vd., Ek B.4 ve D](https://arxiv.org/html/2502.05743v3) ve [Wang vd., §4.1, Denklem 4](https://arxiv.org/html/2508.09138v3) ile birlikte değerlendirilir.

| Sav ve en yakın kaynak [Paper] | LION uygulamasında değişen işlem [Code] | Gözlem [Run] | İddiayı sınırlayan kontrol [Inference/Open] |
|---|---|---|---|
| Seçici sadakat. [3DD-TTA §3.3, Denklem 11–12 ve Algoritma 1](https://arxiv.org/html/2411.14495v1), [LION](https://research.nvidia.com/labs/toronto-ai/LION/) | Çift yönlü kırpma korunur. Temiz tahminde üç yerel koordinat doğrudan düzeltilir. Kodun yön toplamları normalize edilmez. | Stil sabitlenince eski A pilotunda PM 22/32 kaldı. Aynı pilotta tam ve proksimal de 22/32. | Düzeltmesiz ve stil dondurulmuş gradyan eşli kontrolde aynı sonucu verirse yönlendirmenin bağımsız yararı açık kalır. Küçük pilotun tekrarı 16 bloktan ikisinde toleransı aştı. |
| Sabit eşleşmelerde proksimal adım. [Guess & Guide §3 ve Ek B.2](https://arxiv.org/html/2603.07860v1), [DiffPIR §3.2](https://arxiv.org/pdf/2305.08995#page=4), [Parikh ve Boyd §6.1.1](https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf#page=55) | Temiz tahmine yakınlık ve tutulan kenarların karesel artıklarını birlikte en aza indir. Kapalı çözümde her noktanın paydası kendi çokluğuna bağlı. | N8'in ilk adımındaki 12 kayıt için aynı maskelerde ortalama amaç 4,081'den sabit adımla 3,551'e, proksimal adımla 3,529'a düştü. | Amaç farkı cebirsel olarak beklenir. Sabit adım serbest yörüngede aynı doğruluğu verirse çokluk için performans savı zayıflar. |
| 3B veri tutarlılığı ve süre. [Bouzeid vd. §2.2–2.3](https://www.tesa.prd.fr/documents/26/article_ssp.pdf#page=2) açık Chamfer gradyanı, [PointDPS ek S1–S2](https://arxiv.org/html/2612.24048v1) ADMM-TV ve Newton-CG tabanlı karşılaştırmalar, [CloudFixer §4.2](https://arxiv.org/html/2407.16193v1) dönüş ve öteleme | DDIM'in tahmin ettiği gürültüyü sabit tut. Yerel düzeltmeyi sonraki duruma taşı. Denoiser geri yayılımı ve stil adımı birlikte kalkar. | B128'de 148,30 → 107,26 ms/girdi, tepe ayrılmış tensör belleği 59.351 → 44.761 MiB. | Sabit ve proksimal aynı hızdaysa süre kazancı paydaya yazılamaz. N5 terminal 80,38 ms/girdi. Tekil gecikme ayrı. |
| PM. DDA ham ve uyarlanmış girdiyi birleştirir. CloudFixer K stokastik dönüşümde olasılıkları, TEDM farklı zamanlardaki segmentasyon haritalarını, Li beş doğrusal başlığın logitlerini birleştirir. Wang bir ters zincirin ara dil yanıtlarını oylar. | Tek LION ters zincirinin 2/4/6 temiz tahminlerini ve son güncellenmiş durumu aynı donuk sınıflandırıcıyla oku. Ağırlıklar eşit, sıcaklık 1. | Proksimal N8 ile sekiz karşılaştırmada da pozitif nokta tahmini. Gradyanlı N8 ve GSD yörüngelerinde de artış var. | Tek ara okuma, LM ve dört son FPS oyu. Scan Point-MAE'de ilk ara okuma PM'yi geçiyor. Eşit oy kontrolü iki mimaride ortak kazanım göstermedi. |
| Spektral terim. [Wei vd., GSDTTA §3](https://arxiv.org/html/2507.18225v1) düşük frekans katsayılarını değiştirip ters GFT ve öz-eğitim kullanır. | Yerel GSD esinli deneyler LION üzerinde SCD'ye bozuk referansla ortak bazda spektral sadakat ekler. Sınıflandırıcı donuk. | 70 ve 140 nesnelik ayrı panellerde +spektral eksi yalnız SCD, sırasıyla −0,171 ve −0,052 puan. | Sabit önbellekte ve aynı PM'de tekrarlanabilir ek değer yok. Yazarların GSDTTA sonucuna ilişkin hüküm çıkmaz. |
| 3DD-TTA'ya göre tüm yöntem | N5 terminalden N8 + proksimal düzeltme + dört okumaya geçiş. Özel Background yönlendirmesi ana çizelgede yok. | Tek N5'e karşı 8/8 artış. Ayrı 5/35 karşılaştırmasında altı tam B32 eşleştirmenin dördü pozitif. | Özel çizelgeyi ve sabit çizelgeyi ayır. Aynı donanımda iki veri kümesinde doğruluk ve süreyi birlikte doğrula. |

[Paper/Inference] SCD'nin kaynağı 3DD-TTA. Temiz tahmindeki veri sadakatinin tarihsel esin kaynağı [7 Kasım tasarım kaydında](guidance_lion_candidates_20261107.md) Guess & Guide. Genel proksimal cebir, sabit komşuluklar, difüzyonda veri tutarlılığı ve olasılık ortalaması yerleşik fikirler. PointDPS'nin Aralık sürümü Kasım uygulamasından sonra yayımlandı. İlgili çalışma olarak anılır. [Köken incelemesi](proximal_scd_origin_20261223.md) ve [okuma öncülleri](gsd_trajectory_attribution_20261025.md) evrensel öncelik kanıtı sağlamaz.

## Düzeltme hangi problemi çözüyor?

[Code] [Kodlayıcı ve önceki çalışma](papers/lion.md) bir şekil latenti \(z_0\) ve \(B\times2048\times4\) düzeninde yerel latent \(h_0\) verir. Her yerel noktanın üç koordinatı vardır. Dördüncü kanal bir özelliktir. Gizil koordinatlar ham giriş noktalarıyla özdeş kabul edilemez. Dondurulmuş önsel ve decoder kullanılır. N8, 100 adımlık DDIM çizelgesinin son sekiz zamanını 70, 60, …, 0 kullanır.

[Code] [Gradyanlı yol](../tta.py) temiz tahmin ile ilk kodlama arasında iki yönde karesel en yakın komşu uzaklığı bulur. Her yönde en küçük \(\lfloor0{,}95\cdot2048\rfloor=1945\) kalır. Makalede oran 0,96 ve Denklem 11'de yön başına küme boyutu paydası var. Yerel uygulama eşit ağırlıklı toplam kullanır. Başlangıç N5 yerel ve stil hızları 0,01 ve 0,01. Ayarlanmış N8'de 0,03 ve 0,003. Kayıp ilk üç kanalı okusa da denoiser üzerinden türev gürültülü yerel durumun dördüncü kanalına da ulaşabilir. Güncellenen stil sonraki önseli koşullar. Bu 3DD yolunda decoder yine özgün \(z_0\)'ı alır. Stili donduran kontrolde stil adımı sıfırdır, geri yayılım devam eder.

[Code] [Proksimal yol](../lion_guidance_pilot.py) her adımda temiz koordinat \(q_i\) için tutulan ileri kenarı ve bu noktaya gelen tüm tutulan ters kenarları bir çoklu kümede \(E_i\) toplar. İki yönde de bulunan çift iki kez sayılır. \(m_i=|E_i|\), \(s_i=\sum_{j\in E_i}r_j\), \(r_j=h_{0,j,1:3}\) ve \(\tau=0{,}1\). Aynı indeks ve maskeler altında

\[
 Q_i(u)=\tfrac12\|u-q_i\|^2+\tfrac{\tau}{2}\sum_{j\in E_i}\|u-r_j\|^2,\qquad
 u_i^*=\frac{q_i+\tau s_i}{1+\tau m_i}.
\]

[Code/Inference] Hessian \((1+\tau m_i)I\) pozitif tanımlı. \(m_i=0\) olduğunda nokta değişmez. DDIM'in hesapladığı önceki duruma \(\sqrt{\bar\alpha_{\rm prev}}\,(u^*-q,0)\) eklenir, son adımda bu çarpan 1. O adımın gürültü tahmini, özellik kanalı ve stil sabittir. Sonraki önsel dördüncü kanalı tekrar değiştirebilir. Komşular ve kırpma her adımda yeniden hesaplandığı için çözümün tamlığı bu sabit eşleşmeli alt problemle sınırlıdır.

[Code] Sabit kontrol \(v_i=q_i+\frac{\tau}{1+2\tau}(s_i-m_iq_i)\) ile çokluk iki olduğunda aynı adım atılır. \(Q_i(v_i)-Q_i(u_i^*)=(1+\tau m_i)\|v_i-u_i^*\|^2/2\). Ayrıca

\[
 v_i-u_i^*=\frac{\tau(2-m_i)}{1+2\tau}(q_i-u_i^*).
\]

[Inference] **Bu sabit adımda çokluk 14 sınırdır.** Sıfır olmayan artıkta 14'te başlangıç amaç değeri korunur, 14'ün üzerinde o noktanın amaç değeri artar. Buradan toplam amacın ya da sınıflandırma hatasının zorunlu olarak arttığı sonucu çıkmaz. Bu eşik analizin sonucudur ve çıkarım kuralına girmedi.

[Run] [Arşivdeki 16 durum](evidence/lion_paper_20261226/fixed.csv) dört eski kalibrasyon nesnesinin ilk düğümleri. Her satırda 3.890 tutulan kenar var. Arşivin özgün CUDA maskeleri, komşuları ve aynı temiz tahmin kullanıldı. Amaç boşluğu özdeşliği CPU float64 ile tümünde doğrulandı. Sabit ve proksimal sütunlar iki alternatif.

| Kapsam | Durum | En büyük m | Başlangıç Q | Sabit Q | Proksimal Q | Tam güncellemeyle yön kosinüsü, sabit / proksimal |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian, Density, Occlusion N8, t70 | 12 | 14 | 4,081 | 3,551 | 3,529 | 0,998 / 0,986 |
| Yalnız tarihsel Background N35, t340 | 4 | 65 | 22,071 | 35,878 | 15,788 | 0,910 / 0,849 |

[Inference] N8 örneklerinde iki güncelleme yakın. Çokluğu 14'ü aşan nokta sayısı N8'de 0/24.576, N35'te 104/8.192. Dört N35 örneğinin her birinde sabit adımın toplam amacı başlangıcı aştı. Burada hem tür hem başlangıç zamanı değişiyor. Üstelik ortalama yön benzerliği sabit adım lehine. Bu bulgu çokluğun sayısal etkisini gösteriyor. Aynı veride daha önce τ kalibre edildi. Doğruluk, serbest sekiz adım veya genelleme kanıtı olarak kullanmıyorum.

## PM katkısı ve tek çizelge

[Code] Eski N8 dört logit dizisi \(\ell_2,\ell_4,\ell_6,\ell_T\) üretir. İlk üçü ilgili adımdaki SCD düzeltmesinden önceki temiz tahminler. \(T\), sekizinci adımın düzeltmesi uygulanmış son yerel durum. PM kararı \(\arg\max_c\frac14\sum_j\mathrm{softmax}(\ell_j)_c\). LM önce dört logiti ortalar. Tek kararlarla karşılaştırmalar aynı kayıt içindedir. Bağımsız N5 ya da başka yönlendirmeyle karşılaştırmalar yalnız nesne bazında eşlidir.

[Run] [14 Kasımın 240 ZIP'i](fulltest_n5_proximal_n8_results_20261114.md) aynı iki küme, dört donuk başlık, 15 tür, şiddet 5, tohum 0, B32. Hücreler yüzde. Son sütunlar puan. D/B, PM'nin **aynı yörüngenin terminaline göre** düzelttiği/bozduğu karar sayısı. ModelNet40-C için satır başına 37.020 olay ve 2.468 nesne, ScanObjectNN-C için 8.715 olay ve 581 nesne. Başlıklar ayrı raporlanır.

| Küme ve model | N5 | 2 | 4 | 6 | Son | PM | LM | PM − son [%95] | D/B | PM − N5 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| ModelNet Point-MAE | 61,52 | 62,97 | 63,39 | 63,24 | 62,33 | 63,68 | 63,61 | +1,35 [1,12, 1,58] | 1049/550 | +2,15 |
| ModelNet DGCNN | 63,24 | 61,73 | 62,89 | 63,08 | 63,05 | 63,94 | 63,95 | +0,89 [0,63, 1,14] | 1197/867 | +0,70 |
| ModelNet CurveNet | 64,50 | 63,52 | 64,36 | 64,55 | 64,74 | 65,68 | 65,71 | +0,93 [0,66, 1,21] | 1190/844 | +1,18 |
| ModelNet PointNeXt | 68,47 | 67,44 | 68,96 | 69,44 | 69,04 | 70,63 | 70,49 | +1,59 [1,31, 1,86] | 1408/821 | +2,16 |
| Scan Point-MAE | 35,71 | 38,52 | 38,16 | 37,51 | 36,66 | 37,92 | 37,97 | +1,26 [0,80, 1,76] | 207/97 | +2,21 |
| Scan DGCNN | 36,05 | 37,61 | 37,92 | 37,49 | 36,91 | 38,35 | 38,42 | +1,43 [0,84, 2,04] | 356/231 | +2,29 |
| Scan CurveNet | 54,26 | 55,25 | 55,78 | 55,26 | 55,19 | 56,29 | 56,27 | +1,10 [0,60, 1,61] | 279/183 | +2,03 |
| Scan PointNeXt | 48,57 | 48,04 | 49,86 | 49,26 | 49,64 | 50,09 | 50,11 | +0,45 [−0,06, 0,95] | 245/206 | +1,51 |

[Run/Inference] [Tam eşli tablo](evidence/lion_paper_20261226/paired.csv) tüm tek okumaları, PM, LM ve N5 farklarını içeriyor. N5'ten N8 terminale geçiş ModelNet DGCNN'de −0,194 puan. PM eklenince net +0,697 puan. Yöntem paketinin kazancını tek başına yeni düzeltmeye yazamayız. LM − PM aralığı başlıklar arasında −0,135 ile +0,069 puan. Scan Point-MAE'de PM − ilk okuma −0,597 [−1,170, −0,034]. Testte görülen bu sonuçla bir okuma seçmedik.

### Aynı nesnelerin Aralık kayıtları

[Run] [ModelNet40-C](lion_surface_pm_20261202.md) ve [ScanObjectNN-C](lion_scan_surface_pm_20261202.md), B64, Point-MAE, tohum 0. Eski N8'in PM kararı için saklanan GPU sonucu ile CPU float64 yeniden hesabında iki kümede de sıfır sınıf farkı var.

| 2 Aralık kolu | Son % | PM % | PM − son [%95], puan | D/B |
|---|---:|---:|---|---:|
| ModelNet eski | 62,31 | 63,71 | +1,397 [1,161, 1,629] | 1059/542 |
| Scan eski | 36,35 | 37,61 | +1,262 [0,792, 1,744] | 204/94 |
| ModelNet yeni | 63,73 | 64,44 | +0,705 [0,532, 0,881] | 683/422 |
| Scan yeni | 36,24 | 36,41 | +0,172 [−0,057, 0,402] | 62/47 |

[Code] [Yeni kolun kodu](../lion_surface_pm.py) 20/10/0 seviyelerinde temiz tahmini okur. 0'da ek SCD uygulanmadan döngü biter. Çizelge, poz işlemi, okuma sayısı ve son durum tanımı birlikte değişir. Bu satırlar yalnız kendi yörüngesinde yorumlanır. Scan eski kolda PM − ilk okuma yine negatif, −0,757 [−1,331, −0,195] puan. Kasım ve Aralık test nesneleri aynı olduğundan bağımsız tekrar sayılmaz.

[Run] [17 Aralık Scan P3](submit_controls_20261217.md) içindeki 64 nesnelik ayrı B1 protokolünün koşulsuz eski LION kolu ayrıca sayıldı. 15 bozulma ve üç sabit tohumda 1.115/2.880 → 1.150/2.880. D/B 76/41. PM − son +1,215 [0,208, 2,292] puan. Tohumlar sırasıyla +1,771, +0,208 ve +1,667 puan, örnek standart sapması 0,874. Temiz ayrı, 110/192 → 109/192, −0,521 [−3,125, 1,563] puan. Yalnız anlaşmazlıkta çalışan koşullu G kayıtları yok.

## 3DD-TTA ile hangi karşılaştırma geçerli?

[Paper] [3DD-TTA Tablo 2 ve 3](https://arxiv.org/html/2411.14495v1) Point-MAE ile ModelNet40-C %65,7 ve ScanObjectNN-C %64,3 bildiriyor. [Depo README'si](../README.md) ModelNet için %66,1 yazıyor, görünen hücrelerin ortalaması %65,44. [Yeniden üretim notu](papers/3dd_tta.md) şiddet, kırpma, sürüm ve veri kökenini ayırır. Buradaki Scan BFTT3D main_split, 581 nesne ve kaynak checkpoint'iyle yayımlanmış protokolün birebir eşleşmesi gösterilmedi. Bu sayılardan yerel eşli fark üretmiyoruz.

[Run] **Tarihsel 5/35** normalde beş, yalnız Background'da 35 ters adımdır. Bozulma kimliği gerektirir. Aşağıda bu yöntemle gerçek kayıtların kesişimi kullanılıyor. Son sütunda Background dışındaki 14 tür ve Background farkları ayrı. Bu ayrım tanı amaçlı. Ana sonuç 15 türdür. [Ham sayılara dayalı eşli tablo](evidence/lion_paper_20261226/history.csv) ve [Point-MAE B128](evidence/lion_paper_20261226/paired.csv).

| Tam test, tohum 0 | Yerel 5/35 % | GSD + PM % | Sabit proksimal N8 + PM % | Proksimal − 5/35 [%95], puan | D/B | Diğer 14 / Background, puan |
|---|---:|---:|---:|---|---:|---:|
| ModelNet Point-MAE B128 | 63,85 | 65,16 | 63,72 | −0,13 [−0,45, 0,19] | 1642/1691 | +2,04 / −30,51 |
| ModelNet DGCNN | 65,59 | 64,55 | 63,94 | −1,65 [−2,03, −1,26] | 2216/2825 | +1,07 / −39,67 |
| ModelNet CurveNet | 67,07 | 66,08 | 65,68 | −1,39 [−1,80, −0,98] | 2206/2722 | +1,35 / −39,83 |
| ModelNet PointNeXt | 68,29 | 67,22 | 70,63 | +2,33 [1,92, 2,75] | 2650/1786 | +1,86 / +9,04 |
| Scan Point-MAE B32 | — | 35,69 | 37,92 | — | — | — |
| Scan DGCNN | 36,44 | 37,33 | 38,35 | +1,90 [1,06, 2,78] | 663/497 | +2,27 / −3,27 |
| Scan CurveNet | 55,24 | 56,48 | 56,29 | +1,06 [0,32, 1,80] | 520/428 | +2,57 / −20,14 |
| Scan PointNeXt | 49,68 | 46,82 | 50,09 | +0,40 [−0,37, 1,17] | 539/504 | +0,90 / −6,54 |

[Code/Run] GSD değerleri önceki B70, normal 10, Background 30, 3/5/8/son ve 8/15/23/son okumalarıdır. Diğer sütunlar ilk satır dışında B32. İlk satırdaki fark yalnız 8 Kasım B128 gruplarından hesaplandı. Ekim–Kasım B32 karşılaştırmaları aynı nesne, etiket, ağırlık ve veri dosyalarında farklı çalıştırmalardır. Paylaşılan gürültü veya latent garantisi yok. [Eylül B32 Point-MAE](evidence/lion_paper_20261226/september.csv) 5/35 eval/raw 0/1/2 tohumları %63,706, %63,809, %63,901, ortalama %63,805 ±0,097. Sadece toplam ve tür sayıları var. Bu yüzden Eylül kayıtlarından eşli aralık çıkarılamaz.

[Run] İki kümede de Point-MAE için eşli 5/35 kontrolü bulunan **28 Ekim alt panelinde** 140 nesne, tek ortak tohum 0 ve 2.100 olay/küme. Aynı kimliklerde Kasım proksimal PM eksi 5/35, ModelNet'te −0,571 [−1,857, 0,762] puan ve D/B 97/109. Scan'de +1,190 [−0,095, 2,571] puan ve D/B 92/67. Eski üç tohumun tek Kasım tohumuyla çoğaltılması önlendi. 31 Ekimdeki diğer 140 nesnelik panelde kıyas **ayarlanmış gradyanlı 8/35 PM** ile. Ayrı panellerin ayrıntıları CSV'de `Oct28-140` ve `Oct31-140`.

[Inference] Tam B32 testinde PointNeXt iki veri kümesinde de pozitif nokta tahmini veren tek tam eşleştirmeli mimari. Scan'deki aralığı sıfırı içeriyor. ModelNet DGCNN ve CurveNet'te Background yenilgisi diğer 14 türdeki artışın tamamını götürüyor. Bu gözlem veri kümesine, mimariye veya türe göre sonradan kural seçmek için kullanılmadı.

## Hızın ve doğruluğun ayrılması

[Run] [8 Kasım arşivi](lion_guidance_uniform_horizon_results_20261108.md), ModelNet40-C, Point-MAE, tohum 0, tek ölçüm geçişi. B128'in son bloğu 36. Farklı A100 80 GB oturumlarından ayrık ölçüm grupları. [Süre ve tepe bellek dökümü](evidence/lion_paper_20261226/timing.csv). Bellek PyTorch tepe tahsisidir. B1 sütunu 7 Kasımda dört nesne × iki tür × üç operasyonel tekrar, 24 ölçüm/koldur. Tam test gecikmesi diye yorumlanamaz.

| Yöntem | B128 doğruluk % | B128 ms/girdi | B128 MiB | B1 ms | B1 MiB | Önsel / geri yayılım / decoder / başlık |
|---|---:|---:|---:|---:|---:|---|
| N5 terminal | 61,445 | 80,381 | 56.736 | 525,24 | 2.900 | 5 / 5 / 1 / 1 |
| Gradyanlı N8 + PM | 63,736 | 148,297 | 59.351 | 932,89 | 2.900 | 8 / 8 / 4 / 4 |
| Proksimal N8 + PM | 63,722 | 107,259 | 44.761 | 547,91 | 903 | 8 / 0 / 4 / 4 |

[Code] Her işlemde tek kodlama. Çağrı sayıları yöntem yolu ve araçlı küçük denetimle belirlenir. Zaman koşularında kanca yükü yok. Saklanan tek ara okuma veya LM için ayrı süre yok. B1'de proksimal PM gradyanlı N8 PM'den %41,3 daha kısa, N5'ten %4,3 daha uzun. B128'de N5'e göre +2,277 [1,972, 2,580] puan, süre %33,44 daha uzun. Tekil süre ile toplu girdi başına süre aynı ölçü değildir.

| B128, N8 içinde eşli fark | Puan | %95 nesne aralığı | D/B |
|---|---:|---|---:|
| Gradyan PM − kendi sonu | +1,164 | [0,937, 1,388] | 1025/594 |
| Proksimal PM − kendi sonu | +1,478 | [1,253, 1,702] | 1049/502 |
| Proksimal − gradyan, yalnız son | −0,327 | [−0,570, −0,084] | 941/1062 |
| Proksimal − gradyan, PM | −0,014 | [−0,181, 0,154] | 518/523 |
| PM kazanımlarının farkı, proksimal eksi gradyan | +0,313 | [0,046, 0,578] | İki farkın farkı |

[Run/Inference] Proksimal kolda son kararın kaybı çoklu okumada küçülüyor. [Başlangıç denetiminde](evidence/lion_paper_20261226/audit.json) 300 karşılaştırmanın 300'ünde gürültü SHA-256 aynı, \(z_0\) ve \(h_0\) özetleri her biri için 0/300 aynı. [Hız betiği](../scripts/run_lion_guidance_speed.py) taze kodlamalar yapıyor. Özet farklılığı sayısal farkın büyüklüğünü vermez. Etkileşim keşif amaçlı. Stil adımı, geri yayılım ve düzeltme birlikte değişti. Önceki −0,3 puan tanı sınırının geçilmesi bağımsız eşdeğerlik kanıtı sağlamaz.

[Run] [Özel Background içeren B128 ekinde](lion_guidance_all15_results_20261108.md) normal 8/Background 35 proksimal PM %65,729 ve 119,689 ms, gradyanlı PM %66,016 ve 169,922 ms, orijinal 5/35 %63,855 ve 104,452 ms. Proksimal PM'nin 5/35'e karşı +1,875 [1,567, 2,188] puan farkı %14,59 daha fazla süreye karşılık geliyor. Gradyanlı 8/35 PM'ye karşı %29,56 daha kısa süre ve −0,286 [−0,475, −0,097] puan. Önceki −0,3 sınırı burada geçilmedi. 14 türün ham sonuçları sabit çizelgeyle ortaktır. Bu iki tabloyu bağımsız destek saymıyoruz.

[Run] [10 Kasım terminal deneyi](terminal_logit_pilot_results_20261110.md) B32, 32 nesne × 15 tür, tohum 0, ilk operasyonel tekrar. N5 terminal %68,54 → %67,50, −1,04 [−3,54, 1,25] puan ve %32,12 daha kısa süre. N8 terminal %69,58 → %67,71, −1,88 [−4,38, 0,83] puan ve %35,38 daha kısa süre. Proksimal PM %71,67. Aynı PM izinin sonuna göre +3,96 [2,08, 6,04] puan, 23/4. Ayrı P8 çalıştırmasına göre 81,92 → 116,35 ms, %42,03 ek süre. LM %71,88. Üç tekrar aynı tohumda. [Yerel tekrar eşiğini](evidence/terminal_logit_pilot_20261110/pilot_acceptance.json) 80 denemenin 25'i geçti, 55'i geçmedi. Eski plandaki çalıştırılmadı işaretlerini bu tarihli makbuzlar güncelliyor. Yeni bootstrap tohumu bazı pilot aralıklarının uçlarını değiştiriyor.

## Dört sınıflandırıcı çağrısıyla son bulut kontrolü

[Run] [7 Kasım A pilotunda](lion_guidance_pilot_20261107.md) saklanmış **aynı** dört geometriyi yeniden sınıflandırdım. ModelNet40-C, Density ve Occlusion, 16 eski nesne, şiddet 5, tohum 0, N8 ve B2. İlk başlık Point-MAE. İkinci başlık DGCNN ile aynı bulutlar tekrar okundu. Her politika dört başlık çağrısı kullanıyor. PM dört ayrı decoder çıktısı gerektiriyor. Son bulut oylamasında tek çıktıdan ilk FPS ve üç farklı başlangıç var. Son görünüm ortak olduğu için iki kararın birlikte edinimi başlık başına yedi çağrı. Bu deneyde duvar saati karşılaştırması yapılmadı.

| Başlık ve güncelleme | Son doğru | PM doğru | Dört son FPS doğru | PM − dört son FPS, puan [%95] | D/B |
|---|---:|---:|---:|---|---:|
| Point-MAE gradyan | 22 | 22 | 22 | 0 [0, 0] | 0/0 |
| Point-MAE stil kapalı | 22 | 22 | 22 | 0 [0, 0] | 0/0 |
| Point-MAE proksimal | 22 | 22 | 21 | +3,125 [0, 9,375] | 1/0 |
| DGCNN gradyan | 19 | 19 | 19 | 0 [0, 0] | 0/0 |
| DGCNN stil kapalı | 20 | 19 | 19 | 0 [0, 0] | 0/0 |
| DGCNN proksimal | 18 | 19 | 20 | −3,125 [−9,375, 0] | 0/1 |

[Run] Tüm paydalar 32. [Nesne bazında CPU ve eski GPU sınıfları](evidence/lion_paper_20261226/views.csv), [tüm okuma farkları](evidence/lion_paper_20261226/readouts.csv). Dondurulmuş model durumları giriş ve çıkışta aynı. Point-MAE'nin 384/384 tek okuma ve 96/96 PM sınıfı eski GPU ile aynı. En büyük mutlak logit farkı yaklaşık \(2,3\times10^{-5}\). İki ayrı CPU yürütmesinin karar CSV'leri bayt düzeyinde aynı. DGCNN için aynı pilotun eski yerel GPU kararı yok. CPU ve GPU FPS bağları ile KNN sayısallığı farklılaşabilir. Bu eşleşme yalnız kontrol edilen geometriler için.

[Inference] Sıfır genişlikli aralık, örnekte hiçbir doğruluk değişimi gözlenmediğini anlatır. Yöntemlerin popülasyonda eşdeğer olduğu sonucunu vermez. Ayarlar bu görülmüş örneklerden seçilmedi. Pilotun iki türü daha önce teknik tekrarlanabilirliğe göre seçilmişti. Sonuçlar sekiz adımlı serbest düzeltmesiz ve sabit adım hücrelerini doldurmaz.

## GSD ve önceki LION deneylerinin karar kaydı

[Code] Bu bölümde GSD, depo adlandırmasıyla **GSD-inspired latent spectral guidance**. C yalnız seçici Chamfer, S ek spektral terim. Ekim ana kanadı sabit grafik, M=800, β=2 ve spektral ağırlık 1,17 ile çalışıyor. Kalibre edilmiş L2 terimi olan duyarlılık deneyi ayrı. Eski 10/30 ana yönteminde güncellenmiş stil, farklı son alfa ve farklı okuma yerleri var. Özgün GSDTTA kodunun doğruluğu veya hızı burada değerlendirilmedi.

| Kanıt | Kayıtlarda kalan sonuç | Karar |
|---|---|---|
| [4 Ekim düz spektral ağırlıklar](gsd_guidance_ablation_results_20261004.md), ModelNet Point-MAE, 3 tohum, 5/35 | Yönlendirmesiz %61,20, yalnız spektral %61,36, yalnız SCD %63,88, birlikte %63,85. Ortalama kayıt süreleri 16,96 / 75,64 / 29,60 / 76,62 dk. | SCD'ye ek ortalama −0,028 puan. Farklı arşiv gruplarının süreleri kontrollü hız deneyine denk gelmiyor. |
| [11 Ekim Point-MAE](gsd_trajectory_implementation_20261011.md), [19 Ekim Scan](gsd_scan_trajectory_selection_20261019.md), [25 Ekim ModelNet üç model](modelnet_multibackbone_trajectory_handoff_20261025.md) | Aynı GSD yörüngesinde PM − son ModelNet'te +0,565 ile +0,913, Scan'de +1,251 ile +1,561 puan. En yüksek tarihsel ModelNet Point-MAE GSD satırı 23.912 → 24.121/37.020, D/B 953/744. | Ara okuma katkısı başka yönlendirmede de görülüyor. ModelNet'te GSD + PM %65,157 iken B32 proksimal PM %63,676. Scan'de %35,686 ve %37,923. |
| [25 Ekim eşli katkı](guidance_component_confirmation_results_20261025.md) | Küme başına 70 nesne, dört model, üç tohum, 25.200 olay. C+S PM − C PM ModelNet −0,341, Scan 0,000, dengeli −0,171 [−0,365, 0,040] puan, D/B 393/436. | Taze kodlama içeren iki türde ortak yeniden oluşturma 52,34 → 39,28 s, spektrali çıkarmak %24,94 daha kısa. Tam ölçümde C önbelleği tekrar kullandığından bu oran yalnız küçük denetim için. |
| [28 Ekim duyarlılık](guidance_component_sensitivity_results_20261028.md) | Küme başına ayrı 140 nesne, 3 tohum, 50.400 olay. ρ=0,1 için C+S eksi C, ModelNet +0,020, Scan −0,123, ortak −0,052 [−0,234, 0,125], D/B 1010/1036. C+S 26.693, C 26.719, 5/35 27.097 doğru. | C+S − 5/35 −0,802 [−1,558, −0,149] puan. Ayarlanmış C'nin ek tohum 2 Background sayısal hatası ve dört yarım ZIP korundu, üç tam yönteme karıştırılmadı. |
| [31 Ekim gradyanlı N8 aktarımı](chamfer_depth_transfer_results_20261031.md) ve [diğer Chamfer yöntemleri](chamfer_guidance_methods_results_20261031.md) | Ayrı 140 nesne/küme ve 3 tohum. Gradyanlı 8/35 PM sekiz uçta kendi sonuna göre +0,175 ile +1,651 puan. Tarihsel C PM'ye göre +1,00 ile +3,76 puan. | Derinlik, hız katsayıları, stil, son alfa ve batch değişiyor. Tek başına 8 adım savı kurulamaz. |
| [Şekil latenti](shape_latent_proximal_results_20261031.md), [5 Kasım fiziksel tanılar](gsd_hypotheses_results_20261105.md), [6 Kasım GSD taraması](gsd_comprehensive_results_20261106.md) | Global proxy3 59/128, özgün 58/128. Dört mekanizma ve kapsamlı taramadaki tek adım ve geometri sınamaları ortak doğruluk ve hız üstünlüğü sağlamadı. | Global latent düzeltmesi, burada incelenen yerel koordinat çözümünden ayrı. Geometri kayıplarını doğruluk sayma. |
| [8 Kasım M100](gsd_lowband_quarter_comparison_r6_20261108.md) | 448 ModelNet nesnesi, 6.720 karar. SCD 4.438, M100 4.426, yarım karışımın sıfır kontrolü 4.410. M100 − SCD −0,179 [−0,610, 0,238] puan. | 16 nesnelik pilot kazancı sürmedi. Aday kapalı. Scan aktarım kanıtı yok. |

[Run] 25 ve 28 Ekim için [yeniden sayım](evidence/lion_paper_20261226/gsd.csv) tam ve arka plan hariç kapsamı, sabit tohum farklarını ve örnek standart sapmalarını içerir. 48 ve 92 tam ZIP ile dört hata ZIP'i denetlendi. Üç tam konfigürasyonun paydaları karıştırılmadı. Tablodaki ortak GSD aralıklarının kaynağı ilgili orijinal dengeli bootstrap analizleri. Sayımlar bu çalışmada doğrulandı. Diğer yöntemlerin özetlerinde doğrudan bağlantısı verilen eski raporlar kullanıldı.

## Yöntemlerin yayın sınırı ve sıradaki deney

[Inference] **Önerilen makale savı**

LION'un yerel nokta latentinde eşleşme çokluğuna bağlı kapalı adım, dondurulmuş ve kırpılmış alt problemi çözüyor. Aynı sekiz DDIM adımında gradyansız yönlendirme ve dört okuma birlikte, ModelNet40-C'de gradyanlı PM'ye yakın nokta doğruluğu ve daha kısa toplu işlem süresi verdi. İki veri kümesinde aynı yörüngenin ara okumaları terminale göre sıklıkla faydalı. Bu katkının çoklu örnekleme etkisinden ne ölçüde ayrıldığı henüz belirsiz.

| Çalışma | Hipotez ve kontrol | Birincil sonuç |
|---|---|---|
| LION | Yerel eşleşme çokluğunun etkisi için sabit adım, geri yayılım için stil kapalı gradyan, PM için aynı terminalden dört FPS oyu | Geliştirmede önceden kaydedilen proksimal N8 PM − terminal4 doğruluk farkı ve ayrı gecikme. Eldeki tam veri keşif sonucunda PM − kendi terminali ve N8'e karşı ölçülen işlem süresi. |
| Ayrı XYZ çalışması | Kendi ham koordinat önseli ve poz denetimleri, kendi sabit bütçeli karşılaştırması | O oturumun kayıtlı eşli uçları. Bu raporda yeni XYZ sonucu veya parametre değişikliği yok. |

[Inference] İki yazıda ortak tez projesi, veri, kaynak sınıflandırıcılar, FPS, seçici uzaklık, olasılık ortalaması ve ortak uygulama geçmişi açıklanmalı. LION proksimal çekirdeğinin önceki tarihini ve XYZ'deki yeniden kullanımını belirt. Eski PCA'lı Aralık gözlemlerini ayrı yeni katkı diye tekrar sayma. Koşullu anlaşmazlık sonuçları bağımsız LION doğruluğu değildir. [Yayın riski incelemesi](publication_risk_20261223.md) bu ayrım için geçerli.

[Open] **Karar sırası**

Önce iki eğitim panelinde aynı \(z_0,h_0,\epsilon\) ve aynı sınıflandırıcı bütçesi ile proksimal PM − terminal4, proksimal − sabit, proksimal − düzeltmesiz, gradyan − stil kapalı ve proksimal − gradyan ölçülecek. Tek N5 pratik referans olarak kalacak. PM ve terminal ayrı. Parametre seçimi için test yeniden açılmayacak. Ayrı başlıklar ve iki kümede ortak fayda yoksa iddia mekanizma ve maliyetle sınırlı kalmalı. Özellikle B1 ve B16'da karşılaştırılabilir süre veya iki veri kümesine yayılan doğruluk kanıtı olmadan ikinci bağımsız yöntem makalesini göndermeyi önermiyorum.

[Run/Open] [Ön kayıt](lion_paper_protocol_20261226.md) ve [tahsis denetimi](evidence/lion_paper_20261226/allocation.json). Eğitimden 80 + 80 nesne ve 2.560 girdi hazır. Üç tohumla toplam 7.680 nesne–koşul–tohum birleşimi planlandı. Yeni geliştirme panelinden **0 GPU gözlemi**. Colab 6 A100, 3 L4 ve 2 T4 isteği için kapasite veya kullanım sınırı bildirdi. LION VM'si oluşmadı, hesap onayı istenmedi, Drive aktarımı yapılmadı. Başka VM kullanılmadı. Bu engel giderildiğinde yeni çalışma kaydıyla başlanmalı.
