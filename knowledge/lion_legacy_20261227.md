# LION için eski yöntem taraması ve ICHORA kararı

27 Aralık 2026 · [Ana çalışma](lion_paper_20261226.md) · [Ön kayıt](lion_paper_protocol_20261226.md) · [T4 ölçümleri](lion_kaggle_results_20261227.md) · [96 eşli karşılaştırma](evidence/lion_paper_20261226/legacy_20261227/replay.csv)

**[Inference] PM ve Proximal SCD'yi iki özgün algoritma olarak sunarsak kabul şansını düşük görüyorum.** ShapeNet-C'de proksimal N8 + PM yerel N5'e karşı +1–2 yüzde puan kazansa bile bu kıyas adım sayısını, başlangıç düzeyini, düzeltmeyi ve karar kuralını birlikte değiştirir. En makul yayın sorusu, LION'da denoiser üzerinden geri yayılımı kaldırıp tek yörüngeyi birkaç kez okuyarak hangi doğruluk ve gecikme dengesine ulaşabildiğimiz. Bağımsız doğrulama olumluysa bu uygulamalı katkıyı ICHORA'ya göndermek makul. İkinci bir algoritma bulmak için eski ekleri üst üste koymayı önermiyorum.

## Hakemin itirazları

- **[Paper/Code] Özgünlük.** [3DD-TTA §3.3, Denklem 11](https://arxiv.org/html/2411.14495v1) SCD'yi kullanıyor. [Guess & Guide §3, Ek B.2](https://arxiv.org/html/2603.07860v1) farklı bir uzayda proksimal veri tutarlılığını işliyor. [TEDM](https://proceedings.mlr.press/v225/rosnati23a.html) farklı zamanlardaki segmentasyon tahminlerini, [CloudFixer Voting](https://arxiv.org/html/2407.16193v1) farklı stokastik dönüşümleri birleştiriyor. Aynı LION uygulamasının daha önce yapıldığını bu kaynaklar göstermiyor. Genel fikirlerde öncelik iddiasını da desteklemiyorlar.
- **[Code] Özgül adım.** [Türetim ve kod](lion_paper_20261226.md#düzeltme-hangi-problemi-çözüyor). Her DDIM adımında temiz yerel tahminin ilk üç kanalında iki yönlü kırpılmış komşular o güncelleme için sabitlenir. Eşleşme sayısı \(m_i\), karşılıkların toplamı \(s_i\) iken \(q_i+0{,}1(s_i-m_iq_i)/(1+0{,}1m_i)\) bu karesel alt problemi çözer. Aynı işlem noktaya bağlı adım boyu olarak da yazılabilir. Temiz tahmin farkı DDIM'e taşınır. Dördüncü kanal ve stil bu düzeltmede sabittir. Sabit kontrol paydada 1,2 kullanır. Tam Chamfer optimizasyonuna ya da sınıflandırma başarısına garanti çıkmaz.
- **[Run] Daha basit kontrol.** T4 geliştirmede N8 ve PM aynıyken proksimal eksi sabit adım dört hücrede 0,00 ile +0,22 puan. Dört %95 aralık da sıfırı içeriyor. Point-MAE B1 süre farkı yalnız %0,45 ve %0,28. Ayrı proksimal üstünlük gösterilemedi. Bu belirsizlik matematiksel veya istatistiksel eşdeğerlik kanıtı da sağlamaz.
- **[Run] PM'nin değeri.** Yerel N5'in kendi son kararına PM eklemek dört hücrede +0,75 ile +1,31 puan kazandırdı. N8 proksimalde aynı son buluttan dört ayrı FPS örneklemesine karşı fark Point-MAE'de +1,56 ve +1,14 puan. DGCNN'de −0,14 ve +0,50 puan, iki aralık sıfırı içeriyor. Dört ayrı zamandaki okuma B1'de dört son FPS'den yaklaşık %23 uzun sürdü. Sonuç [okuma denetiminde](lion_kaggle_results_20261227.md) sınıflandırıcıya ve bozulmaya bağlı.
- **[Run] Hızın referansı.** T4 Point-MAE B1'de gradyanlı N8 + PM'ye göre süre %49,32 ve %49,11 düştü. Doğruluk +0,31 [−0,25, +0,86] ve +0,47 [−0,11, +1,06] puan. Stil adımını kaldırmak tek başına süre kazandırmadı. Aynı paket yerel N5 son karara göre %10,55 ve %10,28 kısa sürdü. [Eski B128 ModelNet ölçümünde](lion_next_tests_20261226.md) N8 PM kontrolüne göre %27,67 kısa, N5'e göre %33,44 uzun sürdü. %49'u doğrudan 3DD-TTA'ya, proksimal paydaya veya her donanıma genelleme.
- **[Run] Ana karşılaştırma.** Aynı N5'te ModelNet Point-MAE proksimal PM eksi gradyanlı son karar +0,14 [−0,50, +0,75] puan. Önceden aranan dört hücrede ortak artış çıkmadı. Eski B128 tam testte proksimal N8 PM eksi yerel N5 +2,28 puan, tarihsel 5/35'e göre −0,13 puan. [Çizelge duyarlılığı](lion_uniform_20261226.md). Ana deneyde 15 tür için tek işlem korunur. Yerel N5, yayımlanmış sayının bağımsız tekrarı sayılmaz.

### Aynı başlangıç ölçütüne göre dört yol

[Run] T4'te her veri kümesinin eğitim bölümünden 80 nesne, üç tohum, 15 tür, şiddet 5. Her hücrede 3.600 eşli karar. Tabloda tüm adaylar N8 + PM, referans yerel gradyanlı N5 son karar. Değerler yüzde puan. Bu kıyasın amacı daha basit seçenekleri görünür kılmak. Güncellemenin marjinal etkisi [N8 içindeki doğrudan eşli farklarla](lion_kaggle_results_20261227.md) ölçülür.

| Yönlendirme | ModelNet Point-MAE | ModelNet DGCNN | Scan Point-MAE | Scan DGCNN |
|---|---:|---:|---:|---:|
| Düzeltmesiz | +2,44 | +0,44 | +0,25 | +0,14 |
| Ayarlanmış gradyan | +2,78 | +1,56 | +2,17 | +1,28 |
| Sabit katsayı | +3,08 | +1,50 | +2,47 | +1,17 |
| Proksimal | +3,08 | +1,64 | +2,64 | +1,39 |

[Inference] ModelNet Point-MAE'de sadece daha uzun yörünge ve PM ile düzeltmesiz yol bile +2,44 puana ulaşıyor. Scan Point-MAE'de düzeltmenin etkisi belirginleşiyor. Aynı hücrede sabit katsayı da kazancın çoğunu sağlıyor. Bu, proksimal paydanın gerekliliğini sınayan en önemli itiraz.

## CloudFixer öncesi adaylardan geriye ne kaldı?

[Code/Run] `fc76dd0` sürümündeki `knowledge/` ağacında 379 Markdown dosyasını dizinledim ve metinlerinde yöntem, deney, doğruluk ve süre kayıtlarını aradım. İlgili çalışma, takip deneyi ve olumsuz sonuçları [önceki karşılaştırma](lion_next_tests_20261226.md) ile uzlaştırdım. Aşağıdaki tarihsel sonuçların her biri kendi kontrolüne göre. 10/30 ve 8/35 geçmişteki özel Background çizelgeleridir. Bu koşullar yeni deneylere aktarılmıyor. Bir yöntemin daha sonra kullanılmamış olması, bırakılma nedenini tek başına açıklamıyor.

| Aday | Kanıt ve sınırı | Karar |
|---|---|---|
| [Gradyan katsayıları](chamfer_depth_tuning_results_20261030.md) | ModelNet Point-MAE, 256 nesne, üç tohum, aynı 8/35 PM. Yerel ve stil hızları 0,01/0,01 → 0,03/0,003 ile +1,042 [0,686, 1,406] puan. Background hariç +0,605 [0,270, 0,949]. [İki kümede aktarım](chamfer_depth_transfer_results_20261031.md) sekiz hücrede +1,00–3,76 puan, ancak 10/30 kontrolünden birden fazla ayar değişti. | Kanıtlı tarihsel ayar. Güncel N8 gradyan kontrolünde zaten var. Proksimalde aynı gradyanlar yok. |
| [Marjinal entropi gradyanı H](chamfer_guidance_methods_results_20261031.md) | Ham ve çözülmüş görünümün ortalama dağılımında entropi azaltımı. 140'ar nesne, üç tohum, 10/30 PM. Dört sınıflandırıcı ortalamasında ModelNet +0,325 [0,079, 0,571], Scan +0,083 [−0,107, 0,278]. Point-MAE tek başına +0,175 ve +0,333. Gaussian ve Background ölçümünde süre +%7,43 ve +%8,16. [CurveNet tekrarı](scan_curvenet_entropy_followup_20261030.md) belirsiz. | Doğruluk için yedek. Decoder ve sınıflandırıcıdan geri yayılım gerektiriyor. Karar anında en düşük entropiyi seçmek ayrı bir deney. |
| [Şekil latentinin ortalamasını yenileme](shape_latent_refresh_results_20261031.md) | Yeniden kodlanan ortalama, eski standart sapma ve aynı gürültü. ModelNet 64 nesne, bir tohum. +0,833 [−0,521, 2,188], 30 düzeltme, 22 bozma. [Temiz latent](shape_latent_oracle_results_20261031.md) ile +4,06 gerçek kullanımda erişilemez. [İkinci tam yörünge](lion_reencode_depth_results_20261101.md) −2,50 ile −5,21. | Pahalı ve belirsiz. [Statik posterior ortalaması](scan_mean_20261220.md) başka bir hipotez. |
| [GSD esinli spektral terim](guidance_component_confirmation_results_20261025.md) ve [ikinci panel](guidance_component_sensitivity_results_20261028.md) | Aynı PM ve SCD üstünde, iki küme ve dört modelin dengeli ortalamaları, 70 ve 140'ar nesne. −0,171 [−0,365, 0,040] ve −0,052 [−0,234, 0,125]. [M100](gsd_lowband_quarter_comparison_r6_20261108.md) pilotta +2,50, 448 nesnede −0,179 puan. | Eski paket artışını spektral ek açıklamıyor. Geri getirme. |
| [Stil gradyanı projeksiyonu](gsd_accuracy_branch_audit_20261007.md), [spektral stil](scdh_spectralz_results_20261101.md), [fiziksel spektral](decoded_physical_accuracy_20261104.md) | 15 türde projeksiyon +0,037 puan. Spektral stil 5.760 kararda bir net kayıp. Fiziksel düzenleme pilotta 315/480 → 313/480. | Tutarlı doğruluk kazancı yok. |
| [KL, seyrek geri yayılım ve yoğunluk ağırlığı](chamfer_guidance_variants_results_20261030.md) | ModelNet ve Scan için sırasıyla +0,163/−0,052, −1,357/−0,968 ve −0,726/−0,504 puan. Seyrek yolun yaklaşık %21 zaman tasarrufu yalnız iki türde ölçüldü. | İki kümede güçlü bir ek çıkmadı. |
| [Kararlı voxel ve SCD toplama](scan_scd_20261220.md) | Sonraki Scan denetiminde aynı A100, iki süreç, 32 nesne, 288/288 karar ve logitler aynı. [T4 tekrarında](lion_kaggle_results_20261227.md) bazı gradyanlı yollarda küçük farklar kaydedildi. | Küçük farkları yorumlama ve tekrar denetimi için tut. Doğruluk katkısı yazma. |

## Arşivden yeni sınama

[Code] [Eski okuma kodu](gsd_trajectory_implementation_20261011.md) ile en düşük entropi, entropiye göre ağırlıklı ortalama ve son iki okuma değerlendirildi. [Erken durma fikrini](gsd_trajectory_selection_20261011.md) ayrıca iki sabit kuralla sınadım. Bu iki kuralı ilk kez burada geriye dönük değerlendirdim. Aynı N8 proksimal yörüngede 2/4 veya 2/4/6 temiz tahminlerini eşit olasılık ağırlığıyla birleştirirler. Referans 2/4/6 ve sekizinci düzeltmeden sonraki son kararın PM'si. İlk üçü ilgili düzeltmeden önce okunuyor. [İki FPS görünümünün tutarlılığı](gsd_sampling_consistency_20261011.md) her ara durumda ikinci bağımsız örnekleme gerektiriyor. Tek görünümden türetmedim.

**[Run] İlk üç okuma eksi dört okuma, Point-MAE.** Farklar yüzde puan, aralıklar özgün nesne üzerinden eşli %95 bootstrap. Önceden görülen tam testler keşif amaçlı.

| Arşiv | Nesne × tohum | 2/4/6 ve PM doğru sayıları | Fark [%95] | Artı / eşit / eksi tür |
|---|---:|---:|---:|---:|
| 14 Kasım ModelNet | 2.468 × 1 | 23.627 / 23.573 | +0,146 [0,024, 0,270] | 9 / 1 / 5 |
| 14 Kasım Scan | 581 × 1 | 3.336 / 3.305 | +0,356 [0,138, 0,574] | 9 / 4 / 2 |
| 8 Kasım ModelNet B128 | 2.468 × 1 | 23.631 / 23.590 | +0,111 [−0,019, 0,243] | 7 / 1 / 7 |
| 2 Aralık ModelNet | 2.468 × 1 | 23.629 / 23.584 | +0,122 [−0,005, 0,249] | 8 / 1 / 6 |
| 2 Aralık Scan | 581 × 1 | 3.286 / 3.278 | +0,092 [−0,138, 0,321] | 8 / 1 / 6 |
| 17 Aralık Scan alt küme | 64 × 3 | 1.161 / 1.150 | +0,382 [−0,035, 0,833] | 7 / 6 / 2 |
| T4 ModelNet geliştirme | 80 × 3 | 2.036 / 2.024 | +0,333 [−0,028, 0,694] | 10 / 1 / 4 |
| T4 Scan geliştirme | 80 × 3 | 1.584 / 1.577 | +0,194 [−0,306, 0,667] | 5 / 4 / 6 |

[Run/Inference] Sekiz Point-MAE nokta tahmini pozitif. Yalnız iki aralığın alt ucu sıfırın üstünde ve aynı nesneler farklı tarihlerde yeniden kullanılıyor. 14 Kasım'da ModelNet'te 302 karar düzeldi, 248'i bozuldu. Uniform, Gaussian, Background ve Impulse net +49, diğer 11 tür +5. Scan'de 62 düzeldi, 31 bozuldu. Aynı dört tür +22, diğerleri +9. Scan'de [ikinci adımın tek başına 3.357 doğrusu](evidence/lion_paper_20261226/scores.csv) üç okumanın 3.336 doğrusunu aşıyor. T4 üç tohum farkı ModelNet'te +1,08/+0,25/−0,33, Scan'de −0,17/+0,08/+0,67 puan.

[Run] 14 Kasım'da aynı 2/4/6 kuralının ModelNet ve Scan farkları CurveNet'te −0,311/−0,011, DGCNN'de −0,151/+0,333, PointNeXt'te −0,440/−0,149 puan. Sekiz hücre genelinde yalnız 2/4 okumalarının farkı −1,234 ile +0,769. En düşük entropi −0,356 ile +0,252, entropi ağırlığı −0,023 ile +0,049. Son iki okuma sekizinde de geride (−0,861 ile −0,172). Sınıflandırıcı veya bozulmaya göre seçim yapılmadı.

[Inference/Open] Aday, N8 başlangıç düzeyinden altıncı temiz tahmine kadar ilerleyip orada durmak. Böylece sekiz yerine altı önsel ve dört yerine üç decoder/sınıflandırıcı çağrısı yeterli olabilir. Baştan altı adım seçilen bir örnekleyicinin başlangıcı farklıdır. Saklanan logitler sadece kararları sınar. Kısaltılmış yolun sayısal eşliği ve gecikmesi ölçülmedi. Bu sonuç 26 Aralık r2 birincil yöntemini değiştirmez.

## ICHORA 2027 ve doğrulama eşiği

[Paper] 27 Aralık 2026 tarihinde [kapsam](https://ichoracongress.com/?go=scope) içinde Track 3 bilgisayarlı görü ve çoklu ortam. [Gönderim sayfası](https://ichoracongress.com/?go=submission) 31 Ocak 2027'ye kadar kaynaklar dahil 4–10 sayfalık tam metin ve çift kör hakemlik belirtiyor. [Hakem formunda](https://ichoracongress.com/review_form.pdf) 15 ölçütten 2 ve 15 özgünlük ve katkıya, 7 yöntem kalitesine, 8 ve 9 bulgular ve tartışmaya değiniyor. Belirli bir doğruluk artış eşiği verilmemiş. [Yayın koşullarında](https://ichoracongress.com/?go=publish) kayıt, sunum ve IEEE kapsam ve kalite koşulları ayrıca geçerli.

| Resmî rapor, s. 5 | Genel kabul | O yılın yapay zekâ başlığı |
|---|---:|---:|
| [ICHORA 2025](https://ichoracongress.com/ichora2025/ICHORA2025_Congress_Information.pdf#page=5) | 288/702 · %41,03 | 105/246 · %42,68 |
| [ICHORA 2026](https://ichoracongress.com/ichora2026/ICHORA2026_Congress_Information.pdf#page=5) | 306/594 · %51,52 | 159/274 · %58,03 |

[Inference] Geçmiş oranlar tek bir gönderinin şansını ölçmez. 2027 başlıkları da değişmiş. İki ayrı algoritmik yenilik iddiası için hem özgünlük hem de her bileşenin ek faydasına ilişkin kanıt zayıf. Bir verimlilik makalesi için aşağıdaki kanıtlarla görüşüm olumlu yönde değişir.

1. [Open] Eğitimden ayrılan yeni nesnelerde, mevcut geliştirme örnekleriyle örtüşmeyi engelleyerek önce N8 ve PM sabitken gradyanlı, sabit katsayılı ve proksimal düzeltmeyi karşılaştır. Tohum 0/1/2, 15 türün tamamında aynı adım, şiddet 5, temiz ayrı. B1 ve B16 uçtan uca süre, çağrı sayısı ve bellek. Ana hız iddiası için iki kümede de Point-MAE B1 azalması en az %15 ve doğruluk farkının %95 alt ucu >−0,30 puan. Bu eşikleri [proje ön kaydında](lion_paper_protocol_20261226.md) biz belirledik. Birinde kalırsa ortak hız iddiasını bırak.
2. [Open] Yerel N5 son karar ve N5 PM karşılaştırmalarını koru. Aynı N8 içinde proksimal son, dört son FPS, 2/4/6 ve dört zamanlı PM'yi ayır. Bozulma adına göre yönlendirme yapma. Sabit adıma karşı üstünlük çıkmazsa çokluğa bağlı paydanın katkısını kapalı çözüm ve yerel kararlılıkla sınırla. Önceden tanımlanan yüksek çokluklarda yerel amaç farkının aşağı akıştaki hatalara yansıyıp yansımadığını ayrıca denetle.
3. [Open] [ShapeNet-C hazırlığı](shapenet_flow_20261226.md) 55 sınıf ve 10.261 test satırı sağlıyor. LION karşılaştırması bu kayıtta yapılmadı. Önselin eğitim verisiyle olası CAD örtüşmesi, satır eşleşmesi ve ağırlıklar doğrulanmalı. Sonucu görmeden yöntem, kontrol ve ana ölçütü kilitle. +1–2 puan yalnız N5'e karşı gelirse toplam yöntemin aktarımına destek verir. Aynı N8 PM ve daha basit kontroller üzerinde de güvenilir artış olursa özgül katkı güçlenir.

## Yeniden üretim

[Code/Run] `research/lion-paper-20261226` tabanı `fc76dd06f9f2fc41ab3f99b4495690114f907fca`. [Yeniden sayım betiği](evidence/lion_paper_20261226/legacy_20261227/replay.py) arşiv ve kimlik doğrulaması için mevcut betikleri kullanır. [Ham kaynaklar ve ortam](evidence/lion_paper_20261226/README.md) içindeki yol tanımlarını kullanarak, proje kökünden çalıştır.

```sh
set -eu
R="$HOME/Desktop/projects/3DD-TTA-worktrees"
K="$HOME/.codex/worktrees"
P=result/preparation/lion_paper_20261226
E=knowledge/evidence/lion_paper_20261226/legacy_20261227
O=$(mktemp -d "$P/legacy.XXXXXX")
A="$R/lion-guidance-publication-20261107/result/modelnet40_c/lion_guidance_speed/raw"
B="$K/2c16/3DD-TTA"
C="$K/lion-20261202/3DD-TTA/result/preparation/lion_surface_pm_20261202"
D="$R/lion-scan-20261202/result/scanobjectnn_c/lion_surface_pm"
S="$R/submit-controls-20261217/result/scanobjectnn_c/submit_controls_20261217"
RAW="$P/kaggle/delivery-submission/raw"
PYTHONPATH=. "$P/venv/bin/python" "$E/replay.py" "$B" "$RAW" "$A" "$C"/lion-*.zip "$D"/*/*.zip "$S"/*.zip "$O/replay.csv"
cmp "$O/replay.csv" "$E/replay.csv"
```

[Run] Yerel dosyalar `result/preparation/lion_paper_20261226/ichora_20261227/` içinde. `knowledge_index.tsv` tarama dizini. `replay4.csv` ve `replay5.csv` bayt düzeyinde aynı. SHA-256 `17276f3c76525a1c34836ed11f5de0a614e84971ce80b8d3fd70c0668db31986`. Son 15 sütun her türde net ek doğru sayısı, `repair` ve `harm` düzelme ve bozulma sayıları. 80 okuma kıyası 16 panel × 5 kural olarak dağılır. Ek 16 kıyas T4'te dört panel × dört N8 yolu. `cheap` proksimal, `T5.end` yerel gradyanlı N5'in son kararı. Aynı nesnenin 15 türü ve tüm tohumları bir arada yeniden örneklendi. 10.000 çekiliş, tohum 20261226, çoklu karşılaştırma düzeltmesi yok. Kasım ve 2 Aralık tam taramalarında tohum 0, 17 Aralık ile T4'te 0/1/2. T4 geliştirme ve eski testler ayrı. Yeni GPU çalışması veya gönderim yok.
