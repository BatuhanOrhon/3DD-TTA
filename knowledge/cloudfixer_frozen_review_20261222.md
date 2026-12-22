# Kaynak sınıflandırıcı sabitken CloudFixer hâlâ en iyi yöntem mi?

[Paper/Run, 22 Aralık 2026] [PM ve DDA atıfları](gsd_trajectory_attribution_20261025.md) · [Proximal SCD ve PCA](geometry_originality_20261222.md) · [Uni-Adapter hızları ve iki tam yerel test](adapter_accuracy_speed_20261222.md). Bu rapordaki DDA, yayımlanmış uyarlama yöntemidir. Yeni PM kontrolünde yalnızca birleştirme kuralı aynı D yörüngesine taşındı.

**22 Aralık 2026 · 3B nokta bulutlarında nesne sınıflandırması**

**[Inference] CloudFixer için genel bir SOTA iddiası desteklenmiyor.** Kaynak modelin öğrenilmiş parametrelerini sabit tutan yöntemler arasında CloudFixer'ı geçen doğrudan karşılaştırmalar var. Kaynak modelin iç işleyişi de sabit kaldığında, test örnekleri arasında bilgi taşınmadığında ve düzeltme yalnızca geometri üzerinden yapıldığında dahi liderlik omurgaya bağlı. **ModelNet40-C, şiddet 5, Point2Vec ve örnek başına girdi uyarlamasında CloudFixer çok güçlü bir referans.** Taranan yayınlarda aynı kaynak ve protokolde tek düzeltmede %78,23, beş oyda %79,09 düzeylerini aşan bağımsız bir yöntem doğrulayamadım. Bu, bütün omurgalar için bir rekor tespiti sağlamıyor. [CloudFixer, T1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=9) · [Ek I1–I4](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf#page=7)

[27 atıf adayı, 24 güncel doğrulama ve ek aramalar](evidence/cloudfixer_frozen_20261222/search.md) · [44 sayısal satırın yeniden hesabı](evidence/cloudfixer_frozen_20261222/means.csv) · [18 Kasım incelemesi](cloudfixer_citation_review_20261118.md)

## Karşılaştırma için hangi koşullar eşleşmeli?

[Inference] Birincil ölçüt, her bozulmanın top-1 doğruluğuna eşit ağırlık veren 15 tür ortalaması. Temiz veri bu ortalamanın dışında. PointDA-10'da altı aktarım yönünün ortalamasını ayrıca ele aldım. Karşılaştırmanın gücü, aynı çalışmada aynı kaynak modelle ölçüm yapılmasına, uyarlamasız doğruluğa, örnek kümesine ve test sırasında erişilen bilgiye bağlı. Yayınların tabloları ortak checkpoint özetini, tohumları veya ham tahminleri her zaman vermiyor. Tablodaki farklar betimsel.

| Test anında ne değişiyor? | Öğrenilmiş kaynak ağırlıkları | Tez açısından anlamı |
|---|---|---|
| Noktalar, poz, difüzyon değişkenleri ve aynı nesnenin tahminleri | Sabit | CloudFixer, oy verme, DDA ve 3DD-TTA en yakın karşılaştırıcılar. Girdi üzerinde gradyan hesaplanabilir. |
| Token dizisi veya BatchNorm (BN) istatistikleri | Sabit kalabilir | DUA, Purge-Gate ve SATOR için iç erişim veya aynı gruptaki diğer örnekler önemlidir. |
| Harici özellik belleği ve karar puanları | Sabit kalabilir | Uni-Adapter ve Point-Cache geçmiş test örneklerinden yararlanır. Tek seferde bir örnek almak, belleksiz çalışmayı garanti etmez. |
| Yeni adaptör veya etkin normalizasyon katsayısı | Özgün matrisler korunabilir | LoTT-PC ve L-ROPE yeni parametre öğrenir. LN-TTA, LayerNorm'un etkin ölçek ve kaymasını yeniden belirler. |
| Kaynak özellik çıkarıcısı veya öğrenilmiş BN/LN katsayıları | Güncellenir | CloudFixer-O, tam GSDTTA, MATE ve MAMVI ana sorunun dışında. |

[Paper/Code] Shim ve arkadaşları, kaynak veri üzerinde ayrıca eğittikleri Point-E tabanlı difüzyon modelini testte sabit tutuyor. Düz CloudFixer 30 adımda dönüşü ve nokta ötelemelerini optimize ediyor. Oylama, aynı örneğin bağımsız düzeltilmiş görünümlerinden olasılıkları ortalıyor. **CloudFixer-O** özgün ve düzeltilmiş girdi tahminlerini yaklaştırmak için sınıflandırıcının özellik çıkarıcısını da güncelliyor. Sınıf başlığı sabit kalsa bile Point2Vec **%81,49** ve Point-MAE **%77,20 / %80,36** (B1/B64) bu soruda kullanılamaz. [§3–5, T4](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=7) · [Algoritma 1, Ek G ve I3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf) · [Uyarlama ve oylama kodu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L187-L368) · [Hangi ağırlıklar açılıyor?](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/utils/tta_utils.py#L134-L155)

## CloudFixer'ın kendi deneylerinde sıralama

[Paper] Her satır kendi içinde okunmalı. DDA ve düz CloudFixer tek örnekle (B1) çalışıyor. [DUA](https://openaccess.thecvf.com/content/CVPR2022/papers/Mirza_The_Norm_Must_Go_On_Dynamic_Unsupervised_Domain_Adaptation_by_CVPR_2022_paper.pdf) yalnızca BN istatistiklerini güncelliyor. DUA satırlarında B1 belirtilmediğinde grup büyüklüğü 64. Çizgi, tabloda oylama sonucu verilmediğini gösteriyor. [ECCV 2024, T1 ve T5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=9) · [Ek E–I, I1–I3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf#page=7)

| Veri, omurga ve tablo | Kaynak % | CloudFixer % | Oylama % | DDA % | DUA % |
|---|---:|---:|---:|---:|---:|
| ModelNet40-C · Point2Vec · T1 | 62,09 | 78,23 | **79,09** (5) | 74,37 | 61,79 (B1) |
| ModelNet40-C · PointMLP · I1 | 53,53 | 74,68 | **76,15** (3) | 71,43 | 75,80 |
| ModelNet40-C · PointNeXt · I2 | 67,03 | 75,75 | — | 75,05 | **78,51** |
| ModelNet40-C · Point-MAE · I3 | 53,70 | 67,97 | — | **68,13** | 67,87 |
| PointDA-10 · DGCNN · T5 | 63,71 | 64,92 | 65,23 (3) | **65,35** | 60,26 |

[Paper/Inference] **Point-MAE'de DDA, 15 sütunun 13'ünde önde.** CloudFixer'ın kazandığı iki sütun Background (+30,47 puan) ve Rotation (+15,68). Bu iki büyük fark, ortalama farkını DDA lehine yalnızca 0,16 puana indiriyor. Ana metin [T7](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=12) sadece altı bozulma kullanıyor ve orada CloudFixer %58,50, DDA %56,68. Tezin tam protokolü için I3 kullanılmalı. PointDA-10'da iki yöntem üçer yön kazanıyor. Tohumlar arası değişkenlik raporlanmadığından küçük ortalama farklarından tekrarlanabilir üstünlük çıkarılamaz.

[Paper/Inference] **Point2Vec'te** CloudFixer, DDA'ya karşı 9 türde önde, 5 türde geride ve birinde eşit. +3,86 puanın yaklaşık 3,54 puanı Background ve Rotation'dan geliyor. Beş oy, düz sürümü 14 türde yükseltiyor ve birinde eşit kalıyor. [Ek I5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf#page=9) içindeki %80,60 için kaynak eğitiminde MetaSets de kullanılmış. Kaynak başlangıcı değiştiği için bu sonuç T1'deki %62,09 kaynakla eşlenemez.

[Paper/Code/Open] DDA'nın bu sayıları [özgün görüntü yöntemini](https://openaccess.thecvf.com/content/CVPR2023/papers/Gao_Back_to_the_Source_Diffusion-Driven_Adaptation_To_Test-Time_Corruption_CVPR_2023_paper.pdf) en uzak nokta örnekleme ve Chamfer uzaklığıyla 3B'ye aktaran **CloudFixer yazarlarından** geliyor. [Kodda](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L334-L362) DDA, ham ve düzeltilmiş örneğin sınıf olasılıklarını ortalıyor. İki sınıflandırma kullanıyor. Düz CF'nin tek çıktı kararıyla maliyeti eşitlenmiş sayılmaz. Ayrıca [yayımlanan sürümdeki yükleyici](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L414-L422) difüzyon modelini yalnızca CloudFixer seçeneklerinde yüklüyor. Tek başına DDA yolunda model boş kalırken [DDA işlevi](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/adapt.py#L24-L35) modeli kullanıyor. Bu nedenle yayımlanmış ölçümün bu sürümle birebir üretilebildiği doğrulanamadı.

## Atıf yapan çalışmaların doğrudan karşılaştırmaları

### 1. Uni-Adapter · AAAI 2026

[Paper] Tamjidi ve arkadaşları açıkça yalnızca geometrik düzeltmeyi kullandıkları CloudFixer†'ı raporluyor. Uni3D-Large, B1, 1.024 nokta, şiddet 5, 15 bozulma. Uni-Adapter sınıfa göre birden çok prototipi önbellekte tutuyor, graf üzerinde sözde etiketleri yumuşatıyor ve belleğin puanını görsel-dil modelinin puanıyla birleştiriyor. Kaynak parametreleri sabit. Point-Cache satırı aynı ekibin uyarlaması. [Ana yayın, T1–3 ve uygulama ayrıntıları](https://ojs.aaai.org/index.php/AAAI/article/download/37888/41850#page=5) · [Yazar sürümü](https://arxiv.org/pdf/2511.15311#page=5) · [Point-Cache, CVPR 2025](https://arxiv.org/pdf/2503.12150)

| Basılı ortalamalar % | Kaynak | CF† | 3DD-TTA | LAME | TDA | Point-Cache | Uni-Adapter | Uni-Adapter − CF† |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ModelNet40-C | 59,15 | 56,09 | 56,06 | 59,17 | 63,63 | 66,73 | **69,70** | +13,61 puan |
| ScanObjectNN-C | 38,07 | 34,43 | 30,78 | 39,05 | 40,62 | 42,13 | **46,33** | +11,90 puan |
| ShapeNet-C | 57,92 | 57,24 | 55,30 | 58,01 | 59,43 | 57,70 | **62,41** | +5,17 puan |

[Inference] Uni-Adapter her veri kümesinde 15 bozulmanın **13'ünde** CF†'ı geçiyor. CF† üçünde de uyarlamasız kaynağın altında. Bu sonuç kaynak ağırlıkları sabit genel sınıfta güçlü bir karşı örnek. Uni3D-Large'ın metin prototipleri ve test akışındaki bellek, Point2Vec ve Point-MAE üzerinde yalnızca XYZ düzeltilen problemden farklı olanaklar sağlıyor.

[Open] İki aritmetik uyuşmazlık, **3DD-TTA ile CF† arasındaki sıralamayı değiştiriyor**. Yazarların ham sonuçları olmadan basılı sayıları düzeltme yoluna gitmedim.

| Yayın ve hücre | Basılı % | 15 hücreden % | 3DD-TTA − CF† basılı → yeniden hesaplanan |
|---|---:|---:|---:|
| T1 ModelNet40-C, 3DD-TTA | 56,06 | 849,13 / 15 = 56,6087 | −0,03 → +0,52 puan |
| T2 ShapeNet-C, CF† | 57,24 | 825,44 / 15 = 55,0293 | −1,94 → +0,28 puan |

[Inference] ShapeNet-C'de Uni-Adapter farkı hücrelerle +7,38 puan. Her iki hesapta da Uni-Adapter ve Point-Cache üstün. [Daha geniş yöntem karşılaştırması ve bozulmalar](papers/cloudfixer_foundation_comparisons_20261118.md).

### 2. GSDTTA · ICCV 2025

[Paper] Tam yöntem hem düşük frekanslı spektral kaymayı hem sınıflandırıcı parametrelerini güncelliyor. DGCNN ile ModelNet40-C'de %79,07'ye karşı tabloda CloudFixer %76,54. ScanObjectNN-C'de %61,83'e karşı %60,73. [Makale §3.2, §4.2–4.4 ve T1–3](https://openaccess.thecvf.com/content/ICCV2025/papers/Wei_3D_Test-time_Adaptation_via_Graph_Spectral_Driven_Point_Shift_ICCV_2025_paper.pdf#page=6) · [Ek §2 ve T2](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Wei_3D_Test-time_Adaptation_ICCV_2025_supplemental.pdf#page=2)

[Paper/Inference] Ekteki CloudFixer tanımı üç oy ve model öğrenme oranı 10⁻⁵ içeriyor. Bu açıklama çevrimiçi model uyarlamasına işaret ediyor. Tez için önemli kol **GSDTTA w/o GSGMA**. ScanObjectNN-C ve DGCNN'de model güncellemesi kaldırılınca %58,35, tam yöntemle %61,83. Bu tablodan %58,35 ile aynı deneyde çalıştırılmış düz CloudFixer arasındaki fark çıkmıyor. [Omurga ve varyant ayrıntıları](papers/cloudfixer_geometric_comparisons_20261118.md).

### 3. SMART-PC · ICML 2025

[Paper] [T1, §3 ve ek](https://proceedings.mlr.press/v267/bahri25a.html) Point-MAE ailesinde CF %68,0 ve çevrimiçi CF %77,2 veriyor. SMART-PC özel iskelet eğitimiyle %61,7'den başlıyor. Standart yöntem %63,1, yalnızca BN istatistikleriyle çevrimiçi yöntem %70,8 ve öğrenilen ağırlıklar da güncellendiğinde %72,9. %70,8 öğrenilmiş parametreleri koruyan geniş tanım için ilgili. Özel kaynak eğitimi ve test akışından bilgi kullanımı farkın tek başına geometri düzeltmesine bağlanmasını engelliyor. CF sayıları Ek I3'ün yuvarlanmış değerlerine uyuyor. Bağımsız tekrar doğrulanmadı.

## Yakın yöntemler hangi koşulları sağlıyor?

[Paper/Code] Aşağıdaki skorlar çalışmanın kendi protokolünde. Bunları aynı kaynak dosyasıyla ölçülen CloudFixer farkları olarak kullanmadım.

| Çalışma | İlgili bulgu ve erişim koşulu |
|---|---|
| [3DD-TTA, WACV 2025, T2–3](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf) | LION ve seçici Chamfer ile girdi uyarlaması. Point-MAE, ModelNet40-C %57,6 → %65,7. CF I3'te kaynak %53,70. ScanObjectNN-C'de 3DD kaynağı %61,5. [Yerel veri ve ağırlık denetimi](tta_accuracy_reliability_conclusion_20261025.md) yüzünden makaleler arası çıkarma güvenilir bir etki ölçüsü vermiyor. |
| [Purge-Gate, ICCV 2025, §3.3.2, T2](https://openaccess.thecvf.com/content/ICCV2025/papers/Yazdanpanah_Purge-Gate_Backpropagation-Free_Test-Time_Adaptation_for_Point_Clouds_Classification_via_Token_ICCV_2025_paper.pdf) | ModelNet40-C, PG-SF %68,68. Token seçiyor ve BN istatistiklerini sıfırlıyor. PG-SP %68,93 için ayrıca kaynak prototipleri kullanılıyor. |
| [SATOR, Ekim 2026, T1–3](https://arxiv.org/html/2610.21367v1) · [WACV 2027 kabul kaydı](https://arxiv.org/abs/2610.21367) | ModelNet40-C %54,16 → %70,26, ScanObjectNN-C %36,96 → %49,43. Dikkat ve geometri üzerinden token seçiyor. Makalede ayrı CF ölçümü yok. |
| [LN-TTA, WACV 2026, §3.4, T1–3](https://openaccess.thecvf.com/content/WACV2026/papers/Yazdanpanah_Revisiting_Layer_Normalization_for_Point_Cloud_Test_Time_Adaptation_WACV_2026_paper.pdf) | ModelNet40-C %69,74. CLS prototipiyle etkin LayerNorm katsayılarını yeniden belirliyor. Gradyansız, fakat sınıflandırıcının iç dönüşümü farklı. |
| [MAMVI, ICPR 2026, uygulama ve T1](https://arxiv.org/pdf/2606.12939#page=7) | %54,13 → %74,80. BN çalışma istatistikleri sabit tutulurken öğrenilen BN ve LN katsayıları değişiyor. |
| [LoTT-PC, CVPR 2026, Şekil 2 ve T1](https://openaccess.thecvf.com/content/CVPR2026/papers/Ye_Low-Rank_Test-Time_Training_for_Pre-Trained_Point_Cloud_Models_CVPR_2026_paper.pdf) | Kaynak matrisleri donmuş, ek modüller eğitiliyor. Kaynak %74,4 ve çevrimiçi %75,5. T1 başlığı şiddet düzeyleri üzerinden ortalama tarif ediyor. |
| [L-ROPE, IJCV, 8 Aralık 2026](https://link.springer.com/article/10.1007/s11263-026-03148-9) | Sürekli alan değişiminde yeni LoRA modülleri açıp güncelliyor. Yayıncı özetindeki farkın düz CF'ye karşı ölçüldüğü doğrulanamadı. |
| [CanDO, Ekim 2026, §3–4](https://arxiv.org/pdf/2610.34850) | Yalnızca sınıf skoruyla çalışan poz düzeltmesi. Rotation için anlamlı bir kontrol. Özel poz dağılımı, standart 15 bozulma ortalamasından ayrı. |

**[Code] SATOR'da kritik ayrım.** [Resmî üç komut](https://github.com/iskong17/SATOR/blob/e65983b60a83936e1e5241d339475436f1a1738d/commands.sh) `--BN_reset` kullanıyor. [Çıkarım](https://github.com/iskong17/SATOR/blob/e65983b60a83936e1e5241d339475436f1a1738d/tools/tta_sator.py#L155-L191) `eval()` sonrasında [BN yordamıyla](https://github.com/iskong17/SATOR/blob/e65983b60a83936e1e5241d339475436f1a1738d/utils/misc.py#L157-L168) kayıtlı ortalama ve varyansı temizliyor. [Varsayılan grup 32](https://github.com/iskong17/SATOR/blob/e65983b60a83936e1e5241d339475436f1a1738d/utils/parser.py#L8-L14) ve [veri okuyucusu](https://github.com/iskong17/SATOR/blob/e65983b60a83936e1e5241d339475436f1a1738d/tools/tta_sator.py#L13-L49) eksik son grubu atıyor. Yönlendirme her örnek için ayrı yapılsa da normalizasyon örnekler arasında bilgi taşıyabilir. Bu bulgu yayımlanan komutları tanımlar. Makale tablosunu üreten özgün komut ve kullanılan nesne sayısı doğrulanmadı.

## Tez verisi nasıl yorumlanmalı?

[Code] Tezin [D referansı](current_baseline.md) CloudFixer'ın XYZ difüzyon önselini kullanıyor. Sekiz ters adım, seçici Chamfer, t50'de yüzey onaylı PCA dönüşü ve t20/t10/t0 olasılık ortalaması birlikte değerlendiriliyor. Bunlar aynı yörüngeden üç okuma. CloudFixer'ın bağımsız dönüşüm oylarıyla hesap maliyetleri farklı. [Deney kodu](../scripts/submit_full.py#L31-L74) her kolu aynı sınıflandırıcılara veriyor ve [model durumlarını kontrol ediyor](../scripts/submit_full.py#L138-L207).

**[Run] ModelNet40-C, 18 Aralık.** Aynı 2.468 nesne × 15 tür, şiddet 5, B96, tohum 0. CF30 yerel tek oylu 30 adım. t0, D'nin yalnız son tahminden aldığı sınıf. Aralıklar, D'nin üç okuması ile CF30 arasındaki eşli nesne bootstrap farkları için nominal %95 aralıklardır. [Çalışma kaydı](submit_controls_20261217.md#tam-modelnet40-c-sonuçları) · [Farklar](evidence/submit_controls_20261217/full_s0_paired.csv) · [15 tür](evidence/submit_controls_20261217/full_s0_per_corruption.csv)

| Kaynak | CF30 % | D tek t0 % | D üç okuma % | D − CF30, puan | D'nin önde olduğu tür |
|---|---:|---:|---:|---:|---:|
| Point-MAE | 68,23 | 70,88 | 71,76 | +3,53 [3,03, 4,03] | 14/15 |
| DGCNN | 71,29 | 71,46 | 71,93 | +0,64 [0,23, 1,06] | 10/15 |
| Point2Vec | 77,11 | 75,91 | 76,20 | −0,91 [−1,28, −0,52] | 7/15 |

[Run/Inference] Point-MAE'de tek t0 bile CF30'dan **980 doğru** fazla (+2,65 puan). Üç okumanın ek payı 326 doğru (+0,88). En büyük kayıp Background'da −363 doğru. Point2Vec'te net −336'nın dağılımı Background −242, Rotation −107, kalan 13 tür toplam +13. DGCNN'de aynı döküm −271, −154 ve +662. Bu iki bozulma, CloudFixer'ın DDA'ya karşı da güçlü olduğu yerler. Ortak desen olası bir açıklamaya işaret ediyor. Tek başına mekanizmayı kanıtlamıyor ve test ölçütünde bu türleri korumak gerekiyor.

**[Run] ScanObjectNN-C, 21 Aralık.** 581 × 15, şiddet 5, B1, tohum 0. Buradaki birincil aday farklı. [Koşullu karar](evidence/paired_final_20261220/inference.py#L112-L145) sıfır başlangıçlı XYZ'nin son sınıfıyla gözlem sınıfı uyuşmazsa LION G'yi çağırıyor. LION gözlemi desteklerse gözlemin sınıfını, diğer durumlarda XYZ'nin kararını kullanıyor. [Tam kayıt](paired_final_20261220.md#scanobjectnn-c-tamamlandı) · [Özet](evidence/paired_final_20261220/scan_summary.csv) · [Eşli analiz](evidence/paired_final_20261220/scan_paired.csv)

| Kaynak | CF30 % | Eşlenmiş D % | Koşullu % | Koşullu − CF30, puan |
|---|---:|---:|---:|---:|
| DGCNN | 57,51 | 52,04 | 58,57 | +1,06 [0,09, 2,05] |
| CurveNet | 57,84 | 51,43 | 59,12 | +1,27 [0,23, 2,32] |

[Inference/Open] ModelNet40-C'de D'nin ve ScanObjectNN-C'de koşullu adayın iyi sonuçlarını tek bir yöntemin başarısı diye birleştiremeyiz. [Koşullu yöntemin ModelNet40-C koşusu](paired_final_20261220.md#modelnet40-c-ara-sonuçları-ve-son-durum) incelenen sürümde kısmi. Aralıklar tek tohuma koşullu. Önceki test erişimleri, farklı grup boyutları, ek sınıflandırma çağrıları ve çoklu karşılaştırmalar genellemeyi sınırlıyor.

## Tez için karar

[Inference] Tezde şu ifadeyi öneriyorum.

> CloudFixer, donmuş kaynak sınıflandırıcıyla örnek başına geometrik girdi uyarlamasında güçlü bir referanstır. Göreli başarısı omurgaya, bozulma türüne ve test sırasında izin verilen bilgiye göre değişir.

[Inference] Ana karşılaştırma aynı sınıflandırıcıyla düz CF30, yakın alternatifler 3B DDA ve 3DD-TTA. DDA için ham ve düzeltilmiş tahminlerin ortalaması, tez için tek t0 ve üç okuma, CF için tek ve çoklu oy ayrı gösterilmeli. Hesap bütçesi, sınıflandırıcı çağrısı ve gecikme eşlenmeden maliyet üstünlüğü kurulamaz. İç erişim açılırsa SATOR ve Purge-Gate, akış belleği açılırsa Uni-Adapter ve Point-Cache ayrı tablolara alınabilir.

[Open] Point2Vec için dar sonucu değiştirecek kanıt, aynı kaynak model, aynı 15 dosya ve şiddet, eşit oy ve gecikme bütçesiyle, BN ve model durumunu koruyan daha yüksek tekrarlı bir ölçümdür. Yerel üstünlüğün genellenebilmesi için bir yöntem önceden seçilip aynı protokolde farklı tohumlarla ve geliştirmede kullanılmamış örneklerle sınanmalı.

### Kayıt ve kapsam

[Code/Run] Çalışma dizini `gsd-multibackbone-study@5d0b89b`, güncel ortak kayıt `origin/thesis-integration@30f1762`. ModelNet deney kaynağı `ce4e1a2`, [makbuz](evidence/submit_controls_20261217/full_s0_receipt.json) ve `result/modelnet40_c/submit_controls_20261217/20261217T215645Z_full_s0.zip`. Scan çıkarım kodu `a31e679`, [16 arşivin tam yolları](evidence/paired_final_20261220/scan_receipts.json) ve `result/scanobjectnn_c/paired_final_20261220/20261220T182000Z_paired_final_scan_*.zip`. Bu çalışmada kayıtlardaki bozulma sayıları ve yayın tabloları yeniden toplandı. Ham ZIP'ler yeniden işlenmedi, yeni model veya GPU deneyi yapılmadı.
