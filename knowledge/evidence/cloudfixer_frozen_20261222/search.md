# CloudFixer atıf taraması · 22 Aralık 2026

[Sonuç ve yöntem ayrımları](../../cloudfixer_frozen_review_20261222.md) · [Aritmetik denetim](means.csv) · [18 Kasım listesi](../cloudfixer_citation_review_20261118/search.md)

## Arama ve eleme

[Code] İleri atıflar için [ECCV yayını](https://doi.org/10.1007/978-3-031-72751-1_26) ile [arXiv kaydı](https://arxiv.org/abs/2407.16193) ayrı sorgulandı. Başlıkları küçük harfe çevirip harf ve sayı dışındaki karakterleri kaldırdım. Bir çalışmanın farklı sürümlerini tek başlıkta topladım.

| İşaret | Sorgu | Dönüş |
|---|---|---:|
| E | [OpenAlex, ECCV](https://api.openalex.org/works?filter=cites:W4403770401&per_page=100) | 25 |
| A | [OpenAlex, arXiv](https://api.openalex.org/works?filter=cites:W4406073732&per_page=100) | 1, E içinde |
| S | [Semantic Scholar, arXiv](https://api.semanticscholar.org/graph/v1/paper/ARXIV:2407.16193/citations?fields=title,externalIds,year,venue,url,openAccessPdf&limit=100) | 19 |
| Kontrol | [OpenCitations, ECCV](https://api.opencitations.net/index/v2/citations/doi:10.1007/978-3-031-72751-1_26) | 1, Point-Cache |

E ile S'nin kesişimi 17, birleşimi **27 farklı aday**. Kasım listesine göre yeni dört başlık LoTT-PC, L-ROPE, Drug-TTA ve Beyond Model Adaptation. LoTT-PC daha önce ek metin aramasıyla bulunmuştu. ECCV kaydındaki 26 atıf sayacı yerine indirilen 25 satırı kullandım. Google Scholar başlık sorgusu HTTP 403, Semantic Scholar'ın ECCV DOI sorgusu 404 döndürdü. Sayılar, küresel atıf toplamını temsil etmez.

[Paper/Open] 21 çalışmanın tam metninde CloudFixer adını veya Shim ve arkadaşlarının kaynakça kaydını doğruladım. Üçünde yayıncı kaynakçası veya Crossref kaydı yeterliydi (SMOTE3D, SAR, L-ROPE). İki tezin PDF erişimi doğrulama ekranında kaldığı için kasım kaydını korudum. APCoTTA bağlantısı açık kaldı. Böylece güncel belgeyle doğrulanmış **24 atıf** var. Doğrudan CF sınıflandırma doğruluğu bulduğum araştırma makaleleri ilk üç satırda. Bunların deney koşulları farklı. Tam metin erişilemediğinde ilgili yayında tablo bulunmadığını varsaymadım.

## 27 adayın her biri

Sayfalar bağlantıdaki belgeye aittir. T tabloyu, köşeli parantez o sürümün kaynakça numarasını gösterir. Doğrulama için erişilebildiğinde konferans metnini, gerektiğinde yazar sürümünü kullandım.

| Çalışma | Dizin | Atıf veya ölçüm | Karar |
|---|---|---|---|
| [Adapt-As-You-Walk Through the Clouds: Training-Free Online Test-Time Adaptation of 3D Vision-Language Foundation Models](https://ojs.aaai.org/index.php/AAAI/article/download/37888/41850) | E+S | T1–3, s. 5–6, 8 | Uni3D-Large üzerinde açıkça model güncellemesiz CF†. Aynı yayında bellek ve çıktı uyarlaması kıyasları. |
| [3D Test-Time Adaptation via Graph Spectral Driven Point Shift](https://openaccess.thecvf.com/content/ICCV2025/papers/Wei_3D_Test-time_Adaptation_via_Graph_Spectral_Driven_Point_Shift_ICCV_2025_paper.pdf) | E+S | T1–3, §4.4, [32] | Doğrudan CF satırı var. Ekte rakip için model öğrenme oranı belirtiliyor. GSDTTA içinde yalnızca GSGMA çıkarılan kol donmuş kaynak koşuluna uyuyor. |
| [SMART-PC: Skeletal Model Adaptation for Robust Test-Time Training in Point Clouds](https://raw.githubusercontent.com/mlresearch/v267/main/assets/bahri25a/bahri25a.pdf) | E+S | T1, s. 7 ve 10 | CF ve CF-O sayıları var. Özel kaynak eğitimi, BN veya ağırlık güncellemesi. Değerler önceki yayının yuvarlanmış sonuçlarıyla uyumlu. |
| [SATOR: Backpropagation-Free 3D Test-Time Adaptation via Sample-Adaptive Token Routing](https://arxiv.org/pdf/2610.21367) | E+S | T1–3, [20] | SATOR, donmuş ağırlıklar ve iç token erişimi. Resmî komut BN istatistiklerini sıfırlıyor. CF satırı yok. |
| [Revisiting Layer Normalization for Point Cloud Test Time Adaptation](https://openaccess.thecvf.com/content/WACV2026/papers/Yazdanpanah_Revisiting_Layer_Normalization_for_Point_Cloud_Test_Time_Adaptation_WACV_2026_paper.pdf) | E+S | §3.4, T1–3, [24] | LN-TTA etkin LayerNorm ölçeğini ve kaymasını değiştiriyor. Doğrudan CF satırı yok. |
| [Point-Cache: Test-time Dynamic and Hierarchical Cache for Robust and Generalizable Point Cloud Analysis](https://arxiv.org/pdf/2503.12150) | E+S | §2–4, [46] | Kaynak ağırlıkları sabit, akış belleği var. İlk çalışma yedi bozulmalı ModelNet-C. CF karşılaştırmasını sonraki Uni-Adapter çalışması veriyor. |
| [Adapting Point Cloud Analysis via Multimodal Bayesian Distribution Learning](https://arxiv.org/pdf/2603.22070) | E+S | §2, T1, [22] | BayesMM. Görsel-dil yöntemi, yedi bozulma, şiddet 2. |
| [Recovering Black-Box Point Cloud Models from Pose Shifts via Derivative-Free Optimization](https://arxiv.org/pdf/2610.34850) | E+S | T1, [44] | CanDO, sabit modelin çıktılarına erişerek poz düzeltir. Özel dönüş deneyi. |
| [MAMVI: 3D Test-Time Adaptation via Masked Multi-view Point Clouds](https://arxiv.org/pdf/2606.12939) | E+S | §3–4, [20] | MAMVI, BN ve LN öğrenilebilir afin parametrelerini güncelliyor. |
| [Low-Rank Test-Time Training for Pre-Trained Point Cloud Models](https://openaccess.thecvf.com/content/CVPR2026/papers/Ye_Low-Rank_Test-Time_Training_for_Pre-Trained_Point_Cloud_Models_CVPR_2026_paper.pdf) | E+S | Şekil 2, T1, [26] | LoTT-PC, özel kaynak eğitimi ardından LoRA parametrelerini optimize ediyor. |
| [L-ROPE: Tackling 3D Continual Test-Time Domain Shifts via LoRA Routing and Progressive Expansion](https://doi.org/10.1007/s11263-026-03148-9) | E | Yayıncı özeti ve kaynakça [26] | L-ROPE. Sürekli uyarlama ve dinamik LoRA. Tam tablo doğrulanamadı. |
| [Test-time adaptation for point cloud denoising under unseen noise](https://arxiv.org/pdf/2610.27410) | E+A+S | s. 3, 15, [32] | Görülmemiş gürültüleri giderme ve yüzey hatası. |
| [Test Time Adaptation Methods for Point Cloud Registration in Laparoscopic Surgery](https://arxiv.org/pdf/2608.02883) | E+S | s. 10, [25] | Laparoskopik 3B kayıt. Ölçüt hizalama hatası. |
| [Multi-level latent-diffusion adaptation for cross-region point cloud segmentation of ancient terraces](https://arxiv.org/pdf/2611.18033) | E+S | s. 37, kaynakça | Bölgeler arası teras segmentasyonu. PDF metninde Cloudfxer olarak çıkarılıyor. |
| [APCoTTA: Continual Test-Time Adaptation for semantic segmentation of airborne LiDAR point clouds](https://arxiv.org/pdf/2505.09971) | E+S | Açık | Havadan LiDAR segmentasyonu. arXiv v4 ve Crossref kaynakçasında Shim veya CloudFixer eşleşmesi doğrulanamadı. |
| [Geometry-Guided Diffusion SAR Point Cloud Denoising](https://doi.org/10.3390/rs18152458) | E | Yayıncı kaynakçası, [38] | SAR nokta bulutlarında gürültü giderme. |
| [SMOTE3D: Geometry‐ and color‐aware volumetric data augmentation for 3D fashion asset segmentation](https://doi.org/10.4218/etrij.2025-0458) | E | Yayıncı kaynakçası, Crossref | Moda nesnelerinin segmentasyonu ve veri artırımı. |
| [LiDAR remote sensing meets weak supervision: Concepts, methods, and perspectives](https://arxiv.org/pdf/2503.18384) | E+S | s. 36, [200] | LiDAR ve zayıf denetim taraması. |
| [CodeMerge: Codebook-Guided Model Merging for Robust Test-Time Adaptation in Autonomous Driving](https://arxiv.org/pdf/2505.16524) | E+S | s. 12, [32] | Otonom sürüş, model birleştirme. |
| [Beyond Model Adaptation at Test Time: A Survey](https://arxiv.org/pdf/2411.03687) | E | s. 26, [277] | Alan taraması. Ayrı bir sınıflandırma deneyi yok. |
| [A Survey on Self-Improving Test-Time Intelligence: Feedback-Driven Adapting, Learning, and Scaling at Inference](https://arxiv.org/pdf/2609.01679) | E | s. 24, 43, 67, [325] | Test zamanı öğrenme taraması. |
| [Two Simple Principles for Diffusion-Based Test-Time Adaptation](https://arxiv.org/pdf/2312.05274) | E+S | s. 11, [32] | Görüntü uyarlaması. |
| [Low-Cost Test-Time Adaptation for Robust Video Editing](https://arxiv.org/pdf/2507.21858) | S | s. 8, [25] | Video düzenleme. |
| [AdapTable: Test-Time Adaptation for Tabular Data via Shift-Aware Uncertainty Calibrator and Label Distribution Handler](https://arxiv.org/pdf/2407.10784) | S | s. 11, [46] | Tablo verisi. |
| [Drug-TTA: Test-Time Adaptation for Drug Virtual Screening via Multi-task Meta-Auxiliary Learning](https://raw.githubusercontent.com/mlresearch/v267/main/assets/shen25n/shen25n.pdf) | E | s. 10, kaynakça | İlaç sanal taraması. |
| [Robust and generalizable deep geometric representation learning for 3D point clouds](https://espace.etsmtl.ca/id/eprint/3869/1/BAHRI_Ali.pdf) | E | Önceki inceleme, s. 141 ve 188 | Bahri tezi SMART-PC tablosunu içeriyor. Bu taramada yeniden okunamadı. |
| [Backpropagation-free adaptation of vision transformers for robust and efficient 3D and 2D perception](https://espace.etsmtl.ca/id/eprint/4122/1/YAZDANPANAH_Moslem.pdf) | E | Önceki inceleme, s. 87 | Yazdanpanah tezi. Bu taramada yeniden okunamadı. Ayrı bir CF deneyi sayılmadı. |

## İleri atıf dizinleri dışında

[Code] [OpenAlex sözcük sorgusu](https://api.openalex.org/works?search=CloudFixer&per_page=100) 25 kayıt döndürdü. Ek sonuçlardan [4D nokta segmentasyonu](https://ojs.aaai.org/index.php/AAAI/article/download/39277/43238#page=7) metinde yöntemi Zhang ve arkadaşlarına atfediyor. [TTA taksonomisi](https://doi.org/10.2139/ssrn.7456938) için tam metin doğrulanamadı. Bunları, CloudFixer'ın kendi sürümlerini ve ECCV cildini ileri atıf toplamına eklemedim.

[Code] OpenAlex works üzerinde aşağıdaki altı ek sorguda sayfa sınırı 100 idi. 71 farklı kimlik, birebir başlık eşlemesinde **68 ayrı başlık** döndü. Önceki adaylarla örtüşüyorlar. Bunlar ilgi bakımından taranan başlıklar, tamamı okunan 68 yeni yayın anlamına gelmiyor.

| Arama ifadesi | Kayıt |
|---|---:|
| `"ModelNet40-C" AND "test-time adaptation"` | 31 |
| `"ScanObjectNN-C" AND "test-time adaptation"` | 26 |
| `"3D test-time adaptation"` | 37 |
| `"Point2Vec" AND "ModelNet40-C"` | 4 |
| `"test-time input adaptation" AND "point clouds"` | 4 |
| `"PointDA-10" AND "test-time adaptation"` | 7 |

[Paper/Open] Web, arXiv tam metni, konferanslar ve yazar depolarında CloudFixer, CloudFixer-O, ModelNet40-C, ScanObjectNN-C, PointDA-10, Point2Vec, frozen, test-time input adaptation ve backpropagation-free sözcüklerini birlikte aradım. Aşağıdaki yayınlarda doğrudan CloudFixer karşılaştırması doğrulamadım. Güncel sınıflandırma tablosu için ilgili olanları ek kontrol olarak değerlendirdim.

- [3DD-TTA, WACV 2025, T2–3](https://openaccess.thecvf.com/content/WACV2025/papers/Dastmalchi_Test-Time_Adaptation_of_3D_Point_Clouds_via_Denoising_Diffusion_Models_WACV_2025_paper.pdf), [Purge-Gate, ICCV 2025, §3.3.2, T2](https://openaccess.thecvf.com/content/ICCV2025/papers/Yazdanpanah_Purge-Gate_Backpropagation-Free_Test-Time_Adaptation_for_Point_Clouds_Classification_via_Token_ICCV_2025_paper.pdf) ve [SVWA, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Bahri_Test-Time_Adaptation_in_Point_Clouds_Leveraging_Sampling_Variation_with_Weight_WACV_2025_paper.pdf) sırasıyla girdi düzeltme, token eleme ve ağırlık güncelleyip ortalama örnekleridir.
- [BFTT3D, CVPR 2024, T1–2](https://arxiv.org/pdf/2403.18442) kaynak veriden prototipler çıkarıyor. [3D-BBDA, Kasım 2026 ön baskısı, T2–3](https://arxiv.org/pdf/2611.03588) PointNet ve GDANet üzerinde kara kutu çıktıları ve hedef prototipleri kullanıyor. İki yayın da hata yüzdesi bildiriyor. 3D-BBDA'nın 32,08 ve 29,62 ModelNet sonuçlarını doğrudan doğruluk olarak kullanma.
- [PTA, T4](https://arxiv.org/pdf/2604.21360), [CSA, Aralık 2026, T7](https://arxiv.org/pdf/2612.04958) ve [PGMC, ek T1](https://github.com/ConstantineWayne/PGMC/blob/main/Supplementary_for_PGMC.pdf) yedi bozulmalı aileyi ele alıyor. PGMC ayrıca [temiz kaynakla adaptör eğitimi ve bellek](https://github.com/ConstantineWayne/PGMC) istiyor. [AtlasEdit](https://arxiv.org/pdf/2612.00475) etiketli örnekler ve ağırlık değişimi kullanıyor. [ToCoTTA başvurusunun](https://openreview.net/forum?id=JNOzMBBlrn) birincil metnine erişilemedi. Başvuruya ait sayılar ve atıf ilişkisi karara dahil edilmedi.

## Tabloları tekrar denetlemek için

[Paper/Inference] [means.csv](means.csv) iki araştırma grubunun sekiz tablosundan 44 seçili satır ve 615 koşul hücresini özetler. `cf` [ECCV ana metni](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf), `cfs` [eki](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf), `uni` [AAAI ana metnidir](https://ojs.aaai.org/index.php/AAAI/article/download/37888/41850). Sayfalar PDF içinde 1'den başlar. CF, Uni3D-Large tablolarında † sürümüdür. CF-vote için T1'de K=5, T5 ve I1'de K=3 kullanıldı. T5 altı aktarım yönünü, diğer tablolar 15 bozulmayı içerir. Temiz veri dahil edilmedi.

1. Basılı ortalamayı ayrı sakla. Karşısındaki koşul yüzdelerini toplayıp hücre sayısına böl. Bu satıra ait ham tahminlerin ortalaması bilinmiyor.
2. Her satırdan aynı tablodaki CF satırını çıkar. Basılı değerlerden ve hücre ortalamalarından gelen farkı ayrı ver. Aynı sütunları karşılaştırıp yüksek, eşit ve düşük sayısını bul. Örneğin I3 DDA toplamı 1.022,00 ve CF toplamı 1.019,53. Fark 2,47 / 15 = 0,1647 puan.
3. Basılı iki ondalıklı hücreler ve iki ondalıklı ortalama arasındaki 0,01 puan civarındaki sınırı aşan uyumsuzlukları işaretle. T1'de 3DD-TTA ve T2'de CF† bu sınırı açıkça aşıyor. T3'te Point-Cache için 42,13 ile 42,1413 arasındaki küçük uyuşmazlık da korunuyor.

Dizinlerin daha sonraki değişiklikleri, tam metin erişim kısıtları ve farklı adlarla basılan sürümler kapsamı sınırlıyor. Yeni bir yayının bu değerlendirmeyi değiştirmesi için karşılaştırılan CloudFixer sürümü, kaynak ayarları ve ölçüm tablosu birlikte kontrol edilmeli.

[Code] Ana sayım için PDF metinlerini PyMuPDF ile okudum. Altı PDF sayfasında ikinci bir çıkarımla (pypdf) her satırın basılı ortalaması ve onu önceleyen 15 veya 6 sayının toplamını kontrol ettim. 44/44 eşleşti. Kritik tablo satırlarını görsel olarak da inceledim. Aşağıdaki SHA-256 özetleri indirilen PDF'lere aittir.

| PDF | SHA-256 |
|---|---|
| cf | `5d180bd056c3f20272751ec48f9b2f6f8c2b7f2e49421b4e09f8f19eaecdbba9` |
| cfs | `5c0656740cbcb066ec37d7ee367e854d5247ab482065c49e4ea5f86147954250` |
| uni | `147ba3b4a702443a1fbd2ed81a3d6cac6d1dcd8b05cc55f5909bae63d5af263d` |
