# Uni-Adapter, TDA ve Point-Cache ile doğruluk ve süre karşılaştırması

22 Aralık 2026 · [Yöntem ve özgünlük](geometry_originality_20261222.md) · [PM karşılaştırması](gsd_trajectory_attribution_20261025.md) · [Hesaplar ve tekrar sayımı](evidence/pm_geometry_cost_20261222/README.md)

**[Inference] Kısa karar.** Uni-Adapter'ın belirgin avantajı, Uni3D-Large zaten çalışıyorsa ek uyarlama maliyetinin düşük olması. ModelNet40-C'de kaynak hızının %94,23'ünü koruyor. Kendi kaynağına göre iki veri kümesinde de güçlü kazanç bildiriyor. D'nin DGCNN ve CurveNet ile son doğrulukları daha yüksek. Başlangıç modeli, metin girdisi, bellek, ön işleme ve donanım aynı olmadığı için bunun ne kadarı uyarlama yöntemine ait, bu sayılardan ayrıştırılamıyor. **Bizim D'yi Uni3D üzerinde ölçen bir satır yok.** Makaledeki 3DD-TTA ve CloudFixer† farklı yöntemler.

## 1. Aynı makalede, aynı Uni3D-Large ile

[Paper] [Tamjidi vd., AAAI 2026, Tablo 1–3 ve 5](https://ojs.aaai.org/index.php/AAAI/article/download/37888/41850#page=5) · [Ek ve veri ayrıntıları](https://arxiv.org/pdf/2511.15311#page=11). Tek NVIDIA RTX 4090, B1. 1.024 nokta, şiddet 5, 15 türün top-1 ortalaması, temiz ayrı. ModelNet40-C 2.468, ScanObjectNN-C 581 test nesnesi. Süreler [Tablo 5'te yalnız ModelNet40-C](https://ojs.aaai.org/index.php/AAAI/article/download/37888/41850#page=7) için var. Son sütun yayımlanan hızın tersi. Tek tek örneklerin gecikme dağılımı verilmemiş.

| Yöntem | ModelNet40-C % | Kaynağa fark (puan) | ScanObjectNN-C % | Kaynağa fark (puan) | Nesne/sn | 1.000 / hız (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Uni3D kaynağı | 59,15 | — | 38,07 | — | 39,19 | 25,52 |
| CloudFixer† | 56,09 | −3,06 | 34,43 | −3,64 | — | — |
| TDA | 63,63 | +4,48 | 40,62 | +2,55 | 36,02 | 27,76 |
| Point-Cache | 66,73 | +7,58 | 42,13 | +4,06 | 9,73 | 102,77 |
| **Uni-Adapter** | **69,70** | **+10,55** | **46,33** | **+8,26** | **36,93** | **27,08** |

[Paper/Inference] Bu düzende Uni-Adapter, TDA'dan **+6,07 / +5,71 puan** ve %2,53 daha yüksek işlem hızında. Point-Cache'e karşı **+2,97 / +4,20 puan** ve **3,80 kat** hız. Uyarlamasız kaynağın üstüne yaklaşık 1,56 ms/nesne ekliyor. Kaynakla fark ModelNet40-C'de 15/15, ScanObjectNN-C'de 14/15 türde olumlu. Scan LiDAR %8,61'den %4,81'e geriliyor. Graf üzerinde prototip etiketlerini düzeltmenin ek katkısı [Tablo 6](https://arxiv.org/html/2511.15311v1#Sx5.T6) ModelNet'te +1,22, Scan'de +1,21 puan. Tam kazancı yalnız bu işleme bağlamak hatalı olur.

[Paper/Open] ShapeNet-C için aynı tabloda TDA %59,43, Point-Cache %57,70 ve Uni-Adapter %62,41. Bizim aynı koşullu tam satırımız yok. 3DD-TTA ve CF†'ın bazı basılı ortalamaları hücrelerle tutmuyor. [Önceki yeniden hesap](cloudfixer_frozen_review_20261222.md) ve [yayımlanan hücreler](evidence/pm_geometry_cost_20261222/inputs.csv) ayrıntıları koruyor. Yukarıdaki Uni-Adapter, TDA, Point-Cache ve kaynak satırları yeniden doğrulandı.

## 2. Bizim tam testlerimiz

[Code/Run] 21 Aralık tarihli kısmi devrin ardından yerel `research/paired-final-20261220` dalında **iki veri kümesi de tamamlandı** (`7118875`). Bu incelemede 30 bozulma arşivinin özeti ve kararları yeniden hesaplandı. [Tam sonuçlar](evidence/pm_geometry_cost_20261222/full.csv) · [Tür başına doğru sayıları](evidence/pm_geometry_cost_20261222/correct.csv) · [Kaynakla giriş farkı ve yöntemler](evidence/paired_final_20261220/inference.py#L83-L147). Sabit ağırlıklarla nesne başına tek işlem, tohum 0. ModelNet40-C 37.020, ScanObjectNN-C 8.715 karar/yöntem/ağ. Şiddet 5 ve 15 tür aynı. Birebir aynı girdi dosyası, normalleştirme, eğitim veya sinir ağı varsayılmadı.

- **D** burada eşlenmiş girdi düzeninde gürültülü başlangıç, yüzey onaylı PCA, proximal SCD ve geç PM. [Önceki B96 ölçümünden](submit_controls_20261217.md) farklı bir koşu.
- **Sıfır PM** başlangıçtaki rastgele gürültü çekimini sıfırlıyor. **Sıfır t0** aynı yolun son çıktısını kullanıyor.
- **Koşullu** sıfır t0 ile hizalanmış girdi sınıfı ayrışırsa LION G'yi çağırıyor. G girişle aynı sınıftaysa giriş kararı, diğer durumlarda t0 geçerli. Bu karar akışında nesneler arası bellek yok.

| Veri / ağ | Kaynak % | CF30 % | D % | Sıfır PM % | Sıfır t0 % | Koşullu % |
|---|---:|---:|---:|---:|---:|---:|
| ModelNet / DGCNN | 63,64 | 71,41 | **71,93** | 70,77 | 70,54 | 69,37 |
| ModelNet / CurveNet | 68,93 | **75,88** | 74,77 | 74,09 | 74,13 | 73,14 |
| Scan / DGCNN | 55,07 | 57,51 | 52,04 | 58,28 | 57,91 | **58,57** |
| Scan / CurveNet | 53,08 | 57,84 | 51,43 | 58,55 | 58,67 | **59,12** |

### Son doğruluk ile uyarlamanın etkisini ayırmak

[Inference] Aşağıdaki ilk üç fark bizim ilgili satır eksi Uni-Adapter'ın basılı sonucu, yüzde puan. Son üç sütun kendi kaynağımıza göre yerel değişimi veriyor. Farklar yuvarlamadan önce hesaplandı. Aynı mimarideki değişim daha anlamlı. Kaynağın eğitim biçimi ve tavan etkisi nedeniyle bu değişimler de yöntemler arası nedensel etki vermez.

| Veri / ağ | D − Uni | Sıfır PM − Uni | Koşullu − Uni | D − kaynak | Sıfır PM − kaynak | Koşullu − kaynak |
|---|---:|---:|---:|---:|---:|---:|
| ModelNet / DGCNN | +2,23 | +1,07 | −0,33 | +8,29 | +7,14 | +5,73 |
| ModelNet / CurveNet | +5,07 | +4,39 | +3,44 | +5,85 | +5,16 | +4,22 |
| Scan / DGCNN | +5,71 | +11,95 | +12,24 | −3,03 | +3,21 | +3,50 |
| Scan / CurveNet | +5,10 | +12,22 | +12,79 | −1,65 | +5,47 | +6,04 |

[Inference] Örneğin Scan DGCNN'de kaynaklarımızın farkı 55,066 − 38,07 = 16,996 puan. D kendi kaynağına 3,029 puan kaybettirirken Uni-Adapter 8,26 puan kazandırıyor. Böylece başlangıçtaki yaklaşık 17 puanlık fark son doğrulukta +5,71 puana iniyor. Uni-Adapter kendi kaynağına göre bu iki ağdaki D'den ModelNet'te 2,26–4,70, Scan'de 9,91–11,29 puan daha fazla artış bildiriyor.

[Inference] Aynı sırada D eksi TDA +8,30 / +11,14 / +11,42 / +10,81 puan. D eksi Point-Cache +5,20 / +8,04 / +9,91 / +9,30 puan. Bunlar sistemler arası betimleyici farklar.

[Run] **Ek mimariler.** Tam ModelNet40-C, [B96 ayrı koşuda](evidence/submit_controls_20261217/full_s0_summary.csv) D, Point-MAE'de %71,76, Point2Vec'te %76,20 ve DGCNN'de %71,93. [Ayrı üç Scan ağı](evidence/pm_geometry_cost_20261222/scan_three.csv) için sıfır PM / koşullu sonuçları PointNeXt %58,28 / %58,50, Point-MAE %41,57 / %40,03 ve Point2Vec %59,75 / %61,97. Böylece Uni-Adapter'ın %46,33'ü **Point-MAE'yi 4,76 / 6,30 puan geçiyor**. Beş Scan ağının eşit ortalaması %55,29 / %55,64. Bunlar tek bir ortak dondurulmuş modelin sonuçları gibi kullanılmamalı.

### Fark nereden geliyor?

[Paper/Run/Inference] [Yayın Tablo 1 ve 3](https://ojs.aaai.org/index.php/AAAI/article/download/37888/41850#page=5) ile [yerel tür dökümü](evidence/pm_geometry_cost_20261222/correct.csv) farklı modelleri yan yana gösteriyor.

- **ModelNet Background** için Uni3D %70,21 → %78,32. DGCNN %24,47 → D %43,80. CurveNet %4,54 → D %32,41. D ciddi iyileşme sağlasa da Uni-Adapter'ın son doğruluğu 34,52 ve 45,91 puan daha yüksek. Koşullu CurveNet %9,36'da kalıyor. En büyük açık zaten ham kaynakta görülüyor.
- **ModelNet Gaussian** için Uni3D %54,01 → %65,52. DGCNN %75,04 → %88,70. CurveNet %76,94 → %88,45. D'nin farkı +23,18 ve +22,93 puan. D, Uni-Adapter'ın basılı hücrelerini ModelNet'te 8/15 ve 11/15, Scan'de 11/15 ve 10/15 türde geçiyor.
- **Scan Background** için Uni-Adapter %53,35, D %29,09 / %25,30. **Scan Uniform** için aynı sıra %35,28 ve %57,49 / %54,56. Ortalama tek başına hangi bozulmada hangi sistemin hata yapacağını göstermiyor.

## 3. Çalışma hızı

[Run/Inference] **ModelNet40-C'de tek nesne.** Yayımlanan 36,93 nesne/sn'yi bizim her oturumdaki $1000/\mathrm{ortalama\ ms}$ değerine böldüm. Aralıklar üç oturumun en küçük ve en büyük oranları. Bunlar güven aralığı veya algoritmanın aynı GPU'daki hızlanma katsayısı olarak kullanılamaz. [Ortalama, p95 ve hızlar](evidence/pm_geometry_cost_20261222/timing.csv). Aşağıdaki üç süre sütunu ms/nesne. Sıralama DGCNN ve CurveNet için ayrı.

| Yöntem | L4 r1, 42 ölçüm | A100 r5, 170 | A100 r6, 28 | Yerel nesne/sn | Uni hızı / yerel hız |
|---|---:|---:|---:|---:|---:|
| DGCNN D | 225,40 | 213,79 | 264,34 | 3,78–4,68 | 7,90–9,76× |
| DGCNN sıfır PM | 227,53 | 214,70 | 264,59 | 3,78–4,66 | 7,93–9,77× |
| DGCNN sıfır t0 | 217,16 | 210,21 | 262,88 | 3,80–4,76 | 7,76–9,72× |
| DGCNN koşullu | 536,92 | 462,13 | 829,05 | 1,21–2,16 | 17,07–30,62× |
| CurveNet D | 347,27 | 337,04 | 389,94 | 2,56–2,97 | 12,45–14,40× |
| CurveNet sıfır PM | 346,54 | 337,09 | 391,11 | 2,56–2,97 | 12,45–14,44× |
| CurveNet koşullu | 825,81 | 729,60 | 1.047,05 | 0,96–1,37 | 26,94–38,67× |

[Code/Run] Her türde önceden seçilmiş 16 nesne, toplam 240 B1 zamanlaması/yöntem/ağ. Oturumlar farklı bozulmaları ve bazı türlerde farklı nesneleri içeriyor. r6'nın daha uzun sürmesini GPU farkı olarak yorumlama. Yerel saatler ayrı tek örnek çağrılarını ölçüyor. [Uni-Adapter kodundaki CUDA olayları](https://github.com/Mehran-TAM/Uni-Adapter/blob/cf0d8b17aefccbb8860643a24f3df050c7c2d844/Uni_Adapter.py#L239-L294) veri GPU'ya aktarılmadan önce başlıyor ve sınıflandırma doğruluğu sayılmadan bitiyor. Yayınla aynı sürüm kullanıldığı kesinleşmedi. İki tarafın CPU, veri transferi ve ön işleme kapsamı birebir aynı kabul edilemez.

- [Inference] TDA'nın D'ye göre yayımlanan/yerel hız oranı DGCNN için 7,70–9,52×, CurveNet için 12,14–14,05×. Point-Cache için sırasıyla 2,08–2,57× ve 3,28–3,79×. Bu hesapta Uni-Adapter makalesindeki TDA ve Point-Cache ölçümleri kullanıldı.
- [Run] Aynı A100 r5 oturumunda DGCNN'de kaynak 6,22 ms, D 213,79 ms ve CF30 735,73 ms. CurveNet'te 130,38 / 337,04 / 860,29 ms. D, CF30'un işlem hızının sırasıyla 3,44 ve 2,55 katına çıkıyor. Ham kaynağa yaklaşık 208 ve 207 ms ekliyor. Uni3D'deki +1,56 ms ile kıyaslandığında maliyet sorunu belirgin. DGCNN sıfır PM → tek t0 bu oturumda yalnızca 4,50 ms kazandırıyor. Hız için ilk incelenecek yer tekrarlı geometri hesabı.
- [Run] [Bütün türleri aynı GPU'da ölçen 64 nesnelik ek panellerde](evidence/pm_geometry_cost_20261222/readouts.csv) üç tohum ve 2.880 bozuk girdi/panel. A100 Point2Vec D 251,67 ms, L4 Point2Vec D 282,95 ms, L4 DGCNN D 251,31 ms. Aynı hız oranları 9,29×, 10,45× ve 9,28×. Temizler süreye katılmadı.
- [Run] [A100 B96](submit_controls_20261217.md#süre-ve-bellek) toplam süre / girdi sayısı D için Point-MAE 94,30, Point2Vec 85,33 ve DGCNN 87,52 ms. Yaklaşık 10,60–11,72 nesne/sn. Bu oranlar toplu işlemin verimini gösteriyor. Üç ağ için yalnız geometri 83,82 ms/girdi. Toplu işte D, CF30'dan hızlı, CF10'dan biraz yavaş.
- [Run/Open] ScanObjectNN-C L4 B1 DGCNN / CurveNet sıfır PM 262,26 / 467,81 ms, koşullu 514,95 / 1.014,76 ms. Koşullu p95 1.206,53 / 2.321,04 ms. LION gerektiğinde maliyet artıyor. Uni-Adapter'ın bu veri kümesi için ayrı hızı verilmediği için Scan'e bir hız oranı taşımadım.

## 4. Erişim koşulları ve uygulama tercihi

**[Paper/Code, 26 Aralık 2026]** [Uni3D ön eğitimi, Uni-Adapter belleği ve diğer altı yöntem](tta_training_20261226.md). ShapeNet-C'de aynı temel modelin başlangıç doğruluğu %57,92. Uni-Adapter farkı +4,49 puan. Üç kümedeki kaynak ve Uni-Adapter ortalamaları 15 tür üzerinden doğrulandı.

| Yöntem | [Paper/Code] Kullandığı bilgi ve işlem | [Inference] Avantaj ve sınırlama |
|---|---|---|
| [Uni-Adapter](https://arxiv.org/html/2511.15311v1) | Donmuş nokta ve metin kodlayıcıları, sınıf metinleri, birden çok çevrimiçi prototip, grafla sözde etiket düzeltme. | Çok düşük ek süre, akıştan bilgi, sıfır örnekli kullanım. Uyumlu özellik uzayı ve bellek gerekiyor. Önceki yanlış etiketler sonraki kararları etkileyebilir. Düzeltilmiş XYZ üretmiyor. |
| [TDA, Karmanov vd., CVPR 2024, §3](https://openaccess.thecvf.com/content/CVPR2024/papers/Karmanov_Efficient_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2024_paper.pdf#page=4) | Pozitif ve negatif tahmin bilgisini önbelleğe alan görsel-dil yöntemi. 3B sayılar Tamjidi vd. uyarlamasından. | Benzer hız, Uni-Adapter'a göre daha düşük doğruluk. Önbelleğe kabul ve güvenilirlik eşiklerine bağlı. |
| [Point-Cache, Sun vd., CVPR 2025](https://arxiv.org/pdf/2503.12150) | Global özelliklere ek olarak yerel yama merkezlerini saklıyor. | Ayrıntılı yerel arama mümkün. Uni-Adapter deneyinde yüksek ek süre, yerel özellik erişimi gerekiyor. Orijinal makalenin farklı bozulma düzenini bu tabloya taşımadım. |
| [BayesMM, Zhu vd., CVPR 2026, Tablo 1 ve 6](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhu_Adapting_Point_Cloud_Analysis_via_Multimodal_Bayesian_Distribution_Learning_CVPR_2026_paper.pdf#page=5) | Metinsel ve geometrik sınıf dağılımlarını çevrimiçi birleştiriyor. | Kendi **7 tür, şiddet 2 ModelNet-C** deneyinde Uni3D %69,69 → hiyerarşik Point-Cache %74,63 → BayesMM %76,56. [Ayrı ModelNet40 hız deneyinde](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhu_Adapting_Point_Cloud_Analysis_via_Multimodal_Bayesian_Distribution_Learning_CVPR_2026_paper.pdf#page=8) RTX 3090 B1 için 7,77 / 7,69 / 7,45 nesne/sn. Farklı protokolde Point-Cache maliyeti bile değişiyor. |
| D / sıfır PM ve t0 | Donmuş XYZ önseli, gözlem ve donmuş sınıflandırıcının tahminleri. Metin prototipi veya önceki test örneği gerekmiyor. | Nesneler arası karar belleği olmadan çalışıyor. Düzeltilmiş geometriyi farklı ağlara verebilir. Ek önsel, tekrarlı denoiser ve komşu arama gerekiyor. Kaynak alanla uyuşmayan geometrinin kaybı ve yüzey varsayımı belirgin sınırlar. |
| Koşullu XYZ + LION | Ayrışmada ikinci bir üretici yol ve ek sınıflandırma. | Scan'de iki ağda CF30'dan daha yüksek ortalama, ModelNet'te daha düşük. Ek ağırlıklar ve değişken gecikme özellikle p95 bütçesini zorlaştırıyor. |

**[Code/Open] B1 ile geçmişsiz kullanım ayrılmalı.** Uni-Adapter'ın [test döngüsü](https://github.com/Mehran-TAM/Uni-Adapter/blob/cf0d8b17aefccbb8860643a24f3df050c7c2d844/main_test-time.py#L66-L95) her bozulmaya ayrı, sırası karıştırılmamış yükleyici açıyor. [Bellek](https://github.com/Mehran-TAM/Uni-Adapter/blob/cf0d8b17aefccbb8860643a24f3df050c7c2d844/Uni_Adapter.py#L218-L293) başlangıçta sıfırlanıyor, mevcut örnek son karardan önce ekleniyor. Bu düzen önceden görülmemiş bir tek nesne veya karışık akış performansını ölçmüyor. [Kod ayarı](https://github.com/Mehran-TAM/Uni-Adapter/blob/cf0d8b17aefccbb8860643a24f3df050c7c2d844/utils/hyperparams.py) β=150, makale β=10. Denklem 13 ile koddaki olasılık birleştirmesi arasında da fark var. [Önceki kaynak denetimi](papers/cloudfixer_foundation_comparisons_20261118.md). Sıra duyarlılığının büyüklüğü ve bellekten doğan zararın miktarı açık.

**[Inference/Open] Karar ve ayırt edici deney.** Uyumlu bir Uni3D modeli, metin ve geçmiş örnekler mevcutsa düşük gecikme için ilk kıyas Uni-Adapter olmalı. Yalnız XYZ ve sabit bir kapalı sınıf modeli sunuluyorsa D ve sıfır PM'nin kullanım koşulları daha uygun. Ortak testte aynı Uni3D-Large, aynı metinler, ön işleme ve örnekler, aynı GPU ve zaman sınırları altında kaynak, D, sıfır PM, Uni-Adapter ve Point-Cache çalıştırılmalı. Bellek için her örnekte sıfırlama, tür başına sıfırlama ve karışık akış ayrı raporlanmalı. Sabit ve birden çok rastgele sırada ilk örnek, ilk 32, tüm akış, doğruluk artışı, ortalama, p50, p95, nesne/sn ve tepe bellek ölçülmeli. Ortak koşulda D'nin üstünlük veya süre iddiası bu ölçümlerle değişebilir. Bu analiz mevcut sonuçların yeniden sayımıyla sınırlıdır.
