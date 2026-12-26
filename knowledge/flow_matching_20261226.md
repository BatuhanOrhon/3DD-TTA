# Flow Matching ile 3B test zamanı adaptasyonu

**26 Aralık 2026 · 3DD-TTA tez araştırması** · Literatür incelemesi ve uygulanabilirlik değerlendirmesi

**[User report/Inference/Open] [26 Aralık tarihli yöntem eki](flow_matching_guidance_20261226.md)** seçili adımlarda proksimal SCD ile hız yönlendirmesini önceliklendiriyor. Bölüm 13'teki gürültü tahminini koruyan güncelleme karşılaştırma kolu olarak sürüyor. Ek, eğitilmiş modelleri ve CloudFixer'ın gerçek eğitim bölümünü de inceliyor. [Dört ek kaynak](evidence/flow_matching_20261226/guidance.bib) ilk 60 kayıttan ayrı tutuldu.

**[User report/Inference, 26 Aralık 2026]** [Tek uzun eğitim kısıtında güncel sıra](flow_matching_pilot_20261226.md). Bölüm 12'deki C yolu, temiz eğitim nesnelerinden üretilen gürültü ve eğimle ilk ince ayar adayı oldu. B yolunun ayrı eğitimi kaynak bulunursa karşılaştırma için korunuyor.

## 01 · Araştırma kararı

**[Paper/Inference/Open] Veri kümesi ve görev kısıtını kaldırınca iki ayrı sonuç çıkıyor.** 3B nokta bulutlarında test girdisine göre FM çözümünü değiştiren çalışmalar var. [UBone3D](https://arxiv.org/pdf/2609.11506#page=9) son şekli kestirip hız alanına gözlemden gelen bir düzeltme ekliyor. [MRFM](https://arxiv.org/pdf/2611.20879#page=4) yerel adım sayısını optimize ediyor. Önceki geniş “test anında uyarlama” ifadesi bu iki işlemi kapsıyordu. Dağılım kaymasını azaltmak için FM'yi doğrudan bir 3B nokta bulutu TTA yöntemi olarak değerlendiren çalışma doğrulanmadı. [Tarama ölçütleri ve sınırlar](#veri-kümesi-kısıtı-olmadan-3b-tta).

**[Open] Tezdeki sınıflandırma deneyinin doğrudan bir emsalini bulamadım.** ModelNet40-C veya ScanObjectNN-C gibi yaygın bozulma testlerinde, etiketsiz tek nesnenin XYZ koordinatlarını öğrenilmiş FM hız alanı ve gözleme bağlı geometrik düzeltmeyle uyarlayan, sınıflandırıcısı ve normalizasyonu sabit, örnekler arasında durum taşımayan bir sınıflandırma çalışması aradım. Bu özellikleri tek çalışmada birleştiren bir deney bulamadım. Daha geniş 3B nesne sınıflandırması taramasında da FM temelli bir TTA sonucu doğrulayamadım. Özgünlük iddiası ancak bu kapsam belirtilerek tartışılabilir.

| Soru | Bulguların izin verdiği yanıt |
| --- | --- |
| FM daha önce TTA için kullanıldı mı? | Evet. [TTA-Flow](https://arxiv.org/pdf/2606.18876#page=4) OCT girdisini, [Flow-TTA](https://doi.org/10.1016/j.patcog.2026.115385) görsel özellikleri uyarlar. İsimleri benzer iki ayrı çalışma. |
| 3B veride FM ile testte optimizasyon var mı? | Evet. [MRFM](https://arxiv.org/pdf/2611.20879#page=7) adım bütçesini değiştiriyor. [RAP](https://arxiv.org/pdf/2512.01850#page=6) kayıt sırasında rijitlik kısıtı uyguluyor. |
| Bozulmuş 3B ölçümün düzeltilmesi tanımaya yardım eder mi? | Belirli koşullarda evet. [A2CFlow](https://arxiv.org/pdf/2612.10841#page=6) segmentasyonda, [C-LaV](https://github.com/USTC-SPIN/CLaV) yer tanımada kanıt sağlıyor. |
| Bizde hazır uygulanabilir mi? | Mevcut gürültü tahmincisini farklı koordinatlarda kullanabiliriz. Öğrenilmiş yeni bir FM önselini göstermek için uygun ağırlıklar veya kaynakta eğitim gerekir. |

**[Inference] Önerim** mevcut Sıfır XYZ PM referansını korumak. Araştırma sorusu, gözleme bağlı bir akışın **temiz şekli daha az bozarak aynı doğruluğu daha az ağ çağrısıyla** sağlayıp sağlayamadığı olmalı. En belirleyici karşılaştırma aynı veriyi gören doğrudan düzeltici, kısa difüzyon ve gerçek FM arasında yapılır. Bu raporda yeni model eğitimi veya GPU sonucu yok.

[Tarama sorguları](evidence/flow_matching_20261226/queries.csv) · [Bibliyografik kayıtlar](evidence/flow_matching_20261226/records.csv) · [BibTeX](evidence/flow_matching_20261226/references.bib) · [Mevcut referans](current_baseline.md)

## 02 · Tarama nasıl yapıldı?

**[Paper] Kapsam.** 26 Aralık 2026 kesiti için önce görev adından bağımsız olarak akışın ne öğrendiğini ve test örneğinin işlemi nasıl değiştirdiğini aradım. Sonra 3B nokta bulutu sınıflandırmasını, LiDAR segmentasyonu ve yer tanımayı, geometrik ters problemleri, görüntü ve robotik TTA çalışmalarını ayırdım. Yazarların kullandığı TTA terimiyle yöntemlerin işlevsel benzerliğini ayrı kaydettim.

**[Code] Tekrarlanabilir sorgular.** [OpenAlex](https://openalex.org/) üzerinde belirtilen tarihe kadar 28 ayrı `search` sorgusu, 227 sorgu-kayıt eşleşmesi ve OpenAlex kimliğine göre 160 tekil kayıt elde ettim. Her sorguda en fazla 100 sonuç istendi. En uzun liste 64 kayıttı. [Sorgu dosyası](evidence/flow_matching_20261226/queries.csv) tam ifadeyi, tarih filtresini, sayıyı ve URL’yi, [kayıt dosyası](evidence/flow_matching_20261226/records.csv) başlık ve kimliklerle hangi sorgularda sonuç alındığını saklıyor. Bir ön baskı ve dergi makalesi farklı kimliklerde bulunabilir.

| Seçilen sorgular | Eşleşme | Yorum |
| --- | ---: | --- |
| Q01 / Q02 · FM / Rectified Flow + test-time adaptation + point cloud | 64 / 23 | Başka bir yöntemi kaynak göstermek bile eşleşme doğuruyor. |
| Q03 / Q04 · FM / Rectified Flow + ModelNet40-C | 2 / 0 | [ProtoGDA](https://arxiv.org/pdf/2604.03154#page=1) grafik aktarımı, [PointAlign](https://openaccess.thecvf.com/content/CVPR2026/papers/Su_PointAlign_Feature-Level_Alignment_Regularization_for_3D_Vision-Language_Models_CVPR_2026_paper.pdf#page=4) eğitimde token hizalaması. |
| Q05 / Q11 · FM / Rectified Flow + ScanObjectNN-C | 0 / 0 | İsim ve yazım varyantlarına duyarlı sonuç. |
| Q06 / Q16 · FM + TTA + LiDAR / 3D segmentation | 38 / 3 | A2CFlow ve S2D2 gibi yakın çalışmalar bu kanaldan da bulundu. |
| Q08–10, Q12, Q14, Q18, Q27 | Her biri 0 | CloudFixer, 3DD-TTA, GSDTTA, PointDA-10 ve dar görev ifadeleri. |

**Tamamlayıcı arama.** arXiv başlık, özet ve metin aramaları, yayıncı sayfaları, CVF, MICCAI, OpenReview, yazar depoları ve atıflar tarandı. `conditional flow matching`, `rectified flow`, `test-time training`, `input adaptation`, `purification`, `corruption`, `restoration`, `flow prior`, `point cloud classification` ve veri kümesi adları çaprazlandı. Bu kaynaklar OpenAlex sayısına eklenmedi. [Kaynakça](evidence/flow_matching_20261226/references.bib) metinde tartışılan 60 akademik çalışmayı içeriyor. Teknik açıklama ve patent metni ayrıca bağlantılı. İlgili adaylarda yöntem bölümü, deney verisi, testte güncellenen değişken ve çıktı ölçütüne bakıldı.

**[Paper] İki çalışmayı neden eledim?** [DriveFlow, s. 1–2](https://arxiv.org/pdf/2511.18713#page=1) RGB eğitim görüntülerini değiştirerek 3B dedektörü güçlendiriyor. [Zhang vd., s. 1 ve 4](https://arxiv.org/pdf/2609.13823#page=4) mahremiyet için şekli diğer sınıfa taşıyor. İkinci hedef bizim korumak istediğimiz sınıf kimliğiyle çelişiyor.

**Sınır.** Bu bir kapsam taramasıdır. 160 kaydın tamamı tam metin okumayı gerektirmedi. Başlık taramasını seçili tam metin kontrolleri izledi. İndeks gecikmesi, farklı adlandırmalar ve kapalı tam metinler nedeniyle sıfır sonuç yokluk ispatı sağlamaz. [Paper] yayın bulgusunu, [Code] kaynak incelemesini, [Run] mevcut deneyleri, [Inference] çıkarımı, [Open] yanıtlanmamış soruyu gösterir.

### Üç bozulma kıyasına odaklı ek tarama

**[Paper/Open, 26 Aralık 2026]** Aşağıdaki üç ölçütün birlikte karşılandığı bir yayın doğrulanmadı. Sadece bir veri kümesinin sonuç tablosunda yer alması yeterli kabul edildi. Ağın donmuş olması, çevrimiçi güncellenmesi veya SCD kullanımı ön koşul yapılmadı.

1. Görev, 3B nokta bulutundan nesne sınıflandırma.
2. Testte giriş, özellik, model veya çözüm süreci uyarlanırken öğrenilmiş bir Flow Matching ya da Rectified Flow alanı kullanılıyor.
3. ShapeNet-C, ModelNet40-C veya ScanObjectNN-C üzerinde bozulma altındaki sınıflandırma sonucu raporlanıyor.

**[Code]** [12 ek OpenAlex sorgusu](evidence/flow_matching_20261226/benchmark_queries.csv) ve [45 tekil OpenAlex kimliği](evidence/flow_matching_20261226/benchmark_records.csv). 83 eşleşme var. İlk taramayla üç ortak kimlik ve aynı yayının farklı kayıtları bulunduğundan kimlik sayısı bağımsız çalışma sayısı olarak kullanılamaz. B01–03'te FM terimleri ModelNet40-C ile iki, ShapeNet-C ve ScanObjectNN-C ile sıfır kayıt getirdi. B04–06 ters yönden TTA, test zamanı eğitimi ve arıtmayı aradı. Sırasıyla 33, 19, 26 eşleşme ve birleşimde 42 kimlik var. B12 doğrudan üç koşulun terimlerini birlikte aradığında sıfır kayıt verdi. Başlık taraması, seçili tam metinler, arXiv ve konferans aramalarıyla birlikte yorumlandı. İndeks kapsamı ve adlandırma değişebilir.

**[Paper]** İki sözcük eşleşmesinde de FM atıf olarak geçiyor. [ProtoGDA](https://arxiv.org/abs/2604.03154) grafikler arasında alan uyarlıyor. [PointAlign](https://openaccess.thecvf.com/content/CVPR2026/papers/Su_PointAlign_Feature-Level_Alignment_Regularization_for_3D_Vision-Language_Models_CVPR_2026_paper.pdf#page=3) eğitimde özellikleri hizalıyor. [3DD-TTA, Tablo 1–3](https://arxiv.org/pdf/2411.14495#page=6) üç kıyası da difüzyon ve seçici Chamfer ile ele alıyor. [MRFM, Tablo 1](https://arxiv.org/pdf/2611.20879#page=6) testte FM adım sayısını PU1K ve PUGAN üzerinde nokta yoğunlaştırma için uyarlıyor. [AnchorFlowNet, Tablo 5](https://arxiv.org/pdf/2612.12213#page=7) ScanObjectNN test taramalarını seyrelterek yoğunlaştırmayı ölçüyor. Bu son deney ScanObjectNN-C sınıflandırmasına karşılık gelmiyor.

**[Inference]** Savunulabilir araştırma sorusu, gözleme dayalı hız düzeltmesinin bu üç kıyasta doğruluk, temiz kararların korunması ve çağrı maliyetini nasıl etkilediği. Mevcut tarama öncelik ispatı sağlamıyor.

### Veri kümesi kısıtı olmadan 3B TTA

**[Open, 26 Aralık 2026]** Sınıflandırma, segmentasyon, tespit, kayıt, tamamlama ve yoğunlaştırma dahil olmak üzere kaynak ile test verisi arasındaki dağılım farkına karşı uyarlamayı aradık. Test örneğinden veya akışından gelen sinyal, öğrenilmiş FM ya da Rectified Flow aracılığıyla girdiyi, özellikleri, çözüm sürecini veya modeli uyarlamalı. Sınıf etiketi, belirli bir kıyas, ağ ağırlıklarının değişmesi veya makalede TTA kısaltmasının geçmesi şart koşulmadı. Gözleme bağlı üretim ve örnek başına optimizasyonu ayrıca işaretledik.

**[Code/Paper]** [Üç OpenAlex başlık ve özet sorgusu](evidence/flow_matching_20261226/field_queries.csv) sırasıyla FM ve TTA, FM ile nokta bulutu veya LiDAR'da test zamanı, son olarak aynı 3B veride uyarlama veya dağılım kayması terimlerini aradı. 12 + 10 + 6 eşleşme, [26 tekil OpenAlex kimliği](evidence/flow_matching_20261226/field_records.csv). Bunlar arama sonuçları. İlgili adayların yöntemleri ve deneyleri arXiv, konferans ve ek tam metin aramalarıyla kontrol edildi. İndeks ve terim kapsamı sınırlı.

**[Paper/Inference]** Üç sorgunun ortak kaydı [Generative Semantic Scene Completion, s. 1](https://arxiv.org/pdf/2608.26737#page=1) ek test uyarlaması uygulamadığını belirtiyor. Çoklu görüş işlemi test zamanı veri artırımı. [AGuide, s. 5](https://arxiv.org/pdf/2603.13919#page=5) hız ağlarını çıkarımda kaldırıyor. Ters yönden, [Hatem vd.](https://arxiv.org/abs/2308.16484) yoğunlaştırmada, [PointMAC](https://arxiv.org/abs/2510.10365) tamamlamada test örneğine meta-öğrenmeyle uyarlanıyor. Bu deneylerde FM kullanılmıyor.

## 03 · Flow Matching neyi öğreniyor?

**[Paper] Bir nokta hangi yönde hareket etmeli?** Bir nesneyi aynı sayıda satırı olan iki bulutla temsil edelim. Başlangıç `A`, istenen temiz son durum `B`, varsa gözlem `y` olsun. Önce hangi satırın hangisine bağlandığını belirleyelim. Basit doğrusal örnekte zaman `s` sıfırdan bire ilerler.

- Ara durum `Z(s) = (1−s) A + s B`. Her eşlenmiş çiftin hedef hızı `U = B−A`.
- Eğitimde rastgele `s` çekilir. Ağ `vθ(Z(s),s,y)` üretir ve ortalama `||vθ − U||²` küçültülür. Koşulsuz ağda `y` verilmez. Bu kaybı hesaplamak için her eğitim örneğinde bir ODE çözmek gerekmez.
- Testte `B` bilinmez. Bir Euler adımı `Z(s+h) = Z(s) + h vθ` verir. Doğrusal yol için o andaki temiz uç tahmini `q = Z(s) + (1−s) vθ` olur. Bu tahmin birden çok olası son şeklin ortalamasına yaklaşabilir.

[Lipman vd., §3, Teorem 1–2 ve §4](https://arxiv.org/pdf/2210.02747#page=3) koşullu hedeflerle marjinal alanın nasıl öğrenildiğini gösterir. Buradaki “koşullu” sözcüğü eğitimde çiftin bilinmesini de ifade edebilir. Ağa testte de gözlem vermek ayrı bir tasarım kararıdır. [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) farklı yollar ve parametreleştirmeler için başvuru kaynağıdır.

**[Paper/Inference]** Koşullu hedefi öğrenen ideal ağ, aynı ara duruma ulaşabilen farklı çiftlerin hızlarını koşullu beklentiyle birleştirir. Böylece tahmin edilen hız alanı boyunca çözülen diferansiyel denklem (ODE), uygun koşullarda istenen ara dağılımları izler. Çift başına çizilen yol ile tahmin edilen alanın ürettiği yörünge bu yüzden farklı olabilir.

### Düz çizgili eğitim neden bir adımı garanti etmez?

**[Inference]** Bir boyutta aynı `A=0` başlangıcından eşit olasılıkla `B=−1` veya `B=+1` hedefi gelsin. Hedefi ayırt eden ek bilgi yoksa başlangıçtaki karesel hatayı en aza indiren hız tahmini sıfırdır. Tek Euler adımı tam ortada kalır. Nokta bulutunda eksik bir sandalye ayağının nerede olması gerektiği benzer biçimde belirsiz olabilir. Bu örnek, tüm rastgele başlangıçlı akışlara dair bir imkânsızlık sonucu vermez.

**[Paper]** [Liu, Gong ve Liu, Algoritma 1](https://arxiv.org/pdf/2209.03003#page=6) Rectified Flow ve modelin ürettiği yeni uç çiftleriyle tekrar eğitilen ReFlow’u tanımlar. [Geng vd., §4](https://arxiv.org/pdf/2505.13447#page=3) MeanFlow’da bir zaman aralığının ortalama hızını ayrıca öğrenir. Tek adımlı güçlü bir model için bu tür ek eğitimin maliyeti hesaba katılmalı.

**Kavram ayrımı.** [PointFlow](https://arxiv.org/pdf/1906.12320#page=3) sürekli normalleştirici akışları olabilirlik temelli eğitir. “Scene flow” zaman içinde fiziksel hareketi belirtir. ODE kullanımı, model adında “flow” geçmesi veya bir yer değiştirme vektörü üretmek tek başına FM eğitimi kanıtı sağlamaz.

## 04 · Nokta bulutlarında eşleştirme sorunu

**[Inference]** Aynı üçgenin köşelerini iki dosyada farklı sırayla tutmak şekli değiştirmez. Oysa satır satır `B−A` hesabı köşeleri birbirine sürükleyebilir. Yalnız sırası ters çevrilmiş `A=(−1,+1)` ve `B=(+1,−1)` için ara durumda iki nokta da sıfıra düşer. Doğru eşleştirmede hız sıfır olur. Permütasyonla eşdeğişen bir ağ, yanlış kurulmuş eğitim hedeflerini kendiliğinden düzeltmez.

| Düzey | Hangi kararı veriyoruz? | Tez açısından sonuç |
| --- | --- | --- |
| Dağılım | Hangi başlangıç örneği hangi bitiş örneğine bağlanıyor? | Aynı kaynak şekilden üretilen bozuk ve temiz örneklerin nesne kimliğini koru. |
| Tek nesne | Başlangıçtaki hangi nokta hangi hedefe gidiyor? | Korunmuş nokta kimliklerini kullan. Eksik ve eklenmiş noktalarda başka eşleme gerekir. |
| Testte gözlem | Önerilen temiz şeklin neresi güvenilir ölçümle uyuşuyor? | SCD çiftleri her aşamada değişebilir. Bunlar eğitimdeki gerçek eşleme olarak kabul edilemez. |

**[Paper] Optimal taşımanın üç anlamı.** [Lipman vd., §4](https://arxiv.org/pdf/2210.02747#page=5) belirli bir hedefe koşullu Gauss yollarını inceler. [Tong vd., §3.2.3](https://arxiv.org/pdf/2302.00482#page=7) ve [Pooladian vd., §3](https://arxiv.org/pdf/2304.14772#page=4) başlangıç ve hedef örneklerini küçük gruplarda eşleştirir. Bir nesnenin kendi noktaları arasındaki atama problemi bu iki yapıdan ayrıdır. [Hertrich vd.](https://arxiv.org/abs/2505.19712) doğrultma ile optimal taşıma arasındaki eşdeğerlik için güçlü koşullar gerektiğini karşı örneklerle açıklar.

**[Paper] En öğretici deney.** [Hui vd., ICLR 2025, §4–5 ve Tablo 1](https://arxiv.org/pdf/2502.12456#page=10) nokta ile gürültü arasındaki yaklaşık optimal atamayı çevrimdışı hazırlar. Daha kısa yollar başlangıçtaki hız alanını öğrenmeyi zorlaştırabiliyor. 100 adımlı üretim incelemesinde yaklaşık optimal eşlemeye bir miktar rastgelelik karıştırmak, iki uç tercihten de iyi sonuç verebiliyor. Bildirilen yaklaşık β=0,2 bir ShapeNet bulgusu. Tez için hazır bir katsayı sunmuyor.

**[Paper/Inference]** [Cheng vd., §3.2–3.3](https://arxiv.org/pdf/2503.10636#page=4) koşulu yok sayan mini-batch OT’nin koşullu başlangıç dağılımını bozabileceğini gösterir. Örneğin, bir sandalye gözlemini başka bir temiz şekle sırf ulaşım maliyeti düştüğü için bağlamak sınıf bilgisini bozabilir. İlk eğitim için kaynak nesnenin kendi eşini ve varsa nokta kimliğini seçerim. Eksik bölgelerde dengeli bire bir atamayı zorlamak yerine kısmi eşleme veya kapsama terimini ayrı bir deney yaparım.

## 05 · FM’yi doğrudan uyarlamada kullananlar

### TTA-Flow · Girdiyi testte kaynak görünümüne taşıma

**[Paper]** [Hucke vd., §2–3, Denklem 2–5](https://arxiv.org/pdf/2606.18876#page=4) yüksek kaliteli OCT verisinden bir FM ağı eğitir. Referans yörüngelerin yoğunluk histogramlarını önceden hesaplar. Yeni test kesitinin histogramını seçilen ara noktaya hizalar ve kalan yörüngeyi tamamlar. Ağın açık zaman girdisi almayan sürümünü de inceler. [Yazarlar s. 2’de](https://arxiv.org/pdf/2606.18876#page=2) son görevleri 3B→3B ve 3B→2B olarak tanımlıyor. [Deney düzeninde](https://arxiv.org/pdf/2606.18876#page=5) FM aşaması 224 × 224 boyutunda **B-scan** işler. Verinin hacimlerden gelmesi ve GA ölçümünde 3B’den 2B’ye çalışan bir model kullanılması, FM işlemini 3B XYZ taşımaya dönüştürmez.

| RETOUCH, ortalama Dice | Ham | DDA | Standart FM | TTA-Flow, zaman girdisiz |
| --- | ---: | ---: | ---: | ---: |
| Cirrus → Spectralis | 39,1 | 40,3 | 50,8 | 58,6 |
| Topcon → Spectralis | 40,0 | 34,1 | 48,3 | 51,0 |

[Tablo 1 ve Şekil 3](https://arxiv.org/pdf/2606.18876#page=6) · [Yazar kodu](https://github.com/Veit21/tta-flow). Standart FM’ye göre +7,8 ve +2,7 Dice puanlık farklar birden çok tasarım değişikliğini içeriyor. Toplam 100 adımlık referans ızgarası, başlangıç zamanı için tarama ve koşulsuz ağ ayrıntıları önemli. Bu bulgu sabit bir başlangıcın her bozulmada uygun olduğunu göstermiyor. Test etiketleriyle zaman seçmek tezde bağımsız teyidi bozar.

### Flow-TTA · Özellik düzeltme ve çevrimiçi bellek

**[Paper]** [Wang vd., yayıncı özeti ve Methodology](https://doi.org/10.1016/j.patcog.2026.115385) CLIP ve X-CLIP özelliklerini metinden başlatılan, zamanla güncellenen prototiplere göre koşullu FM ile düzeltiyor. Küçük düzeltici ve prototip durumu testte değişiyor. Tek adımlı özellik düzeltmesi, uyarlamanın tüm maliyetini tek ağ çağrısına indirmiyor. [Proje deposu](https://github.com/LiwenWang919/Flow-TTA). DOI kaydı Kasım 2026’da açılmış, basılı sayı Mayıs 2027 tarihli. Burada erişilen yayıncı bölümleriyle sınırlı bir değerlendirme var.

### Aynı terimin farklı kullanımları

- [RA-VLA, §3.2](https://arxiv.org/pdf/2608.25585#page=3) erişilen örneklerle bir eylem politikası koşulluyor. [Verify, Act, Distill, s. 2](https://arxiv.org/pdf/2610.14885#page=2) başarılı denemeleri FM kaybıyla eylem modelinin LoRA parametrelerine aktarıyor. İkisi de robot eylemi üretiyor.
- [SymmAdapt, Faz II–III](https://papers.miccai.org/miccai-2026-sat/paper/SASHIMI_013.pdf#page=4) etiketsiz hedef örnekleri ve sentetik kaynaklarla yeniden eğitim yapıyor. [Huang vd., §3](https://arxiv.org/pdf/2610.30685#page=3) ara alanlar üzerinden kademeli aktarım öğreniyor. Bu veri erişimi, bir defa görülen tek nesneden daha zengin.

## 06 · 3B veride yakın çalışmalar

### 1. MRFM, test sırasında gerçekten bir değişken optimize ediyor

**[Paper]** [Shang vd., ön baskı, §3.2, s. 4–5](https://arxiv.org/pdf/2611.20879#page=4) önceden eğitilmiş FM ağını sabit tutuyor. Seyrek giriş yamaları için adım sayısını sürekli bir değişkenle temsil ediyor. Geçici çözümleri gözlem, yerel yüzey ve aralık bilgisiyle değerlendiriyor. Seçilen bütçeyi tam sayıya çevirip son çözümü yeniden hesaplıyor. Dolayısıyla son çözümün çağrı sayısı, optimizasyon ve geri yayılım maliyetini içermiyor.

[PU1K ve PUGAN, Tablo 1, s. 6–8](https://arxiv.org/pdf/2611.20879#page=7). Yazarlar ortalaması yama başına 16,48 olan aynı adım sayılarını 10 kez karıştırıyor. Doğru yamaya bütçe verme geometrik hatayı düşürüyor. Bu, **3B nokta bulutunda test sırasında FM çözücüsü uyarlanmış mı** sorusuna olumlu yanıt. Sınıflandırma altında negatif aktarımı ölçmüyor.

### 2. A2CFlow, donmuş algı modelinden önce giriş düzeltiyor

**[Paper]** [Ni vd., §III–IV](https://arxiv.org/pdf/2612.10841#page=3) simülasyondaki kötü hava ve temiz tarama çiftlerinden öğreniyor. 64 × 1.024 küresel menzil görüntüsünde, bozuk taramaya koşullu gürültüden temiz taramaya taşıma kuruyor. Yerel zaman çizelgesi, ReFlow ve damıtmayla iki ağ değerlendirmesi kullanıyor. Temiz SemanticKITTI ile eğitilmiş SpUNet sabit.

| mIoU, aynı segmentasyon ağı | Ham | Koşullu R2Flow | A2CFlow | A2C − R2Flow |
| --- | ---: | ---: | ---: | ---: |
| Adverse-KITTI, simülasyon | 55,82 | 61,72 | 67,87 | +6,15 |
| SemanticSTF, gerçek hava | 11,29 | 26,52 | 27,94 | +1,42 |

[Tablo II–III, s. 6](https://arxiv.org/pdf/2612.10841#page=6). Her iki akış da iki değerlendirme kullanıyor. Kazanç gerçek veride küçülüyor. Yazarlar [s. 5](https://arxiv.org/pdf/2612.10841#page=5) gerçek veride ek eğitim veya test zamanı uyarlaması yapmadıklarını belirtiyor. ModelNet nesnelerinde ışın düzeni ve hava çifti yok. mIoU ile sınıflandırma doğruluğu karşılaştırılamaz.

### 3. C-LaV ve 4. S2D2, düzeltmeyi farklı yerde yapıyor

**[Paper]** [Cao vd.](https://github.com/USTC-SPIN/CLaV) LiDAR’ı kuşbakışı görüntüye dönüştürüyor. Donmuş DINOv2 tabanlı temsili koşullu FM ile temizleyip SALAD ile yer tanıyor. [CVPR eki](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cao_C-LaV_Conditional_Latent_CVPR_2026_supplemental.pdf) ve yazar deposu incelendi. [Chen ve Ge, s. 7–8, 16](https://arxiv.org/pdf/2608.26737#page=7) S2D2 ile donmuş modelin voksel etiketlerinden doğru etiketlere bir düzeltme öğreniyor. Tek adımda SemanticKITTI gizli testinde 38,8 mIoU bildiriyorlar. Şekil 12’de yayaların silindiği örnek, sebep olabileceğimiz yeni hataları ayrıca saymamız için iyi bir gerekçe.

### 5. UBone3D ile son şekilden hız düzeltmesi

**[Paper]** [Chen vd., ECCV 2026](https://arxiv.org/abs/2609.11506) kısmi ultrason nokta bulutundan tam omur şekli üretiyor. [§3.5, Denklem 9–13](https://arxiv.org/pdf/2609.11506#page=9) akışın o andaki hızından son şekli `Q = x(t) + (1−t)v_cfg` ile kestiriyor. USimNet bu şeklin ultrasonda nasıl görüneceğini tahmin ediyor. Gözlemden bu tahmine yönlü Chamfer uzaklığının mevcut konuma göre gradyanı hesaplanıyor. Yazarlar gradyanı nokta başına sınırlayıp zamana bağlı ağırlıkla hızdan çıkarıyor ve Heun yöntemiyle ilerliyor. [§4.2](https://arxiv.org/pdf/2609.11506#page=10) 35 adımda `t < 0,5` için düzeltmeyi kapatıyor, sonrasında `λ(t) = 0,6 t³` kullanıyor.

**[Paper/Inference]** [Tablo 4](https://arxiv.org/pdf/2609.11506#page=14) simülasyonda USimNet olmadan ve tam fizik modeliyle CD × 10³ değerini sırasıyla 49,196 ve 28,161 veriyor. Makale görülmemiş bakış açılarını ve gerçek taramaları da inceliyor. Bu ölçüm şekil tamamlama başarısını gösteriyor. Yazarlar işlemi testte fiziksel düzeltme olarak tanımlıyor. Dağılım kayması altında sınıflandırma başarısına veya proksimal SCD'nin etkisine ilişkin sonuç çıkarmıyoruz.

**[Inference/Open]** [A ve B önerilerinden](flow_matching_guidance_20261226.md#6--son-şekli-iki-farklı-yoldan-tahmin-etme) A'nın son şekil tahmininin ve seçili zamanlarda hız yönlendirmesinin açık bir öncülü var. B kalan adımlarda hızları yeniden hesaplıyor. Araştırılacak fark, öğrenilmiş bir ölçüm simülatörü gerektirmeden doğrudan gözleme göre proksimal SCD uygulamanın donmuş sınıflandırıcıya etkisi. Aynı hız ağı ve adım düzeninde yönlendirmesiz çözümü, doğrudan Chamfer gradyanını ve proksimal SCD'yi karşılaştır. Geri yayılım, ek ağ çağrıları ve gecikmeyi ayrıca ölç.

## 07 · Nokta bulutu için hangi FM tasarımları aktarılabilir?

**[Paper/Inference]** Aşağıda her çalışma bir tasarım kararına bağlanıyor. Üretim kalitesi, kayıt doğruluğu ve nesne sınıflandırması birbirinin yerine kullanılamaz.

| Kaynak ve görev | Gerçekte öğrenilen ya da ölçülen | Teze aktarılabilecek fikir |
| --- | --- | --- |
| [PUFM, Şekil 3, s. 4](https://arxiv.org/pdf/2501.15286#page=4) | Orta noktalarla sayıyı artırıp EMD ile eğitim çiftlerini hizalıyor. Seyrekten yoğuna akış öğreniyor. | Girdiyle başlamak mümkün. Eğitimin eşleme bilgisini testte kullanma. |
| [PUFM++, s. 4–7](https://arxiv.org/pdf/2512.20988#page=5) | İki aşamalı eğitim, gürültülü örnekler, zamana göre örnekleme ve yüzey kısıtı. | Bozuk başlangıçlarda gözleme sadakat ve zamanın ayrı etkilerini ölç. |
| [ControlFlow3D, s. 5–7](https://arxiv.org/pdf/2610.21190#page=5) | Eğitimde çoklu görünüş bilgisini damıtıyor, testte yalnız noktalarla yoğunlaştırıyor. | Ek öğretmen ve görüntü verisi varsa karşılaştırmanın maliyetine yaz. |
| [LiFlow, s. 5–8](https://arxiv.org/pdf/2602.02232#page=5) | LiDAR tamamlama için eğitim ve çıkarım başlangıcını eşliyor. Yakın komşu hedefi ve Chamfer kullanıyor. | Bozuk girdiden başlanacaksa eğitim başlangıcını da buna göre kur. |
| [R2Flow, s. 3](https://arxiv.org/pdf/2412.02241#page=3) | LiDAR üretimi için yolları doğrultuyor ve belirli adımlara damıtıyor. | Az çağrının nereden geldiğini açıkla. A2CFlow’un yeniden eğittiği koşullu kontrol ayrı bir deney. |
| [Rectified Point Flow, s. 4–8](https://arxiv.org/pdf/2506.05282#page=5) ve [RAP, s. 6–7](https://arxiv.org/pdf/2512.01850#page=6) | Parça pozu ve kayıt. RAP örnekleme sırasında tarama başına rijitliği zorluyor. | Poz kaynaklı hareketle yerel deformasyonu ayır. Tek nesnede eşlenecek ikinci tarama yok. |
| [MFM-Point, Algoritma 2](https://arxiv.org/pdf/2511.20041#page=4) | Çok ölçekli 3B üretim, ShapeNet ve Objaverse-XL deneyleri. | Önce kaba yapı sonra yerel ayrıntı. Ölçekler arası maliyeti toplam çağrılara ekle. |
| [HFM, Tablo 3](https://arxiv.org/pdf/2608.05557#page=6) ve [TokenFlow, Tablo 3 ve s. 9](https://arxiv.org/pdf/2610.27418#page=9) | ModelNet10/40 üzerinde eğitim bölümünden öğrenilmiş doğrusal SVM ile temsil kalitesi. | “FM + ModelNet40 + classification” eşleşmesi bozulma altında TTA demeye yetmiyor. |

**[Code/Open] Ağırlık uyumu.** [A2CFlow](https://github.com/bonjour-npy/A2CFlow) öğretmen ve öğrenci ağırlıklarını, [C-LaV](https://huggingface.co/xueweicao/clav) yer tanıma ağırlıklarını listeliyor. [PUFM](https://github.com/Holmes-Alan/PUFM), [LiFlow](https://github.com/matteandre/LiFlow) ve [RAP](https://github.com/PRBonn/RAP) başlangıç kodları. ModelNet kaynak ayrımımızla eğitilmiş, ham XYZ, maske, normalizasyon ve zaman sözleşmemize uyan bir FM ağırlığını doğrulayamadım. Listelenen dosyaları çalıştırmadım.

## 08 · 3B TTA literatüründeki gerçek rakipler

**[Paper]** Sınıflandırıcının dosyadaki ağırlıklarını değiştirmemek, testte her şeyin sabit kaldığı anlamına gelmez. Karşılaştırmada giriş, normalizasyon, özellikler, örnekler arası bellek ve karar sayısı ayrı izlenmeli.

| Aile | Test örneğiyle yapılan işlem | Bu projeye yakınlığı |
| --- | --- | --- |
| [DDA](https://arxiv.org/pdf/2207.03442#page=4) ve [Diffusion-TTA](https://arxiv.org/pdf/2311.16102#page=4) | İlkinde görüntü kaynak alanına taşınır. İkincisinde üretici geri bildirimle ayrımcı model öğrenir. | Girdi uyarlaması ve ağırlık uyarlaması ayrımının 2B kökeni. |
| [CloudFixer, §3–4](https://arxiv.org/pdf/2407.16193#page=5) | Dondurulmuş difüzyon önseliyle dönme ve nokta ötelemeleri optimize edilir. CloudFixer-O özellik çıkarıcıyı da günceller. | En yakın XYZ kontrolü standart tek oylu sürüm. |
| [3DD-TTA, Algoritma 1](https://arxiv.org/pdf/2411.14495#page=5) | LION’un şekil ve nokta gizil değişkenlerine seçici Chamfer ile yön verir. Sınıflandırıcı sabit kalır. | Gözlemden gelen geometrik sinyalin yakın öncülü. |
| [GSDTTA, §3.1–3.2](https://arxiv.org/pdf/2507.18225#page=4) | Graf spektrumundaki nokta kaymasını model uyarlamasıyla birleştirir. | Projedeki GSD esinli gizil yönlendirme, tam GSDTTA’yı kapsamıyor. |
| [MATE](https://arxiv.org/pdf/2211.11432#page=4) ve [Bahri vd.](https://arxiv.org/pdf/2411.01116#page=3) | Maskeli yeniden kurma veya farklı örneklemelerde TENT ve ağırlık ortalaması. | Öğrenilen parametreler değişebilir. |
| [BFTT3D](https://arxiv.org/pdf/2403.18442#page=4) ve [Uni-Adapter](https://arxiv.org/pdf/2511.15311#page=5) | Kaynak prototipleri ya da çevrimiçi önbellek ve sınıf kanıtı. | Kaynak özeti veya akış belleği erişimini ayrıca raporla. |
| [Purge-Gate](https://arxiv.org/pdf/2509.09785#page=4) ve [SATOR](https://arxiv.org/pdf/2610.21367#page=4) | Token silme veya örneğe göre yönlendirme. | İç temsile erişir. DGCNN gibi ağlara aynı biçimde taşınamaz. |

**Diğer 3B görevler.** [Point-TTA](https://arxiv.org/pdf/2308.16481#page=4) kayıt için yardımcı görevler kullanır. [Wang vd.](https://arxiv.org/abs/2407.06043) coğrafi bulut segmentasyonunda BN’yi uyarlar. [MeTTA](https://arxiv.org/pdf/2408.11465#page=3) tek görüntüden ağ yüzeyi üretimini difüzyonla yönlendirir. [CAPA](https://arxiv.org/pdf/2602.14751#page=3) seyrek derinlikle küçük parametre kümelerini günceller. “FM” burada temel model kısaltması olarak da geçer.

**[Inference]** [CloudFixer deneyleri, Tablo 1 ve Ek I](https://arxiv.org/pdf/2407.16193#page=9) ile [proje denetimi](cloudfixer_frozen_review_20261222.md) farklı omurgalarda sıralamanın değiştiğini gösteriyor. Bu yüzden ana karşılaştırma aynı ön işlem, nokta sayısı, sınıflandırıcı ağırlığı, tek nesne ve tek sınıf okumasıyla yapılmalı.

## 09 · Gözlem bilgisi akışa nasıl katılabilir?

**[Paper]** FM eğitimi ile testte ölçüme sadakat iki ayrı seçim. İlki makul temiz şekillerin dağılımını öğrenebilir. İkincisi üretilen şeklin eldeki nesneyle bağını korur. Ters problem literatüründeki sonuçların çoğu görüntülerde ve ölçüm operatörünün bilindiği durumlarda elde edildi.

| Yöntem | Hangi fikir alınabilir? | Hangi sonuç aktarılamaz? |
| --- | --- | --- |
| [PnP-Flow, §3](https://arxiv.org/pdf/2410.02423#page=5) ve [Jia vd.](https://arxiv.org/abs/2512.04283) | FM’den zamana bağlı bir temizleyici elde etmek, ölçüme uyum adımını temizlemeyle dönüşümlü uygulamak. | Değişen en yakın komşular ve kırpma için aynı düzgünlük varsayımları doğrulanmadı. |
| [FlowDPS, §3.1–3.2](https://arxiv.org/pdf/2503.08136#page=3) | Tahmini temiz uç ve gürültüyü ayırmak, ölçüm yönlendirmesini ve stokastikliği ayrı ele almak. | Seçici Chamfer’ın gerçek bozulma olabilirliği olduğu sonucunu vermez. |
| [FlowChef, §3](https://arxiv.org/pdf/2412.00100#page=4) ve [Feng vd., Teorem 3.1](https://arxiv.org/pdf/2502.02150#page=3) | Hız alanını yönlendirme, yaklaşık ve tam düzeltmelerin varsayımlarını ayırma. | Ağdan geri yayılım yapmamak, geometrik işlemlerin bedelsiz veya istatistiksel olarak tam olduğu anlamına gelmez. |
| [PointDPS, Algoritma 1 ve ek s. 10](https://arxiv.org/pdf/2612.24048#page=4) | Sırasız kümelerde ileri ölçüm ve enerji uzaklığı ile difüzyonu yönlendiriyor. ADMM kontrolleri var. | Üretici difüzyon. Tamamlama veya gürültü giderme başarısı sınıf etiketinin korunmasını garanti etmez. |

### Savunma literatürü bağımsız bir öncelik riski

**[Paper/Open]** [Lin vd., PST, Algoritma 1](https://arxiv.org/pdf/2409.14940#page=5) saldırı ile bozulmuş nokta bulutlarında arıtma ve testte öz eğitimi inceliyor. [Chongqing University başvurusu CN122265982A](https://eureka.patsnap.com/patent/CN122265982A), 23 Haziran 2026 tarihli yayımlanmış metnin [0005], [0010–11] ve [0049] paragraflarında saldırılı ve temiz nokta çiftleri, yerel geometrik bağlam, hız alanı ve tek geçişli arıtma tarif ediyor. Erişilen kaynak üçüncü taraf patent dizininin çevirisi. Bilimsel performans kanıtı veya hukuki değerlendirme olarak kullanmıyorum. “İlk FM tabanlı nokta temizleyici” iddiası bu nedenle de riskli.

**[Inference]** [Flow Mismatching](https://arxiv.org/abs/2605.23070) görüntü anomalisinde beklenen ve öğrenilen hızların uyuşmazlığını ölçüyor. Bu gözlem, bizde güvenilir düzeltme seçimi için bir hipotez üretiyor. Yüksek uyuşmazlık yoğun bozulmayı da, kaynakta seyrek görülen geçerli bir şekli de işaret edebilir. Temiz örnek yanlış alarmı ölçülmeden seçici olarak kullanmamalıyız.

## 10 · Mevcut XYZ zinciriyle matematiksel bağ

**[Code]** `8261054` sürümündeki [xyz_path, satır 100–124](evidence/scan_priors_20261220/priors.py#L100) ek gürültüyü sıfırlıyor. [sample, satır 82–164](../cloudfixer_diffusion.py#L82) `[B,N,3]` koordinatlarını kullanıyor. Ağ bütün noktaları görüyor, maske geçerli gözlem eşleşmelerini belirliyor. 500 adımlı takvimde t80’den t0’a sekiz geçiş ve t0’da bir son ε tahmini var. Toplam dokuz önsel çağrısı. t50’deki temel bileşen analizi (PCA) önerisi yüzey denetimini geçerse dönme, düzeltilmiş şekle, ε’ye ve referansa uygulanıyor. PM (Probability Mean), t20 ve t10’daki SCD öncesi tahminlerle son t0 tahmininin sınıf olasılıklarını ortalıyor. Başlangıçta yalnızca ek gürültü sıfırlanıyor. Başlangıç koordinatları ölçekli gözlem.

### Aynı ağ, aynı düğümler, aynı deterministik adım

**[Paper/Inference]** [DDIM, Denklem 12–14](https://arxiv.org/pdf/2010.02502#page=5), [olasılık akışı ODE’si](https://arxiv.org/pdf/2011.13456#page=7), [Stochastic Interpolants, §2](https://arxiv.org/abs/2303.08797) ve [Diffusion Meets Flow Matching, Sampling](https://diffusionflow.github.io/) arasındaki bağı burada gürültüden veriye artan zamanla yazdım. `a` ve `σ` kodun genlik katsayıları, `x` mevcut durum, `e` ağın ε tahmini. Üstteki kesme işareti sonraki düğümü göstersin.

1. `q = (x − σ e) / a` ve `x = a q + σ e`. Bu aralıkta `a > 0`.
2. `s = a / (a + σ)` ve `z = x / (a + σ) = s q + (1−s) e`.
3. `v = q − e` alınırsa `z + (s’−s) v = s’ q + (1−s’) e`.
4. Sağ tarafı `a’ + σ’` ile çarpmak kodun `x’ = a’ q + σ’ e` güncellemesini verir.

Bu eşitlik aynı ε tahminini, dönüştürülmüş aynı zamanları ve deterministik adımı varsayar. Yeni bir FM ağı eğitilmiş olmaz. Aynı sayıda ağ çağrısını farklı koordinatlarda yazmanın sağladığı bir hız garantisi yoktur. Başlangıç `z = s y` olduğundan bunu standart Gauss başlangıcı diye yorumlayamayız.

### Proksimal SCD nerede fark yaratır?

**[Code/Inference]** [Sabit eşleşme çözümü](../pointcloud_proximal.py#L5) her noktada `q* = (q + τ S) / (1 + τ n)`. Burada `S` iki yönde tutulan eşlerin koordinat toplamı, `n` sayıları, `τ=0,1` ve tutma oranı %95. Tam çözüm o anki sabit çiftler içindir. `δ=q*−q` dersek, dönüş öncesi gerçek adım şu olur.

**`z’ = z + (s’−s)(q−e) + s’ δ`**

Yalnız hızda `q` yerine `q*` yazmak `s δ` kadar eksik düzeltir. Örneğin `s=4/7`, `s’=12/17`, `q=1,1`, `e=0,2`, `δ=0,1` için gerçek değer 0,90588, yalnız hız güncellenirse 0,84874. Fark 0,05714. Dönme kabul edilirse eşitlik aynı koordinat çerçevesinde kurulmalıdır.

## 11 · Mevcut deneyler neyi çözmemizi istiyor?

**[Run]** [Tam beş model özeti](xyz_five_20261223.md), [karar sayımları](evidence/xyz_three_20261222/readout_audit.csv) ve [kontrol eşleşmeleri](evidence/xyz_three_20261222/comparison.csv) üzerinden hesapladım. DGCNN, CurveNet, PointNeXt, Point-MAE, Point2Vec. Şiddet 5, tohum 0, 15 tür eşit ağırlıklı. “Girdi” aynı çerçeveye getirilmiş gözlem. Dört tür Uniform, Gaussian, Impulse, Upsampling. Gruplama sonuçlar görüldükten sonra yapılan betimsel inceleme.

| Beş model, yüzde veya yüzde puan | ScanObjectNN-C | ModelNet40-C |
| --- | ---: | ---: |
| Sıfır XYZ PM, top-1 | %55,29 | %73,09 |
| PM − hizalı girdi, 15 tür | +5,23 | +10,22 |
| PM − hizalı girdi, dört tür | +23,83 | +24,63 |
| PM − hizalı girdi, kalan 11 tür | −1,53 | +4,97 |
| PM − hizalı girdi, temiz | −3,44 | −2,15 |
| PM − yalnız t0, 15 tür | +0,014 | +0,116 |
| PM − CF30, 15 tür | +1,67 | −0,44 |

**[Inference]** Scan’de dört türde 3.215 hata düzelirken 446 yeni hata oluşuyor. Diğer 11 türde 2.016 düzelmeye karşı 2.504 yeni hata var. Temiz Scan’de net kayıp 100/2.905 karar. Bir nesne beş ağda tekrar edildiği için bunları bağımsız örnekler gibi saymamak gerekir. ModelNet’te Background ve LiDAR’da PM’nin CF30’a farkı −9,88 ve −6,05 puan. Aynı iki türde hizalı girdiye farkı +26,76 ve +7,29. **Karşılaştırıcı değişince yorum değişiyor.** CF30 iki modelde eşli, üçünde tarihsel.

### Aynı bütçede DGCNN ve ScanObjectNN-C

**[Run]** Ayrı yerel deneyde 581 × 15 = 8.715 karar, tohum 0. L4 üzerinde B1 süreleri 16 sabit nesne × 15 türden. [Ortak protokol](cf9_components_20261223.md) ile güncel yerel kanıtın konumları son bölümde. Bu panelde CF9 %52,86 / 264,36 ms, XYZ t0 %57,91 / 254,38 ms. Her ikisi dokuz önsel çağrısı ve tek sınıflandırma kullanıyor. Fark +5,05 puan, eşli nesne örneklemesinde %95 aralık [+3,52, +6,53].

**PM sabitken** SCD kapalı %52,92, proksimal SCD %58,28, sabit adımlı gradyan %58,34. SCD eklemek +5,36 [+4,26, +6,51] puan. Proksimal eksi basit adım −0,06 [−0,42, +0,32]. Dolayısıyla korunması en önemli unsur gözlem bilgisi. Bu ölçüm özel proksimal formül için üstünlük sağlamıyor. ModelNet’in ayrı CF9 deneyi eldeki kesitte 10/15 tür. Tam sonuç gibi kullanmadım.

## 12 · Uygulanabilir üç yol

### A · Mevcut ağırlıklarla çözücü deneyi

**[Inference] Uygulama yükü en düşük yol.** Aynı donmuş ε ağı ile yukarıdaki değişken dönüşümünü kullan. İlk kontrol her adımda `q`, düzeltilmiş uç, kabul edilen dönüş, t0 ve sınıf skorlarını mevcut XYZ ile eşleştirsin. Ardından yalnız zaman düğümlerinin yerini veya sayısını değiştir. `s` değerlerini eşit aralıklarla seçmekle özgün zaman indekslerini eşit aralıklarla seçmek farklı deneylerdir. Gerçek `α,σ` tablosunu kullan, indeks yuvarlamasıyla aynı çağrıyı iki kez yapma. Kazanç çıkarsa çözücü veya zaman seçimine atfet.

[Code] [Mevcut grid işlevi](../cloudfixer_diffusion.py#L31) en az dört ters güncelleme istiyor. Terminal dahil 5 ve 9 çağrı doğrudan karşılaştırılabilir. İki veya dört **toplam** çağrı için ayrı, doğrulanan kısa yol gerekir. İlk deneyi basitleştirmek için PCA ve PM kapalı, yalnız son karar açık olsun. Referansın tam sürümünü ayrıca koru.

### B · Temiz kaynakta gerçek bir FM önseli

**[Inference] Tez için ilk tercih.** Aynı kaynak eğitim bölümünde ve mümkünse aynı ağ kapasitesiyle, geçerli XYZ örneklerine gürültüden giden bir hız alanı eğit. Testte parametrik ağ ve BN sabit. Yeni örneği ara zamana yerleştir, her adımda temiz uç tahmini al, güvenilir gözlemlerle tutarlı kıl ve sonraki durumu üret. Bu yöntem testte ek kaynak örneği veya bilinen bozulma adı istemez.

**Temel risk** bozuk gözlemin eğitimdeki Gauss ara durumlarına uymaması. `z = s y` ile `z = s y + (1−s) ε` başlangıçlarını, aynı koordinat ölçeğinde karşılaştır. Sıfır ek gürültü gözleme yakın başlamayı amaçlayan bir tercih. Dağılım eşleşmesini garanti etmiyor. Ağırlıklar değiştiğinde herkese t80 ya da t50 etiketini taşımak yerine sinyal ve gürültü oranıyla eşdeğer başlangıcı ara.

### C · Bozuk kaynaktan temiz kaynağa koşullu FM

**[Inference] Uygulama açısından güçlü, eğitim varsayımı farklı.** Kaynak şekil `B` üzerinden bozulmuş `y` üret. Başlangıç `A=y` ya da düşük gürültülü kopyası olsun. Ağı `y` ile koşulla. Eğitim, gözlemden doğru şekle uç çiftlerini gördüğü için veri restorasyonu avantajı taşır. Sadece temiz örneklerle eğitilmiş önselden ayrı tabloda göster.

**Belirleyici kontrol.** Tam olarak `A=y` ve `s=0` iken tek Euler adımı `y+vθ(y,0,y)` biçiminde bir artık düzelticidir. Çıktı biçimi doğrudan regresyonla aynıdır. Farkı ara zamanlardaki eğitim ve çok adımlı çıkarım yaratabilir. Aynı mimari, çiftler ve optimizasyon bütçesiyle `B−y` tahmin eden ağı mutlaka karşılaştır. Yöntem sadece bilinen sentetik bozulmalarda çalışırsa iddiayı o restorasyon koşuluyla sınırla.

## 13 · Geometrik düzeltme ve başarısızlık biçimleri

**[Inference]** B yolunda ilk hipotezim, hareketi **güvenilir yüzey gözlemleriyle** sınırlamanın yeni sınıflandırma hatalarını azaltacağı. Aşağıdaki öneri eğitim sırasında kullanılan doğrusal FM yolunu varsayıyor. Yeni bir deney veya olasılıksal olarak tam bir örnekleyici iddiası içermiyor.

1. Geçerli noktalar ve normalizasyonla gözlemi hazırla. Kaynak eğitim verisinde ayrılmış doğrulama nesneleriyle sabitlenmiş bir başlangıç kullan. Testte sınıf etiketi ve bozulma kimliğini alma.
2. Ağdan `v` elde et. Tahmini temiz uç `q=z+(1−s)v`, diğer uç `e=z−s v`. Kaynak bir Gauss ise `e` gürültü tahminidir. Doğrudan köprüde başlangıç gözleminin tahminidir.
3. Önce `δ=0`, sonra aynı seçici komşularla sabit adım ve proksimal düzeltme kollarını sınamayı öneriyorum. Ana öneri `z’=s’(q+δ)+(1−s’)e`. Bu bir tasarım kararı. Öğrenilmiş koşullu dağılımdan tam örnek verdiği gösterilmedi.
4. Son noktaları bir kez sınıflandır. Ek poz denetimi, ham girdiye dönüş kararı ve çoklu olasılık okumasını ayrı ayrı ekle. Her ek okumayı ve geometrik eşlemeyi süreye kat.

### Adım sayısı ve toplam gözlem etkisi

**[Inference]** Salt sabit komşulu proksimal işlemi tekrarladığımız basit örnekte aynı hedefe kalan uzaklık her uygulamada `1/(1+τ n)` ile çarpılır. `τ=0,1`, `n=2` için sekiz uygulamada %23,3, iki uygulamada %69,4 kalır. Gerçek zincirde ağ, katsayılar ve eşleşmeler değişir. Bu yüzden örnek tam yörünge tahmini sunmaz. Az adımlı yöntemde aynı τ ile toplam gözlem etkisinin eşit kaldığını varsayamayız. Toplam düzeltme normunu ölç, düzeltme sayısını ve adım gücünü ayrı kontrol et.

| Bozulma | Neden başarısız olabilir? | Tanısal kontrol |
| --- | --- | --- |
| Temiz ve hafif gürültü | Sık görülen şekle doğru gereksiz taşıma | Kimlik örnekleriyle eğitim, hiç işlem yapma kontrolü, yeni hata sayısı |
| Background | Yakın ama yabancı noktalar gerçek yüzey gibi tutulabilir | Kırpmasız, %95 kırpılmış ve tek yönlü eşleşme |
| Occlusion, LiDAR, Cutout | Çift yönlü yakınlık eksik bölgeyi gözlenen yüzeye çeker | Gözlemden öneriye tek yön, ayrı kapsama ve sınıf doğruluğu |
| Rotation | Yerel hız rijit hareketi deformasyonla karıştırabilir | PCA kapalı ve aynı bağımsız poz adımı açık |
| ScanObjectNN aktarımı | Kaynak şekil dağılımı gerçek nesnelerin ayrıntılarını silebilir | Temiz ve 11 türdeki kayıp, değişen kararlar ve sınıf bazında geri çağırma |

## 14 · Hipotezi yanlışlayacak deney

**[Open] Birincil soru.** Temiz kaynakta eğitilen, testte gözleme bağlı düzeltilen bir XYZ akışı, dokuz önsel ve bir sınıflandırıcı çağrısı kullanan XYZ t0’a göre daha az gecikmeyle bozulma doğruluğunu koruyor mu? Temiz örneklerdeki kayıp azalıyor mu? Bugünkü sonuçlar FM için bu iki soruyu da yanıtlamıyor.

### Önce bilgi eşitliği, sonra maliyet

| Kol | Eğitimde erişilen veri | Karar ve bütçe |
| --- | --- | --- |
| Hizalı girdi, CF9, CF30 | Mevcut sabit kaynaklar | Tek sınıf okuması. CF30 uzun referans. |
| XYZ t0 ve XYZ PM | Mevcut ε önseli | 9/1 ve 9/3. İlk sayı önsel, ikincisi sınıflandırılan görünüm. |
| Kısa XYZ ve A | Aynı ε ağı | 5/1 ve 9/1. Aynı düğümlerde eşitlik kontrolü önce. |
| Yeni difüzyon ve B | Aynı temiz kaynak, aynı mimari ve benzer eğitim hesabı | 5/1 ve 9/1 eşli. FM için 2/1 ayrıca hız adayı. |
| Doğrudan regresyon, koşullu difüzyon ve C | Aynı bozuk ve temiz kaynak çiftleri | Regresyon 1/1, diğerleri için çağrı ve gerçek süre eğrisi. |

**[Inference] Geliştirme.** Eğitim ve doğrulamayı özgün nesne kimliğine göre ayır. Aynı şeklin tüm bozuk sürümleri aynı bölümde kalmalı. En az bir bozulma ailesini ve seçilmiş şiddetleri hem eğitimden hem de yöntem seçiminden dışarıda tut. Başlangıç, τ, zamanlar, kimlik kararı ve birincil modeli doğrulamada dondur. DGCNN ilk kontrol, CurveNet aktarım kontrolü. Süre karşılaştırması için aynı cihaz, B1, ısınma, senkronizasyon, çekim sırası ve nokta sayısı kullan.

**[Inference] Ölçüm.** Önerilen üç bağımsız eğitim tohumu 0, 1, 2. Her biri için aynı nesne, alt örnekleme ve uyumlu olduğunda ortak gürültü. Her veri kümesinde ayrı şiddet 5 makro top-1, 15 tür, temiz, düzelen ve bozulan kararlar. Aynı nesnenin bütün bozulmalarını birlikte tutarak 10.000 eşli bootstrap ve tohum sonuçlarını ayrı raporla. Ortalama ve p95 gecikme, tepe bellek, toplam ağ çağrısı, geri yayılım, eşleme süresi, eğitim ve damıtma giderini ekle. Örnekler arası bellek kapalı.

**[Open] Ön kayıt önerisi.** Geliştirmede seçilen tek düşük maliyetli aday için her iki veri kümesinde doğruluk farkının %95 alt sınırı −0,5 puanın üstünde, temiz kaybı artmıyor ve ölçülen gecikme en az %25 düşükse ilerle. Bunlar önerilen karar eşikleri. Aksi halde hız iddiasını bırak. Eşli regresyon da aynı sonucu verirse FM’ye özgü katkıyı savunma. Daha önce kullanılan test kümeleri keşif kanıtı olarak kalır. Bağımsız teyit için seçimde hiç kullanılmamış veri gerekir.

## 15 · Tez için sonuç ve kanıt izleri

**[Inference] Kullanılabilecek tez cümlesi.** “Akış eşleştirme daha önce görüntüde test zamanı uyarlaması, 3B nokta yoğunlaştırmada örneğe bağlı çözücü seçimi, anatomik şekil tamamlamada gözleme bağlı hız yönlendirmesi ve LiDAR algısı öncesi düzeltme için kullanılmıştır. Bu çalışma, tek ve etiketsiz bir nesneden elde edilen geometrik ölçümlerin, sabit bir 3B sınıflandırıcı önündeki az adımlı akışta doğruluk, temiz örneklerin korunması ve gecikme üzerindeki etkisini araştırır.”

**Hangi bulgu kararı değiştirir?** Aynı bozulma protokolünde FM ile etiket kullanmadan tek nesneyi düzelten, donmuş sınıflandırıcılı bir çalışma bulunursa dar boşluk yeniden yazılmalı. Mevcut ε ağının kısa zinciri aynı maliyet ve kaliteyi sunarsa yeni önsel eğitiminin gerekçesi azalır. Kazanç yalnız eğitimde görülen bozulmalardaysa sonuç dağılım dışı TTA’ya genellenemez.

### Tekrar kontrol etmek için

- **[Code]** Ortak temel `origin/thesis-integration@826105465124d2b40127d3f60b257a03dfcac7d5`. [Önsel kimliği](cloudfixer_paper_protocol_audit_20261115.md) CloudFixer’ın Transformer/Point-E tabanlı XYZ ağı, SHA-256 `b64841d022e08b1a89f58dd9b16d9023e00be52fbca3dca735d5798362bb5a5a`. [SCD’nin kökeni](proximal_scd_origin_20261223.md), [referans seçimi](current_baseline.md) ve [önceki test erişimi](publication_risk_20261223.md) korunuyor.
- **[Run]** [İki model](paired_final_20261220.md) ve [ek üç model](xyz_three_20261222.md) için ham arşiv kökleri `result/scanobjectnn_c/paired_final_20261220/`, `result/modelnet40_c/paired_final_20261220/`, `result/scanobjectnn_c/xyz_three_20261222/` ve `result/modelnet40_c/xyz_three_20261222/`. Çalışma kimlikleri `20261220T182000Z_paired_final` ve `20261222T091900Z_xyz_three`. Bölüm 11’deki gruplar `readout_audit.csv` dosyasında `head=all5` satırlarından hesaplandı. Her grup için toplam doğru farkı toplam karar sayısına bölündü.
- **[Run]** Ayrı L4 paneli yerel `research/paired-final-20261220@46b3eb6`, `result/scanobjectnn_c/cf9_components_20261223/20261223T095700Z_cf9_components_scan_*.zip`. Yerel `research/xyz-contribution-audit-20261226@b65116b`, `knowledge/evidence/xyz_contributions_20261226/scan.csv`. 10.000 eşli nesne örneklemesi, yeniden örnekleme tohumu 20261227. Süre aralıkları 16 nesneyle, doğruluk aralıkları tek model ve tohumla sınırlı. Bu dallardaki ham veriler buraya taşınmadı.
- **[Inference]** Bölüm 10’daki skaler eşitlikler Python çift duyarlıkta 10.000 sentetik durumda kontrol edildi. Tohum 20261226, açılar `t` için 0,05–1,48, `t’` için 0–t, `a=cos(t)`, `σ=sin(t)`, `x,e` için −3 ile 3 ve `δ` için −0,75 ile 0,75 arasından düzgün çekildi. En büyük mutlak artık 8 × 10⁻¹⁵’in altında. Bu cebir kontrolü eğitimli ağ, komşu seçimi veya GPU eşitlik testi kapsamıyor.

[Open] İlk karar noktası 5/1 kısa XYZ kontrolü. Sonrasında bütçe uygunsa temiz kaynakta eşli eğitimle B yolu. Doğrudan köprü C, sentetik çiftlere erişimin kabul edildiği ayrı bir çalışma olarak değerlendirilmeli. **Sıfır XYZ PM referansı değişmedi.**
