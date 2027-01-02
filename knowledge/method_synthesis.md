## 2 Ocak 2027 · SCD uzaklıkları ve yerel gürültü

[Run/Inference] [Ters ve ileri uzaklık karşılaştırması](scd_noise_20270102.md). Gözlemden tahmine mesafe, Impulse üreticisinin dokunduğu satırları belirlemede ileri mesafeyi geçti. Satır eşliği varsa ters mesafe aynı indeksli yer değiştirme ile üstten sınırlı. Sıfır başlangıçta ikinci puan önselin öngördüğü gürültü normunun karesiyle orantılı. İkisi çoğu kez aynı satırları seçiyor. 16 Impulse eğitim girdisinde en yüksek 52/1.024 ters mesafeye tek ara adımda veya ilk tahminden sonra yeniden başlatmada gürültü vermek iki alanda ortak kazanç sağlamadı. [Önceki yöntemler ve adaylar](scd_noise_literature_20270102.md). SCD eş seçimi, yön küçültme, taze gürültü ve ek kapasite ayrı etkiler olarak sınanacak.

## 1–2 Ocak 2027 · XYZ'de kopyalar, ek noktalar ve merkez aşımı

[Run/Inference] [Beş Kaggle işi](drn_kaggle_20270101.md). 880 girdide 68 satır-adım merkezi aştı. Yalnız bu satırlarda merkezi geçmeyi önlemek veya proksimale dönmek hiçbir doğru/yanlış kararını değiştirmedi. Dar CPU örnekleminden daha geniş bir sonuç. Kopya kilidi hipotezi desteklenmedi. İleri eş sayısını gözleme bağlamak kilitli yönlü kesimde H'yi %0,395 azaltırken F'yi 117/117 nesnede büyüttü. Poz kapalı ModelNet40'ta ilave yerel satır ve sınırlı K ile net +16, aynı satırlar gürültüsüzken +14 doğru. Scan'de kayıp var. Taze ξ, aynı ξ tekrarını geçti ancak deterministik XYZ'yi geçmedi. Yalnız kör maske uyarlaması 880/880 kararı korudu. A1–A3 ortak alan koşulunu geçmedi. A4 test edilmedi. Mevcut yöntem değişmedi.

## 1 Ocak 2027 · XYZ başlangıcında kopyalar ve ters eşleşme

[Code/Run/Inference] [DRN-PnP denetimi](drn_review_20270101.md). İlk ağ tahmininde özdeş kalan satırlara ters SCD farklı katkı verebilir. CPU'da t60 ve onaylı t52 ile 55 LiDAR girdisinin tamamında ilk SCD'den sonra ayrışma görüldü. 55 Cutout girdisinde başlangıç kopyası yoktu. Sıfır başlangıcı sekiz adım boyunca zorunlu simetri kilidi yaratmıyor. Ek kapasite, gözleme bağlanma ve başlık örneklemesi ayrı sınanmalı. Tez referansı değişmedi.

## 30 Aralık 2026 · Filtrenin payı ve yüzey onayının eksen varsayımı

[Run/Inference] [Hibrit ×2 duyarlılık deneyi](xyz_r5_sensitivity_20261230.md). Eşli CPU ölçümünde +21/600 ve +10/225 net doğru tamamen Background kaynaklı. Dönüş onayındaki yüzey puanı koordinat eksenlerine bağlı. Aynı fiziksel öneri sekiz rastgele çerçevede sınanınca ilk kararların %33,82'si ve son büyütme kararlarının %39,22'si değişti. Pilot açılarının büyüklüğünü koruyup eksenleri değiştirince son büyütme 12 kabulün ikisinde açı hatasını artırdı. Çarpan doğrulanmış bir optimum sayılmıyor.

## 30 Aralık 2026 · Dönüş güveni, başlangıç ve CloudFixer rastgeleliği

[Run/Inference] [Tek L4, üç çalışma](xyz_r5_l4_20261230.md). Aynı eğitim pilotunda yüzey onaylı son açıyı iki katına kadar büyütmek Rotation ortalama artığını 17,57° / 20,48°'den 16,19° / 17,88°'ye düşürdü. Doğru sayısına ek katkısı 0 / 1, temiz Scan hareketi arttı. PCA yedek yolu iki alanda da katkı sağladı. SCD'nin tam matrisini paylaşmak R5'i yaklaşık %8 hızlandırdı, beş kararı değiştirdi. T60 ve a=0 başlangıcından SCD ağırlıklarını birleştirerek yedi çağrı kullanmak süreyi %21,51 / %22,02 düşürdü. Hareket ve SCD eşleşme kararlılığıyla bu bütçeyi seçmek iki alanda da sabit kısa yola göre daha yavaş ve birer doğru geride.

[Run/Inference] [CF30 faktörleri](xyz_r5_l4_20261230.md#cloudfixer-zaman-ve-gürültü-deneyi). Bağımsız zamanlı, sabit t37 ve tabakalı 30 güncellemede her adımda yeni ε en yüksek ortak etkiyi verdi. Aynı ε ile fark ortalama +4,00 [1,28, 7,06] / +7,26 [4,89, 9,63] puan. Taze ε ile bağımsız ve sabit t arasında belirgin fark yok. CF30'un optimize edilen aynı örneği farklı gürültülerle sorgulaması, XYZ'nin tek ters zincirinin başlangıcına ne kadar gürültü ekleneceği sorusunu çözmüyor. Yeni yöntem iddiası için ayrı geliştirme verisi ve tohumlar gerekir.

## 30 Aralık 2026 · İlk yön kararı ve son açı

[Code/Run/Inference] [R5 ile onaylı PCA](xyz_r5_20261230.md). R5, CF30'un rijit dönüş için kullandığı 6B temsili ve tam Chamfer hedefini sekiz ters geçişte güncelliyor. Her geçişte SCD'nin yanında ikinci bir eşleme var. L4'te PCA'ya göre +50,64 / +50,13 ms. R₁⁸ yalnız ilk yönün değerlendirilmesinde kullanıldığında 15 türde 439/600 ve 184/225 doğru. Aynı kararda PCA çıkarılınca 436 ve 183. Yüzey onaylı son açı büyütme, açı hatası ile sınıflandırmanın ayrışabildiğini gösterdi. Kalibrasyonda Gauss düzeylerini sıralayan yerel düzlem artığı seyrekliğe duyarlı. [T, a ve N](xyz_r5_20261230.md#başlangıç-ve-adım-sayısı) ayrı sınanmalı. Kontrol değişmedi.

## 29 Aralık 2026 · XYZ geliştirme karşılaştırması

[Run/Decision] [İki sıra, 120 + 120 eğitim nesnesi](xyz_next_20261228.md). Şiddet 5'te koşullu k=8, sıfır t60, onaylı t52 ve t0 tek okuma kontrol olarak korundu. Pilot dışında SOR2 kullanımı ModelNet'te iki sistemi de geriletirken eş filtreli farkın işaretini değiştirdi. Kademeli dönüş, bilinen 30° bozulmada kalan açıyı azalttı ama onaylı PCA'ya göre 15 türde −0,33 / +1,78 puan getirdi. İlk tahminin artık varyansı Gauss düzeylerini sıraladı. Adım seçiminin eşli doğruluk alt sınırları −3,33 ve −2,22 puan. Kalıcı gözlem güncellemesi ve yalnız SCD referansında SOR2 ortak kazanç getirmedi. Yeni bileşim ve doğrulama yok. İleri çalışmada karşılaştırma hem aynı filtreli CF30'u hem XYZ'nin kendi değişmeyen kontrolünü içermeli.

## 28 Aralık 2026 · Örnekleme düzensizliği ile genlik seçimi

[Code/Run/Inference] [Tek eşikli H kontrolü](xyz_next_20261228.md#karar--h-birleşime-girmiyor). Koşullu filtre sonrası farklı konumlarda sekizinci komşu uzaklığının %90 yüzdeliği / medyanı, 55 temiz pilotla kalibre edildi. Sıfır ve yarım arasında seçim iki kalan panelde birlikte iyi sabiti geçmedi. Nesne profillerini karıştırmaya karşı iki aralık da sıfırı içeriyor. H elendi. SOR2'nin nokta eşliği sınıflandırma yararını göstermiyor.

## 28 Aralık 2026 · Sonraki yöntem karşılaştırmaları

[Paper/Code/Plan] [Kaynaklar](xyz_sor_rotation_noise_sources_20261228.md) · [Ayrı deneyler](plans/xyz_next_experiments_20261228.md). SOR2 standart SOR'un k=8, iki standart sapmalı kontrolü. Tam CloudFixer'da ağ hedef verir, her örneğin 6B dönüşü ve nokta kaymaları birlikte optimize edilir. Önceki sabit t50 denemesi bu döngüyü içermiyordu. Yeni plan son dönüşü ayrı aktaracak, ardından tek zincirde yenilenen hedefleri ölçecek. Gürültü düzeyi, ilk zaman ve ters geçiş sayısı ayrı faktörler. Bu plan şu anki yöntemi veya temel sonuçları değiştirmiyor.

## 28 Aralık 2026 · Eş filtre ve sabit genlikler

[Code] [L4'te SCD](xyz_l4_20261228.md#scd-hangi-koordinatları-güncelliyor) her adımdaki temiz tahminin koordinatlarına sabit gradyan uyguluyor. Sonraki ağ girdisi düzeltilmiş tahminden kuruluyor. Ön işlemdeki [SOR2 kontrolü](xyz_l4_20261228.md#sor2-ortak-ön-işlem-olarak-kullanılabilir-mi) ayrı bir değişken. Mevcut doğruluk sonuçları koşullu k=8 filtresine ait.

[Run/Inference] [L4 sistem kıyası ve ayrıştırma](xyz_l4_20261228.md). Birincil ölçümde sıfır t60 + yüzey onaylı t52, aynı filtreli CF30’a göre iki DGCNN geliştirme panelinde de daha yüksek ortalama verdi. Ham k=8 kuralı, son t0, sabit 9 çağrı, CF30'da aynı maske. Filtre etkileri arasındaki fark +0,89 / +0,72 puan. Üçüncü eğitim panelinde filtre öncesi 345'er, sonra 368 ve 363 doğru. ModelNet ilk seçim sonrası ters işaret ve aynı anahtarda CF30 karar farkı varken bağımsız üstünlük iddiası yok. Yarım + t52 de toplamda artı verdi, kalan iki grup için kayıtlı koşulu karşılamadı.

[Run/Inference] [Gürültü karşılaştırmaları](evidence/xyz_l4_20261228/comparison.csv) ayrı bir soruyu yanıtlıyor. Düşük ve orta şiddette yarım genlik XYZ ve LION'da tamdan iki alanda daha yüksek ortalama verdi. XYZ'de yarımın ModelNet aralıkları sıfırı içeriyor. LION'da dört nominal aralık da pozitif olsa da temiz skorlar iki alanda −1,67 puan düştü ve şiddet 5'te ModelNet −0,17. Yarım sabit gelecek yöntemlerde güçlü kontrol. Tek başına gürültü düzeyinin seçilmesi, yeni bir mekanizmanın iki ailede genelleştiğini göstermez.

## 28 Aralık 2026 · Oturum kararı ve yeniden üretim

[Run/Decision] [Aynı 185 eğitim nesnesi](xyz_session_20261227.md#aynı-nesnelerde-ek-gürültü-etkisi). İlk üç yerel kanalda ek gürültüyü azaltma Scan'de iki ailede de yararlı. Sıfır eksi tam aralıkları XYZ t80'de [+5,08, +11,87], t60'ta [+3,17, +8,19], LION N8'de [+1,59, +5,78]. ModelNet'te aralıkların üçü de sıfırı içeriyor. [Aynı tohumla LION](xyz_replay_20261228.md) 768 sabit kararın 10'unu değiştirdi. Her kolu aynı kodlanmış örnek üzerinde karşılaştır, farklı koşuların skorlarını tek bir değişkene bağlama.

## 28 Aralık 2026 · t60 çizelgesinde t52 onayı

[Run/Inference] [T52 kontrolü](xyz_pose52_20261228.md#karar--kısa-zaman-ve-yüzey-onayı). T60 kapalıya göre ModelNet'te 19 net kazanımın 18'i Rotation. Scan'de diğer 14 türde 152 kabul, 10 düzelen ve 13 bozulan var. Zayıf halka, yüzey kontrolünün Scan'de çok sayıda dönüşe izin verirken sınıflandırmaya aynı oranda yardım etmemesi. Sabit ve ucuz bir başlangıçla dokuz sorguda CF9'u geçme bulgusu ayrı, CF30 farkı ve yeni örnekleme aktarımı ayrı.

## 28 Aralık 2026 · Hangi kanal etkili?

[Run/Inference] [LION tekrarı](xyz_channels_20261228.md#karar--dördüncü-kanalı-ayıran-tekrar). Scan'de ilk üç kanaldaki gürültüyü azaltma bulgusu ilk 15 dışındaki 105 nesnede de var. Sıfır eksi tam, dördüncüye gürültü eklenirken +3,68 ve eklenmezken +3,62. Farkların farkı +0,06 [−1,59, +1,78]. ModelNet ve temiz sonuçları tek bir genel ayarı desteklemiyor.

## 28 Aralık 2026 · Sabit adım sayısıyla başlangıç zamanını kısaltma

[Run/Inference] [Zaman tekrarı](xyz_short_20261227.md#karar--kısa-zaman-tekrarı). Sıfırda t80'den t60'a geçiş Scan'de +1,90 puan, t40'a geçiş +3,05 puan. ModelNet'te +0,50 ve −0,33 puan. Aynı dokuz çağrıda zamanları kısaltma Scan'e daha çok yaradı. ModelNet'teki t60 ile CF30 farkının yarısından fazlası Rotation. Yüzey onaylı PCA'yı daha önceki t50 kuralına en yakın t52'de sınamak iki etkiyi ayırabilir.

## 28 Aralık 2026 · LION'da N8 sabitken genlik

[Run/Inference] [LION pilotu](xyz_lion_20261227.md#karar--lion-aktarımı). İlk üç kanaldaki ek gürültüyü sıfırlamak Scan'de Rotation dışındaki 14 türde de +10 puan verdi. ModelNet'te aynı değişiklik temiz 40 nesnede dört doğru kaybettirdi. Yönler ek sorgu gerektiriyor, basit sabitleri birlikte geçmiyor. LION ve XYZ işlem zincirleri farklı olduğundan ailelerin mutlak skorları yerine kendi kontrollerine göre farklarını kıyasla.

## 28 Aralık 2026 · Ters yönün tamamlayıcı satırlarda tekrarı

[Run/Inference] [İşaret ve adım sayısı](xyz_reverse_20261227.md#karar--ters-işaretin-tekrarı). İlk tahmine uzak yönde başlamak ModelNet'te hem aynı toplam maliyette hem de aynı ters çizelgede kaybetti. Scan'de dokuz çağrılı sıfıra göre +2,03 puan, on çağrılı sıfıra göre +1,08 puan. İlk temiz tahmini doğrudan gözleme yaklaştıran kontrol iki alanda da yaklaşık aynı doğruluğu veriyor. Tek başına ek yön sorgusunun gerekli olduğu gösterilmedi.

## 27 Aralık 2026 · Sabit bir hedefe dönüş

[Run/Inference] [Poz pilotu](xyz_pose_20261227.md#karar--poz-ve-yüzey-onayı). Bilinen 30°'de onaylı PCA'nın medyan artık açısı yine 30°. Az sayıda büyük düzeltme ortalamayı düşürüyor. Bir Adamax adımı yaklaşık 2°, sekiz adım ortalama yarım derecenin altında. Yüzey kontrolü bir adımın 825 önerisinden 6'sını, sekiz adımın 2'sini aldı. ModelNet'te PCA'yı onaylamak diğer 14 türde onaysız PCA'nın yol açtığı 11 kaybı önledi. Bu gözlem t50'deki sabit hedefle ve bu pilotla sınırlı.

## 27 Aralık 2026 · Gürültü seviyesini nesneye göre seçme

[Run/Inference] [İlk 3B DGAD uyarlaması](xyz_time_20261227.md). Scan'de üretilmiş ve gerçek temiz veriyi ayırt etmek, üretilmiş ile bozuğu ayırt etmek kadar kolay görünüyor. Bozuk girdilerin %81,33'ünde eşik geçilmedi. Geçişsizlerde ilk zamana dönmek t80'e göre 25 ek doğru getiriyor. Diğer 42 gözlemde seçim t80'den beş karar düşük. Sabit t40 tam Gauss her iki geri dönüşü de geçti. Birincil seçici iki alanda aynı zaman histogramına karşı ortak yarar göstermedi. T60 sıfır tarama sonucudur ve başka kimliklerde doğrulanmadan yeni varsayılan sayılmaz.

## 27 Aralık 2026 · İlk tahmine yaklaşmak ve ters yön

[Run/Inference] [Dondurulmuş önselin yönü](xyz_direction_20261227.md). Sıfırdaki tahmin q ile gözlem y arasındaki farkı yarım katsayıyla ileri taşımak, sabit referansta −0,5ε eklemekle cebirsel olarak aynı. Float32 sıralaması 825 bozuk karardan sekizini değiştirdi. Bu iki yazım bağımsız yöntem kanıtı sağlamıyor. İlk q'ya aynı işaretli müdahale de iyi sabitlerin altında. +0,5ε kontrolü on çağrıda iki alanda önde göründü. Aynı zamanda ters güncelleme sayısı sabit on çağrılı kontrollerden bir eksik. Eş norm, aynı çizelge ve bağımsız eğitim satırlarıyla kontrol gerekiyor. Sabitleri aşan bir kazanan henüz yok.

## 27 Aralık 2026 · Karşılıklı en yakın komşularda başlangıç

[Code/Run] [Geometri denetimi](xyz_pairs_20261227.md). Her alanda ayrı 120 temiz eğitim nesnesi ve eşit nokta sayısı. Yalnız bozuk girdilerde çift kapsamı ModelNet %58,65, Scan %60,72. Eşleşmeyenler yarım çekim. Birim standart sapma, tüm buluta ait moment kuralını çoğu girdide tam Gauss’a yaklaştırıyor. Çiftlerin ortak bileşeni daha fazla değişiyor. Üçer nesnelik CPU kontrolünde eş normlu izotropiğe karşı ModelNet’te bir düzelen ve bir bozulan, Scan’de iki bozulan ve hiç düzelmeyen karar var. İki [T4 panelinde](xyz_pairs_20261227.md#karar--eş-bütçeli-t4-geliştirme-pilotu) eş normun +0,33 ve +0,17 puan üstünde, karıştırmanın 0,17 ve 0,83 puan altında. Dört aralık da sıfırı içeriyor. Scan’de sıfır başlangıca karşı −4,78 puan. Yakın komşu yapısına özgü yarar gösterilemedi.

## 27 Aralık 2026 · [LION'da adaptif PM](lion_adaptive_pm_20261227.md) ve [Chamfer öncülleri](lion_gradient_free_prior_20261227.md)

[Paper/Code/Run/Inference] Quach vd. 2020'de iki yönlü çekimle gradyansız nokta hareketi var. CloudFixer'da ağın geri yayılımı kalkıyor, dönüşüm gradyanı sürüyor. Katkı adayı sabit kırpılmış eşleşmelerin kapalı çözümünü LION'un temiz yerel latentinde uygulayıp DDIM'e taşımak. Entropi ve tutarlılık ile 2/4/6/8 adaptif çıkış, Point-MAE B1'de sabit altıncı adıma göre %43,00 / %42,45 / %48,86 ortalama süre tasarrufu ve 0,000 / +0,625 / −1,042 puan fark verdi. Geometri eşiği maliyeti geri getirdi. Tekrarlar ve farklı sınıflandırıcılar için doğruluğun korunduğu açık kalıyor.

## 27 Aralık 2026 · [Üç kümede SCD süresi ve pilot](lion_pilot3_20261227.md)

[Run/Inference] T4 B1'de sekiz geri yayılım 873–878 ms, stil türevi kapalıyken 845–850 ms. İki tarafta da stil sabitken SCD bölümünde %98,68–98,74 süre azalması. Aynı N8 PM'de proksimal eksi düzeltmesiz ModelNet +1,35, Scan +3,02, ShapeNet +2,40 puan. Sabit katsayılı eşi karşısında −0,10, +0,73, −0,21 puan. Çokluk katsayısının ek doğruluk değerini ve geri yayılımsız hesaplamanın hızını ayrı ele al. Her kümede 64 nesne ve tek tekrar.

## 27 Aralık 2026 · [SCD'de denoiser geri yayılımını kaldırmak](lion_backprop_20261227.md)

[User report/Run/Inference] Kullanıcının vurguladığı katkı benzer doğrulukla geri yayılımsız yönlendirme. Aynı N8 ve PM'de stil türevi zaten kapalıyken bile proksimal yolla T4 B1 süresi %48,80 ve %48,43 azaldı. Yalnız geri yayılımın milisaniyesi kaydedilmedi. Temiz latentte yeniden eşlenen SCD azalmasının alt sınırı 16 eski durumda sağlandı. Sabit adımın ham SCD'si 15'inde daha düşük.

## 27 Aralık 2026 · Gürültü dağılımı ve zaman seçimi

[Paper/Code/Plan] [Onaylanan sıra ve 3B uyarlama](plans/xyz_noise_initialization_20261227.md). Sabit zamanda ek Gauss katsayısı, bileşenler arası kovaryans ve ağın gördüğü zaman farklı değişkenler. Olivato ve arkadaşlarının zaman seçicisini, eğitimsiz başlangıç adaylarından ayrı değerlendir. Yazar kodundaki ilk indise dönüş, tavan ve yeniden çekim kayıtta. Aynı zaman dağılımını nesneler arasında karıştırma kontrolü ile örneğe özgü faydayı ayır.

## 27 Aralık 2026 · Başlangıç dağılımı ve dönüşün ayrılması

[Paper/Code/Inference] [İlgili yayınlar ve uygulama yerleri](xyz_initialization_literature_20261227.md). XYZ'de sıfır başlangıç αy, LION'da ilk gürültü yerel latentte, CloudFixer'da her yinelemede yeniden örnekleme var. Yönü deterministik değiştirmenin başlangıç gözlemini kaydırmakla cebirsel eşdeğerliğini aynı SCD referansıyla kontrol et. SCD güncellemesi 6B poz parametresinden bağımsızdır.

[Run/Plan] [Ölçümler](evidence/xyz_noise_20261227/selection.csv) temiz yüzey yüzdeliğiyle üç genlik arasında seçimi desteklemedi. Bir sonraki sınama kaynakta ölçülen göreli ve ortak komşu hareketlerine göre başlangıç varyansı, izotropik eş enerji ve karıştırılmış çiftler. Sabit gradyan, t0, poz kapalı. LION'a aktarım görülene kadar ortak yöntem açık bir soru. Yüzey onaylı PCA'nın sıfır başlangıçta diğer 14 türde neti üç ayrı panelde de sıfır. Onaysız PCA, poz kapalı, 6B ve 6B artı aynı onayı ayır. Referans aynı.

## 27 Aralık 2026 · Ön işleme ve bilinen kamera etkisini ayırma

[Run/Inference] [Toplu rapor](xyz_karsilastirma_20261227.md), [eşleşmiş tablolar](evidence/xyz_repair_20261226/benchmark.csv). Aynı ön işlemle CF30 ve tek yönlü filtreli PM arasındaki farklar sıfırdan güvenilir biçimde ayrılmıyor. Scan geliştirmede filtreli kaynak %77,11 ile iki düzeltmeyi de geçti. ShapeNet-C'de MN önseli ve eşit filtre ile +1,35 [−2,19, +5,10]. Göreli farkın iki önsel arasındaki değişimi +2,92 [−0,10, +6,56]. Başlık aynı. Sonuçlar bağımsız test kanıtı olarak kullanılamaz.

[Paper/Code/Run] Ayıklamayı etkinleştiren koşul gerçek yüzeyi koruyor ama 5 şiddette SOR2'ye karşı −19,00 / −8,00 / −19,38 puan. Alternatif küme ve yüzeye yakın eklemelerde hiç açık değil. İkinci yön için üreticiye özel ters dönüş rastgele kamera sınamasında rastgele ikinci açıyı hiçbir alanda geçmedi. Filtreyi eşlenmiş ön işlem kontrolü, sabit dönüşü tanı olarak koru. İkisi için de özgünlük iddiasını ve genellemeyi bu panellerle temellendirme. Proksimal ve PM'nin etkilerini ayırmak için [tek nesne karşılaştırması](evidence/xyz_repair_20261226/ablation.csv) geçerli.

## 26 Aralık 2026 · 64 ShapeNet-C test nesnesinde t50 dönüşü

[Run/Inference] [Aynı 960 bozuk girdi](xyz_transfer_20261226.md) üzerinde F 581, CF9 561, CF30 596 doğru. Yüzey onaylı PCA açıldığında Rotation'da 29 doğru 34'e çıktı. Diğer 14 türde 547 doğru sabit. 43 kabulün 8'i hatayı düzeltti, 3'ü doğruyu bozdu. Farkın işareti ve belirsizliği için nesneleri eşli yeniden örnekle. Tek test alt kümesinden genelleme iddiası çıkarma.

## 26 Aralık 2026 · DGCNN ile iki alanda sınıflandırma

[Run/Inference] [Eğitimden ayrılan geliştirme nesnelerinde](xyz_joint_classify_20261226.md) 15 bozulma ortalamasında yüzey onaylı PCA sabitken tam gürültüden sıfıra geçiş ModelNet40’ta +0,39, ScanObjectNN’de +8,83 puan getirdi. Aynı sırayla sıfır başlangıç ve onaylı PCA’nın hizalı, uyarlamasız kaynağa göre farkı +9,00 ve −1,17 puan. Scan’de bu ikinci karşılaştırmada güven aralığı sıfırı içeriyor.

[Inference/Decision] Sıfır başlangıçta yüzey onaylı PCA’nın onaysıza göre farkı +2,56 ve +2,67 puan. PCA kapalıyken elde edilen sonuca göre fark +0,78 ve +0,22 puan. Net artış Rotation’dan geldi. [Aynı sayıda rastgele müdahalenin beklenen sonucuna göre](evidence/xyz_joint_classify_20261226/selection.csv) fark +0,37 ve +0,72 puan. Bu keşifsel kontrol, yüzey bilgisinin hangi dönüşlerin yararlı olduğunu ayırt edebildiğine dair sınırlı kanıt sunuyor. Yarım gürültü ve geniş açı iki alanı birlikte iyileştirmedi. Referansı koru.

## 26 Aralık 2026 · İki alanda başlangıç ve poz düzeltmesi

[Code/Run/Inference] [Ortak eğitim pilotu](xyz_joint_20261226.md) sabit katsayılı SCD'de iki başlangıcı ve t50 yüzey kararını ayırıyor. Sıfır çekimde Rotation açısal hatası, dönüşsüz duruma göre ModelNet'te 5,88°, Scan'de 3,06° azaldı. Scan'de 60° öneri, 30° hareket ve kısaltıldıktan sonra ikinci yüzey kontrolü ek 2,39° azalma ile birlikte temiz örneklerde 8 yerine 11 dönüş getirdi. Bu tanı sınıflandırma ölçümü değildir. [LION araştırması](lion_paper_20261226.md) kendi eşli kontrolleriyle ayrı yürütülecek.

## 26 Aralık 2026 · Proksimal SCD, yüzey onayı ve son adım

[Run/Inference] [26 Aralık XYZ denetimi](xyz_contributions_20261226.md) önceki hız sorusunu bir yapılandırmada yanıtladı. Scan DGCNN'de sabit gradyan yerine proksimal adımın ortalama uçtan uca süre farkı +2,09 ms. Gözleme bağlanmayı sağlayan SCD düzeltmesi, kapalı sürüme göre +5,36 puan. Geç olasılık ortalaması kaldırıldığında XYZ t0, aynı çağrı sayılı CF9'a karşı +5,05 puan ve −9,97 ms. Tek tohumlu, keşif amaçlı yeniden sayım. Referans ve eşikler korunuyor.

## 27 Aralık 2026 · [LION'da eski adayları ayırma](lion_legacy_20261227.md)

[Run/Inference] T4 geliştirmede Point-MAE için yerel N5 son karara karşı proksimal N8 PM +3,08/+2,64, sabit katsayılı N8 PM +3,08/+2,47 ve düzeltmesiz N8 PM +2,44/+0,25 puan. Çokluğa göre ölçeklemeye özgü üstünlük belirsiz. Arşivde 2/4/6 kararı N8'in altıncı düzeltmesinden önce okunur. Bu öneri altı adımlı yeni bir çizelge veya ölçülmüş bir hız kazancı sayılmaz. Yeni karar kuralı seçilmedi.

## 26 Aralık 2026 · LION’da sabit adım ve okuma etkisi

[Run/Inference] [Sabit bütçe incelemesi](lion_uniform_20261226.md). B128 tek N8 Point-MAE ModelNet40-C’de proksimal PM eksi ayarlanmış gradyanlı son karar +1,151 puan. Yalnız gradyanlı yola PM eklenince +1,164 puan. İkisi PM kullanınca −0,014 puan ve %27,67 süre azalması. [Yeni kontrol](../scripts/run_lion_paper.py) aynı örnekleyicide stil güncellemesini durdurmayı, stil türevini kapatmayı ve bütün geri yayılımdan vazgeçmeyi ayırır. Önceki geniş zaman önerisi r2’de yer almıyor.

## 26 Aralık 2026 · Önceki yöntemlerden hangisi LION’u tamamlayabilir?

[Run/Inference] [Eşli hata incelemesinde](lion_next_tests_20261226.md) ModelNet DGCNN ve CurveNet’in Background’daki 1.058’er kaybından 971 ve 987’sinde hiçbir tekil sınıf doğru değil. Eski GSD + PM bunların 712 ve 718’ini doğru bildi. Aynı koşullarda spektral ekin katkısı için 28 Ekim’deki C ve C+S çiftine bakılmalı. Sade SCD de ilgili alt panelde bu kayıpların çoğunu düzeltiyor. Önerilen öncelik başlama zamanı ve düzeltme sayısını ayırmak. Aynı çizelgede spektral katkı kanıtı sınırlı.

## 26 Aralık 2026 · LION’da yerel düzeltme ve dört karar

[Code/Run/Inference] [Sabit komşuluk hesabında](lion_paper_20261226.md) iki yönden tutulan kenarlar çokluklarıyla paydada yer alıyor. τ=0,1 ve çokluk 2’de eşleşen sabit adım, çokluk 14’ü aştığında sıfır olmayan düzeltme için nokta maliyetini artırıyor. Bu eşik 12 eski N8 ilk adımında aşılmadı. Dört tarihsel Background N35 örneğinde 104 noktada aşıldı. Bu sayısal sonuç, sınıflandırma yararını açıklamaya yetmez. PM kazancı gradyanlı ve proksimal N8’de, ayrıca farklı uzunluktaki GSD esinli yörüngelerde görülüyor. [Eşit oy kontrolü](evidence/lion_paper_20261226/readouts.csv) iki başlıkta birer karar farkıyla ters yönde.

## 23 Aralık 2026 · Kısa difüzyon zincirinde poz ve maliyet

[Code/Run/Inference] [Yayın değerlendirmesi](publication_risk_20261223.md) aynı sayıda ve benzer açılarda dönüşle ölçülen seçim etkisini, daha az difüzyon çağrısının sağladığı süreden ayırıyor. 15 türde D, eşlenmiş rastgele dönüşlere göre üç panelde +0,53 ile +1,02 puan. Türü bilen kontrolle fark küçülüyor. Dönüşün ne zaman yapılacağı katkı adayı. Genel poz çözümü ve yeni proksimal çözücü iddiaları desteklenmiyor. [Eski N8 LION ölçümünde](lion_guidance_uniform_horizon_results_20261108.md) gradyanlı kola göre %27,67 zaman tasarrufu var. Güncel XYZ'de proksimal adımın tekil hız etkisi açık. Yöntem ve eşikler korunuyor.

## 22 Aralık 2026 · Makalede katkı ve atıf sınırları

[Paper/Code/Run/Inference] [PM](gsd_trajectory_attribution_20261025.md) için DDA, CloudFixer Voting, TEDM ve Li vd. (2025) ana atıflar. Tek yörüngede oylama tartışılırken Wang vd. de anılmalı. Eşlenmiş D'de giriş + t0 ortalamasına karşı geç PM, ModelNet'te önde, Scan'de geride. [Proximal SCD ve PCA](geometry_originality_20261222.md) için 3DD-TTA, proksimal çözümler, Li vd. (2021) ve yerel normal literatürü doğrudan ilgili. Yüzey puanı 24 çerçeveyi birbirinden ayıramaz. Gereksiz dönüşleri engelleme en güçlü deneysel ayrım. [Bellekli yöntemler](adapter_accuracy_speed_20261222.md) ek bilgi kullanıyor. Aynı model, erişim ve cihaz olmadan doğrudan sıralama yapma.

## 15 Aralık 2026 — yüzey kontrolünün katkı sınırı

[Paper/Code/Run/Inference] Ara tahminden tek poz önerisi, bozuk gözlemden yüzey onayı ve aynı dönüşün zincire aktarımı birlikte araştırma katkısı adayı. Eşli 512 nesnede Rotation +18,49, kalan 14 tür +0,01 puan. Bu testte karşılaştırıcı dönüşsüz SCD + PM. Yüzey kontrolü ile zincire taşımanın ayrı faydaları açık. [Öncüller, güncel kanıt ve ayırt edici deneyler](publication_readiness_20261215.md)

## 2026-11-29 — yüzey onaylı t50 PCA + geç PM

[User report/Decision/Inference] Yeni çalışma referansı, donmuş XYZ diffusion zincirinde tek bir t50 poz önerisini gözlemin yerel yüzeyleriyle doğrular. Rotation’da önceki SCD + PM’ye göre artış, karşılaştırılabilir dört modelin tamamında görüldü. Background ve CurveNet’in plain CloudFixer karşısındaki genel kaybı, geometri politikasının sınırlarını gösteriyor. [Yöntem sözleşmesi](current_baseline.md) · [Model ve bozulma bazında değerlendirme](cloudfixer_surface_four_models_20261128.md#tam-test-sonucu)

## 2026-11-12 — denoiser family and source-training confounds


## 2026-11-21 — A/B baseline decision and geometry questions

[Paper/Code/Inference] A rigid update can fit the observed anchors to the
pre-correction denoiser prediction through a trimmed SO(3) Procrustes solve.
Fitting the prediction back to a rotated observation can undo a correct pose.
A separate low-query candidate uses the frozen head to rank output rotations.
If used, credit Kabsch and Trimmed ICP for the first approach, and CanDO
for the second, alongside the shared CloudFixer and 3DD-TTA sources.
Compare three fits on a fixed target with three fits across denoising steps.
Quantify harm on clean inputs and all 14 non-Rotation conditions against N8.
[Derivation, alternatives and acceptance controls](cloudfixer_gradient_free_rotation_20261121.md).

[User report/Decision/Run/Code/Inference/Open] The main new-method development
reference is now CloudFixer XYZ proximalN8/K80/tau.1/retained.95 with equal
late pre-clean20/10+true-t0 probability mean. A's full Point2Vec seed2/B1
result74.954079% loses to plainCF77.244733%, paired−2.290654pp
CI[−2.663425,−1.925918]. N32terminal73.233387% stays as a negative comparator;
source61.985413% remains a control. This chooses a working policy, not a claim
of efficacy over CF. B's reserved256/three-seed same-trajectory evidence
supports latePM, not isolated Point2Vec PM or a backbone effect.

Rotation−529 and background−266 account for795/848 net deficit,93.75%.
Only matching CF in those cells leaves53 net cases; other13 unchanged requires
at least849 net gains to beat the observed single-seed CF count. Explicit
SO(3), robust-anchor, preprocessing and correction/prior conflict explanations
remain hypotheses; propose isolated pose/anchor controls before combination,
source-derived development, frozen all15 policy and original-ID/seed-aware
validation. No corruption-name routing, test-label retuning or newGPU.
[Detailed decision, code boundary, arithmetic and falsifiers](cloudfixer_baseline_rotation_background_20261121.md).
Existing LION defaults/data, accepted shared literature and native variability
limits remain under their dated protocols. Older A-running statements describe
historical checkpoints: A/B are complete, no pending runtime task.


[Paper/Code/Inference/Open] [CloudFixer denoiser audit](cloudfixer_denoiser_transfer_audit_20261112.md)
establishes author-trained Point-E-derived physical-XYZ Transformer, not an
unchanged OpenAI checkpoint. Its ModelNet40-source training differs from the
ShapeNet-pretrained LION transfer setup. Porting frozen-neighbor proximal+PM
to its physical diffusion is possible in principle, but requires a different
state/schedule/preprocessing contract; accuracy, speed and memory are untested.
No direct prior replacement, new GPU experiment or baseline change follows.

## 2026-11-08 — proximal baseline promoted; readout and terminal ablations registered

[User decision/Code/Run/Open] The active [baseline](current_baseline.md) is now
cheap/proximalN8+PM, all15 atN8, tau=.1, retained.95 and PM2/4/6/terminal.
Accepted common-horizon results show27.6730% less time/−.0135pp versus tuned
N8PM on Point-MAE/ModelNet/all2468/seed0/B128. This is a user promotion based
on the [revised all15 policy](lion_guidance_uniform_horizon_results_20261108.md),
not an unseen-confirmation result or GPU rebenchmark of the integrated CLI.
The historicalN35 accuracy-margin failure below remains true for its policy.
No same-style unguided attribution or first-use claim follows.

[Paper/Inference/Open] [Logit Mean](plans/logit_mean_readout_20261108.md) is a
future matched offline reduction of the same four pre-softmax class-score
vectors, inspired by Li et al. arXivv3 appendixB.4/D. It is not hidden-feature
averaging or a newly trained classifier. Generic LM has prior art; superiority
over PM is unknown. [PM-off terminal acceleration](plans/proximal_terminal_without_pm_20261108.md)
is a distinct future control with N5/N8 matched pairs. Both are NOT_RUN.

## 2026-11-08 — primary-paper mapping and cheap-correction contribution boundary

[Paper/Code/Run/Inference] [Detailed integration audit](lion_integration_originality_audit_20261108.md)
compares original methods step by step with actual LION code. The strongest
specific adaptation is the frozen bidirectional95%-trimmed latent Chamfer
quadratic plus pointwise solve and fixed-epsilon DDIM previous-alpha transport,
with sparse clean/terminal PM readouts. It is not exact original-SCD gradient,
full G&G/Spin, a new generic proximal map, or first backward-free3DTTA.
Current macro14 operational result supports an accuracy-cost improvement;
the later all15 extension is a speed/accuracy tradeoff and fails the frozen
accuracy margin. Causal contribution versus same-style unguided remains distinct.
GSD/PxP and semantic/feature variants retain their own negative/null evidence.
No new model run, source/default change or general novelty guarantee.

## Physical decoded-X spectral hypothesis — 2026-11-03

[User report/Code/CPU/Run/Open] [H7 plan, implementation and owned Colab gate](decoded_physical_spectral_study_20261103.md)
uses the graph on exact pre-encoder prepared X and applies the metric to decoded
predicted-clean XYZ. This differs from legacy physical-basis-on-latent signals.
A single live PM decode can feed detached classification plus physical loss;
decoder/denoiser backward adds cost. Same fixed basis and slot correspondence
remain assumptions; physical-space fidelity still anchors corrupted X.
CPU opt-in prototype is verified, source frozen as c415e87. Own A100 is allocated;
Drive user consent/Cell3–10 and actual native diagnosis remain pending.
No accuracy/speed result, method promotion or integration publication yet.

## GSD mathematical/efficiency diagnosis — 2026-11-03

[Paper/Code/Run/Inference/Open] [New report](gsd_guidance_math_efficiency_20261103.md)
derives corrupted-anchor shrinkage/risk, fixed-versus-adaptive metric gradients,
decoder pullback mismatch and eigenfree square-root heat filtering with loss and
gradient error bounds. Sparse Chebyshev is a compute approximation of the same
smooth objective; it does not repair objective bias or equal hard-M legacy.
New synthetic witnesses and small sampler computation/metric repairs are CPU-only.
Latest spectral-z null/cost evidence and N8 Chamfer+PM baseline remain unchanged.
Prioritize actual direction/decoder evidence, then conditional matched accuracy;
no universal failure explanation or simultaneous speed+accuracy gain established.

# Method Synthesis and Hypotheses

## Graph spectral retrospective conclusion — 2026-11-01

[Paper/Code/Run/Inference/Open] [New primary-paper and evidence audit](graph_spectral_retrospective_audit_20261101.md)
confirms GFT/IGFT algebra and the applied gradient, while distinguishing
GSDTTA's learned low-mode shifts from our corrupted-reference fidelity.
Historical Point-MAE terminal+.857143pp is genuine; later fixed/calibrated
PM deltas−.412698/+.047619pp vary by cohort/readout. Balanced CS−C all15
intervals include0, so no universal harm/necessity/equivalence claim follows.
New30CPU graph cells comprise only ModelNetID38 andScanID14 under15corruptions;
mean effective weight masses442.7556/170.1105 illustrate fixed-filter transfer
sensitivity, not population means or measured causes. Seven self-only-isolate
occurrences in five Scan corruption cells do not override the old offdiag
accuracy null. Preserve the selected N8 Chamfer+PM baseline; no production,
GPU, Colab or new semantic-causality experiment was performed.

## Historical operational baseline — 2026-10-31

[User report/Decision/Code] The user promotes the accepted whole N8 Chamfer
and equal Probability Mean policy (8/35, eta=.003, gamma=.03, p=.95, B32,
original style/final-alpha1/raw LION) for subsequent thesis work.
Use [the exact baseline contract and entrypoint](current_baseline.md).
GSD and calibrated10/30 semantic/sparse/weighted variants remain separate
experimental comparators; their historical coefficients cannot be silently
transferred to this host. Promotion does not establish global optimality,
isolated spectral/depth attribution, or full-data accuracy.

## 2026-10-31 — Chamfer executed-source audit and two untested transfers

[Code/Run/Paper/Inference/Open] [Source audit and refreshed literature](chamfer_guidance_implementation_literature_audit_20261031.md)
reproduces144head/4320batch accuracy/CI and304cache hashes;46historical audit
files and20members of two sealed source ZIPs match. No result-invalidating
loss-sign/reduction/detach/NN-routing/ID/metric defect was established in the
audited paths. This is not complete native-gradient certification. Fixed-X
semantic anchoring and pre-update votes are intentional; .1median calibration
allows P0 calibrated KL/C max7.0093 and H/C3.7240 on calibration states, not a
per-object cap or measured guided-trajectory tail. Two prospective candidates
are per-object semantic update capping and gradient forecasting between exact
sparse backward steps. EmbedOpt/Trust and RACER motivate these distinct
adaptations; original3DD style updates, prior H/KL/weighted/sparse, mean/H+JS,
early exit and projection are not relabelled as new. Six direct-citing PDFs
and current author pins were refreshed. No production change or GPU/Colab run;
new candidates, full native derivatives and deployment costs remain open.

## Agent A fixed ModelNet readouts integrated — 2026-10-30

[Run/Inference] CompletedOct25 all15/2468-ID/seed0 three-head observation:
probability mean exceeds own terminals by+0.7347/+0.9130/+0.8860pp, yet
remains0.9887–1.0778pp below historical separate original3DD. Background
regressions and other negative/zero rows are retained. No isolated spectral,
seed-stability, speed or novelty claim. Agent A closed with permissionOct25;
Agent B's subsequent studies/closure below remain unchanged.
[Full results, protocol and compact evidence](modelnet_multibackbone_trajectory_handoff_20261025.md).



## Agent B executed guidance/math audit — 2026-10-30

[User report/Code/Run/Inference/Open] Before the user's method decision, audited
sealed fixed/sensitivity sources,32fixed+120newGSD head configs/576source bindings;
29CPUregression/property tests pass. Beta2 smoothing is active, but uses restored
raw-eigenvalue/hardM800 legacy fidelity, not September normalized full-spectrum
smooth or full GSDTTA. No detached-gradient/transpose/missing-IGFT explanation found.
Known self-only isolation defect persists; six actual cached-object CPU graph
replays find one missed node in Scan/Gaussian, not CUDA prevalence or accuracy
causality. Prior full offdiag control did not improve mean accuracy.
S−U probabilitymean=-.190476pp,CI[-.535714,+.143155],single-seed development;
best calibrated S52.880952% slightly exceeds U52.809524% on that same cohort.
Final confirmation has no standaloneS/U arms. Historical normalized S>U+.1576pp
is preserved with its build/draw confounds; broad combined gains include SCD.
Latest grid fixes beta/M/graph and cannot reject all spectral formulations;
earlier beta/M studies also retain their null/negative findings. Existing
23pass/1numericfailure acceptance and all raw scores remain unchanged.
No production edit/newGPU/runtime allocation. User method decision is next;
no new experiment scheduled. [Full audit and evidence](guidance_mathematics_execution_audit_20261030.md).


## Multibackbone and trajectory evidence — 2026-10-19

[Run/Inference] Fixed published alternatives now have complete all15 seed0
source/original3DD/GSD terminal coverage on both datasets. Original improves
its source in6/6 cases; GSD terminal improves source in5/6 but loses to
original in6/6. Scan PointNeXt GSD terminal loses3.878371pp versus source and
4.475043pp versus original. The transferred legacy Point-MAE guidance settings
are not established optima for these heads. This is evidence of heterogeneous
transfer, not a universal spectral benefit or a reproduced GSDTTA method.

[Run/Inference] Fixed minimum entropy and equal probability mean over three
clean probes plus terminal improve all four own Scan terminals in seed0.
Mean gains are1.342513/1.457258/1.250717/1.560528pp for CurveNet/PointNeXt/
DGCNN/Point-MAE. Compared with separate original3DD runs, mean gives
+1.239243pp CurveNet,+0.883534pp DGCNN and−2.868617pp PointNeXt. These are
distinct comparisons: same-trajectory readout benefit versus whole-policy
reconstruction differences. No full matched Point-MAE Scan source/original
row, seed-stability claim or measured early-stop speedup is supplied.

[Open/Decision] The original and GSD flows change batch32/70, horizons5–35/
10–30, decoder style and DDIM final alpha. Isolate spectral guidance with a
same-flow spectral0/SCD1 control before attributing accuracy to that component;
then replicate the locked policy across seeds. Neither test was run in this
study. Test labels were not used for inference or a new hyperparameter search.
[Detailed final findings and evidence](gsd_multibackbone_final_findings_20261019.md).

## Unguided versus smooth-only - 2026-10-04

[Run/Inference] All15/seeds0-2 unguided61.2021% versus fixed beta .5,
alpha8.140161 smooth-only61.3596% gives an observed +0.1576 pp in all three
seeds. Native binary hashes differ between arms; repeated seeds do not remove
the method/build confound. This is a small positive development observation,
not a proven causal gain. Recorded smooth-only runtime is about4.46 times
unguided on the reported hardware. Historical same-smooth+SCD still has a
nonpositive increment versus SCD (-0.0279 pp).

[Run] Background is23.6224% unguided and23.8790% smooth-only despite35 actual
reverse steps, versus60.6699% in historical SCD-only. Other14 means are
63.8863/64.0368/64.1092%, respectively. Background dominates the descriptive
SCD-versus-no-SCD gap. Neither this pattern nor the negative descriptive
interaction proves harmful gradient conflict. Reuse common-state probes
before introducing projection or more parameters. See the
[accepted results and limits](gsd_guidance_ablation_results_20261004.md).

## V1 spectral-only Background evidence - 2026-10-04

[Run/Inference] The missing full Background seed0 run gives 23.1767%; the
archived 14 rows plus this run give a descriptive 61.1967% composite.
Against the archived full-screen SCD-only seed0, other-14 means differ by
-0.0434 pp but Background by -37.7229 pp. Thus the observed composite
deficit is concentrated in Background. Different revisions/native binaries,
one seed and unmatched random draws prevent a causal SCD-removal claim.
Wait for unguided and smooth-only Background outcomes before attributing
the failure to spectral fidelity, the graph, or absence of SCD. This does
not isolate smoothing. See the [validation report](../result/modelnet40_c/gsd_latent_spectral_v1/analysis_20261004_background/validation.md).

## Measured smoothing limits - 2026-10-01

[Run/Inference] The [smoothing diagnosis](gsd_smoothing_diagnosis_20261001.md)
supersedes the pending-v2-accuracy status below. Both selected smooth profiles
have nonpositive full-screen mean increments, including when restricted back
to full Gaussian/Impulse. Weighted spectral gradients are finite and applied;
small unweighted norms alone do not explain the null. Broad fidelity to a
corrupted latent reference and changed legacy graph/trajectory remain mechanism
hypotheses. Calibration has no negative local smooth/SCD cosines but measurable
style conflicts; accuracy causality is unproven. No all-15 matched hard-profile
arm exists, so a smoothing-specific regression has not been isolated.

## Proposed mathematics after paper reread - 2026-09-26

[Paper/Inference] GSDTTA's low-frequency shift and our low-frequency fidelity
have different roles. A source-faithful shift requires a driving adaptation
objective; it is not a spectral-matching loss. For scalar guidance in the
existing 3DD-TTA host, fixed-reference common-basis smooth spectral fidelity
is implemented as opt-in `gsd_latent_spectral_smooth_v2`; see the
[mathematics and test plan](gsd_guidance_math_20260926.md). It removes hard
rank boundaries but does not solve corrupted targets, wrong topology or slot
correspondence. The implementation is unverified on model data and has no
accuracy evidence; v1 and its archived results remain unchanged.

## Selected first GSD integration - 2026-09-23

[Code] The implemented opt-in `gsd_latent_spectral_v1` keeps the existing
SCD trajectory and adds static latent-XYZ spectral fidelity. It uses
`sum_b ||U_b^T(Qhat_b-Qref_b)||^2/(3*m_b)`, a detached common basis and
reference, and derivatives through the denoiser to local state and style.
Original encoded style is retained for final decode; weight zero delegates
directly to the original path. See [the mathematical design and audit](gsd_integration_20260922.md).
[Inference] H1 below is now testable under matched controls, not confirmed.
Low-band fidelity can also retain corruption. Physical graphs, dynamic bases,
all-feature distances, global diffusion and projection remain separate ideas.
[Open] Colab pilot and all-15 evidence are pending. Historical code descriptions
below refer to legacy branches unless explicitly superseded by this entry.

## Conceptual synthesis

3DD-TTA supplies a hierarchical generative prior and robust instance anchoring. GSDTTA supplies a graph-frequency view of point-cloud structure. PixelAsParam supplies a way to reason about competing guidance directions. The thesis synthesis is:

```text
corrupted point cloud
  → LION global/local latents
  → DDIM denoising trajectory
       ├─ SCD gradient: preserve reliable observed geometry
       ├─ spectral gradient: preserve/shape graph-frequency structure
       └─ conflict rule: combine or project gradients conditionally
  → decoded adapted point cloud
  → frozen Point-MAE classifier
```

This is a new composition. Evidence for each source method does not automatically validate the composition.

## Baseline objective

**[Code, corrected 2026-09-12]** At a reverse step, the baseline predicts a clean local latent and computes SCD between its first three channels and the original corrupted local latent's first three channels (`tta.py:68-75`). Decoder is called only after denoising (`:87-90`), not inside the loss loop. The gradient updates the noisy local state and conditioning representation. The hypothesis is that the LION prior removes corruption while latent-space SCD limits semantic drift. Earlier decoder-space wording is superseded; do not silently implement physical-space SCD during cleanup.

## Static latent spectral guidance

`tta_gsd.py` computes a graph eigenbasis from the original corrupted local latent and penalizes selected graph-frequency differences between the predicted clean latent and the original latent.

**Hypothesis H1:** low-frequency latent components contain corruption-resistant global shape information, so preserving them reduces semantic drift during SCD-guided reconstruction.

**Falsifiers:** no low-frequency energy concentration; no relationship between spectral loss and classification; matched runs perform no better or become less stable than 3DD-TTA.

**Risk:** preserving the corrupted latent spectrum can preserve corruption, especially if the graph itself is corrupted.

## Multiband guidance

The fork exposes low, mid, and high spectral bands.

**Hypothesis H2:** different corruptions require different bands—low frequencies for global structure, mid frequencies for parts, and carefully weighted high frequencies for local detail.

**Falsifiers:** band ablations show no consistent corruption-specific pattern after multiple seeds, or gains arise only from total gradient magnitude.

Use band-normalized losses or log band size and gradient norm. A sum over 400 coefficients and a mean over 16 coefficients are not comparable by their nominal weights.

**[Code]** Current mean spectra plus summed SCD have batch-dependent relative scale; changing batch size is a method factor as well as a random-number/compute factor. **[User report]** Mean trials gave smaller losses and higher accuracy than sum trials. Raw mean/sum values are not directly comparable. The user deferred sum plus smaller eta/gamma work until the baseline/spectral-off gates. Smaller shared rates change SCD too; later tests need individual band-count normalization, gradient/update logs and separate equivalence/weight/rate controls. See [audit section 3](code_audit_20260912.md).

## Dynamic eigenbasis

Dynamic mode periodically recomputes `U_current` from the changing predicted latent. Both the current prediction and the original target are projected into this current basis.

**Hypothesis H3:** an updated graph better tracks the denoised manifold and avoids anchoring optimization to a corrupted initial topology.

**Falsifiers:** eigenbasis instability dominates, runtime is prohibitive, or static basis is equally accurate under matched settings.

Mechanism diagnostics should use subspace distances/projectors for bands, not only raw eigenvector signs, because eigenvectors are sign-ambiguous and can rotate within near-degenerate eigenspaces.

**[Inference, clarification 2026-09-12]** Since original/predicted signals use the same current basis, shared sign flips and orthogonal rotations within a complete selected band preserve Frobenius/MSE loss. The concern is changing band projectors and near-degenerate spaces crossing a band boundary, not sign flips alone.

## Physical-basis-to-latent guidance

The physical variant builds `U` from XYZ but applies it to aligned local latent channels.

**Hypothesis H4:** LION retains point correspondence, allowing a physically meaningful topology to organize learned local features.

**Falsifiers:** correspondence tests fail; permuting latent point order does not behave as predicted; physical-basis loss does not correlate with decoded geometry or accuracy.

## Global/local diffusion

Sequential and synchronized variants denoise/adapt the global latent as well as the local latent.

**Hypothesis H5:** global latent correction helps with global corruptions such as scale/rotation/shear, where local SCD alone is insufficient.

**Precondition:** determine whether the decoder expects raw `shape_latent`, transformed `style_cond`, or another representation. Without this contract, a result cannot be interpreted as a clean global-latent ablation.

## Conflict-aware gradient composition

Let `g_s` be the weighted spectral gradient and `g_c` the weighted SCD gradient. The legacy `pxp-gradient-projection` branch's one-way mode preserves `g_s` and projects `g_c` when `g_s · g_c < 0`; its symmetric mode modifies both. Current `gsd-smooth-spectrum` uses their ordinary weighted sum and has no projection.

[Run/Inference] The [2026-10-04 composition review](gsd_scd_gradient_composition_review_20261004.md)
distinguishes local magnitude dominance from style conflicts using archived
common-state smooth probes. Weighted local sums rotate SCD by median
.054-.568 degrees, with no local conflicts in that scope. This is not v1
evidence. Obtain missing v1 geometry and prediction complementarity before
choosing per-example style projection, scale control, or separate trajectories.
SCD-priority projection protects SCD locally but need not protect spectral
progress; the proposed symmetric control explicitly tests both objectives.

**Hypothesis H6:** destructive SCD–spectral conflicts cause unstable or suboptimal steps; conditional projection improves final classification or reduces variance.

**Falsifiers:** conflict frequency is negligible; projection improves loss geometry but not accuracy; an equal-norm simple sum performs the same; benefits disappear with per-sample projection/common random numbers.

## Required ablation matrix

| Family | Minimum ablations |
|---|---|
| Baseline | source-only, LION reconstruction, original 3DD-TTA |
| Spectral | SCD only, low only, mid only, high only, low+mid+high, power off/on |
| Basis | static, dynamic with several intervals, physical basis |
| Scale | mean/sum or normalized equivalent, matched gradient norms |
| Style/global | static original decode, updated style decode, sequential, synchronized |
| Projection | none, spectral-priority, Chamfer-priority control, symmetric, per-sample versus batch |

Do not run the full matrix immediately. Use the staged protocol in [experiment_protocol.md](experiment_protocol.md) and promote only well-motivated configurations.

## Interpretation guardrails

- An accuracy gain with a different scheduler is not evidence for spectral guidance.
- A gain on a 25-sample prefix is a pilot signal, not a benchmark result.
- A lower spectral/SCD loss is not necessarily better classification.
- A negative gradient cosine is not automatically destructive; test the post-step outcome.
- ModelNet40-C results from GSDTTA's DGCNN/CurveNet/PointNeXt protocol are context, not a target for Point-MAE here.


## 2026-10-04 local/style objective routing

[User report/Code/Inference] New proposal: local SCD with spectral style,
plus its reverse as a control. Neither low-frequency guidance nor LION's
hierarchy establishes a one-to-one loss/block correspondence. Loss gradients
reach style through the local-prior Jacobian; block routing can still have
cross-block interference. Style-off anchors distinguish useful new guidance
from merely removing old guidance. SCD already adapts conditioning, while
global latent diffusion is inactive in the current GSD path.

[Planning] See [design](gsd_block_routing_design_20261004.md),
[implementation plan](gsd_block_routing_implementation_plan_20261004.md), and
[Colab phases](colab_gsd_block_routing_20261004.md). Initial style PCGrad is
per-example symmetric projection with an explicit cap at ordinary-sum norm,
and an ordinary-sum control at that applied norm. This cap is a documented
variant, not silently identical to standard PCGrad. Global diffusion,
CAGrad, norm calibration, ensembling and scheduling have separate evidence
gates; none is implemented by this planning record.


## 2026-10-11 - Clean diffusion prediction selection and temporal ensemble

[User report/Code/Inference/Open] The user proposes selecting low-entropy
Point-MAE predictions from clean intermediate diffusion estimates, or averaging
class probabilities across steps. Classifier weights, BN and token flow stay
fixed. The actual clean estimate is a latent; it requires VAE decoding before
Point-MAE. Observe pre-guidance clean latent with matching pre-update style and
retain the distinct original terminal decode as comparator.

Hypothesis: intermediate and terminal outputs have useful complementary errors,
and a label-free selector or temporal average improves all15 accuracy. Test
terminal/minimum entropy/equal probability mean on the same saved trajectory.
Falsifiers include no actual selector/ensemble gain, confident error selection,
a fixed earlier output matching the proposed adaptive rule, or equal-cost
terminal voting explaining the gain. Correlated steps are not independent
samples. Existing legacy/offdiag ensemble evidence is not temporal evidence.

Conditional efficiency hypotheses: causal early exit can save more work than
extra probes cost; one guidance component may be removable at acceptable
accuracy cost. Profile both/all/none guidance in the same host; shared backward
and upfront graph costs prevent additive runtime attribution. Active-batch
execution is required to establish real per-sample exit speedup.
See [trajectory proposal](gsd_trajectory_selection_20261011.md) and
[advisor agenda](advisor_meeting_log.md). Not implemented; no new GPU result.


## Later 2026-10-11 — Legacy trajectory observation implementation

[Code/CPU/Open] Implemented the bounded clean-trajectory hypothesis without
changing guidance, scheduler, classifier weights/BN/tokens or original terminal
inference. Three sparse decoded clean probes and terminal feed a CPU-only
minimum-entropy / equal-probability-mean comparison. See [implementation](gsd_trajectory_implementation_20261011.md).
Synthetic CPU equality is preservation evidence, not accuracy or CUDA evidence.
Confidently wrong selection and stable wrong trajectories are explicit diagnostics.
Early exit, GSD/SCD removal, Purge-Gate and independent generalization remain open.

## 2026-10-11 - Full-data clean-trajectory selector evidence

[Run/Inference/Open] Full all15 seed0 traces show same-trajectory terminal
64.5921%, minimum entropy65.0513% (+0.4592pp) and equal probability mean
65.1567% (+0.5646pp). The probability mean is positive in10/15 corruptions
but reduces Background2.6742pp; one-seed conditional bootstrap does not
establish seed stability. This is a promising small selector signal rather than
a1–2pp result or a speed result. An exploratory entropy-weighted mean may be
computed from saved logits, but tau must not be tuned/presented as confirmatory
on this same evaluation. [Full analysis and limits](gsd_trajectory_implementation_20261011.md).


## Literature-guided next hypotheses — 2026-10-30

[Paper/Code/Inference/Open] The [new review](diffusion_guidance_literature_review_20261030.md)
separates directly citing SATOR/MAMVI/TTAD/LoTT-PC/Uni-Adapter/GSDTTA from
contextual CloudFixer/GDA/Adaptive Guidance/SteeringTTA. SATOR's published
default also changes BN statistics; MAMVI updates normalization affine
parameters. Their reported gains do not transfer to our fully frozen state.
Primary code pins, PDF reference pages and access limits are preserved.

[Inference] Prioritize (A) fixed-timestep sparse real guidance backward,
with a matched style-update control, and (B) two-checkpoint semantic input
consistency through a frozen Point-MAE, with KL-only/marginal-entropy and
equal-readout/compute controls. Keep noise depth/host fixed within contrasts.
Secondary reliability-weighted SCD and causal early exit remain proposals.
Probability mean is a readout, not a gradient loss; SATOR keep-ratio is not a
diffusion-step ratio. No production change, new model output or GPU run.
No accuracy/speed improvement or novelty claim is established.

## 2026-10-31 — literature hypotheses now have separate outcomes

[Paper/Code/Run/Inference] The earlier30October proposal-only entry is historical.
Sparse backward, fixed-X symmetric KL, fixed-X marginal H and density-weighted
latent SCD were independently implemented on the fixed10/30 Chamfer-only
probability-mean host. Sparse is about21%faster with accuracy loss; weighted
loses accuracy on both datasets; KL intervals include0. H changes four-head
MN+.3254pp/Scan+.0833pp; CurveNet-primary Scan+.2381pp CI[-.1587,+.6349]
remains exploratory. No spectral computation or method combination was added.
The [paper/code/results index](chamfer_guidance_methods_results_20261031.md)
records intentional deviations from AG/CloudFixer/MAMVI/GDA and untested papers.
Causal early exit remains unimplemented. The next requested task is independent
code/provenance auditing and another literature review, not a new GPU phase.

## 2026-10-31 — bounded shape-prior hypothesis

[Paper/Code/Inference/Open] The [shape-latent review](shape_latent_tta_research_20261031.md)
separates original gradient-updated conditioning from running p(z)'s denoiser.
LION local training expects clean z; h is encoded conditioned on z. The
original final-z decoder choice has no verified author-intent explanation.
Historical dual defects/confounds are source evidence, not an attribution
of the user's unbound negative result. Existing decoder-only null remains.

[Inference] Candidate A: one low-noise global clean estimate, projected per
object around initial corrupted z, followed by equally bounded style updates.
Compare C vs anchor-only vs anchor+prior; preserve local/classifier RNG with
an independent global-noise generator. Fixed-h and reencoded-h controls are
distinct. Radius0 is style-off, not original C identity. Candidate B, only
after prior-specific benefit, uses a short independent global schedule and
guides predicted clean z toward initial z, differentiating to noisy z.
DPS/L-DPS motivate this chain; neither initial-z anchoring nor SCD is a
calibrated measurement likelihood. Strong anchoring may preserve corruption.

[Decision/Open] Start from clean-z/posterior-mean diagnostics and oracle-only
headroom before expensive global solvers. PSLD cycle/gluing, DAPS inner
sampling and CLAMP curvature are deferred. This revises no existing method
default and launches no experiment. The4Oct four-path/style-off optional
global plan remains a different mechanism study; do not pool its results.

## 2026-10-31 — bounded shape-prior pilot outcome

[User report/Code/Run/Inference] Later test approval supersedes the preceding
proposal-only state. [Fixed five-arm pilot](shape_latent_tta_results_20261031.md)
implemented one global clean query and guided3 at20/10/0 without h reencoding.
Baseline60.9375%, updated60.729167%, anchor/proposal60.3125%, guided3 60.416667%
on64exposed ModelNet objects/all15/seed0/Point-MAE. Proposal−anchor ties;
guided3−anchor is oneevent with CIincluding0. No method promoted.
Drift capping alone does not improve this cohort; low-noise global prediction
still pushes Gaussian z much farther than native style adaptation. This is
mechanism evidence and a null exploratory result, not a proof global priors
cannot help. Clean-z oracle and conditional-h compatibility remain untested.
No extra GPU phase or coefficient search follows automatically.

## 2026-10-31 — before compatibility guidance, measure clean-global headroom

[User report/Decision/Inference/Open] User prioritizes and approves a small
[clean-z four-arm diagnosis](shape_latent_oracle_pilot_20261031.md). Retain global
diffusion off. Compare original pair, clean-z/fixed-h, clean-z/conditional-h
from corrupted input, and clean pair; all preserve dirty Chamfer target and
matched random draws. Conditional reencoding tests a structural hypothesis,
not guaranteed compatibility. Proposed second-guidance metrics remain deferred.
Clean inputs are oracle information, not permissible deployed TTA evidence.

## 2026-10-31 — clean-global headroom positive, reencoding adds no gain

[Run/Inference/Decision] [Four-arm clean oracle](shape_latent_oracle_results_20261031.md)
gives B−A+4.0625pp and mainC−A+2.1875pp with positive conditional original-object
95% intervals, fixed64/all15/seed0/Point-MAE. B retains oldh, C reencodes
corrupted X under cleanz; C−B−1.875pp intervaltouches0. Global information is
useful in this host, while changed-pair incompatibility is not established as
the principal failure cause. Keep operational global prior off; generating
useful clean-global information without clean input is the open mechanism.
All960 clean-z samples lie outside previous5%ball, not proof of a better radius.
D−A+16.875pp is a full canonical local-input intervention under dirtyA-h anchor,
not a strict upper bound. Source labels, oracle leakage and no extra GPU scope
remain explicit. User reviews results before any continuation.

## 2026-10-31 — clean-data-free global direction, before more prior steps

[Run/Inference] [Oracle follow-on research](shape_latent_clean_free_research_20261031.md)
finds97.8677% of aggregate diagonal-Gaussian W2² clean/corrupt posterior
difference in means, not scales. This does not establish accuracy causation
or justify dropping posterior sampling. Existing bounded-prior null and
clean-z headroom remain; useful condition-free proposal is still unproven.

[Proposal/Open] First candidate: baseline denoise h once, decode in LION
frame, infer global mu*, set z'=z_d+(mu*−mu_d), retaining sigma_d*eps and
oldh/noise/Chamfer anchor. Compare AE-only encode–decode mean refresh to
isolate denoising from cycle bias. One direction screen precedes an optional
second local trajectory; total deployment cost includes both trajectories.
Second: local denoiser noise-prediction surrogate energy gradient w.r.t.z,
not exact conditional likelihood. Third: DMPlug-inspired differentiable
short global seed optimization, deferred until a useful data direction exists.
PSLD/RED-Diff/DMPlug/SILO/REED-VAE/MCLC/DiLO inform tradeoffs; no method is
implemented, combined, made default, or claimed novel. No new GPU launch.

## 2026-10-31 — mean refresh tested, weak positive without reliable gain

[Run/Inference/Decision] [Matched three-arm pilot](shape_latent_refresh_results_20261031.md)
implements the earlier clean-data-free mean direction candidate. Baseline
60.9375%, newmean+oldsigma*eps61.770833%, newmean+newsigma*sameeps61.25%.
Mean−baseline+.833333pp CI[-.520833,2.1875]; allthree contrast intervals include0.
No default change or established benefit; global diffusion remains off.

[Code/Run/Open] Candidate z is inferred from one shared baseline decoded X*;
second local trajectory restarts h0 with same noise/anchor/RNG. Conditional
h reencoding absent. Median clean-mean squared-error ratio .9535, mean of
ratios1.0454, AE-only1.0076/1.1105; mixed direction quality.960old input/eps
matches, posthoc target only. Actual probe/final z hashes and physical states
verify. Two-pass cost required; replay timing not deployment speedup. Further
seeds/unseen confirmation/conditional-energy or global-prior guidance remain
separate unrun choices, not automatic continuation.

## 2026-10-31 — Global proximal pilot accepted: distance improves, baseline gain unproven

[Run/Inference/Decision] [Completed result](shape_latent_proximal_results_20261031.md).
32 exposed ModelNet40-C objects × four fixed corruptions/seed0/Point-MAE:
original58/128=45.3125%, mean60=46.875%, prior3 54=42.1875%,
proxy3 59=46.09375%, oracle3 64=50%. Proxy3−original+.78125pp,
conditional object-cluster95%CI[−3.125,+4.6875]; proxy3−prior3+3.90625pp,
CI[0,+7.8125]. All six intervals include/touch0. Proxy3 aggregate clean-z
MSE ratio .895787 vs original; .852213 vs prior3. Weak exploratory mechanism
support, no reliable baseline gain or promotion; mean has one more correct event.
Oracle ratio .016414 is clean-information diagnosis, not deployable TTA/upper bound.

[Run/Code/Open] Pilot20shards/617-filemanifest and smoke10shards/567files accepted
Drive+local SHA/CRC and exact independent NumPy1 acceptance/outcome recount.
Physical global vectors/half-target/DDIM, imported lineage/h0/noise/anchor,
private Gaussian/RNG, own-z probes/final, source and frozen models pass.
Same source/state/RNG smoke/pilot still change some predictions; paired
bootstrap excludes that numerical repeat variance and seed/unseen transfer.
No extra GPU repeat, grid or full-data run. Scientific ledger478.451071s
including smoke, local transition, pilot and remote raw archive;2400s cap.
Raw pilot SHA f00225f0e404d8d7eb410030e5cb2abc2718122e9ee5d794168efccb64336293.
Source a822dirty346files; manifest690caa62…e15f5/sourceZIP1b2fa5b4…23c82;
actual executed98148d90…542b9. Own proximalr1 preserved; no teardown.

[Decision/Open] Operational global diffusion remains off. End-to-end method
requires baseline firstpass/proxy encoder plus second local trajectory; replay
worker timing does not establish deployment speed. Final source/operator/derived archival is accepted; this scoped result is selected for verified normal integration publication.

## 2026-10-31 — Conditional denoising gradient: literature/code audit, unrun

[User report/Paper/Code/Inference/Open] [Focused research](shape_latent_gradient_research_20261031.md)
reviews10 primary full texts, ICML metadata and pinned official Diffusion-TTA
code. The earlier clean-free B candidate is reprioritized after weak
mean/proxy pilots: fixed detached h* plus actual local noise-prediction
energy gradient through condition z, with frozen weights. CWGF§3.2/Eq.21
provides a score-matching condition-gradient connection; arbitrary few-t
MSE is still a surrogate, not exact conditional likelihood. Diffusion-TTA/
Classifier support continuous conditioning and paired-noise variance control.
P2L condition C maps to LION z; its diffusion latent maps to local h.

[Inference/Proposal] Diagnose held-out energy specificity, direction versus
paired clean z, corrupted-h/self-confirmation controls and actual CUDA
finite differences first; only then transport via global clean-estimate
Jacobian to noisy global z in a DPS-inspired sampler. Clean targets/labels
remain posthoc diagnostics, never inference objectives or per-example step
selection. Original h0/noise/anchor/own-z decoder/frozen state and whole
pipeline cost must remain explicit. The old proximal no_grad half-target
experiment did not test this gradient. No method implementation, GPU run,
accuracy gain, convergence or novelty claim; operational default unchanged.

[Run/Open] New CLI19:47:53UTC server inventory has no active sessions, after
last confirmed owned proximalr1 live19:11–19:13UTC. No teardown/allocation
issued; exact disappearance time/cause unknown. Earlier live-runtime notes
are superseded operationally, while all accepted raw/source/derived archives
and scientific results remain preserved.

## 2026-10-31 UTC / 2026-11-01 local — Two-start conditional-gradient pilot accepted

[Run/Code/Inference/Decision] [Results](shape_latent_conditional_results_20261031.md)
test encoder original_style versus final SCD updated_style, same detached
firstpass h*, original h0/noise/anchor/own-z PM decoder.32exposed objects ×
four corruptions/seed0/Point-MAE. Encoder off42.1875%, prior43.75%,
guided42.96875%; SCD off/prior42.96875%, guided41.40625%. Guided−own-off
+.78125pp CI[−2.34375,4.6875] /−1.5625pp CI[−4.6875,1.5625]. All seven
conditional object-cluster intervals include0; no reliable gain or default
promotion. Encoder guided ties firstpass42.96875%; numerical repeat limits
matter for one-event differences.

[Run/Inference] Actual small CUDA condition/global-chain derivative gate
passes both starts, relative finite-difference errors3.16–6.49% under10%
tolerance. Conditional clean-gradient first-step cosine medians .141/.126
are weakly positive and decay across steps. Final clean-z MSE .134194536/
.133730226 vs starting .128359380/.127878650: +4.546%/+4.576%. Guidance
reduces drift vs matched prior by .994%/.916%, and held-out energy by about
.13%, but does not converge closer than the initial latent. SCD start itself
reduces encoder MSE only .375%. Clean targets are posthoc only; no selector,
coefficient or step tuning with oracle/labels. Surrogate is not likelihood.

[Run/Code/Open] Canonical10/native/data/checkpoint/strictCPU gates,807-file
technical and874-file pilot Drive/local SHA/CRC, physical state/RNG/global
DDIM/correction/own-z decoder and independent exact PM/outcomes/latents
recount pass. Two operator API errors preserved; completed firstpass reused
rather than rerun. Native repeat predictions vary even for exact input/z/
h0/noise/source/model/RNG; bootstrap excludes this variance. Seven prior
production identities unchanged; new code is an exploratory source audit.
Scientific ledger970.088193s; whole registered-to-research-end3239.514669s,
under prospective59min/1165s caps; timing amendment preceded full pilot and
did not change science. Own conditionalr1/monitor85488 preserved, no teardown.
More seeds/unseen confirmation or a pure conditional-energy step without
global prior remain unrun choices, not automatic scope expansion.

## 2026-10-31 21:34 UTC / 2026-11-01 local — Baseline scope and closed conditional study

[Run/Code/Inference/Decision] [Conditional results](shape_latent_conditional_results_20261031.md)
retain the two-start null result: native derivatives pass, but guided final
clean-z MSE increases about4.55%/4.58% over each start; all seven accuracy
contrast intervals include0. SCD initialization has no reliable advantage.

Reaggregating the already accepted refresh baseline gives585/960=60.9375%
on64objects/all15,117/256=45.703125% on64/the same4 corruptions, and55/128=
42.96875% on the exact current32/the same4. Current firstpass also55/128.
The apparent17.96875pp drop is reproduced by scope alone on old predictions;
rotation/lidar carry2/4 instead of2/15 weight. This does not certify full-data
performance or equality of individual/native predictions. Keep absolute
accuracy comparisons on matched IDs/corruptions/severity/readout/seeds.

[User report/Run/Decision] Completed conditionalr1 was explicitly closed at
user request; CLI stop succeeded and21:34:18UTC server inventory has no
assignment. Owned monitor85488 stopped; all existing raw/source/derived
roundtrips were verified beforehand. Earlier keep-live statements are dated
history. No new GPU/seed/grid or default change; clean-z recovery remains open.


## 2026-11-01 — Two-pass LION full reencoding pilot

[Run/Inference/Decision] [Accepted pilot](lion_reencode_results_20261101.md) tests a complete N8/B35 baseline → decoder2048LION frame → q(z|X*)q(h|X*,z) → fresh N3local diffusion, global prior off. Common explicit posterior/local Gaussians, new h1XYZ SCD reference, own initial decoder z. On64exposed/all15/seed0, second PM loses2.5pp and equal pooled PM loses.9375pp to own first PM; both intervals include0. Cycle-only loses.5208pp (uncertain), while paired archived clean-z MSE improves5.14%. Thus better global latent proximity alone does not establish task improvement. No isolation of local reencoding, anchor reset, renewed noise or extra diffusion; no universal anti-reencoding claim. N5/entropy/additional seeds or unseen confirmation unrun, baseline unchanged.


## 2026-11-01 — N5/N8 second-only replay follow-up

[Run/Inference/Decision] [Accepted follow-up](lion_reencode_depth_results_20261101.md) fixes the archived first output and reencoded z1/h1/noise/RNG, then compares current N3/5/8 local depth policies. First PM60.5208%; second57.9167/56.5625/55.3125%, pooled59.8958/59.3750/59.4792%. More depth does not recover accuracy in this exposed single-seed pilot. Second terminal also declines; PM alone is not isolated as the cause. Exact-input native prior nonrepeatability is confirmed and reported; fresh full N3 control replaces assumed numerical replay parity. No global-z change across depths, no z-only/h-only/anchor separation, no full-pipeline speed claim. Keep baseline; no extra search.

## 2026-11-01 — Spectral style guidance versus guided global diffusion

[Code/Run/Inference/Open] [Audit and separate-loss assessment](shape_latent_spectral_guidance_audit_20261101.md)
reconciles old GSD routing with recent shape pilots. Frozen local prediction
spectral loss has a real conditioning-z gradient by chain rule; it is not a
copy of the8192-D h gradient into128-D z. R_SG(local SCD/style spectral)
167/256=65.234375% vs R_S0(style off)164/256=64.0625%, +1.171875pp,
64examples/corruption/Gaussian-Impulse-Background-Shear/seed0; global prior
unused. No matched standard-SCD superiority claim; cross-phase controls have
different input/native identities. Later style projection replication gives
+.8464pp vs matched C_SCD on256/fourcorruptions/three seeds, still no global prior.
Later all15 component confirmation shows no general C+S advantage; Point-MAE
MN C64.3492→CS64.3968%, Scan34.3810→33.9048%.

[Code/Open] Legacy a458cd4 dual_seq global phase is unguided; dual_sync does
update global next_noisy_z from local spectral/SCD loss, but detaches the
global-step output and feeds its noisy state as clean conditioning. This
cuts the global denoiser Jacobian, not all subsequent local-condition gradient.
No file-bound old dual accuracy/runtime was recovered in the documented
history/result search. Do not invent a negative score or call it never coded.
Recent actual conditional guidance uses epsilon-MSE, not Graph Spectral Loss.

[Inference/Decision] Separate block objectives may be useful, but local
low-frequency fidelity does not guarantee a semantic z direction, and both
SCD/spectral may preserve the same corrupted anchor. Different h/z objectives
need not be one scalar-gradient system. Prefer an isolated z-objective
comparison with unchanged local SCD and matched style-off/standard-SCD/norm
controls before jointly changing global DDIM. Pure conditional-energy steps
without global prior remain unrun. No implementation, GPU, model/default or
peer-runtime action. Current source7bf0/a82200a dirty preserved; audit based
on latest shared6ff2e49 plus recoverable legacy Git sources and old accepted
analysis files. New note/compact audit only; raw archives untouched.

## 2026-11-01 — New-agent smooth spectral style-routing search handoff

[User report/Proposal/Code/Open] User requests another agent to allocate a new
Colab and retest local-SCD/style-spectral with smoothing, independent rates
and M search; current agent prepares docs/prompt only. [Plan](scdh_spectralz_search_plan_20261101.md)
and [complete startup prompt](scdh_spectralz_agent_handoff_20261101.md).
No implementation, numerical model experiment, runtime query/allocation or
peer intervention. Source7bf0/a82200a dirty preserved; current shared7cec870
and newer baseline/retrospective evidence reconciled rather than overwriting.

[Code/Proposal] eta/gamma names reverse between baseline/composition and
legacy v2. Use semantic local alpha_h and effective spectral-style kappa_z.
Modern all-active degree-normalized smooth does not use M as a heat cutoff;
primary proposed profile explicitly reuses truncated raw-lambda legacy_l2
beta2 with fixed minimal offdiag-corrected graph. This is declared, not a
claim that isolate correction/smoothing guarantees accuracy improvement.
Spectral lambda and style step are redundant as separate search dimensions.

[Proposal/Open] Label-free style-only gradient norm calibration freezes b_M;
5M ×4rho at alpha_h.03, then2selected pairs at alpha_h.01/.03/.05 with
completed .03 reuse and matched SCD/style-off controls: at most30dev64/all15/
seed0 conditions. Positive-dev winner freeze → disjoint128/all15/three-seed,
3–4arms/max12conditions; no confirmation retuning. Up to51,840core events,
plus technical/calibration and384fresh timing events. Draft2–4h whole GPU
estimate requires the Colab skill's explicit >60min approval before scientific
GPU phase, after concrete code/source/assets/commands are reviewable. Exact
budget/source/ID manifests and numeric calibration are not yet produced.
Global prior/refresh/default changes/full benchmark excluded. First next step:
implementer Batch1 audit/CPU contracts, not launching historical experiments.


## 2026-11-01 — finite SCD-h / smooth spectral-z study completed

[Run/Decision] Separate spectral step calibration/grid with fixed local SCD.03
selected M400/rho1 on development (+.625pp vsC), but128stage-disjoint IDs/all15/
three seeds gave spectral65.5729%, C65.5903%, Z065.4861%. Paired−.01736pp vsC
CI[−.39931,+.36458]; +.08681pp vsZ0 CI[−.3125,+.46875]. Macro14 lower than both
controls; BG higher descriptively. Fresh B32 cost3.338×Gaussian/2.810×BG.
Do not promote this opt-in profile. GFT/native coordinate math checks pass;
absence of accuracy gain is not an established GFT-transpose bug or universal
spectral harm. Raw-lambda/graf-density/reference-anchor transfer hypotheses
remain causal questions. [Results, independent acceptance and limits](scdh_spectralz_results_20261101.md).


## 2026-11-03 — physical decoder spectral guidance and H8 bounded evidence

[Run/Code/Inference] [Native pilot/results](decoded_physical_spectral_results_20261103.md).
On the exact prepared encoder input X, compare decoded Y via fixed F_X. This
uses a common physical graph and still anchors corrupted X. LION decoder
D=Πh+.01R permits an explicit frozen-residual surrogate with the same pointwise
loss value but gradient Πᵀ2F_X(Y−X)/(3N); the omitted term is .01J_Rᵀg_X.
Two Gaussian objects/three checkpoints give post-denoiser joint-gradient
cos>=.999839; broader validity and accuracy remain open. H8 skips decoder
backward while retaining its live forward. Removing the forward graph by also
detaching decoder inputs failed a predeclared native-value gate and was reverted.
Native repeat drift and graph setup must be controlled before total-cost/gain
claims. Defaults and accepted N8Chamfer+PM baseline remain unchanged.

## 2026-11-07 — Standalone robust proximal/lift proposal: accepted negative and uncertain results

[Paper/Run/Code/Inference/Open] [Nov4literature and derivations](gsd_lion_spectral_literature_20261104.md), [Nov5results](gsd_hypotheses_results_20261105.md), [status inventory](gsd_hypotheses_test_inventory_20261107.md). Generic graph-posterior correction is acknowledged prior art, not novelty. In this separate study's local H1–H4 naming, reconstructed-anchor superiority is unestablished, robust-surface mean benefit uncertain, and uniform lambda1 worse than lambda0.784SPD solves/actual frozen-Huber descent and DDIM algebra pass while direct coordinate identity lift fails. Cached F application and graph construction/PCG costs remain separate; no SCD throughput/accuracy benefit. Future final physical refinement or measured decoder-aware lift requires independent validation; neither was implemented here. Preserve later comprehensive decoder/graph/native diagnostics as a different dated protocol, not overwritten evidence.


## 2026-11-10 — matched terminal acceleration and same-logit reductions

[Code/Run/Inference] T5→P5 -1.0417pp,95%CI[-3.5417,+1.2500],32.1167%less time; T8→P8 -1.8750pp,95%CI[-4.3750,+0.6250],35.3848%less time; P8-PM→P8-LM +0.2083pp,95%CI[+0.0000,+0.6250]; P8→P8-PM +3.9583pp,95%CI[+2.0833,+6.0417],-42.0284%less time.
[Bounded pilot](terminal_logit_pilot_results_20261110.md):32 original objects,
all15/s5/Point-MAE/seed0/B32, repeat0 primary, fresh repeats1/2 separate.
Classic uses actual tta.py; proximal N5/N8 is terminal-only, one decoder/head
and zero denoiser backward steps. LM/PM share exactclean2/4/6+terminal8 logits.
These are operational pipeline comparisons with frozen settings, not a new
optimizer novelty claim. Native floor fails55/80, so no isolated guidance
causal attribution or strict native parity. Full-data/held-out/multiseed
confirmation was not run; current proximal N8+PM baseline remains unchanged.

## 26 Aralık 2026 · Flow Matching ve kısa XYZ yolu

[Paper/Inference] [3B TTA taraması, §5–10](flow_matching_20261226.md). MRFM testte yerel çözücü bütçesi öğreniyor. A2CFlow çiftlerden öğrenilmiş LiDAR restorasyonunu sabit segmentasyon önünde sınamış. ModelNet40-C ve ScanObjectNN-C üzerinde aynı tek nesne sınıflandırma protokolünde FM emsali doğrulanmadı. İlk kullanım iddiası çıkarılamaz.

[Code/Inference] Aynı ε ağı ve zamanlarda deterministik adımı normalize edilmiş Euler biçiminde yazmak mümkündür. Proksimal düzeltme δ, bir sonraki temiz uç katsayısıyla çarpılır. Sadece hızı değiştirmek eşitliği bozar. Bu dönüşüm yeni FM eğitimi sayılmaz. [Önerilen kontroller](flow_matching_20261226.md#14--hipotezi-yanlışlayacak-deney) önce 5 ve 9 çağrıda mevcut önsel, sonra aynı temiz kaynaktan difüzyon ve FM. Bozuk-temiz çiftlerle eğitilen sürümde doğrudan regresyonu ayrıca sınamak gerekir. Sıfır XYZ PM korunuyor.

## 26 Aralık 2026 · Seçili adımlarda akış hızını gözlemle yönlendirme

[User report/Inference] [Yöntem eki](flow_matching_guidance_20261226.md). Kullanıcı, proksimal SCD ile belirli adımlardaki hız vektörlerini yönlendirme fikrini önceliklendirdi. Temiz uç düzeltmesi `δ`, seçili bir adımda mevcut konum korunursa duruma `λ h δ/(1−s)` olarak eklenir. XYZ'nin ε tahminini koruyan kuralı `λ s′ δ` ekler. Aynı eşleşmede katsayılar eşitlenirse tek adım çakışır. Hız gösterimini tek başına katkı sayma.

[Open] İlk karşılaştırma donmuş mevcut önselde aynı çağrı bütçesi ve tek son kararla. Zamanlama, düzeltme büyüklüğü ve eşleme sayısını ayır. Yeni FM eğitimini aynı temiz kaynağı gören difüzyonla karşılaştır. Bozuk-temiz eğitim çiftlerinin katkısını ayrı ölç. Sıfır XYZ PM çalışma referansı olarak kalıyor.

## 26 Aralık 2026 · Son şekil üzerinden hız yönlendirmesi

[User report/Inference] [Aynı noktadan iki son şekil tahmini](flow_matching_guidance_20261226.md#6--son-şekli-iki-farklı-yoldan-tahmin-etme). Hızı kalan süre boyunca sabit tutmak önceki öneriyle aynı. Geçici bir kopyada kalan hızları yeniden hesaplamak farklı bir öneri. İkisinde de gözlemden gelen proksimal farkı hıza ekleyip tek adım uygula. Ek ağ çağrılarını ayrıca say. [Tek buluttaki yön farkı](evidence/flow_matching_20261226/endpoint_check.json) doğruluk etkisini belirlemiyor.

[Open] Eğitim maliyetini sınırlamak için önce eldeki XYZ kontrolü. WFM için sınıfsız kullanımı doğrulanmış ağırlık bulunursa ModelNet40-C öncelikli. Hui'nin ayrı modelleri için sabit sandalye modeliyle üç veri kümesinde aktarım ve diğer sınıfları bozma riski birlikte ölçülmeli.

## 26 Aralık 2026 · WFM'de ağ ve girdi güncellemesi

[Code/Inference] [WFM eğitim kodu ve karar sırası](flow_matching_guidance_20261226.md#8--wfm-deposu-ve-ince-ayar-kararı). SCD testte girdi hızını değiştirir. Kaynakta ince ayar yalnız uyumlu ön eğitim ağırlığı ve ölçülmüş uyumsuzluk varsa değerlendirilecek. Mevcut kodda çıplak `train()` yeni ağ parametreleri oluşturur.

## 26 Aralık 2026 · Son şekil kestirimiyle testte hız yönlendirmesi

[Paper/Inference] [UBone3D, Denklem 10–13](flow_matching_20261226.md#5-ubone3d-ile-son-şekilden-hız-düzeltmesi) A kolundaki mevcut hızdan son şekli kestirme ve geç adımlarda gözlemle hızı düzeltme fikrine emsal. Fizik simülatörü üzerinden yönlü Chamfer gradyanı kullanıyor. MRFM'nin optimize ettiği değişken yama başına adım sayısı. Her iki çalışma için görevi ve testte değişeni belirt. [Dağılım kaymasında 3B TTA](flow_matching_20261226.md#veri-kümesi-kısıtı-olmadan-3b-tta) ayrı bir iddia. Proksimal SCD'nin sınıflandırmada ek yararı açık.

## 26 Aralık 2026 · CloudFixer XYZ ile FM başlangıcı

[Run/Inference] [Katman karşılaştırması ve CPU testi](flow_matching_guidance_20261226.md#9--cloudfixer-ağırlıklarını-hız-ağına-aktarma). CloudFixer'ın XYZ projeksiyonu, zaman tokenı, 12 Transformer bloğu ve çıkışı birlikte korunabiliyor. Dört başlığa geçiş aynı gizli genişlikte bile dikkat çıktısını değiştiriyor. İlk denemede 8 başlığı koru. Dondurulmuş çözücüden sonra son iki blok, son LayerNorm ve çıkışın ince ayarını aynı mimarinin rastgele başlangıcıyla karşılaştır. Önceki sıfırdan eğitim önceliği bu denetimle güncellendi. Hız dönüşümünün tek başına yeni bir eğitim yolu veya doğruluk kazancı sağlaması beklenmemeli.

## 26 Aralık 2026 · Hız için eğitim çiftleri ve duruş

[User report/Run/Inference] [CloudFixer üzerinde üç eşleme ve ayrı dönüş kontrolü](flow_matching_training_20261226.md). Otuz dokuz milyon parametreli donmuş XYZ ağının bağımsız Gauss girişi beklenen ölçeği korudu. Noktaları OT ile eşlemek hedef hareketini kısaltıyor ve girdi dağılımını değiştiriyor. İlk eğitimde bağımsız eşlemeyi koru. Sonrasında hibrit ve tam OT'yi ayrı karşılaştır. Her nesne için ortak açısal hız yerel XYZ hareketinden ayrılabilir. Yönlendirmede referansı da aynı çerçeveye taşı. Yönü belirsiz veya simetrik nesnelerde fazla düzeltmeyi denetle. Açısal başlığın kazancı açık.

## 26 Aralık 2026 · Eğitimde sentetik onarım ve test anında uyarlama

[Paper/Code/Inference] [Yedi difüzyonsuz yaklaşım ve eğitim çiftleri](tta_training_20261226.md). Uni-Adapter önceden eğitilmiş çok kipli modeli test akışında prototiplerle destekliyor. MATE ve SMART-PC yardımcı görevlerini temiz kaynakta öğreniyor. Kendi çalışmamızda bağımsız Gauss ve bozuk–temiz eşleri ayrı eğit. Aynı sınıflandırıcıda iki koşulu da proksimal SCD açık ve kapalı ölç. Eşli eğitimde ayrıca aynı veriden tek geçişli artık düzeltmeyi karşılaştır. Yalnızca görülen türde kazanmak yeni bozulmalara genelleme kanıtı sağlamaz.

## 26 Aralık 2026 · Tek eğitim hakkı ve SCD referansı

[User report/Paper/Run/Inference] [Veri artırma taraması](tta_augmentation_20261226.md) · [Tek eğitim ve çerçeve deneyi](flow_matching_pilot_20261226.md). Önceki çoklu eğitim önerisi bütçeye bağlı. Hazır Transformer üzerinde sınıfsız eşli onarım, temiz hedefe bağımsız Gauss, eğim ve birleşik örnekler ilk aday. ModelNet40-C'nin üreticisi ve verileri eğitim dışında. Aynı hedefe rijit hareketi iki kez yazma. [Geometri kontrolü](flow_matching_pilot_20261226.md#dönüş-ve-scd-için-cpu-kontrolü) gerçek ters dönüş verildiğinde ham gözlemle hizalanmış gözlem arasındaki farkı gösteriyor. SCD'yi sırf açı büyük diye kapatmadan önce referansı birlikte taşı. Karar eşiğini kalan açı ve alt örnek tutarlılığıyla, yalnız kaynaktan belirlemeyi sına. Sıfır XYZ PM referans.
