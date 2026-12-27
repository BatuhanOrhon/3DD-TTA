# XYZ ve LION için başlangıç gürültüsü deney sırası

27 Aralık 2026 · [Literatür ve adayların denklemleri](../xyz_initialization_literature_20261227.md) · [Üç alanda sonuçlar](../xyz_karsilastirma_20261227.md) · [Çevrimdışı seçim deneyi](../evidence/xyz_noise_20261227/README.md)

**[User report/Plan] Araştırma sorusu** Dondurulmuş bir 3B diffusion modelinde, gözlemdeki bozulma türünü veya sınıfı bilmeden başlangıç gürültüsünün dağılımını seçmek uyarlamayı iyileştirir mi? Kullanıcı önce geometriye bağlı gürültü, sonra önselden yön, aynı bilginin guidance olarak kontrolü, dönüş kıyası, LION ve son doğrulama sırasını onayladı. Ayırt edici modelle zaman seçimi de ayrıca sınanacak. Bu kayıtta yeni GPU sonucu yok.

## Ölçülmüş durum

[Run] Sabit katsayılı gradyanla %95 SCD, t80/500, 8 ters güncelleme, toplam 9 denoiser çağrısı, tek t0 kararı. Şiddet 5, temiz hariç, 15 tür eşit ağırlıklı. [DGCNN geliştirme ölçümleri](../xyz_joint_classify_20261226.md) her alanda aynı 120 eğitim nesnesinde. Tablonun ilk üç satırında yüzey onaylı t50 PCA açık. Yarım ve tam Gauss aynı çekimi kullanıyor.

| Ölçüm | ModelNet40 | ScanObjectNN |
|---|---:|---:|
| Sıfır / yarım / tam Gauss | %68,50 / %69,50 / %68,11 | %71,22 / %69,61 / %62,39 |
| Sıfır eksi tam, eşli %95 aralık | +0,39 [−1,50 … +2,17] | +8,83 [+5,61 … +12,00] |
| Temiz yüzey yüzdeliği ile genlik seçimi | %69,06 | %70,39 |
| **Poz kapalı ilk deneyin kontrolleri**, sıfır / yarım / tam | %67,72 / %68,56 / %67,06 | %71,00 / %69,50 / %62,39 |

- [Run] Yüzey istatistiğiyle seçimin sıfıra farkı +0,56 ve −0,83 puan. Scan’de yalnız ModelNet istatistiği kullanılırsa −2,61 puan. Etiketlerden her tür için üç genliğin en iyisini seçmenin mevcut çekimde en iyi sabite kazancı 19 ve 5 doğru. Bu tanı hesabı örnek başına seçimi veya yeni bir dağılımı sınırlamaz.
- [Run] [Önceki eşli tam test](../paired_final_20261220.md) farklı protokolde proksimal SCD ve PM ile sıfır eksi tam Gauss farkını DGCNN ve CurveNet’te ModelNet40-C için −1,15 / −0,68, ScanObjectNN-C için +6,24 / +7,13 puan buldu. [Scan’de gradyan ve proksimal ayrımı](../xyz_contributions_20261226.md) %58,34 ve %58,28. Proksimalin bağımsız hız kazancı yok.
- [Run] [Tek yön, aynı filtre ve CF30](../xyz_karsilastirma_20261227.md) karşısında XYZ PM farkları ModelNet +0,11, Scan −0,17, ShapeNet-C’de ShapeNet önseliyle −1,56, ModelNet önseliyle +1,35 puan. ShapeNet’te farkın değişimi +2,92 [−0,10 … +6,56]. 55 sınıflı aynı Point-MAE ve 21 sınıfı kapsayan aynı 64 test nesnesi. Aktarım kanıtı henüz zayıf. Sabit kamera tersi ve 8. komşu filtresini bağımsız katkı sayma.
- [Run] Başlangıç sıfır ve karar t0 iken onaylı PCA eksi kapalı, Rotation’da +11,67 / +3,33 / +7,81 puan. Geri kalan 14’ün neti üç panelde de sıfır. [Eşli dış kıyas ve ShapeNet sonuçları](../xyz_transfer_20261226.md) ile yukarıdaki L4 tablosu farklı yürütümler. T4 sayıları ve L4 sayıları değiştirilebilir kabul edilmemeli.
- [Inference] En iyi basit ayarın veri kümesine göre değişmesi yeni deney için gerekçe. Başlangıç gürültüsü üzerinden guidance, veri bağımlı kovaryans ve örnek başına zaman seçiminin literatürde öncülleri var. Özgünlük iddiasını aynı bütçede hem XYZ hem LION’da ölçülen, etiket ve bozulma adına dayanmayan belirli mekanizmayla sınırla.

## Uygulama sırası

### 1. Geometriye bağlı başlangıç

[Plan] İlk deneyde filtre, kaynak güveni, ikinci yön, PM ve poz düzeltmesi kapalı. [Kısa XYZ örnekleyicisi](../../cloudfixer_diffusion.py) ve [eski giriş yolu](../evidence/xyz_joint_classify_20261226/inference.py) üzerinde aynı maskeleri, ölçeği ve önseli koru. Çiftlerin birbirine göre hareketiyle ortak hareketine, [literatür kaydının 4. bölümündeki](../xyz_initialization_literature_20261227.md) ikinci moment denklemine göre ayrı rastgelelik ver.

Önce küçük bir CPU kontrolünde eşleşme ve sıra değişimine duyarlılığı, tekil noktaları, çift kapsamını, katsayılar eşitken izotropik sonuca dönüşü, sıfır normu ve kırpılma sıklığını doğrula. Sıra testinde gürültüyü de aynı permütasyonla taşı. Çift yoksa seçili sabit kontrolü çalıştır ve say. Sonra yeni aday, sıfır, yarım, tam, eş normlu izotropik, tek katsayılı moment ve karıştırılmış çiftleri eşle. Girdilerin hemen hepsinde aynı katsayılar çıkarsa bunu kaydet ve adayın ek hesap maliyetini büyütme.

### 2. Kaynak önselinden yön

[Plan] İlk tahminin gözlemden farkını kullan. Gözleme doğru ters işareti, aynı normda rastgele yönü, aynı başlangıcı veren deterministik ön düzeltmeyi ve kısa inversion’ı kontrol et. İşareti birim testle doğrula. Kaynak sınıflandırıcının doğruluk veya güven tahminini kullanma. Donmuş önselden gelen bu kol için ham kaynak örnekleri gerekmiyor.

### 3. Başlangıç mı, ilk guidance adımı mı?

[Plan] Aynı bilgiyi ilk temiz tahmine uygulayan kontrol ekle. SCD referansını değiştirme. Ön sorgu + sekiz çağrı ile standart dokuz çağrıyı karşılaştır. Ön sorgu + dokuz için ayrıca on çağrılı eş maliyetli kontrol kullan. Gerçek çağrı ve tek nesne gecikmesini ayrı kaydet. Yalnız girdiyi deterministik kaydırıyorsak bunu ayrı bir gürültü dağılımı katkısı sayma.

### 3 ek. Discriminator-Guided Adaptive Diffusion’ın 3B uyarlaması

[Paper] [Olivato, Beyan ve Murino, §3.2–3.3, Şekil 2 ve §4](https://arxiv.org/html/2604.23636). Gürültülenmiş, kaynak benzeri üretilen görüntüler ile gürültülenmiş hedef görüntülerini ayıran ikili bir model çevrimdışı eğitiliyor. Test sırasında bütün ağlar donduruluyor. Hedef alana ait olma güveni düştüğünde ileri süreç duruyor. Makale yeniden ölçeklenmiş 100 zaman, genel 0,5 eşiği, ikili çapraz entropi, Adam, 2 × 10⁻⁵ ve 10 eğitim turu bildiriyor. Bu karar nesne sınıfı güveninden farklı. Sınıflandırıcının eski cevabına dönmüyor.

[Code] [Yazar deposunun](https://github.com/fmolivato/dgadiffusion/tree/2782710ae9e1ba16d2dab4aff02fb6d94fbfc740) 2782710 sürümü 27 Aralık’ta incelendi. [Eğitim kodunda](https://github.com/fmolivato/dgadiffusion/blob/2782710ae9e1ba16d2dab4aff02fb6d94fbfc740/main.py#L49-L173) varsayılan 5 tur, AdamW ve ağırlıklı ikili çapraz entropi var. Kaynak ve hedef klasörlerini alan veri yükleyicisi içe aktarılıyor. Bu sürümde `dataset.py` bulunamadığı için orijinal eğitim bölmesini ve üretilmiş kaynakların kullanımını koddan doğrulayamadık. [Değerlendirme kodundaki](https://github.com/fmolivato/dgadiffusion/blob/2782710ae9e1ba16d2dab4aff02fb6d94fbfc740/eval_reconstruction.py#L245-L343) varsayılan `noise` yolunda 0, 5, …, 95 zamanlarında ayrı gürültü sorguları var. Zamanı da alan ayırt edici modelin çıktısı ilk kez 0,5 veya altındaysa ilgili indis seçiliyor. Hiç geçiş yoksa bütün değerler eşit ve ilk indis seçiliyor. Seçim 60 veya üzerindeyse kod değeri 0’a çeviriyor. Düzeltilmek üzere seçilen zamanda yeni gürültü çekiliyor. [Model](https://github.com/fmolivato/dgadiffusion/blob/2782710ae9e1ba16d2dab4aff02fb6d94fbfc740/model.py#L84-L110) ve [eğitimde zaman seçimi](https://github.com/fmolivato/dgadiffusion/blob/2782710ae9e1ba16d2dab4aff02fb6d94fbfc740/utils.py#L137-L165) ayrıca incelendi.

[Plan] Üç değişkeni ayır. *t* zaman ve ağın beklediği gürültü düzeyi, *ρ* sabit zamanda rastgele terimin katsayısı, kovaryans ise bu terimin yönlere göre dağılımı. Sıfır başlangıçta dahi *t* seçimi ağı ve ölçeği değiştirir. Aşağıdaki kollar yazar sonucunun yeniden üretimi olarak raporlanmamalı.

1. **Veri erişimini isimlendir.** Makaleye yakın kolda kaynak benzeri bulutları dondurulmuş diffusion modelinden üret ve hedef benzeri örnekleri ayrı, etiketsiz eğitim nesnelerinden al. Üretim mümkün değilse temiz kaynak eğitim verisi ile bozulmuş eğitim örneklerinin kullanıldığı kolu kaynak verisi gerektiren bir uyarlama olarak raporla. Bu iki protokolü karıştırma. İlk 120’lik paneller, ayrılmış 120’lik doğrulamalar ve test kimlikleri ayırt edici eğitimine girmesin. Doğal hedef örnekleri ve sentetik hedef benzetimini ayrı belirt.
2. **Sızıntıyı engelle.** Her iki sınıfta aynı zaman dağılımı, ön işleme, nokta sayısı, tekrar/dolgu ve ölçek kullan. Kimlik bazlı ayır. Sınıf etiketi, bozulma adı ve şiddet girdi olmasın. Küçük, nokta sırasına değişmez ve zaman koşullu bir ikili ağ yeterli. Kaynak ile üretilmiş örnekleri sırf üretici izinden ayırıp ayırmadığını temizden temize negatif kontrolle incele. Daha önce öğretilmeyen bozulma türünde aktarımı raporla.
3. **Zaman kuralını kaydet.** XYZ’de ilk öneri 40, 60, 80, 100, 120 / 500 ve sabit 0,5 eşik. Bunlar pilot tercihleri, makale ayarları değil. Olasılık ilk kez 0,5 veya altına indiğinde ilgili zamanı seç. Hiç düşmezse ilk pilotta t80’e dön ve oranı bildir. Bu geri dönüş kullanıcı tarafından belirlenmedi. Kodun ilk indise dönmesiyle farkı ayrıca raporla. Orijinal 0 indisini sekiz ters adım isteyen [grid](../../cloudfixer_diffusion.py) fonksiyonuna geçirme. LION için zamanı doğrudan kopyalamak yerine σ/α oranını eşle. Farklı başlangıçlarda t50 her çizelgede bulunmadığından poz ilk kıyasta kapalı.
4. **İzole et.** Aynı sekiz ters güncellemeyle sabit t80, her sabit aday zaman, ayırt edicinin seçtiği zaman ve seçilen zamanların nesneler arasında rastgele karıştırılması. İlk karşılaştırmada standart Gauss kullan. Ardından aynı zaman kararlarıyla sıfır ve yeni kovaryans yöntemini eşle. Böylece ayırt edicinin gürültülü sorguları ile ters zincirin başlangıç çekimi ayrılır. Sorgu, eğitim ve kaynak üretim maliyetini sakla. Zaman dağılımı, eşik geçememe oranı, bağımsız alan ayırma doğruluğu ve nihai sınıf doğruluğunu raporla.
5. **Karar.** Aynı zaman histogramı rastgele dağıtıldığında kazanç korunursa örneğe özel zaman seçiminin etkisi gösterilemez. Ayırt edici faydalı olsa dahi bu mekanizmanın öncülünü açıkça atfet. Ek eğitim gerektirmeyen adayların katkı testlerini bağımsız tut.

### 4. Poz düzeltmesi

[Plan] Aynı t50 durumunda kapalı, PCA, yüzey onaylı PCA, yalnız 6B dönüş ve 6B dönüş + aynı yüzey onayı. Son iki kol CloudFixer’dan uyarlama. SCD öncesi hedefi dondur. Yalnız referansın R parametresine türev al. Kalıcı nokta kayması kapalı. Tam CF9/30 bağımsız kalır. İlk deney t80 ve sıfırda. Yeni zaman çizelgesi t50 içermiyorsa pozu sessizce atlama, birleşik deneyin tanımını önceden yaz. Dönüş açısı, kapsama, Rotation, diğer 14, temiz, tek nesne gecikmesi ve her iki yönde değişen doğru sayıları ayrı.

### 5. LION aktarımı

[Plan] Başarılı başlangıç kuralını [LION yerel temsilinin](../../tta.py) ilk üç kanalına uygula. Dördüncü kanal, kodlayıcı çekimi, stil, N, SCD ve okuma eşleşsin. Ortak daldaki `knowledge/lion_kaggle_results_20261227.md` ve `knowledge/lion_legacy_20261227.md` kayıtlarını oku. N ve PM değişikliklerini başlangıç etkisiyle karıştırma. Diğer oturumun deneylerini, süreçlerini ve dallarını değiştirme. LION sonucu yoksa iki diffusion ailesi için genelleme iddiası da yok.

### 6. Doğrulama ve karar

[Plan] Başarıyı aynı zincirde en iyi önceden sabitlenmiş başlangıca ve eş normlu izotropik kontrole göre değerlendir. Sistem hedefi aynı ön işlemede CF30’a karşı **her veri kümesinde 15 tür ortalamasında +2–3 yüzde puan**. DGCNN’den sonra ikinci bir sınıflandırıcı, şiddet 1–5 ve temiz veri, birden çok tohum (ilk öneri 0/1/2), nesne bazlı eşli %95 aralıklar, düzelen/bozulan kararlar, çağrı sayısı ve B1 süre/bellek ayrı. Doğrulamadan önce aday, çoklu karşılaştırma planı ve kabul edilen temiz kayıp sınırını dondur. [ModelNet](../evidence/xyz_joint_20261226/modelnet_split.json) ve [Scan](../evidence/xyz_joint_20261226/scan_split.json) için ayrılmış 120’şer nesneyi yalnız bu aşamada kullan. ShapeNet-C’de 64 keşif nesnesinin dışındaki, daha geniş ve sınıfları kapsayan örneklemi önceden sabitle. Her iki önseli aynı başlık ve aynı kimliklerle eşle.

## Devam için kanıt ve kapsam

- [Code/Run] Temel araştırma dalı `research/xyz-contribution-audit-20261226`, ölçüm ve tarama tabanı `436bcaa`. [Eğitim panelleri](../xyz_joint_20261226.md), [sınıflandırma ve tekrar komutları](../evidence/xyz_joint_classify_20261226/README.md), [kaynak yüzey seçimi](../evidence/xyz_noise_20261227/README.md), [ön işlem ve özgünlük denetimi](../xyz_repair_20261226.md). Yerel ham klasörler `result/preparation/xyz_joint_classify_20261226/`, `result/preparation/xyz_transfer_20261226/` ve `result/preparation/xyz_repair_20261226/`. Arşivlerdeki yöntem, önsel, nesne ve tohum değişmedikçe kaynak, CF9 ve CF30’u yeniden çalıştırma. Yeni kimlik veya değişen koşul için uygun kontrolü yeniden üret.
- [Run] 27 Aralık 09.13 UTC kontrolünde Colab CLI etkin oturum göstermedi. Önceki notlardaki açık T4/L4 durumları tarihsel. Eski VM, kurulum ve gönderim makbuzlarını yeni bir çalışma için kullanma. Yeni hesaplamaya geçmeden önce envanteri ve kullanıcıya ait doğru atamayı doğrula. Bu kayıt model çalıştırma komutu içermiyor.
- [Open] Ayırt edici zaman seçimi, iki yeni başlangıç kuralı, 6B dönüş kıyası ve bağımsız doğrulama ölçülmedi. Yazar kodunun eksik eğitim veri yükleyicisi nedeniyle birebir 2B tekrar iddiası yok.
