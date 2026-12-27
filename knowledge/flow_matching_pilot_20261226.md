# Tek uzun eğitim bütçesinde Flow Matching ve dönüş

**26 Aralık 2026** · [TTA ve veri artırma taraması](tta_augmentation_20261226.md) · [Eğitim çiftleri ve eski deneyler](flow_matching_training_20261226.md) · [Uç tahmininden SCD](flow_matching_guidance_20261226.md#6--son-şekli-iki-farklı-yoldan-tahmin-etme) · [Tez referansı](current_baseline.md)

**[User report]** İnce ayar günler sürebilir ve tek bir uzun eğitim hakkımız olabilir. Temiz eğitim nesnelerine kendi sürekli rastgele Gauss gürültümüzü ve dönüşümüzü uygulayalım. ModelNet40-C üreticisini, şiddet reçetelerini, hazır bozuk örnekleri ve temiz test eşlerini eğitim ile seçim dışında tutalım. Büyük açıda SCD'yi, küçük açıda açısal düzeltmeyi kapatma önerisini sınayalım.

**[Inference/Open] Güncel tercih.** Hazır CloudFixer XYZ Transformer'ından bir kez ince ayar yapma imkânı varsa ilk aday, sınıf koşulu olmayan eşli onarım ve ortak eğim tahmini. Eski bağımsız Gauss önseli donmuş kontrol olarak kalıyor. Bu, daha önceki [çoklu eğitim ve üç tohum önerisini](flow_matching_guidance_20261226.md#5--eğitim-ve-sınama-sırası) tek bütçe için güncelliyor. Sıfır XYZ PM tez referansı değişmedi. Veri karışımı, sınırlar ve eşik henüz seçilmedi. Yeni bir FM modeli eğitilmedi.

## Üç araştırma sonucu kararı nasıl etkiliyor?

1. **[Paper/Code]** [Literatür ayrımı](tta_augmentation_20261226.md). Uni3D dönüşlerle temsil öğreniyor. Uni-Adapter test akışında bellek kullanıyor. MATE, ortak eğitiminde benzer artırmalardan kaçınıyor. Point-DAE hangi ailelerin ön eğitimde görüldüğünü ayrıca veriyor. Biz, bilinen ailelerde eşli denetim kullandığımızı raporlayacağız.
2. **[Code/Run]** [Ağırlık denetiminde](flow_matching_guidance_20261226.md#9--cloudfixer-ağırlıklarını-hız-ağına-aktarma) CloudFixer'ın 12 bloğu ve 8 dikkat başlığı korunabiliyor. Eski ε ağını hıza dönüştürmek aynı yol üzerinde denoising kaybını yeniden ağırlıklandırıyor. [40 nesnedeki bağımsız Gauss, tam OT ve hibrit denetimi](flow_matching_training_20261226.md#noktaların-eşleştirilmesi) donmuş ağı hangi girdinin daha az şaşırttığını inceledi. Temizleme eğitimi sonrasındaki sıralamayı bilmiyoruz. [Hazır WFM ve Hui ağırlıkları](flow_matching_guidance_20261226.md#8--wfm-deposu-ve-ince-ayar-kararı) için etiketsiz tek nesneye uygun aktarım doğrulanmadı.
3. **[Run]** [Arşivlenmiş ScanObjectNN-C deneyi](flow_matching_20261226.md#tekrar-kontrol-etmek-için), DGCNN, şiddet 5, tohum 0. Rotation'da proksimal SCD kapalıyken 309/581, Sıfır XYZ PM'de 341/581 doğru. Eşli fark +5,51 puan, 54 düzeltme, 22 kayıp, nominal %95 aralık [+2,58, +8,43]. Uyarlamasız hizalı kaynak 361/581. SCD'nin katkısı olumlu, kaynağa göre toplam sonuç −3,44 puan. Yerel `b65116b:knowledge/evidence/xyz_contributions_20261226/scan.csv` dosyasında `rotation,XYZ_PM,no_scd` ve `rotation,XYZ_PM,aligned`. SCD değişince t50 PCA kararı da değişebiliyor. Bu geçmiş difüzyon ölçümünden FM için eşik seçmiyoruz.

## Üretim sözleşmesi

**[Inference]** Önce nesne kimliklerini ayır. Sonra her gösterimde bağımsız çekim yap. Geçerli XYZ koordinatlarından merkezi çıkarıp bulutun tek standart sapmasına bölen işlemi `N`, CloudFixer eksenlerine getirilmiş temiz şekli `X` ile gösterelim. İlk sürüm 2.048 noktalı, aynı örnek içinde nokta kimliğini koruyan dönüşümlerle sınırlı.

| Eğitim örneği | Gözlem | Yerel hedef | Dönüş hedefi |
|---|---|---|---|
| Temiz | `X` | Sıfır | Sıfır |
| Gürültü | `U=N(X+σ ε)` | Gürültüyü gider | Sıfır |
| Eğim | `R X` | Sıfır | Ters eğim |
| Birleşik | `R U` | Gürültüyü gider | Ters eğim |

- `ε` her noktada bağımsız standart Gauss. `σ` sürekli, fiziksel ölçeği tanımlanmış ve eğitimden belirlenmiş bir aralıkta çekilir. `A∼N(0,I) → X` şekil üretimi ile `X+σ ε → X` eşli onarım farklıdır. Gözlemi normalize ederken kendisinden ölçülen istatistikleri kullan. Temiz merkezin veya ölçeğin testte verileceğini varsayma.
- `R=Exp([r]×)`. Önce ortak yukarı ekseni güvenilir şekillerde yatay düzlemde rastgele eksen ve sürekli eğim kullan. Eksen, açı, gürültü çekimi, örnek sırası ve akış zamanı birbirinden bağımsız olmalı. Dönüş büyüklüğüyle gürültü büyüklüğünü eşleştirme. Temiz ve tek etkili örneklerle bir başlığın diğerini gereksiz yere tetiklemesini ölç. Bağımsız izotropik gürültü dağılımı dönmeyle değişmez. Sırf gürültüyü dönüşten sonra eklemek yeni bir sınama dağılımı oluşturmaz.
- Ortak bir yatay dönüşle çeşitlendirme yapılırsa giriş ve hedefe birlikte uygula. Hedefi de rastgele çevirdiğin bir eksende mutlak yön kestirmeye çalışma. Simetri ve bilinmeyen ön yön nedeniyle ilk aday yalnız eğim. Z çevresindeki dönüşler ayrı sınanacak. Resmî Rotation ailesini **kısmen görülmüş** olarak raporla.
- Dört durum, gürültü ve eğimi bağımsız olarak açıp kapatarak üretilebilir. İlk ucuz kontrolde gürültü ve eğimin her biri 1/2 olasılıkla seçilirse dört durumun beklenen payları %25 olur. Bu oran optimal veya nihai sayılmıyor. Davranışı doğrulamadan eğitim reçetesine dönüştürme. Kimlik ve dönemden üretilen alt tohumları ayır. Her dönemde aynı nesneye aynı açıyı verme.
- İlk uzun eğitimde eksiltme, yabancı nokta ekleme, arka plan, örtülme veya LiDAR benzetimi yok. Bunlar nokta eşliğini ve gözlem sürecini değiştirir. Bu aileler hakkında çıkarımı ayrı raporla. Resmî test bulutlarından şiddet, kırpma, eksen, normalize etme dizisi veya örnek oranı türetme.

## Bir kez eğitilecek aday

**[Inference/Open]** Tek omurga, nokta başına yerel hız `v` ve nesne başına açısal hız `ω`. Başlangıç adayı, ilk on Transformer bloğunu dondurup son iki blok ve son normalizasyonu yeni hız çıkışlarıyla eğitmek. Yeni zamanı doğrudan koşulla. Eski ε çıkışını `s` ile bölen dönüşüm bozuk girdinin başladığı `s=0` için tanımsız. Ağa sınıf, temiz eş, gerçek açı, şiddet ya da bozulma adı verme.

**[Inference]** Dönüşü iki kez öğretmemek için aşağıdaki yol öneriliyor. Sütun vektörleri kullanıldı. `U` gürültülü fakat eğimsiz ara bulut, `Y=R U` eğitim gözlemi. `s` nesne başına tek bir akış zamanı.

```text
B_s = Exp((1−s)[r]×)
Z_s = B_s ((1−s)U + sX)
v*  = B_s (X−U)                 yerel hız
ω*  = −r                       radyan / birim zaman
dZ_s/ds = v* + ω* × Z_s
Z_{s+h} = Exp(h[ω]×) (Z_s + h v)
```

`Z_0=Y`, `Z_1=X`. Saf dönüşte yerel hedef sıfırdır. Bu örneklerde ayrıca `X−Y` yerel hedefi verilirse dönüş iki kez öğrenilir. Bu tanım koşullu yolun toplam hızını iki bileşene ayırıyor. İki ayrı kayıp seçimi toplam hız hatasına otomatik eşdeğer değil. Geçerli noktalarda yerel MSE ile nesne başına açısal MSE'yi ayrı ortala. Göreli ölçeği ve ortak bloklara gelen gradyanları kısa kontrolde kaydet, katsayıyı kaynaktan sabitle. Gerçek başlangıç `s=0` eğitimde de örneklensin. `s=1` terminalinde yeni hız sorgusu gerekmez.

### Proksimal SCD ile birleşim

**[Code]** [Geçerli sampler](../cloudfixer_diffusion.py#L134-L161) ilgili adımda önce SCD yapıyor. Çıkış dönüşü seçilirse temiz tahmin, ε ve referans birlikte taşınıyor. [Sabit eşleşmeli proksimal işlem](../pointcloud_proximal.py#L5-L16) kendi başına mutlak yön belirleyemez.

**[Inference]** Kalan süre `b=1−s`, tahmini kalan dönüş `E=Exp(b[ω]×)`, önceki adımların gerçekten uygulanan birikimli dönüşü `A` olsun. İlk durumda `A=I`. Sabit hız varsayımıyla son şekil ve referans aynı son çerçevede karşılaştırılır.

```text
q      = E (Z_s + b v)
Y_ref  = E A Y
δ      = prox_SCD(q, Y_ref) − q
Z_next = Exp(h[ω]×) (Z_s + h v + λ (h/b) Eᵀ δ)
A_next = Exp(h[ω]×) A
```

Sadece seçili adımlarda `0<h≤b` için uygula. `λ=0` olduğunda eşleştirmeyi atla. Konumda düzeltme için son çerçeveden geri dönüş `Eᵀ` gereklidir. Referansı yalnız kabul edilen rijit dönüşle taşı, yerel temizleme adımlarını ona kopyalama. Uygulamada satır vektörleri için matrisleri transpoze et. [Önceki son şekil önerisindeki](flow_matching_guidance_20261226.md#6--son-şekli-iki-farklı-yoldan-tahmin-etme) kısa ek çözümle uç tahmini daha maliyetli bir kontrol olarak kalıyor.

**[Inference]** Her iki buluta aynı rijit dönüşü uygulamak Öklid mesafelerini korur. Bu nedenle ideal aritmetikte, aynı eşleşmelerde `Eᵀ δ` doğrudan `Z_s+b v` ile `A Y` arasında hesaplanabilir. Önemli fark, birikmiş dönüşü ham gözleme de uygulamaktır. Aynı dönüşü iki tarafa eklemek güven ölçüsü üretmez.

| [User report/Inference] Durum | Sınanacak davranış |
|---|---|
| Küçük ve güvenilir kalan açı | Açısal düzeltmeyi bastır, yerel hız ve seçilen adımlardaki SCD ile ilerle. |
| Büyük ve güvenilir kalan açı | Kullanıcının önerisinde o adımda SCD kapalı. Karşılaştırmada referansı taşıyarak SCD'yi açık tut. Eğim azaldığında yeniden etkinleştirmeyi sına. |
| Büyük fakat yönü kararsız veya simetrik nesne | Büyük tek dönüş uygulama. Açısal öneriyi sınırla veya atla. Yerel düzeltmenin temiz kaybını denetle. |

Kararı `||ω||` tek başına vermesin. Kalan dönüş açısını `d_SO(3)(I,E)` ile ölç. Küçük açılarda bu yaklaşık `(1−s)||ω||` radyan. İki nokta alt örneklemesinin önerdiği kalan dönüşlerin açısal farkını güven göstergesi olarak sınayabiliriz. İki tahmin aynı yönde yanlış olabilir. Bu ek maliyeti say. Karar `ω` değerini değiştirirse bütün dönüşleri kabul edilmiş değerle yeniden hesapla. Alt ve üst eşiği yalnız kaynak doğrulamasında seç. Geçiş aralığında önceki kararı koruma ayrı bir seçenek. Hiçbir sayısal eşik henüz onaylanmadı.

## Uzun eğitimden önce geçilecek kontroller

[Inference/Open] Bunlar önerilen deney kuralları. Henüz eğitim yapılmadı. Birden fazla tam eğitim, eşli eğitim ile temiz önselin nedensel karşılaştırması ve eğitim tohumları arasındaki değişkenlik bütçeye bağlı kalıyor.

### Veriyi ayırma

1. [ModelNet40 kaynağının](flow_matching_guidance_20261226.md#5--eğitim-ve-sınama-sırası) 9.840 eğitim kimliğini, bütün artırmalardan önce ve sınıf dağılımını koruyarak böl. Önerilen oranlar %80 eğitim, %10 model ve eşik seçimi, %10 kilitli iç sınama. Bölüm tohumu 20261226. Daha önce incelenen 16, 80 ve 40 nesnelik panellerin birleşimini kilitli bölümden çıkar. Kimlik, dosya özeti ve yakın kopya denetimini kaydet. Bu yeni bölüm önerisi önceki %90/%10 örneğini güncelliyor.
2. Ön eğitimde kaynak nesneleri görülmüş olabilir. CloudFixer yazar kodunda [temiz testle model seçimi olasılığı](cloudfixer_denoiser_transfer_audit_20261112.md) bulunuyor. Eski tez çalışmalarında kıyas sonuçlarına da bakıldı. Kilitli iç bölüm yalnız bu ince ayar ve eşik seçimi için saklanmış olacak. Tarihsel testleri hiç görülmemiş dış doğrulama olarak raporlama.
3. Eğitim dosya listesi yalnız temiz eğitim parçalarından oluşsun. Dönüş ve gürültüyü her çağrıda üret. Eğitim işçileri ve yeniden başlatma için tohumları nesne, dönem ve görünümle kaydet. Aynı çekim tekrar kurulduğunda aynı örneği vermeli, dönem değiştiğinde örnek yenilenmeli. Model girdisi yalnız o andaki noktalar ve zamandan oluşsun.
4. Seçim bölümünde sabit çekimler kullan. İç sınama nesnelerinde aşağıdaki panelleri önceden tanımla. Sınama sonuçlarını gördükten sonra ayar değişirse bu bölüm artık geliştirme verisidir.

| Panel | Soru | Uygulama |
|---|---|---|
| Temiz ve aynı üretici | Yeni nesneye aktarım ve temiz kayıp | Temiz, gürültü, eğim, ikisi birlikte. Yeni nesneler ve yeni çekimler. |
| Aynı aile, farklı zorluk | Şiddet değişince ne oluyor? | Eğitim aralığı dışında fiziksel olarak makul büyüklükler. Bu deneyi görülmemiş aile sayma. |
| Ayrı üretici | Model hangi ipucuna bağımlı? | Eş büyüklükte yönlü veya uzamsal korelasyonlu gürültü, eğim için farklı eksen dağılımı ve bileşik dönüşler. Aynı örnekte ölçülen yer değiştirmeyi ve kaynağın performansını raporla. |
| Saklı aile | Eğitimde hiç üretilmeyen bozulmaya aktarım var mı? | Örneğin bağımsız kısmi görünüm veya arka plan. Nokta sayısı değişiyorsa satır bazında RMSE kullanma. |
| Resmî değerlendirme | Kıyas sonuçları ne? | Model, eşikler ve çizelge kilitlendikten sonra ModelNet40-C, ayrıca aktarım için ShapeNet-C ve ScanObjectNN-C. Aynı sınıflandırıcı, maskeler ve okuma bütçesi. Daha önceki kıyas erişimini açıkla. |

### Ucuz ön kontrol ve durdurma koşulları

- **Üretici.** Kimlik kesişimi, tekrarlı tohum, geçersiz koordinat, sabit açı yığını, yön işaretinde dengesizlik, nokta sayısı veya dosya sırasından kestirilebilen bozulma varsa önce üreticiyi düzelt. Sınıf başına açı ve gürültü histogramlarını, RMS yer değiştirmeyi ve en yakın komşu uzaklığına oranını kaydet. En küçük ve en büyük değerlerde şekilleri görsel olarak denetle.
- **Kestirme ipuçları.** Aynı şekil ve açıda gürültüyü değiştir, aynı gürültüde açıyı değiştir. Nokta sırasını ortak bir permütasyonla karıştırınca açısal çıktı sabit kalmalı, yerel çıktı aynı sırada değişmeli. Model yalnız sıra, dolgu, ölçek veya dosya kalıntılarından etkileniyorsa bu özellikleri kaldır. Gerçek geometriye ait istatistiklerin bozulmayla ilişkili çıkması tek başına sızıntı kanıtı değildir.
- **Geometri.** Temizde iki hedef de sıfır. Saf eğimde ikili uzaklıklar korunmalı ve doğru işaretle ters dönüş temiz örneği vermeli. Birleşik durumda gerçek hızlarla bir ara ve bir son adım analitik yolla uyuşmalı. Yeni eğitim veri yükleyicisi ile ağın aldığı tensör üzerinde de tekrarla.
- **Kısa eğitim kontrolü.** Önce yalnız eğitimden sabit küçük bir grupta kayıpları ve iki başlığa ulaşan gradyanları izle. Ardından yeni çekimler ve seçim nesnelerinde bak. Sıfır hızdan daha iyi olamayan başlık, temizde sistematik dönme, NaN, yanlış ölçek veya geri yükleme farkı varsa günler sürecek aşamayı durdur. Küçük grubu öğrenmek kapasite kontrolüdür, genelleme kanıtı sağlamaz.
- **Tek çalışmayı koruma.** Model, optimizasyon, zamanlayıcı, varsa EMA ve karışık duyarlık durumu, örnekleyici konumu, rastgele sayı üreteçleri ve bölüm özetlerini birlikte sakla. Kısa kesintiden sonraki bir sonraki grup ile kaybı kesintisiz yürütümle karşılaştır. Süre ve bellek bütçesini gerçek adım ölçümünden çıkar. Şu aşamada gün sayısı ölçülmedi.

### Aynı ağırlıkla hangi iddialar sınanabilir?

[Inference] Aynı kaydedilmiş ağ için açısal hareket ve SCD kapalı, yalnız SCD, yalnız açısal hareket, ikisi birlikte hizalı SCD ve koşullu geçişi eşli değerlendir. Yerel hız bütün bu kollarda açık. Ham referans yalnız tanı kontrolü. Tek adım ve çoklu adım, ağ çağrısı, ek güven ölçümü ve süreyi ayrı göster. Başlangıç kıyasları uyarlamasız kaynak, Sıfır XYZ PM ve donmuş CloudFixer kontrolü. Bu düzen, açık olan bileşenlerin **çıkarım sırasındaki** etkisini ölçüyor. Ayrı eğitim gerektiren doğrudan regresyon ve eğitimsiz başlangıçla üstünlük iddiası kurmuyoruz.

[Open] Birincil hedef, donmuş sınıflandırıcıda aynı örneklerin makro top-1'ı ve temiz doğru kaybı. Her aile için düzelen ve bozulan kararlar, medyan ve kuyruk açı hatası, yeni temiz hareket, süre, bellek ve SCD çağrı sayısını da ver. Önceden belirlenen temiz kayıp sınırını sağlayamayan adayın ilerlemesini durdur. Sınır ve eşikler seçim bölümü açılmadan önce tanımlanmalı veya seçimde nasıl belirlenecekleri yazılmalı. Tek eğitim tohumu 0 önerisiyle genelleme belirsizliğini nesne kimliğine göre eşli bootstrap ile raporla. Farklı test çekimleri eğitim tohumu belirsizliğini ölçmez. SCD ek kazanç sağlamazsa uyarlama katkısı iddiasını geri çek. Ayrı kontrol olmadan kazancı tek bir eğitim bileşenine atfetme.

## Dönüş ve SCD için CPU kontrolü

**[Run] Açısal çıktı.** [Önceki 120 kayıtta](evidence/flow_matching_20261226/angular_probe.csv) her nesnenin temiz ve ±15° girişindeki `pred_deg` büyüklüğünü eşledik. Eğim X çevresindeyken 38/40, Z çevresindeyken 20/40 nesnede temizden büyük. Temiz ile dönmüş 40 × 40 çiftte büyük değerin dönmüş gruba ait olma oranı (eşitlik yarım) X için 0,962, Z için 0,491. Ortalamalar temiz 0,173°, X 1,146°, Z 0,172°. Bu sinyal mevcut denoiser'ın yer değiştirmesinden çıkarılan rijit bileşen. Öğrenilmiş bir açısal başlığın doğruluğu veya güveni olarak kullanma.

**[Run] Çerçeve deneyi.** [Kod](evidence/flow_matching_20261226/scd_frame_probe.py) ve [320 kayıt](evidence/flow_matching_20261226/scd_frame_probe.csv). Aynı 40 kaynak eğitim nesnesinde dört durum, iki uç tahmini. Her satır için üç düzeltme seçeneği. Sadece analizde **gerçek ters dönüş verildi**. Böylece modelin yönü bulma hatasını dışarıda tutup, zaten hizalanmış bir tahmini hangi referansa çektiğimizi sınadık. Ölçüt geçerli nokta eşliğinde nesne başına `sqrt(mean((q−X)²))`, sonra 40 nesne ortalaması. Küçük değer daha iyi.

| Uç tahmini | Girdi | SCD kapalı | Ham gözlem | Hizalı gözlem | Hizalı, hamdan daha iyi |
|---|---|---:|---:|---:|---:|
| Donmuş ağ | Temiz | 0,07626 | 0,07063 | 0,07063 | Aynı |
| Donmuş ağ | Gürültü | 0,08622 | 0,08205 | 0,08205 | Aynı |
| Donmuş ağ | Eğim | 0,07626 | 0,07352 | 0,07063 | 39/40 |
| Donmuş ağ | İkisi | 0,08622 | 0,08444 | 0,08205 | 38/40 |
| Denetim, `q=(X+U)/2` | Temiz | 0 | 0 | 0 | Aynı |
| Denetim, `q=(X+U)/2` | Gürültü | 0,02259 | 0,02490 | 0,02490 | Aynı |
| Denetim, `q=(X+U)/2` | Eğim | 0 | 0,01267 | ≈0 | 40/40 |
| Denetim, `q=(X+U)/2` | İkisi | 0,02259 | 0,02896 | 0,02490 | 26/40 |

**[Inference]** Doğru dönüş verildiğinde hizalı referans, donmuş ağın ilk tahminindeki koordinat hatasını azalttı. Tam ters dönüş nedeniyle hizalı girdi ve referans açısız çiftle zaten örtüşüyor. Satırlar bağımsız tekrarlamalar değil. İkinci uç yapay olarak hedefe yakın. O uçta gürültü varken hizalı SCD bile kalan hatayı ortalama 0,02259'dan 0,02490'a yükseltti. Dolayısıyla SCD'nin yararı açının yanı sıra hangi uçtan ve ne kadar güvenilir bir gözlemden başlandığına bağlı olabilir. Bu sonuç sınıflandırma başarısını, öğrenilen pozun güvenilirliğini veya ideal eşiği ölçmüyor.

**[Code/Run] Tekrarlama.** [Önceki okuyucu](evidence/dgcnn_gate_20261220/modelnet_train.py#L21-L43) yalnız beş temiz eğitim parçasını okudu. [Önsel ve yükleyici](evidence/flow_matching_20261226/cloudfixer_velocity.py#L15-L35) dosya özetini ve yazar sürümünü doğruladı. B1, CPU, dört iş parçacığı, Python 3.11.17, PyTorch 2.16.0, NumPy 2.4.6, SciPy 1.17.1, h5py 3.16.0 ve Open3D 0.19.0. Seçim tohumu 20261226. Yeni çekim 20261227 + eğitim sıra numarası. Nesne başına yatay eksen azimutu [0, 2π), eğim [0, π/6), σ ise [0, medyan en yakın komşu uzaklığı) aralıklarında düzgün çekildi. Gerçekleşen açı 0,168°–28,549°, σ 0,00102–0,11218. Bu değerler yalnız mekanizma deneyi içindir.

- `frozen` satırları `k=80`, sıfır ek başlangıç gürültüsü, tek ε tahmini ve tek [proksimal işlem](../cloudfixer_diffusion.py#L40-L79). `τ=0,1`, iki yönde %95 saklama, 2.048 geçerli nokta. SCD ölçümü çift duyarlıkta. Aynı `U` ile ağ tahmini iki açıda ortak. `midpoint` satırları temiz hedef gerektiren matematik kontrolü.
- [CloudFixer satır vektörlerini sağdan çarpıyor](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/utils/pc_utils.py#L345-L388). İlk taslakta SciPy'ye aynı işaretin verilmesi çerçeveyi ters çevirdi. O taslakta bulunan 36/40 sayıları geçersiz. Yukarıdaki kayıtlar yazarın `rotate_pc` ve `scale` işlevleriyle ve bağımsız +π/2 SciPy denetimiyle üretildi. `s=0,37`, `h=0,23` için gerçek hızlarla ara adım ve son uç 10⁻¹² toleransında doğrulandı. Dönüşsüz iki referans eşitliği ve ters dönüş denetlendi. İki bağımsız CPU yürütümünün 320 satırlık CSV çıktıları bayt düzeyinde aynı. SHA-256 `628e2732270037f8393a7bbedaec9af917c66934f9d4704013dff3f9605eb831`.
- Git dışında kalan dosyalar önceki [kaynak kayıtlarında](flow_matching_training_20261226.md#denetim-kaydı) tanımlı. `OUT` yeni bir CSV yolu. Test dizisi, kıyas üreticisi, güncellenen ağırlık veya yeni sınıflandırma çalışması yok.

```bash
python -B -m knowledge.evidence.flow_matching_20261226.scd_frame_probe \
  "$TRAIN_ZIP" "$CF" "$WEIGHTS" > "$OUT"
```

## 27 Aralık 2026 · Colab TPU uygunluğu

**[Code]** Colab CLI 0.8.1 yardımında `colab new --help`, V5E1 ve V6E1 seçeneklerini listeliyor. [Ortam](../env.yaml#L1-L22) Python 3.8 ve PyTorch 2.1.2+cu121 kullanıyor. [Derleme](../scripts/build_cuda_extensions_colab.sh#L77-L92) CUDA 12.1, [doğrulama](../scripts/verify_colab_environment.py#L5-L24) CUDA, A100, FPS, KNN, Chamfer ve EMD gerektiriyor. [LION](../models/lion.py#L19-L23) ve [XYZ değerlendirmesi](evidence/scan_priors_20261220/priors.py#L153-L170) de CUDA'ya bağlı. Bu nedenle mevcut on hücrelik kurulum ve tüm TTA deneylerinin TPU'ya taşınması kapsamlı bir değişiklik gerektirir.

**[Code/Inference]** Yalnız yeni FM eğitim döngüsünü taşımak daha dar bir iş. [CloudFixer Transformer](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/transformer.py#L149-L208) standart PyTorch katmanları kullanıyor. [CPU denetimi](evidence/flow_matching_20261226/cloudfixer_velocity.json) aktarılacak ağda gradyan akışını gösterdi. Yerel ve açısal hız kaybı için LION, sınıflandırıcı ve SCD gerekmez. [Proksimal SCD](../cloudfixer_diffusion.py#L40-L78) ile [eşleştirme güncellemesi](../pointcloud_proximal.py#L5-L16) tensör işlemleri kullanıyor. TPU'daki işlem desteği ve performansı ölçülmedi.

**[Open]** [Google yeni PyTorch işleri için TorchTPU ve Python 3.11+ öneriyor](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu). [Donanım desteği](https://torchtpu.readthedocs.io/en/latest/faq/) ve [Colab tahsisi](https://research.google.com/colaboratory/faq.html?hl=en) ayrı konular. Mevcut GPU doğrulamasını koru. TPU düşünülecekse ayrı eğitim ortamında aynı 2.048 noktalı grupta çıkışları, iki kaybı ve gradyanları karşılaştır. Özel [aktivasyon yeniden hesaplamasını](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/diffusion/transformer.py#L117-L171), derleme sonrası nesne/sn, belleği, kayıttan devamı ve GPU'da ağırlıkların yeniden yüklenmesini sına. Bu kontroller geçmeden tek uzun koşu için TPU seçimi veya hız üstünlüğü varsayma.
