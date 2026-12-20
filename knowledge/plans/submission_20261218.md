# Gönderim öncesi çalışma planı

18 Aralık 2026 · [12 deney, arşivler ve güncel karar](../submission_review_20261218.md) · Taban `origin/thesis-integration@52c7da2`

## 19 Aralık 2026 · Güncel sıra

[Decision, 20 Aralık 2026] Aşağıdaki 19 Aralık sırası tarihsel kayıttır. Kullanıcının 1–2 haftalık bitirme hedefi için [daraltılmış plan](finish_20261220.md) ve [son karşılaştırma](../scan_preserve_20261220.md) önceliklidir. Mevcut D'yi yeni adayla karıştırma.

[User report/Decision] [Dört arşivin yeniden sayımı ve makale karşılaştırması](../transfer_validity_20261219.md) bu sıranın dayanağı. 18 Aralık’taki önce tam tekrar alma önerisi değişti. **Sırada test dışı gerçek taramalarla geliştirme var. P1 en son deney.** [A100 örnekleme tanısı](../scan_fps_20261219.md), [yazar ağırlıklarıyla karşılaştırma](../gsd_scan_20261219.md) ve [15 türde işlem adımları](../scan_steps_20261219.md) tamamlandı. PointDA-10 için mevcut iki yönün arşivlerini kullan. Yeni dört yön son sürüme kadar kapalı kalacak.

P numaraları araştırma sorularını gösterir. Aşağıdaki eski Batch numaraları belge içi iş tanımlarıdır. 17 Aralık’ta “Scan P3” denilen 64 nesnelik deney bugünkü P5’in pilotudur. Batch 5 gönderim kararıdır.

| İş | Soru | Zamanı ve ayrıntı |
|---|---|---|
| P1 · ModelNet40-C tekrarları | Nihai sürüm üç tohumda hangi etki ve maliyeti veriyor? | **En son**, sürüm sabitlendikten ve aktarım değerlendirildikten sonra. Batch 1. |
| P2 · CloudFixer ve yüzey onayı | Aynı giriş ve bütçede referansı üretebiliyor muyuz? Yüzey onayı ayrı nesnelerde işe yarıyor mu? | Önce aşağıdaki PointDA karşılaştırması ve Scan eşleştirmesi. Ardından B1 Point2Vec ve bağımsız D − B kontrolü. Batch 2. |
| P3 · Dönüş aralığı | 30° üzerindeki önerilerde sınırlı hareketin faydası ve zararı ne? | Tanıdan sonra ayrı doğrulama kümesinde. 5–30° şimdilik referans. Batch 3. |
| P4 · Background | Kaynak doğruları mı bozuluyor, hatalar mı düzeltilemiyor? | Önce eşli sayım. Gerekirse yalnız geliştirme verisinde tek değişkenli müdahale. Batch 4’ün Background kısmı. |
| P5 · ScanObjectNN | Temiz ve bozuk veride kaynak, XYZ, LION ve CF30 farkı geniş panelde sürüyor mu? | Eşleştirmeye şimdi başla. Nihai sürümle kapsamı 581’e tamamla. Batch 4’ün Scan kısmı. |

**Sıra** · (1) P5’te temizden bozuğa kayıplar, FPS, kaynak ve CF. P2’de iki mevcut yönün arşiv denetimi. (2) Kayıpların tanısı, P4, P2 yüzey kontrolü ve P3. (3) Yöntem, ön işlem, eşikler, tohumlar, birincil ölçüler ve karar ölçütlerinin sürümünü kilitle. (4) P5’i tamamla ve PointDA-10’da altı yönü puanla. (5) Bulguların desteklediği iddiayı seç, P1’i çalıştır, ardından gönderimi değerlendir. Batch 0’daki tablo taslağı hazırlık sırasında güncellenebilir.

[User report/Plan] D için t50’den, F için uyarlama öncesi gözlemden PCA önerisi üret. Kaynak PCA ana yöntem adayıdır. [İlk denetimde](../transfer_validity_20261219.md) Scan’deki 3.153 net karar farkının 2.939’u iki kolda da dönüş önerisi reddedilen örneklere ait. [Yazar modellerinde](../gsd_scan_20261219.md#pca-önerisinin-değişebileceği-kararlar) yalnız öneri girdisi değişirse en iyi olası ortalama %52,81, kaynak %53,34. PCA değişimi tek başına aktarım kaybını çözmez. D ve F’yi aynı gürültü, yüzey onayı, 5–30° sınırı, uygulama anı, örnekleme ve okumayla ayrık doğrulamada karşılaştır. İki kol da reddediyorsa aynı tahmini vermeli. Kabul ve açı farklarını, temiz zararı ve maliyeti kaydet. F’nin kabul edilebilir en büyük kaybını sonuçları açmadan gerekçelendir. F − D alt sınırı bu kayıp sınırının üzerinde kalıyor ve temiz zarar koşulu sağlanıyorsa daha yalın F seçilebilir. Başka türlü mevcut D referansını koru. Eşdeğerliği yalnız anlamsız farktan çıkarma.

[Plan] Daha önce gördüğümüz ModelNet40-C, ScanObjectNN-C ve ScanNet testleri tanı ve tekrar için kullanılabilir. Yeni eşik, önsel, karışım veya açı seçimini ayrı bir geliştirme kümesinde yap. Eğitim, geliştirme ve test nesnesi ile varsa sahne kimliği kesişimlerini ve ön eğitim kökenini kaydet. Ayrı doğrulama yoksa ayar tarama. Sonuç görüp yöntemi değiştirirsek ilgili testi geliştirme geçmişine ekle. Tohum değiştirmek bu geçmişi silmez.

**Önerilen karar ölçütü** · Her aktarım yönünde ve Scan’in önceden seçilen sınıflandırıcısında birincil fark aynı girdide D − uyarlamasız kaynak. D − yerel CF30, sınıf başına ortalama duyarlılık, düzeltilen ve bozulan kararlar ile temiz zarar ayrı raporlanır. Önce her tohumu, sonra ortalama ve standart sapmayı ver. %95 eşli bootstrap aralığında bir nesnenin tüm koşul ve tohumlarını birlikte çek. Aynı ScanNet nesnelerini iki kez bağımsız sayma. Güçlü aktarım iddiası için her birincil görevde alt sınırın sıfırı aşmasını ve önceden gerekçelendirilmiş temiz kayıp sınırını öneriyoruz. Sınırı geliştirme verisi ve hedef uygulamayla, yeni testleri açmadan belirle. Aralık sıfırı keserse belirsizlik bildir. Yalnız bir yönde kazanç varsa kapsamı o yöne indir. CF üstünlüğü için ayrıca doğrudan eşli fark gerekir.

[Plan] Tüm yeni sonuçlar için önce [deney protokolünü](../experiment_protocol.md), [güncel yöntemi](../current_baseline.md) ve ilgili adımın kaydını oku. Kaynak commit, kilitli ayarlar, kimlikler, veri ve ağırlık özetleri, çalışma süresi, bellek, tam komut, ham puanlar ve ayrı sonuç dizini kaydedilsin. Her blok Drive’a imzayla yazılıp geri okunsun. Kesinti sonrası aynı yapılandırmanın doğrulanmış bloklarından devam edilsin. Kimlik veya özet uyuşmazlığı, eksik Drive makbuzu, süre ya da maliyet sınırı durumunda dur. Her aşama sonunda [bulguları](../findings_log.md) ve [açık soruları](../open_questions.md) güncelle. Bilimsel ana sonuç değişirse [dizine](../README.md) işle.

### Bir sonraki deney · Eğitim ve geliştirme ayrımı

[Run/Decision, 19 Aralık] Aşağıda planlanan eğitim bölmesi ve ilk hareket deneyi [tamamlandı](../scan_development_20261219.md). Ana koşul D ile karşılaştırılan yarım hareket ve sıfır başlangıç ayrı geliştirme adayları. Hiçbirini test doğruluğuna göre seçme. Eğitim H5 satırları ayrık, eğitimde görülmemiş nesne ve sahne garantisi yok. Üç sınıflandırıcının temiz kaynak doğruluğunun ilk iki panelde %100 olması özellikle önemli. Bundan sonraki sırayı [son bölüm](#sonraki-çalışma-için-başlangıç-talimatı) belirler.

[Plan] [19 Aralık bulguları](../scan_mechanisms_20261219.md) sonrası ilk karar, t50 ve kaynak PCA arasında test doğruluğuna bakarak seçim yapmak yerine geliştirme ve son değerlendirme verilerini ayırmak.

1. İlk aşamada gerçek tarama için test dışındaki nesnelerden geliştirme bölmesi tanımla. Aynı nesnenin bütün taramalarını, kopyalarını ve bozulmalarını tek bölümde tut. Sınıflandırıcının geçmişte eğitimde gördüğü örnekleri sadece geliştirme için kullan ve kayda geçir. Kaynak veya önsel eğitimiyle çakışmayı doğrulayamadığın örnekleri bağımsız test diye sunma. Sonuçlara bakmadan veri kimliklerini ve seçim ölçütlerini yaz.
2. Birincil yazar CurveNet, ikincil DGCNN ve PointNeXt. N8/K80 ve SCD sabit. Olağan ve sıfırlanmış ilk çekimi, PCA açık ve kapalı koşullarla 2 × 2 eşleştir. [Aynı 32 nesnedeki 2 × 2 tanı](../scan_steps_20261219.md) bu dört koşulu kapsıyor. Ayrı nesnelerdeki tekrarın amacı bulguların genellenebilirliğini ölçmek. Tekrarlarda aynı giriş, aynı nesneye bağlı rastgele sayılar ve 0/1/2 tohumlarını kullan. Tamamen deterministik yinelenen işlemleri bağımsız tekrar sayma. B1, kaynak ve yerel CF30 ile aynı cihazda doğrula. İlk temiz kestirimde kaybolup finalde geri gelen kararları say.
3. [Gürültüde CF30’a karşı 636 eksik düzeltme, diğer türlerde 825 fazla zarar](../gsd_scan_20261219.md#üç-yazar-modelinde-zarar-ve-düzeltmenin-kaynağı) ilk hedefleri belirliyor. İlk temiz kestirimde, SCD sonrasında ve son kararda kaynağın doğru kaldığı ve yanlışını düzelttiğimiz örnekleri ayrı say. İlk çekim sıfırken kalan 11 türde ilk kestirimde yine kayıp görüldüğü için öncelik, aynı önselle ilk temiz kestirimde gözlem bilgisinin korunmasını sınamak. Dört gürültü türü ve diğer 11 tür, temiz zarar, Rotation ile Background, sınıf ortalaması ve toplam süre birlikte raporlansın. Tür veya doğru sınıf bilgisiyle kol seçme. Testte tek sürüm kullanılmalı. İlk müdahale olarak, yalnız ilk temiz kestirimden sonra gözleme doğru sınırlı bir güncellemeyi mevcut SCD ile karşılaştır. Sonraki zamanları ve ağırlıkları sabit tut. Sınırlı güncellemenin kuralını, temiz zarar eşiğini ve başarı ölçütünü önce kaydet. Aynı anda başlangıç zamanını veya önseli değiştirme. CF30 karşısındaki düzeltme açığı büyürse yalnız korumadaki artışı başarı sayma.
4. Bu seçimden sonra P2, P3 ve P4 kontrollerini geliştir. Gözlem PCA’sı F ve 30° üstü kabulü aynı anda değiştirme. P5’i ve PointDA-10’un dört korunan yönünü ancak sürüm sabitken çalıştır. Geçmiş model seçimindeki rolünü gizlemeden P1’i en son al.

### Öncelikli çalışma · PointDA-10 ve ScanObjectNN eşleştirmesi

- **Goal** · Yayına göre farkın hangi aşamada başladığını ve D’nin hangi doğru kararları kaybettiğini bul. [19 Aralık sayımı](../transfer_validity_20261219.md) başlangıç noktası.
- **Scope** · PointDA-10’da ModelNet → ScanNet ve ShapeNet → ScanNet. Her yönde aynı 1.769 kimlik, 10 sınıf, ilgili kaynak DGCNN ve aynı kaynakta eğitilmiş XYZ modeli. ScanObjectNN’de 15 sınıf, temiz ve şiddet 5, önce tarihsel 64 Point-MAE nesnesi. İki görev ayrı tablolarda.
- **Touched areas** · [PointDA okuyucusu](../../scripts/run_pointda10_scannet_t50.py), [merkezleme deneyi](../evidence/pointda_native_scale_20261202/worker.py), [CF30](../evidence/pointda_plain_cf_20261202/worker.py), [Scan çalıştırıcısı](../../scripts/submit_scan.py), [Scan ayarları](../../cfgs/submit_scan.json).
- **Stack context** · Önce CPU ile arşiv ve girdi kontrolü. Sonraki GPU aşamasında B1, aynı cihaz ve sürümler, örnek başına tohum ve mümkün olan ortak gürültü. Tarihsel Scan L4 B4 ile A100 B1 sürelerini karşılaştırma. Kalibrasyondan tüm fazın süre, CU, durdurma ve devam planını yaz.
- **Dependencies** · Yazar kodu, komut, veri bölmesi ve sırası, sınıf dizini, ağırlık özetleri, eksen, ayıklama, FPS, maske, indeks, merkez ve ölçek kayıtları. Yayınla eşliği kanıtlanamayan ayrıntıları açık bırak.
- **Implementation notes for $development-agent** · Önce uyarlamasız model. PointDA’da tohum 2 ile özgün ve merkezlenmiş girdiyi, nesne başına tek RMS ölçeğini, DGCNN öncesi ters dönüşümü ve kaynak skorlarını denetle. Ardından 30 adımlı tek çıktılı CF, D’nin son adımı ve geç PM. Eski iki ZIP aynı CUDA çekim sırasını kullanmıyor. Yeni seride yöntem sırası değişse de örnek başına rastgele akış korunmalı. Scan’de ham kaynak, aynı çerçevede kaynak, XYZ, LION, eski LION ve CF30 için sınıflandırıcı girişini ve son örneklemeyi eşleştir. Tarihsel 64 panelde olmayan ölçüler için yeni kimlik kullan.
- **Verification** · Tarihsel PointDA kaynakları 937/1.769 ve 794/1.769. Ortak girdiyle bu sayıların yanında karar ve skorları da karşılaştır. Önce uyuşmayan ilk ara çıktıyı bul. Yazar değerine ulaşmak için eşik arama. Kilitli seri 2, 0, 1 tohumlarıyla 2 × 1.769 × 3 = 10.614 karar/yöntem. Her yönde CF − kaynak ile [Tablo 5](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603.pdf#page=11) farkını ve D − kaynak ile D − CF’yi ayrı ver. Scan’de Point2Vec ve DGCNN’in ters yönlü bulgusunu mümkünse aynı B1 protokolünde ayrıca sına.
- **Knowledge artifact to update** · [Aktarım incelemesi](../transfer_validity_20261219.md), [yeniden üretim farkı](../reproduction_gap.md), girdi kimlikleri ve her yeni seri için makbuz.
- **User review gate** · Girdi veya kaynak uyumsuzsa uyarlama kıyasını yorumlamadan önce düzelt. Makaleyle kalan farkı açıklayamıyorsak sonuçları yerel tekrar olarak adlandır. Etiket, sınıf ve bozulma adı yalnız puanlama ve sonradan tanı için.
- **Out of scope** · Yeni testte yöntem seçimi, CloudFixer-O, çoklu oylama ve P1.

### Son sürüm · PointDA-10’da altı yön ve Avg.

- **Goal** · DGCNN ile [Tablo 5’in tamamını](../transfer_validity_20261219.md) oluştur. Altı yönün eşit ağırlıklı ortalamasını CloudFixer %64,92 ve çevrimiçi CloudFixer-O %65,85 ile ayrı ayrı karşılaştır. Gerçek tarama yönlerini ayrıca göster.
- **Scope** · ModelNet → ShapeNet, ShapeNet → ModelNet, ScanNet → ModelNet ve ScanNet → ShapeNet testleri nihai sürüme kadar kapalı. ModelNet → ScanNet ve ShapeNet → ScanNet ile birlikte altı yönü aynı nihai sürümde ve üç tohumda tamamla.
- **Touched areas** · [Yazar okuyucusundaki sınıfa bağlı dönüş](../transfer_validity_20261219.md#shapeneti-hedef-olarak-kullanmak), [ağırlık kayıtları](../evidence/pointda10_scannet_t50_20261201/official_assets.json). Mevcut ScanNet okuyucusu 1.769 satıra sabit. ModelNet ve ShapeNet için ayrı dosya listelerini, sayıları ve kimlikleri doğrula. ScanNet kaynaklı hem DGCNN hem difüzyon ağırlığını denetle.
- **Stack context** · Önce sentetik girdi ve CPU denetimi, sonra B1, sabit DGCNN, tohum 0/1/2, kaynak, CF30, D. Aynı son örnekleme ve sınıf sırası.
- **Dependencies** · Hedef testinin önceki kullanımını, ağırlıkların eğitim verisini ve nesne örtüşmesini denetle. ModelNet40 ağırlığını 10 sınıflı PointDA ağırlığı yerine kullanma. Aday değişiklikleri, veri dönüşümü ve ölçüler kilitlenmiş olmalı.
- **Implementation notes for $development-agent** · Ana değerlendirmede tüm nesnelere etiketten bağımsız tek dönüşüm uygula. Dosya adından sınıf çıkarma. Yazar okuyucusunun `plant` istisnasını ayrı bir karşılaştırmada etiket kullanımını belirterek göster.
- **Verification** · Etiketleri değiştirince ana akışın XYZ, maske, indeks ve tahminleri değişmemeli. Her kimlik ve tohum ilgili yönde bir kez yer almalı. Doğruluk, sınıf ortalaması, eşli nesne farkları, maliyet ve ön eğitim örtüşmesi birlikte raporlansın. Altı tam yön yoksa Avg. boş kalır. Her tohumda yön yüzdelerini yuvarlamadan eşit ağırlıkla birleştir. Yayın ve yerel protokolün model güncellemesi ve B1/B64 farkını belirt.
- **Knowledge artifact to update** · [Aktarım incelemesi](../transfer_validity_20261219.md), hedef listesinin özeti, makbuz ve sonuç tablosu.
- **User review gate** · Yalnız sınıfa bağlı protokol kazanıyorsa etiketsiz aktarım iddiası kurma. Tasarımda kullanılan hedefi bağımsız doğrulama olarak sunma.
- **Out of scope** · ShapeNet-C, yeni model eğitimi ve sonuca göre dönüşüm seçimi.

### Batch 0 - İddiayı ve doğrulamayı sabitle

- **Goal** · Aktarım tanısı sürerken ana tabloyu ve iddia sınırlarını yazmak.
- **Scope** · Ana tabloda B96’da D, F, CF10 ve CF30. Ayrı tabloda tek örnek süresi ile bileşen çıkarma deneyleri. Eksik iki tohum açıkça boş kalır. Gerçek tarama sonuçları ayrı verilir.
- **Touched areas** · [Yayın değerlendirmesi](../publication_readiness_20261215.md), [deney özeti](../submission_review_20261218.md), [tam plan](../../cfgs/submit_full.json).
- **Stack context** · Yerel CPU, arşivler ve sürüm kontrollü tablolar.
- **Dependencies** · Üç sınıflandırıcının sabit sürümleri. Yayın, yerel tekrar ve değişen protokolleri ayrı gösteren bir tablo.
- **Implementation notes for $development-agent** · Birincil ölçüleri seç. Doğruluğu koruyarak hızlanma iddiası için kabul edilebilir doğruluk kaybını yeni sonuçları görmeden gerekçelendir. Böyle bir sınır yoksa farkları ve süreleri olduğu gibi raporla. Uygulanan hareket ile kabul edilen öneriyi ayır.
- **Verification** · 27 özet ve 153 ayrıntı satırının kaynaklarını eşleştir. Bir model, bir tohum ve bir bozulma satırını ham doğru sayısından yeniden hesapla. B1, B96, yerel CF ve yayın satırlarının karışmadığını denetle.
- **Knowledge artifact to update** · Bu plan ve `knowledge/submission_review_20261218.md`.
- **User review gate** · Makalenin önceliği yüzey onayı ve ölçülen hesap maliyeti. Dönüşler için sınıflandırıcı sorgusu kullanılmadığı, son sınıflandırmada üç okuma yapıldığı açık olmalı.
- **Out of scope** · Yeni model, yeniden ayarlama, veri indirme ve ücretli hesap.

### Batch 1 - Tam ModelNet40-C tekrarları

- **Goal** · Point-MAE kazancı, Point2Vec açığı, DGCNN sonucu, D − F ve hız sıralaması yeni tohumlarda korunuyor mu?
- **Scope** · Yöntem, sürüm, ağırlıklar, girdi ve değerlendirme protokolü tohum 0 ile aynıysa yalnız 1 ve 2’yi çalıştır. Herhangi biri değiştiyse eski 0’ı tarihsel tut ve son sürümle 0, 1 ve 2’yi ayrı seride çalıştır. Her tohum için 2.468 × 15, şiddet 5. B96, dört yöntem, üç sabit sınıflandırıcı. Her tohumun çalışma kimliği ve arşivi ayrı.
- **Touched areas** · [Kilitli yapılandırma](../../cfgs/submit_full.json), [yürütücü](../../scripts/submit_full.py), [sayım](../../scripts/report_submit_full.py), [bağımsız denetim](../evidence/submit_controls_20261217/full_audit.py).
- **Stack context** · Colab CLI, A100 40 GB, kayıtlı on hücreli kurulum, PyTorch 2.1.2 ve doğrulanmış bilimsel paket. Ölçülen süreler aynı kalırsa her tohumun yalnız hesap kısmı yaklaşık 5,61 saat ve 53,77 CU. İki tekrar yaklaşık 107,54 CU. Yenilenen üç tohum aynı maliyetle 161,31 CU. Değişen sürümü yeniden kalibre et. Kurulum, arşivleme ve kesintiler ek süre gerektirir.
- **Dependencies** · Aktarım kararı ve yöntem kilidi olmadan başlatma. 18 Aralık son kontrolü 27,92 CU ve sıfır tahsis. Bakiye ve tahsis yeniden okunmalı. Tekrar başına oturum sınırı ve kesinti planı kaydedilmeli. Kalibrasyon B96’yı desteklemiyorsa yeni sonucu aynı seriye ekleme.
- **Implementation notes for $development-agent** · [Tohum 0 makbuzunu](../evidence/submit_controls_20261217/full_s0_receipt.json) referans al. Sürüm değişmediyse ayar değişikliklerini tohum, kimlik, bu tohumun kayıtlı çalışma sırası ve ortam yolları ile sınırla. Yeniden başlatma sırasında tohum 0 dizinine yazma.
- **Verification** · Her ZIP için `python scripts/report_submit_full.py "$ZIP"`, `python knowledge/evidence/submit_controls_20261217/full_audit.py "$ZIP"` ve son komutun `--paired` sürümü. 390 benzersiz blok, 37.020 girdi, 27/153 tablo satırı, Drive ve yerel SHA eşliği. Model başına üç tohum ayrı ve ortalama ± örnek standart sapması. Eşli aralıklarda aynı nesnenin koşulları ve tohumları birlikte kalmalı.
- **Knowledge artifact to update** · [Gönderim kontrolleri](../submit_controls_20261217.md) ve her tohumun ayrı makbuzu.
- **User review gate** · Yalnız Point-MAE belirgin iyileşirse mimarileri ayrı yorumla. F aynı düzeydeyse t50 tahminini zorunlu katkı olarak yazma. Önceden tanımlı sınır yoksa eşdeğerlik ilan etme.
- **Out of scope** · Testte eşik taraması ve tam seriye yeni bir kol ekleme.

### Batch 2 - CloudFixer ve yüzey kontrolünü bağımsız sınama

- **Goal** · Tek girdi protokolünde en yakın rakibe karşı ölçülen etkiyi ve yüzey onayının kendisini doğrula.
- **Scope** · Bir kolda aynı yazar ağırlıkları ve ön işlemle B1 Point2Vec Rotation tekrarını ve 15 tür ortalamasını denetle. Diğer kolda yeni bir nesne kümesinde en az Point2Vec ve DGCNN’de A, B, D, F, CF10 ve CF30 karşılaştır. E’yi yalnız zincire taşıma iddiası yapılacaksa ekle.
- **Touched areas** · [Önceki referans denetimi](../cloudfixer_paper_protocol_audit_20261115.md), [protokol](../../scripts/publication_protocol.py) ve [yürütücü](../../scripts/run_publication_tests.py).
- **Stack context** · Aynı GPU’da B1, sıra dengeli p50/p95, tepe bellek ve çağrı sayıları. Küçük süre ölçümüyle tüm aşama için CU ve süre sınırı çıkar.
- **Dependencies** · Benchmarkı geliştirmede kullanma geçmişini belgeleyerek daha önce yöntemi seçmekte kullanılmamış doğrulama nesneleri ayır. Eğitimden ayrılan nesneleri harici test olarak sunma. Önce temiz doğruluk ve kaynak girdi kimliklerini denetle.
- **Implementation notes for $development-agent** · Yazar sürümü, dönüş parametreleri, veri dizilişi, gürültü ve örnekleme sırasını tek tek karşılaştır. Tek değişkenli kontroller kullan. B1 Point2Vec için yayımlanmış %81,04 ile yerel %69,49 Rotation farkını raporla. Yeni testte eşikleri kilitle.
- **Verification** · Üç tohumda D − B diğer 14, D − A Rotation ve tüm 15, temiz kayıp, CF10/CF30 süre ve doğrulukları. Reddedilen D girdilerinde A ile puanların eşleşmesi. Doğru sayısı ve %95 nesne aralıkları. Kaynak çıktısını da sakla.
- **Knowledge artifact to update** · [Referans açığı](../reproduction_gap.md), yeni bağımsız panel ve bu plan.
- **User review gate** · D − B etkisi kaybolursa yüzey kontrolü iddiasını daralt. Referans açığı sürerse yöntem üstünlüğünü yerel koşullarla sınırla.
- **Out of scope** · Farklı erişim koşullu çevrimiçi CloudFixer-O veya çok oylu CloudFixer’ı tek oylu satıra dahil etmek.

### Batch 3 - Dönüş aralığının zararını ve yararını ölç

- **Goal** · Yüksek açılı önerileri kısmen kabul etmek gerçek Rotation başarısını artırırken z ve x yönlerinde zararı sınırlıyor mu?
- **Scope** · D 5–30°, 5–60° kabul ve en çok 30° hareket, iki sınır da 60°, tek geçişli eksen seçimi. Temiz, Rotation s1–5, z ve x ±60°, iki eğik eksende ±45° ve ±60°, gürültülü örnekler, diğer 14 tür.
- **Touched areas** · [Eksen planı](../../cfgs/submit_axis.json), [tek geçiş](../../scripts/run_submit_axis.py), [aday üretimi](../../scripts/run_publication_tests.py), [yüzey denetimi](../../scripts/surface_grid_geometry.py).
- **Stack context** · Önce CPU’da açı ve karar günlüğünü doğrula. Sonra yeni A100 zamanı tahminini aynı panelden ölç. Aynı gürültü, nesne, tohum 0/1/2, iki işaret ve sabit sınıflandırıcı.
- **Dependencies** · Önceki 192 nesnenin kimliklerini ve tarihsel kullanımı bildir. Yeni doğrulamada örneklem büyüklüğünü nesne düzeyindeki kayıp sıklığına göre önceden seç. Yalnız örnek olarak, 0 zarar görüldüğünde tek taraflı %95 binom üst sınırını %1 altına indirmek için 299 bağımsız nesne gerekir. Bu, net doğruluk farkının güç hesabı değildir.
- **Implementation notes for $development-agent** · Her örnekte öneri açısı, uygulanan açı, özdeğer aralığı, alt örnek uyumu ve yüzey denetimini sakla. İlk ret nedenini ve hesaplanan diğer kontrolleri ayır. Tam değerlendirilmemiş bir öneriyi yüzey denetiminden geçmiş sayma. Gerçek açı, etiket ve bozulma adı karar koduna girmesin.
- **Verification** · Tek geçişin arşivden seçime eşitliği, ± işaret dengesi, s5 ve tüm 15 doğruluğu, yeni kabul edilenlerde kazanç/kayıp, kalan SO(3) açısı ve simetriyi gözeten mesafe. Mevcut ön kayıt doğrultusunda z ve x yönlerinde her iki modelde farkın alt sınırı −1 puanı aşmalı. Başarı için yeni doğrulamada Rotation faydası ve temiz performans koruması da önceden ölçütlere bağlanmalı.
- **Knowledge artifact to update** · [Dönüş protokolü](../submit_controls_20261217.md#dönüş-protokolü) ve yeni açı arşivi.
- **User review gate** · Gerçek Rotation’da güvenilir fayda görülmezse veya geometri ve zarar ölçütleri geçilmezse geniş kural ek analizde kalsın. Mevcut D’yi değiştirme.
- **Out of scope** · Sonuçlara bakıp en iyi açıyı seçmek ve aynı örneklerde bunu doğrulamak.

### Batch 4 - Background ve ScanObjectNN-C için hata düzeltmeyi ayır

- **Goal** · Kaynak doğruyken zarar ile kaynak yanlışken yetersiz düzeltmeyi ayrı ölç.
- **Scope** · P4 için B96’da eşli kaynak çıktısı. P5 için Scan’deki 581 nesneden tarihsel pilotta kullanılan 64’ün tamamlayıcısı olan 517 nesne. P5, P4’ü beklemez. Point-MAE ile kaynak, XYZ t50, LION t50, eski LION, CF30, temiz ve 15 tür s5. Scan’in önceki Point2Vec pilotu ve tarihsel testle örtüşmeyi bildir.
- **Touched areas** · [Scan planı](../../cfgs/submit_scan.json), [Scan raporu](../../scripts/report_submit_scan.py), [önceki ayrım](../submit_controls_20261217.md#scan-p3te-doğruyu-koruma-ve-hatayı-düzeltme).
- **Stack context** · B96 için mevcut blok ve son okuma tohumlarını koru. Scan B1, üç tohum, iki ayrı model ortamı, aynı son koordinatlar ve FPS1024 kuralı. Veri ve süre kalibrasyonundan sonra aşamalı maliyet sınırı belirle.
- **Dependencies** · Kaynak koşusunun eski girdilerle kimlik, ön işlem, sınıflandırıcı ve örnekleme eşliğini doğrula. Eşleştirme kanıtlanamazsa yeni bir eşli blok çalıştır. 517, 8’e bölünmediği için son beş nesneyi her koşul ve tohum için kapsayan kısa bloğu doğrula. Eski 64’ü yalnız yöntem, veri, ağırlık, rastgele akış ve okuma eşliği kanıtlanırsa birleştir. Aksi halde 581’in tamamını aynı yeni protokolle çalıştır.
- **Implementation notes for $development-agent** · 517 nesne için önceki makbuzu koruyan yeni plan ve ayrı çalışma kimliği oluştur. Önce kaynak ve düzeltme sayılarını al. Sonra gerekiyorsa yalnız bir doğrulama kümesinde gözleme bağlılığı veya düzeltme bütçesini tek değişken olarak değiştir. Karıştırma varsa aynı karşılaştırmayı CF’ye de uygula.
- **Verification** · 517 × 15 × 3 = 23.265 bozuk, 517 × 3 = 1.551 temiz karar/yöntem. Kimlik tekrarı ve atlama yok. Her kol için kaynak doğruları − kayıplar + düzeltilen hatalar = son doğru sayısı. 581’in tamamında 26.145 bozuk, 1.743 temiz karar/yöntem beklenir. Her yöntemi önce kendi kaynağına karşı değerlendir. LION − XYZ ve LION − CF30 farklarını ayrıca ver. Eski LION ve temiz sonuçlar aynı tabloda.
- **Knowledge artifact to update** · Yeni arşiv makbuzu, [açık sorular](../open_questions.md) ve bu plan.
- **User review gate** · Scan sonuçlarını her durumda bildir. Pilotun 517 nesnelik tamamlayıcısı tarihsel beş model deneyinde görülmüş olduğundan bu genişletmeyi bağımsız test sayma. Her iki aile kaynak üzerinde kazanmıyorsa ortak fayda iddiasını daralt. Ağırlıklara özgü nedensellik için aynı mimari ve iç örnekleme gerekir.
- **Out of scope** · LION’un yalnız olumlu satırını seçmek veya ScanNet’i ScanObjectNN-C ile birleştirmek.

### Batch 5 - Gönderim kararı

- **Goal** · Başlık, özet ve iddiaları en güçlü tekrarlanan bulguya göre sonlandır.
- **Scope** · Ana makale, ek tablolar, kaynak gösterimi, kod ve veri kullanma şartları, anonimleştirme ve yeniden üretim tarifi.
- **Touched areas** · Sonuç tabloları, makale taslağı ve [özgünlük sınırları](../publication_readiness_20261215.md#3-ne-kadar-özgün).
- **Stack context** · Temiz çalışma ağacı, yerel yeniden sayım. Yeni GPU deneyi gerektirmeyen belge ve kanıt denetimi.
- **Dependencies** · PointDA-10 ve P5 hakkında karar, bağımsız P2 doğrulaması ve kilitli P1. Geniş açı iddiası için P3, Background yorumu için P4. Altı yön ortalaması için tamamı doğrulanmış PointDA-10 satırı gerekli.
- **Implementation notes for $development-agent** · Her iddianın yanına dayandığı tabloyu, protokolü ve sınırı yerleştir. Yazar sonucu, yerel CF, t0, PM, üç terminal oyu ve farklı örnekleme düzenlerini etiketle. Görülmüş testleri ve olumsuz sonuçları belirt.
- **Verification** · Arşiv özetleriyle tablo hücrelerini karşılaştır. Yöntem, donanım ve zaman sınırları tekrar edilebilir olsun. Hedef seçildikten sonra güncel şablon, anonimlik ve ek materyal şartlarını ayrıca doğrula.
- **Knowledge artifact to update** · Son yayın kararı, kanıt dizini ve varsa kalan riskler.
- **User review gate** · Tekrarlanabilir fayda, adil maliyet ve ayrık doğrulama varsa odaklı tam makale. Aksi durumda deneysel analiz veya çalıştay kapsamı. Kabul garantisi yok.
- **Out of scope** · Harici bir sisteme makale yüklemek.

## Sonraki çalışma için başlangıç talimatı

[Run/Decision, 20 Aralık 2026] [İkinci 384 tarama ve hız deneyi](../scan_preserve_20261220.md) önceki t0 üstünlüğünü doğrulamadı. Tam birleşim süre bakımından elendi. Koşullu LION'da 256 girdinin tamamında aynı karar, ancak yerel CF30'a göre p95 daha yüksek. [Son çalışma takvimi](finish_20261220.md) ile ilerle. Son tabloda adayı seçmekten kaçın. Test kullanım geçmişini ve bağımsız sahne gereksinimini koru.

[Run/Decision, 20 Aralık 2026 10.40 UTC] [LION A–G karşılaştırması](../scan_mean_20261220.md) 384 yeni eğitim satırında 15 tür ve temiz için tamamlandı. Deterministik voxel ve SCD ile iki 32'lik koşulun tekrarı geçti. 192 bloğun tamamı yeniden sayıldı. Tam çalışma farklı bir süreçte tekrarlanmadı. Ortalamalı VAE başlangıcı doğruluk artışı sağlamadı. XYZ sıfır referans, LION koşullu ortalama deneysel kalıyor. Gürültü dışı 11 türde kaynak kayıpları sürüyor. İlk iş, aşağıda tanımlanan bağımsız gerçek tarama kanıtını oluşturmak. Yalnız eğitimde görülen XYZ t0 avantajını yeni nesnelerde eşli kontrol olarak kilitle. Bu örneklemde yeniden ayar arama. Resmî taramaları son teyide sakla.

[Run/Decision, 20 Aralık 2026 02.10 UTC] [İki süreçte son denetim](../scan_scd_20261220.md) 32 ayrı Rotation eğitim satırında geçti. LION'da rastgele üretecin durumu aynı kalsa da sayısal farklar oluşabiliyor. Voxel ortalaması ve SCD birlikte sabitken iki işçide dört geçiş eşlendi. Bu, önceki uyumsuzluğu veya doğruluk farkını düzeltmiş sayılmaz. [Ek beş türde](../scan_shared_20261220.md) LION genel üstünlük sağlamadı. Sıfır başlangıç XYZ'yi geliştirme referansı olarak koru. LION tekrar kullanılacaksa önce sabit iki işlemle temiz ve bozuk örneklerde eşliği kontrol et. Nihai kıyaslamaya girecek paneli bu ayarlarla baştan ve aynı koşullarda üret. **Sıradaki yayın sorusu kaynak eğitiminden ve yöntem seçiminden bağımsız gerçek tarama kanıtı.**

[Run/Decision, 20 Aralık 2026] [Hareketi noktalara paylaştırma](../scan_adapt_20261220.md) ve [eşli önseller](../scan_priors_20261220.md) tamamlandı. Bu çalışma madde 3'ün kimlik taramasını ve aynı girdide önsel karşılaştırmasını kapsar. H5 dosyalarında ortak tam bulut görülmedi, ham listelerde 230 ortak sahne var. Nesne ve sahne düzeyinde bağımsız doğrulama hâlâ açık. Yeni [beş koşulun](../scan_shared_20261220.md) aynı A100'deki Rotation kontrolü LION için birebir eşlik vermedi. Bu nedenle koşular arası sonuçları tek bir doğrulama gibi sunma. [Sayısal tanıyı](../scan_voxel_20261220.md) kontrol et.

[Open] Önce ham nesne dosyasından sahneye ve H5 satırına denetlenebilir bağ ara. Önceki sınıflandırıcı eğitiminden ayrıklık gösterilemiyorsa kimliği ve eğitim geçmişi izlenebilir bağımsız gerçek taramalar gerekir. Bu bilgi sağlanmadan daha önce kullanılmış taramaları yeni dış test olarak adlandırma. Aynı koşullarda sabit kaynak, yerel CF30, D, sıfır başlangıç ve temel kontrolleri önceden belirle. Düzeltme kuralını bozulma adı veya başlıkla seçme. Kaynak doğrularındaki kayıp, düzeltilen yanlışlar, temiz, dönüş, Background ve dört gürültü dışındaki ortalamayı birlikte raporla. Madde 4 henüz açılmadı.

[Run/Decision, 20 Aralık 2026 İstanbul] [Yerel hareket sınırı ve Background](../scan_guard_20261220.md) ile madde 2 ve madde 1'in açık kalan Background adım sayımı tamamlandı. CurveNet'te gürültü dışı 11 türde +15, dört gürültüde −8 doğru var. Kural varsayılan olmadı. Ayrı 120 satırın Rotation kaybı azaldı. Bu satırlarda Background ölçülmedi. Bu kayıt sırasında sırada madde 3 vardı. Önce veri kökeni, nesne ve sahne çakışması, ardından aynı gözlem ve çıktı koordinatlarıyla XYZ ve LION. Sıfır başlangıcı karşılaştırmada tut. Geçmiş planın ayrıntıları aşağıda.

[User report/Plan, 19 Aralık 2026] Önce [devir kaydından](../scan_handoff_20261219.md) tahsisi, arşivleri ve kod sürümünü kontrol et. Bu devirdeki [ilk t80 deneyi](../scan_pca_20261219.md) sonradan tamamlandı. Bu tarihte sırada madde 2 ve madde 1'in Background kapsamı vardı. 120 nesnenin altı koşullu PCA panelinde Background yoktu.

[Run/Decision, 19 Aralık 2026] [On beş tür, temiz kayıp, birleşik koşul ve dönüş kontrolü](../scan_corruptions_20261219.md). İlk üç tanı adımı tamamlandı. Yarım hareket ve sıfır başlangıç birlikte genel kazanç sağlamadı. Sıfırın 15 türdeki ortalaması D'den yüksek, gürültü dışı 11 türde kaynak altında. Sürüm henüz kilitlenmedi. Üç modeldeki sıfır başlangıç sonuçlarını ve olumsuz bulguları birlikte koru. D'nin 5–30° aralığı, t50 ve geç PM'i deneylerde karşılaştırma için tut.

1. **Önce kaynak doğrularının hangi adımda kaybolduğunu ölç.** 120 eğitim satırında mevcut Rotation kayıtları sıfır kolu için t20'den başlıyor. Yeni çalışmada aynı satırlarda ilk t80 ve t50'nin SCD öncesi/sonrası bulutlarını al, t20/t10/t0 ve PM ile aynı nesnede eşleştir. Üç sınıflandırıcıda kaynakta doğruyken yanlış olanları, geri kazanımları ve sınıf geçişlerini bildir. Özellikle 18 kaybın oluştuğu zamanı ve ortak yastık tahminlerinin başladığı noktayı ara. Nesne veya sınıf kimliğini karara sokma. Bozulmasız, gürültülü ve arka planlı girdileri karşılaştırma olarak ekle. Girdiden yer değiştirmeyi ve bilinen dönüşle geometri farkını sınıf değişiminden ayrı incele.
2. **Koruma hipotezini geliştirme verisinde sınırla.** Kaynağı olasılıklara sabit ağırlıkla eklemek 18 kaybın 12'sini geri kazandı ancak özellikle PointNeXt gürültü başarısını düşürdü. Tek bir etiketsiz kuralı yeni ölçümden önce belirt. Örneğin ilk kestirimin yerel şekli koruyup korumadığına bağlı olarak girdi yönündeki düzeltme miktarını sınamayı değerlendir. D, sıfır, yarım, uyarlamasız kaynak ve CF30'u aynı nesnelerde sakla. Birincil ölçüler temiz kaynak kaybı, Rotation düzeltme/kayıp çifti ve dört gürültü dışındaki ortalama. Dört gürültü kazanımını ayrıca koru. Sınıf, bozulma adı veya başlık başına kural seçme. Aynı veride seçilen katsayılarla doğrulama iddiası kurma.
3. **Yeni genelleme kanıtını ayır.** OBJ_BG eğitim satırları sınıflandırıcının eğitiminde yer almış olabilir. Dış değerlendirme nesneleri ve sahneleriyle çakışmayı, kaynak ağırlıklarını, önsel eğitimini ve nokta üretimini incele. Aynı nesnelerde XYZ ve LION etkileşimini ayrıca sınamadan kaybın yalnız önselden kaynaklandığını veya önselden bağımsız başarıyı ileri sürme. Dönüş aralığı ve Background bulgularını ayrık örneklerde doğrula.
4. **Yöntemi kilitle ve nihai testlere dön.** 581 nesneye tarihsel test tekrarı olarak dön. Yeni bağımsız gerçek tarama kanıtını ayrıca sun. PointDA-10'un dört saklı yönü son sürüme kadar kapalı, altı yön tamamlanınca Avg. hesaplanacak. ModelNet40-C için P1 en sonda.

[Plan] Yeni Colab oturumunda güncel hazırlama, izin ve maliyet sınırlarını kaydet. Önceki oturumdaki son tarih ve başlatıcıyı yeniden kullanma. Kimlik ve blok temelli Drive devamı, iki yerde arşiv doğrulaması ve bilgi günlüğü her ölçümde sürsün.

### İlk deneyde PCA girdisini başlangıç gürültüsünden ayır

[Run, 19 Aralık 2026 21.07 UTC] [Sonuçlar ve arşivler](../scan_pca_20261219.md). İlk temizleme hipotezi desteklenmedi. Bu bölüm ölçüm öncesi planı korur.

[User report/Plan, 19 Aralık 2026] [Gerekçe ve mevcut kanıtlar](../scan_retention_20261219.md#pca-için-neyi-seçtik). İlk soru, bir denoiser çağrısının PCA'ya sağladığı olası faydanın rastgele başlangıç veya önselin şekli değiştirmesiyle kaybolup kaybolmadığı. Varsayılanı seçmeden önce şu sırayı izle.

1. **Önce bire bir tekrarı doğrula.** Aynı OBJ_BG eğitim bölmesindeki 120 nesnenin tamamında Rotation, özgün görünüm ve önceden belirlenen dört gürültü türü. CurveNet birincil, DGCNN ve PointNeXt ikincil. Sonuçtan seçilmiş 18 nesneyi tek başına puanlama. Aynı girdi, sıra, maske, tohum anahtarı, dondurulmuş ağırlıklar, B1 geometri ve aynı sınıflandırıcı gruplarıyla eski D ile sıfır kararlarını eşleştir. Donanım farkı varsa uyuşmayan satırları ayır, aynı cihazda yeniden hesaplanan referansla eşleştir.
2. **İki başlangıcı dört PCA girdisiyle çaprazla.** Olağan başlangıç 0/1/2, sıfır başlangıç bir kez. Aynı çekimde önce gözlem, ilk t80 ağ tahmini, t80 ilk SCD sonrası ve t50 SCD öncesi bulutlardan öneriler hesapla. Dördünde de dönüş yalnız t50'de, yüzey onayı gözlemde, 5–30° ve geç PM sabit. Ayrıca dönüş kapalı kontrolü. İlk eksenleri ölçmek için gürültülü t80 durumunu da kaydet. Bunu ilk ağ tahmini ile karıştırma. Dönüşü t80'de uygulamak ayrı bir zamanlama sorusu.
3. **Etkileri ayrı ölç.** İlk ağ tahmini eksi gözlem, ilk SCD sonrası eksi öncesi, t50 eksi ilk ağ tahmini. Sıfır çekim ve olağan çekimdeki farkları aynı nesne üzerinde karşılaştır. Girdi PCA'sında bile son sınıf kararı başlangıçtan etkilenebilir. Bu yüzden sınıf ölçüsünü doğrudan PCA açısına eşitleme. Bilinen sentetik dönüşün ardından kalan açıyı, iki yarıdaki tutarlılığı, özdeğer ayrımını, kabulü, doğru kaybını ve düzeltmeyi raporla. Retleri de kimlik hareketiyle hesaba kat. Özgün eş ve etiketler yalnız çevrimdışı değerlendirmede.
4. **Önceden belirlenen karar.** İlk tahmin gözleme göre Rotation'da kalan açıyı azaltmıyor ve kaynak doğrularını daha iyi korumuyorsa ilk temizleme hipotezi desteklenmez. Yalnız sıfır çekimde olumluysa, tohumlar arası açı değişkenliğiyle birlikte değerlendir. Yalnız sınıflandırma kazancı geometrik iyileşme iddiasına yetmez. Eşli nesne aralıklarını, temiz kaybı ve gürültü kazancını birlikte raporla. Zarar toleransı belirlenmeden eşdeğerlik iddia etme. Geliştirme sonucu ile bağımsız doğrulamayı ayır.

[Plan] Ardından etiket kullanmadan kaynak geometrisini koruma kuralı ve XYZ/LION deneyi gelir. Geometrik karşılaştırmada aynı fiziksel gözlem ve çıktı çerçevesi korunur. XYZ uzayında ve LION'un gizil uzayında aynı tamsayı zamanın aynı gürültü düzeyi olduğunu varsayma. Tam 15 tür, temiz koruma, maliyet, saklı hedefler ve P1 için yukarıdaki sıra geçerli.
