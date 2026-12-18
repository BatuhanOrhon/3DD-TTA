# Gönderim öncesi çalışma planı

18 Aralık 2026 · [12 deney, arşivler ve güncel karar](../submission_review_20261218.md) · Taban `origin/thesis-integration@52c7da2`

[Plan/Open] Önerilen sıra önce iddiayı ve karar ölçütlerini yazmak, hesap bütçesi sağlandığında tam tekrarları almak, ardından bağımsız sınama yapmak. Geniş açı kolu ana yöntemden ayrı incelenecek. Scan’in kapsamı makalenin genelleme iddiasına bağlı. Bu plan GPU işi başlatmaz. Her adımın sonundaki değerlendirme bir bilimsel karar noktasıdır. Deney izinlerini değiştirmez.

[Plan] Tüm yeni sonuçlar için önce [deney protokolünü](../experiment_protocol.md), [güncel yöntemi](../current_baseline.md) ve ilgili adımın kaydını oku. Kaynak commit, kilitli ayarlar, kimlikler, veri ve ağırlık özetleri, çalışma süresi, bellek, tam komut, ham puanlar ve ayrı sonuç dizini kaydedilsin. Her blok Drive’a imzayla yazılıp geri okunsun. Kesinti sonrası aynı yapılandırmanın doğrulanmış bloklarından devam edilsin. Kimlik veya özet uyuşmazlığı, eksik Drive makbuzu, süre ya da maliyet sınırı durumunda dur. Her aşama sonunda [bulguları](../findings_log.md) ve [açık soruları](../open_questions.md) güncelle. Bilimsel ana sonuç değişirse [dizine](../README.md) işle.

### Batch 0 - İddiayı ve doğrulamayı sabitle

- **Goal** · Şimdi başlanabilecek iş, ana tabloyu ve iddia sınırlarını yazmak.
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
- **Scope** · Önce tohum 1, sonra 2. Her tohum için 2.468 × 15, şiddet 5. B96, dört yöntem, üç sabit sınıflandırıcı. Her tohumun çalışma kimliği ve arşivi ayrı.
- **Touched areas** · [Kilitli yapılandırma](../../cfgs/submit_full.json), [yürütücü](../../scripts/submit_full.py), [sayım](../../scripts/report_submit_full.py), [bağımsız denetim](../evidence/submit_controls_20261217/full_audit.py).
- **Stack context** · Colab CLI, A100 40 GB, kayıtlı on hücreli kurulum, PyTorch 2.1.2 ve doğrulanmış bilimsel paket. Ölçülen süreler aynı kalırsa her tohumun yalnız hesap kısmı yaklaşık 5,61 saat ve 53,77 CU. İki tekrar yaklaşık 107,54 CU. Kurulum, arşivleme ve kesintiler ek süre gerektirir.
- **Dependencies** · 18 Aralık son kontrolü 27,92 CU ve sıfır tahsis. Bakiye ve tahsis yeniden okunmalı. Tekrar başına oturum sınırı ve kesinti planı kaydedilmeli. Kalibrasyon B96’yı desteklemiyorsa yeni sonucu aynı seriye ekleme.
- **Implementation notes for $development-agent** · [Tohum 0 makbuzunu](../evidence/submit_controls_20261217/full_s0_receipt.json) referans al. Ayar değişikliklerini tohum, kimlik, bu tohumun kayıtlı çalışma sırası ve ortam yolları ile sınırla. Yeniden başlatma sırasında tohum 0 dizinine yazma.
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
- **Scope** · Önce B96 için eşli kaynak çıktısı. Sonra Scan’deki 581 nesneden P3’te kullanılan 64’ün tamamlayıcısı olan 517 nesne. Point-MAE ile kaynak, XYZ t50, LION t50, eski LION, CF30, temiz ve 15 tür s5. Scan’in önceki Point2Vec pilotu ve tarihsel testle örtüşmeyi bildir.
- **Touched areas** · [Scan planı](../../cfgs/submit_scan.json), [Scan raporu](../../scripts/report_submit_scan.py), [önceki ayrım](../submit_controls_20261217.md#scan-p3te-doğruyu-koruma-ve-hatayı-düzeltme).
- **Stack context** · B96 için mevcut blok ve son okuma tohumlarını koru. Scan B1, üç tohum, iki ayrı model ortamı, aynı son koordinatlar ve FPS1024 kuralı. Veri ve süre kalibrasyonundan sonra aşamalı maliyet sınırı belirle.
- **Dependencies** · Kaynak koşusunun eski girdilerle kimlik, ön işlem, sınıflandırıcı ve örnekleme eşliğini doğrula. Eşleştirme kanıtlanamazsa yeni bir eşli blok çalıştır. 517, 8’e bölünmediği için son beş nesneyi her koşul ve tohum için kapsayan kısa bloğu doğrula.
- **Implementation notes for $development-agent** · 517 nesne için önceki makbuzu koruyan yeni plan ve ayrı çalışma kimliği oluştur. Önce kaynak ve düzeltme sayılarını al. Sonra gerekiyorsa yalnız bir doğrulama kümesinde gözleme bağlılığı veya düzeltme bütçesini tek değişken olarak değiştir. Karıştırma varsa aynı karşılaştırmayı CF’ye de uygula.
- **Verification** · 517 × 15 × 3 = 23.265 bozuk, 517 × 3 = 1.551 temiz karar/yöntem. Kimlik tekrarı ve atlama yok. Her kol için kaynak doğruları − kayıplar + düzeltilen hatalar = son doğru sayısı. LION − XYZ ve LION − CF30 öncelikli. Eski LION ve temiz sonuçlar aynı tabloda.
- **Knowledge artifact to update** · Yeni arşiv makbuzu, [açık sorular](../open_questions.md) ve bu plan.
- **User review gate** · Yöntem makalesinin kapsamı ModelNet ile sınırlıysa Scan’i dürüst bir aktarım ve sınırlılık bölümü yap. İki aile arasında ortak fayda iddiası korunacaksa genişletilmiş P3’ü tamamla. Ağırlıklara özgü nedensellik için aynı mimari ve iç örnekleme gerekir.
- **Out of scope** · LION’un yalnız olumlu satırını seçmek veya ScanNet’i ScanObjectNN-C ile birleştirmek.

### Batch 5 - Gönderim kararı

- **Goal** · Başlık, özet ve iddiaları en güçlü tekrarlanan bulguya göre sonlandır.
- **Scope** · Ana makale, ek tablolar, kaynak gösterimi, kod ve veri kullanma şartları, anonimleştirme ve yeniden üretim tarifi.
- **Touched areas** · Sonuç tabloları, makale taslağı ve [özgünlük sınırları](../publication_readiness_20261215.md#3-ne-kadar-özgün).
- **Stack context** · Temiz çalışma ağacı, yerel yeniden sayım. Yeni GPU deneyi gerektirmeyen belge ve kanıt denetimi.
- **Dependencies** · Ana yöntem için 1 ve 2. Geniş açı iddiası için 3, yaygın gerçek tarama kazanımı için 4.
- **Implementation notes for $development-agent** · Her iddianın yanına dayandığı tabloyu, protokolü ve sınırı yerleştir. Yazar sonucu, yerel CF, t0, PM, üç terminal oyu ve farklı örnekleme düzenlerini etiketle. Görülmüş testleri ve olumsuz sonuçları belirt.
- **Verification** · Arşiv özetleriyle tablo hücrelerini karşılaştır. Yöntem, donanım ve zaman sınırları tekrar edilebilir olsun. Hedef seçildikten sonra güncel şablon, anonimlik ve ek materyal şartlarını ayrıca doğrula.
- **Knowledge artifact to update** · Son yayın kararı, kanıt dizini ve varsa kalan riskler.
- **User review gate** · Tekrarlanabilir fayda, adil maliyet ve ayrık doğrulama varsa odaklı tam makale. Aksi durumda deneysel analiz veya çalıştay kapsamı. Kabul garantisi yok.
- **Out of scope** · Harici bir sisteme makale yüklemek.

## Sonraki çalışma için başlangıç talimatı

[Plan] `$development-agent` için ilk iş Batch 0. `knowledge/submission_review_20261218.md`, `cfgs/submit_full.json` ve `knowledge/evidence/submit_controls_20261217/full_s0_paired.csv` üzerinden makalenin iddia ve tablo taslağını hazırla. Tohum 1 ve 2’yi açık bırak. Yeni çıkarım başlatmadan B1 ve B96 ayrımını, 27/153 satırı ve üç sınıflandırıcı için D − CF30 ile D − F farklarını kontrol et. Doğrulanmamış sonuçları boş bırak ve bu plana tarihli durum notu ekle.
