## 2 Ocak 2027 · [Chamfer değerleriyle seçici gürültü](scd_noise_20270102.md)

- [x] 31 Aralık'taki altı geçişli ileri maske yeniden sayıldı. Sabit nokta sayılı sekiz türde üç alanda da net artış yok.
- [x] 96 ham eğitim bulutunda F, R, D, L ölçüldü. Impulse için 8 + 8 nesnede t52→45 ve ayrı t60 yeniden başlatma sınandı. Yüksek R iki alanda birden sıfır ve rastgele konum kontrolünü geçmedi.
- [ ] [Bir sonraki karşılaştırma](plans/scd_noise_20270102.md) aynı satıra aynı vektörle t60→52. Hangi uzaklık dilimi etkili? Yalnız yönü küçültmek yeterli mi? R'nin D'den ayrıldığı noktalarda ek bilgi var mı?
- [ ] Yerel normal, eş belirsizliği, çokluk ve ardışık kararlılık ayrı sınanmalı. İkinci üreticiye ve SHREC'e geçiş için iki ana alanda ve temiz girdide karar ölçütleri sağlanmalı.

## 1 Ocak 2027 · [XYZ gürültüsü ve DRN-PnP değerlendirmesi](drn_review_20270101.md)

- [x] [CPU izlerinde](evidence/drn_review_20270101/trace.csv) ilk ters SCD sonrası ayrışma görüldü. 120 zincirde toplam eşleşme derecesi 12'yi aşmadı. Bu sınama tüm çizelgelere genellenemez.
- [x] [Kaggle yarı kesimi](drn_kaggle_20270101.md). Aynı 2M satır ve aynı başlıkta ileri eş sayısını sınırlamak, kilitli kolda kapsama hedefini geçmedi. Üretilen noktaların yüzeye uzaklığı 117/117 nesnede arttı. Açık adımın merkezi aştığı 17/880 girdiye özel iki düzeltmeden net kazanç yok.
- [x] Kör maske, tekil ölçek, k=8 kontrollü XYZ, aynı filtreli CF9 ve iki CF30 ile karşılaştırıldı. Taze gürültü poz kapalı ve açık sınandı. [A1–A3 koşullarının hiçbiri geçilmedi](evidence/drn_kaggle_20270101/gates.csv). Birleşik DRN-PnP için skor yok.
- [ ] [Open] Ek satırların Cutout ve Density'deki etkisi ModelNet40 ile Scan'de neden ayrılıyor? Aynı sayıda fiziksel satır, aynı sınıflandırıcı örneklemesi ve aynı gerçek gözlemlerle ayrıştırılmadan bir genelleme yapılmamalı.

## 30 Aralık 2026 · [Hibrit ×2 filtresi ve dönüş eksenleri](xyz_r5_sensitivity_20261230.md)

- [x] Koşullu k=8 filtresinin CPU farkı +3,50 / +4,44 puan. Background dışında iki alanda sıfır.
- [x] Aynı geometrinin farklı koordinat gösteriminde yüzey kararı değişiyor. 30° son tavanı tek adayı kırptı, o aday her iki durumda reddedildi.
- [ ] Farklı açı ve eksen dağılımında yüzey eşiklerine dayanmayan kontrol aynı sınıf kazancını ve temiz veriyi korur mu? Aynı pilotta yeni eşik seçilmedi.

## 30 Aralık 2026 · [Canlı L4 sonuçları](xyz_r5_l4_20261230.md)

- [x] 880 girdide ilk yön seçimi ve sabit yollar eş. Onaylı ×2 kalan açıyı azalttı, ModelNet temiz doğruluk ve Scan temiz hareket koşulları sağlanmadı. Her iki adımda normal kontrolü hiçbir adımı kabul etmedi. Tam matris paylaşımı beş sınıf kararını değiştirdi.
- [x] Girdiyle T ve a seçimi, aynı başlangıçtan N seçimi ve sabit 7 çağrı ölçüldü. Mevcut kararlar sabit kontrolleri geçmedi. Kısa sabit için temiz ModelNet ve doğruluk alt sınırı yetersiz.
- [x] 30 güncellemede ε yenileme ile t çeşitliliği ayrıldı. Taze ε avantajı üç kuralda da aynı işarette. Aynı çekimli CF30 tekrarında 55/880 sınıf değişti. İki ölçüm ayrı saklandı.
- [ ] [Tam veri senaryoları](xyz_r5_l4_20261230.md#30-aralık--tam-veri-için-koşullu-tahmin) için temel belirsizlik, pilotun dışında hibritin onaylı PCA üzerine kaç doğru ekleyeceği. Dört PCA ölçümü aynı nesnelere ait. Yeni bağımsız kanıt yok.
- [ ] İki bağımsız alt örnekte tutarlı yön ve açı onayı, temiz hareketi artırmadan Rotation kazancını koruyabilir mi? Ayrı bir plan, temiz kalibrasyon ve dondurulmuş kontroller gerekir. 274 numaralı Scan eğitim nesnesinde CPU ve CUDA arasındaki ilk fark hâlâ açık. Ayrılmış nesne ve resmî test kapsam dışı.

## 30 Aralık 2026 · [R5 ve başlangıç düzeyi](xyz_r5_20261230.md)

- [x] Kayıtlı R5 farkı, CPU eşleme maliyeti, yüzey kararı, PCA çıkarma ve son açıyı artırma denetlendi. Diğer 14 türde PCA'ya göre ModelNet bir doğru geride. Scan'de genel R5 eşitliği var. Pilot genişletilmedi.
- [x] 16 komşulu yerel düzlem ile T, N, T+N ve a seçimi denendi. Dört karar da iki alanda sabit kontrolü aşamadı.
- [x] [İlk öneriler](xyz_r5_20261230.md#sıradaki-deneyler) [aynı gün L4’te sınandı](xyz_r5_l4_20261230.md). Önceki soruların güncel durumu yukarıda. Tek tam uzaklık matrisinden iki ayrı kayıp sayısal eşliği korur mu? İlk yön onayını zincir içinde yenilemek gereksiz hareketi azaltır mı? Yoğunluk etkisinden arındırılmış başlangıç ve çevrimiçi adım seçimi eş maliyetli sabitleri geçer mi? Canlı L4 gecikmesi ölçüldü. CPU ile L4 arasındaki bir sınıf farkının kaynağı ve bağımsız genelleme açık.

## 29 Aralık 2026 · [Deneylerin kapanışı](xyz_next_20261228.md)

- [x] CPU, iki sıralı filtre, dönüş, gürültü ve SCD çalışmaları tamamlandı. Ortak geçiş yok. Aşama 5'te yeni aday dondurulmadı. L4 r2 kapandı.
- [ ] Kademeli dönüşün Rotation'da sağladığı ek doğrular ModelNet'in diğer 14 türündeki kayıp olmadan korunabilir mi? Yeni bir geometri kuralı ancak önceden kaydedilecek ayrı bir geliştirme deneyiyle sınanabilir. Ayrılmış nesneler kapalı.

## 28 Aralık 2026 · [XYZ yerel denetimi](xyz_next_20261228.md)

- [x] 12 arşiv, 291 blok, 12 + 14 sabit kimlik doğrulandı. 26/26 CF30 skor farkı sınırı aştı. [L4 r2 tanısında](xyz_next_20261228.md) ilk ayrışma Chamfer gradyanında. İki sıra [ayrı raporlandı](evidence/xyz_next_20261228/20261229T025448Z_xyz_reverse5_filters.csv).
- [x] SOR2 maskeleri, indisler ve 48 satır eşleşti. Türden bağımsız tekrar kontrolünde Scan'in 54 bulutu farklı. [Altı kolda](xyz_next_20261228.md) SOR2 ham XYZ'ye göre Background dışında ve temiz veride iki alanda da kaybetti. Çalışma referansı koşullu k=8.
- [x] H ile sıfır/yarım seçimi Scan'in kalanlarında sıfırı geçmedi. Birleşime alınmıyor.
- [x] V üç seviyeyi sıraladı, kesik yüzey ve dönüş de etki etti. [T ve N](xyz_next_20261228.md) doğruluk ve süre koşullarını geçmedi.

## 28 Aralık 2026 · [Yeni ajana devir](plans/xyz_next_handoff_20261228.md) · [Deney sırası](plans/xyz_next_experiments_20261228.md)

- [x] [SOR2'nin kayıtlı kaynağını](xyz_sor_rotation_noise_sources_20261228.md) denetle. PCL ve DUP-Net ilk uygulama kaydında. Belirli bir TTA çalışmasından doğrudan alıntı doğrulanmadı.
- [x] [CF30 dönüşü ve R0–R5](xyz_next_20261228.md). R aktarılabiliyor, 39 çağrı. Kademeli R5'te 30° medyanı azaldı. Onaylı PCA'ya göre 15 türde −0,33 / +1,78 puan. İki alanda koşulu geçen dokuz çağrılı kol yok.
- [x] [Girdiye bağlı genlik](xyz_next_20261228.md). H kalan panelde, sürekli V genliği pilotta elendi. V ve tek nesne permütasyonu 417 / 175 doğru ile eşit. Bileşim yok.

- [x] [SOR2 ve eş filtreli farklar](xyz_next_20261228.md). İki sırada da 15 tür ortalamasında XYZ, SOR2'li CF30'un üzerinde. Pilot dışında 14 türde ve temiz girdide kendi filtresiz kontrolünün gerisinde. SOR2 genişletilmedi.
- [x] [SCD müdahaleleri](xyz_next_20261228.md). Kalıcı gözlem −2,83 / −13,78 puan. Ağ türevi +0,33 / 0 ve yaklaşık 2,5 kat süre. Referansla sınırlı SOR2 ham kontrole eşit sayıda doğru.
- [x] [İki alanda hangi başlangıç artı verdi?](xyz_session_20261227.md#ortak-artış-hangi-karşılaştırmada-var) XYZ t60 sabitken tam Gauss'a karşı sıfır genlik iki alanda artı. T4 filtresiz CF30 farkı birleşik 120 + 120'de iki alanda birden artı olmadı.
- [x] [Aynı sabit filtre ile t60 sıfır + t52](xyz_l4_20261228.md) L4 şiddet 5 geliştirme ortalamasında CF30’u +0,56 ve +2,28 puan geçiyor. İlk 40/15 dışında −0,92 ve +2,48. Doğrulama kararı yok.
- [x] [Şiddet 1 ve 3'te sabit genlikler](xyz_l4_20261228.md). XYZ sıfır eksi tam iki DGCNN alanında ortalama olarak artı, ModelNet belirsiz. LION yarım eksi tam iki alanda artı, temiz −1,67'şer. SHREC eğitiminde sıfır eksi tam −0,42 ve −1,04.
- [x] İki L4 ölçümünde eş filtreli t52 sıfır skorları birebir. CF30'un 236 sınıf kararı değişti. Yarım + t52 de kalan gruplarda kayıtlı ilerleme kuralını karşılamadı.
- [x] [CF30'daki ilk sapma](reproduction_gap.md) 78 izli çiftte Chamfer geri yayılımında. Çoklu eşleşmelerin float32 toplama sırası her iki değeri de açıklayabiliyor. Çekimler aynı.
- [ ] T52'nin dönüş katkısını koruyarak ModelNet'teki kısmi örnekleme kaybını iki alanın basit sabitlerine ve eş filtreli CF30'a karşı azaltmak mümkün mü? Önce geliştirme nesneleri ve temiz kontrol. [Ayrılmış 120'şer nesne](xyz_session_20261227.md#tamamlayıcı-karşılaştırmadan-önce-karar-kuralı) kapalı.

## 28 Aralık 2026 · [L4 kurulumu](xyz_setup_20261228.md)

- [x] [Aynı L4’te on kurulum hücresinin doğrulaması](xyz_setup_20261228.md) tamamlandı. Sekizinci hücre bağlantı kesintisinden sonra uzaktaki işaretlerden doğrulandı.

## 28 Aralık 2026 · [Oturum kararı](xyz_session_20261227.md#oturum-kararı)

- [x] Aynı T4'te geometri, yön, guidance, ayırt edici, poz, LION, tamamlayıcı ölçümler ve aynı tohum denetimi tamamlandı. CF30 hedefi ve doğrulama geçişi karşılanmadı.
- [ ] Scan'de gürültüyü azaltmanın faydası hangi şiddetlerde ve hangi ortak koşullarda temiz kaybı olmadan korunur? İlk adayın ModelNet'i geriletmemesi de gerekiyor. Aday kilitlenmeden ayrılmış satırlarda yeni yöntem arama.

## 28 Aralık 2026 · [LION](xyz_lion_20261227.md)

- [x] N, stil, PM, VAE ve dördüncü kanalı eşle. Çift ve yön iki alanda ortak kontrolleri geçmedi.
- [x] [Tamamlayıcı 105 Scan nesnesinde](xyz_channels_20261228.md) dördüncü kanal tam ve sıfır ek gürültüdeyken ilk üç kanalda sıfır eksi tam +3,68 / +3,62 puan. Temiz kayıp ve ModelNet'e aktarım açık sorun.

## 27 Aralık 2026 · [Poz](xyz_pose_20261227.md)

- [x] t50 hedefi sabitken 6B güncelleme ve yüzey onayını PCA ve kapalıyla karşılaştır. İki alanda da üstünlük ya da ±1 puanlık eşdeğerlik gösterilmedi. Bilinen 165 dönüş ayrıca ölçüldü.

## 27 Aralık 2026 · [Sabit zaman ve ayırt edici](xyz_time_20261227.md)

- [x] Üretilmiş kaynak, temiz hedef kontrolü, görülmemiş dört tür, zaman histogramı ve sabit kontrolleri ayır. Ana seçim kapıyı geçmedi.
- [x] [Sıfır t60](xyz_short_20261227.md) tekrarında sıfır t80 iki alanda da geçildi. ModelNet'te yarım t80 önde kaldı. Beş çift uyuşmazlığı aynı B1 başlıkta iki oranla üretildi.

## 27 Aralık 2026 · [Yön ve guidance](xyz_direction_20261227.md)

- [x] Ön kayıtlı ilk tahmine yaklaşma ile ilk guidance'ı 9 ve 10 çağrıda ayır. İki bütçede de iyi sabitler önde.
- [x] [Ters işaret](xyz_reverse_20261227.md) ilk 55 nesne dışındaki 80 + 105 satırda Scan için artı, ModelNet için eksi. Ortak kontrol ölçütü geçilmedi.
- [x] [Aynı T4'teki ek araştırma](xyz_extension_20261227.md) sonuçlandı. Zaman, poz, LION ve ek kontroller tamamlandı. Aday seçilemediği için kilitli doğrulama başlamadı.

## 27 Aralık 2026 · [Çiftlere göre başlangıç pilotu](xyz_pairs_20261227.md)

- [x] Önceki eğitim panelleri, ayrılmış nesneler ve kalibrasyonu kimlik bazında ayır. Eşit katsayı, sıfır norm, tekillik, permütasyon, maske, kapsam ve kırpılmayı doğrula.
- [x] [CPU ön pilotu](xyz_pairs_20261227.md#yerel-ön-pilotun-sonucu). İki alanda üçer nesne, temiz ve 15 bozulma. Dokuz çağrı bütçesi doğrulandı. Eş normlu kontrole karşı 0 ve −2 net doğru.
- [x] Kullanıcının bu iş için açtığı [T4 oturumunda](xyz_pairs_20261227.md#kullanıcının-bu-çalışmaya-atadığı-t4-high-ram) 120 + 120 geliştirme nesnesinde yedi kolu eşle. Ön kayıtlı eşik geçilmedi, çift yaklaşımı yükseltilmedi.
- [x] Önsel yönü, sabit referanslı ilk guidance ve çağrı kontrollerine ilk aşama kararı kaydedildikten sonra geçildi.

## 30 Aralık 2026 · [LION N8 ve ShapeNet-C kısmi testi](lion_n8_20261230.md)

- [x] İlk dört tür için iki T4 ve 328 makbuz doğrulandı. Upsampling kararları ayrıca yedeklendi.
- [x] İkinci işin iptali CLI üzerinden doğrulandı. 22/22 kısmi kayıt ham skorlarla eşleşti. Tam tarama durduruldu.
- [ ] Varsayılan N8 son ile P8 son ve PM'yi eğitimden ayrılan nesnelerde karşılaştır. ShapeNet-C test örneklerini eğitim verisi gibi kullanma.

## 28 Aralık 2026 · [Eşli LION doğrulaması](lion_validation_20261228.md)

- [x] Yeni 128'lik paneller, tohum 0/1/2, aynı girdide N5, G8, P8, F8, U8 son / PM / FPS4, B1 ve B16 profili. Üç kümede P8 PM − N5 son hedefi geçti.
- [ ] Scan'de P8 PM − G8 PM alt sınırı −0,30 puanı aşıyor mu? Yeni panel alt sınırı −0,399. Daha büyük önceden ayrılmış bir panelde sabit ayarlarla doğrula.
- [ ] Temiz kaybının ve Shear'daki ortak düşüşün kapsamını incele. İlk beş tür dışındaki keşif sonuçlarını yeni veride sınamadan genelleme.
- [ ] Eşleşme sayısına bağlı paydanın sabit katsayıya üstünlüğü açık. Yeni yöntem için kilitli P8 üzerine üç kümede pozitif alt uç ve +1–2 puan hedefini koru.

## 28 Aralık 2026 · [Sonraki LION oturumuna devir](plans/lion_handoff_20261228.md)

- [x] 64 XYZ, 64 LION ve 0 ile 5163 numaralı ShapeNet-C satırlarının birbirinden ayrı olduğunu doğrula. Adaptif pilot ilk LION pilotunun alt kümesi.
- [x] Yeni LION doğrulama örneklemini kaynak skorlarına bakmadan sabitle. Bilinen 130 satırı ve devirden sonra kullanılan ek kimlikleri dışla. Tam kaynak ölçümünde tüm satırları tut.

## 28 Aralık 2026 · [LION veri akışının özgün kodla karşılaştırması](lion_fork_audit_20261228.md)

- [x] İki kümenin 15 türünde eski okuyucuyu, LION girişini ve temsili çıktıdan FPS öncesine dönüşü denetle. Scan etiketlerinin tek boyutlu saklanmasından doğan okuma hatasını ayır.
- [x] Aynı Scan H5 satırlarında 1.024 ve 2.048 noktanın uyarlamasız Point-MAE'ye etkisini eşli ölç. Yazar dosyaları, ağırlıklar ve sınıf eşlemesi için kanıt ara.
- [x] [ShapeNet-C tam kaynak doğruluğunu ölç](lion_source_20261228.md).
- [ ] 3DD-TTA yazarlarının dosya, bölüm, şiddet ve ağırlık özetleriyle yayın tablolarını eşleştir.
- [x] Görülmüş pilot kimlikleri dışındaki LION doğrulamasını sabit ayarlarla yap.
- [ ] Kaynak uyuşursa gerçek FPS indeksleri, skorlar ve ilk DDIM adımını karşılaştır.

## 27 Aralık 2026 · [Seçici Chamfer ve adaptif çıkış](lion_adaptive_pm_20261227.md)

- [x] [CD/SCD'yi gradyansız kullanan öncülleri](lion_gradient_free_prior_20261227.md) tara. Gradyansız arama ve noktasal çift yönlü çekim var. LION'daki kapalı düzeltme ve DDIM geçişinin birlikte kullanımı incelenenlerde yok.
- [x] Aynı adaptif kuralı karşılaştırma yöntemlerinde yeniden say. ModelNet B128'de gradyanlı N8'e karşı −0,157 [−0,348, +0,030] puan.
- [x] Yedi B1 kolunu üç kümede ölç. F6'ya göre süre hedefi geçti. −0,30 puan sınırının korunduğu gösterilemedi. %1 geometri kontrolünü ilerletme.
- [ ] Sabit N8 PM, F6 ve erken çıkışlı gradyan/proksimal kolların hızını ve doğruluğunu aynı deneme koşullarında, çoklu tohum ve yeni kimliklerle doğrula. Özellikle ShapeNet’te ikinci adımda çıkışın ve temiz verideki kayıpların nedenlerini, Scan kaynak farkını ve p95 sürelerini açıkla.

## 27 Aralık 2026 · [Geri yayılımsız SCD maliyeti](lion_backprop_20261227.md)

- [x] Aynı N8'de PM açık ve kapalı mutlak süre kazancını karşılaştır. B1'de fark iki kümede de 3 ms altında.
- [x] [Üç kümede doğrudan CUDA süreleri](lion_pilot3_20261227.md) ile ileri geçiş, SCD, geri yayılım ve düzeltmeyi ayrı ölç. Tekrarda 90/90 B1 çiftinde P8 PM daha kısa sürdü.
- [x] Şiddet 5, 15 tür ve tek çizelgede N5 karşısında proksimal N8 PM ile üç ayrı +2 puan hedefini sına. Sınırlı pilotta yalnız Scan geçti.
- [ ] Kamera çerçevesi, örnekleme ve kaynak ağırlıklarını denetle. Üç kümede aynı ayarlarla ayrılmış nesnelerde çoklu tohum, N5 son, eşit N8 PM ve erken çıkış kontrolleri. Yeni yöntem için P8 PM üzerine her kümede en az +1 puan ara.

## 27 Aralık 2026 · [Onaylanan sıra ve ayırt edici model](plans/xyz_noise_initialization_20261227.md)

- [x] Makale ve yayımlanan kodun zaman seçimi, eğitim ve eşik farklarını kaydet. Yeni oturuma aktarılacak sıra belirlendi.
- [x] Veri ayrımını ve öğrenme maliyetini kayıt altına alıp ayırt edici zaman seçimini sabit ve karıştırılmış zamanlarla karşılaştır. Yeni başlangıcın etkisini aynı zaman kararlarında yeniden ölç.
- [ ] Görülmemiş bozulma ve ikinci diffusion ailesinde fayda korunuyor mu? Hücre başına aynı ön işleme sahip en güçlü sabit kontrolü ve CF30 farkını ayrı raporla.

## 27 Aralık 2026 · [Başlangıç ve guidance araştırma kararı](xyz_initialization_literature_20261227.md)

- [x] Gözleme bağlı başlangıç, öğrenilmiş önsel, inversion, 3B TTA ve dönüş öncüllerini kodla karşılaştır.
- [x] İki geliştirme panelinde temiz kaynak yüzey istatistiğine bağlı genliği, aynı sıklıkta rastgele seçim beklentisini ve tür başına en iyi üç sabit ayarın tanı amaçlı hesabını doğrula.
- [ ] Aynı enerjide izotropik ve karıştırılmış çift kontrolleriyle kaynak istatistiklerinden gelen geometrik varyansı, aynı çağrı sayısında başlangıç ve ilk-adım yönlendirmesini ayır. Sabitlere karşı kazanç yoksa ilgili iddiayı bırak.
- [ ] Poz kapalı, onaysız, yüzey onaylı, t50 6B ve t50 6B artı yüzey kontrolünü aynı yörüngede sınayıp açıyı, süreyi, temiz kaybı ve diğer 14 türü ölç.
- [ ] Sabit kuralı LION ve XYZ'de farklı tohum, sınıflandırıcı, şiddet, ayrılmış kimlikler ve yeni ShapeNet örnekleminde doğrula. Eşit ön işlemede her alanda CF30 farkını ayrıca raporla.

## 27 Aralık 2026 · [Eşit işlem ve katkı denetimi](xyz_karsilastirma_20261227.md)

- [x] Üç eğitim pilotunu ve 15 eşit ağırlıklı türde standart, aynı filtreli ve kaynak karşılaştırmalarını doğrula.
- [x] Aynı 64 ShapeNet-C kimliğinde iki önsel ve üretici yönü açık/kapalı karşılaştırmasını tamamla.
- [x] K. komşu sayısı, farklı şiddetler, alternatif gürültü, SOR ve kapısız yarıçap kontrolünü tamamla. Kamera dönüşünü bilinmeyen açılarla sına.
- [ ] Bağımsız doğrulamada tek yön ve eşit ön işlem altında kazanım korunuyor mu? Önceden sabitlenmiş, sınıf dengeli daha geniş bir örneklemde sıfırdan ayrılan olumlu fark ve farklı üreticide tekrarlanma yoksa genel üstünlük iddiası kurma. Ayrılmış DGCNN doğrulaması bu aşamada kapalı kaldı.

## 26 Aralık 2026 · [XYZ ve üç alanda CloudFixer](xyz_transfer_20261226.md)

- [x] Kaynak tahminiyle uyarlanmış kararı etiket kullanmadan karşılaştır. Girdi koordinatlarını, Occlusion ve LiDAR üreticisinin ek dönüşünü incele.
- [x] DGCNN ile iki geliştirme alanında CF30 ve CF9 için aynı önişlemeyi, aynı güven kontrolünü ve gözlem PCA'sını karşılaştır. Kaynağın ters kamera dönüşüyle davranışını ayrı ver.
- [x] ShapeNet-C Drive paketi doğrulandığında sabit 64 test satırında Point-MAE ile üç ana yöntemi ve ek kontrolleri say. Bu veriyle yöntem seçme.
- [x] ShapeNet-C sabit alt kümesinde D, E ve F ile üç okumanın Probability Mean etkisini ölç. Kaynağı ve CF9/CF30'u yeniden çalıştırma.
- [x] [Kayıp nedenleri](xyz_repair_20261226.md) için ayrılmış doğrulama verisini açmadan, 40 ModelNet40, 45 ScanObjectNN, 32 SHREC eğitim nesnesinde SCD, seyrek aykırı noktalar ve kamera hipotezlerini temiz kontrollerle karşılaştır.
- [x] T4 ve L4'ü önceki dokuz koşullu Gaussian ve Rotation bloklarında eşleştir.

## 26 Aralık 2026 · [İki alanlı XYZ geliştirmesi](xyz_joint_20261226.md)

- [x] H5 eğitim nesnelerini önceki geliştirme kimliklerinden ayır. 120 + 120 geliştirme nesnesinde temiz ve 15 bozulmayı üret. Ayrılan 120 + 120 doğrulama kimliğini kullanma.
- [x] İki başlangıçta t50 kararını ve aynı nesnelerde geniş açılı önerinin uygulanmadan önce tekrar denetimini ölç. Temiz girdilerdeki ek hareketleri kaydet.
- [x] [Aynı 85 eğitim nesnesinin yerel sınıflandırma pilotu](xyz_joint_classify_20261226.md). ModelNet 1.080, Scan 1.215 karar ve önceki t50 onayları doğrulandı.
- [x] [DGCNN ile sabit adımlı SCD ve t0](xyz_joint_classify_20261226.md) üzerinde iki başlangıç × üç dönüş koşulu, yarım gürültü, geniş açı ve aynı sayıda rastgele müdahale beklentisi. 15 tür ve temiz doğruluk, iki bileşenin etkileşimi ve paylaşımlı çalışma süresi ölçüldü.
- [ ] Occlusion ve LiDAR üretimini denetle. Özellikle Scan’de kaynak model doğruyken uyarlamanın eklediği hataları incele. Açı eşiği ve doğrudan gözlemden PCA ile eşit müdahale sayısında karşılaştır.
- [ ] Kuralı ve kabul ölçütlerini sabitle. Ayrılmış 120 + 120 nesnede, ikinci mimaride ve farklı gürültü çekimlerinde sınayıp bağımsız B1 gecikmesini ölç.
- [x] [LION geliştirme sonuçlarında](lion_kaggle_results_20261227.md) proksimal formül ve stil adımı, PM ve yörünge ayrıldı. [Ayrı LION doğrulama planı](lion_legacy_20261227.md) korunuyor.

## 26 Aralık 2026 · [26 Aralık XYZ denetimi](xyz_contributions_20261226.md)

- [x] ScanObjectNN-C DGCNN'de SCD'yi kaldırma, sabit gradyana geçme, PCA ve PM'yi birlikte kaldırma etkilerini aynı kayıtlar üzerinden ayır. Yeniden hesaplanan t0 kararlarına ölçülmemiş süre atama.
- [ ] Ayrı değerlendirmede dokuz gürültü giderici çağrısı ve tek sınıf kararıyla XYZ t0, CF9'a karşı doğruluk ve süre avantajını koruyor mu? Temiz kaybı, ikinci mimariyi ve PCA kapalı t0 süresini denetle.
- [ ] Geri yayılımlı SCD ile aynı XYZ zinciri karşılaştırıldığında doğruluk korunarak zaman kazanılıyor mu? ModelNet40-C'de güncel SCD ve PCA kontrolleri açık.

## 27 Aralık 2026 · [LION'un eski adayları ve yayın kararı](lion_legacy_20261227.md)

- [x] Eski entropi ve son iki okuma kurallarını aynı N8 yörüngesinde PM ile karşılaştır. Bütün mimarilerde iki kümeye taşınan fayda bulunmadı.
- [ ] N8 başlangıcından altıncı temiz tahmine kadar ilerlemek, aynı 2/4/6 kararlarını yeni nesnelerde daha kısa sürede üretiyor mu? Keşif sonucu. Dört zamanlı PM, tek erken karar ve eşit maliyetteki basit kontrolleri koru. ShapeNet-C değerlendirmesinden önce yöntemleri ve veri örtüşmesi denetimini kaydet.

## 27 Aralık 2026 · [LION'da eşit bütçeyle hız](lion_kaggle_results_20261227.md)

- [x] B1 ve B16'da şekil güncellemesi, stil türevi ve yerel geri yayılım farklarını ayır. N8'de ilk ikisi toplam sürenin %2'sinden azını açıklıyor. Sabit adım da hızlı.
- [ ] Eğitimle örtüşmeyen bağımsız nesnelerde N8 proksimal PM, gradyanlı PM'ye göre iki kümede de B1 %15 ve doğruluk alt sınırı >−0,30 puan koşulunu sağlıyor mu? Sabit adım, dört son FPS ve N5 son karar kontrollerini koru. DGCNN'de PM'nin dört son FPS'ye üstünlüğü henüz kanıtlanmadı. Yeni çalışma başlatılmadı.

## 26 Aralık 2026 · [Kaggle üzerinde LION deneyi](lion_kaggle_20261226.md)

- [x] Şiddet 5 ve temiz eğitim panelleri, LION, Point-MAE ve DGCNN kimliklerini özel Kaggle girdisinden doğrula. İki T4'lük çevrimdışı işi gönder.
- [x] Kısa GPU kontrolü, iki kartta yerel operatörler, B1/B16 ısınma ve eşzamanlı çalışma doğrulandı.
- [x] `lion-t4-uniform-20261226/1` kapandı. 672/672 blok, iki sayım ve yerel ZIP kopyaları [doğrulandı](lion_kaggle_results_20261227.md).

## 26 Aralık 2026 · [LION test sırası için ek kararlar](lion_next_tests_20261226.md)

- [x] 31 Ekimdeki 8/35’i ve tek proksimal N8’i aynı 140 kimlikte aynı özgün referansla karşılaştır. PM ve dört tekil sınıfta kaybedilenleri kaynak, GSD ve eşli spektral kontrol ile say.
- [x] [Sabit adım kararı](lion_uniform_20261226.md) uyarınca Background dahil 15 türü tek N5 referansıyla yeniden say. 5/35, geniş N8, N35 ve erken çıkış önerileri etkin listeden çıkarıldı.
- [x] Beş ve sekiz adımda gradyanlı ve proksimal PM, son karar ve stil türevi kapalı kontrolü paketle. [İkinci ön kayıt](lion_paper_protocol_20261226.md) hazır. [A100 isteği](evidence/lion_paper_20261226/uniform_allocation.json) reddedildi.
- [x] Kaggle üzerinde iki geliştirme panelinde (80 + 80, 0/1/2) N5 ve N8 eşli PM, güncelleme ve etkileşim ölçüldü. N5 ortak eşik geçilmedi.

## 26 Aralık 2026 · [LION makalesi ve 3DD-TTA kontrolleri](lion_paper_20261226.md)

- [x] Geçmiş tek ve çoklu okumaları, logit ortalamasını, Eylül ve Ekim 5/35 kontrollerini, GSD katkı deneylerini ve terminal pilotunun olumsuz sonuçlarını [ayrı say](evidence/lion_paper_20261226/README.md).
- [x] Eski maskelerde sabit ve proksimal adımın farkını ölç. Aynı son buluttan dört FPS oyu ile üç ara okuma ve son karardan oluşan PM’yi 16 nesnede iki başlıkta karşılaştır. Kararlar ters yönlü.
- [x] N8 PM ve dört son FPS, sabit adım, düzeltmesiz ve stil kontrolleri, Point-MAE B1/B16 süre ve bellek ölçüldü. Temiz ve 15 tür ayrı. Eski 5/35 tam Scan Point-MAE boşluğu tarihsel sınırlılık olarak kalır.

## 26 Aralık 2026 · [ShapeNet'i üçüncü veri kümesi olarak eklemek](shapenet_integration_20261226.md)

- [x] 3DD-TTA'nın 55 sınıflı görevini CloudFixer'ın PointDA-10 protokolünden ayır. Hazır paketi, ortak Point-MAE'yi ve iki farklı XYZ önselini denetle.
- [x] [PointDA ShapeNet dosyalarını](evidence/shapenet_20261226/audit.json) ve okuyucunun sınıfa bağlı dönüşünü doğrula. Girdiler ve sayımlar görüldü. Yeni tahmin yok.
- [ ] Yazar HDF5 parçaları ve dosya/etiket listeleri bulunursa 10.225, 10.261 ve 10.266 test sayıları arasındaki farkı açıkla. [Aday etiket sırasını](evidence/shapenet_20261226/label_candidates.csv) ve bozulmaların satır kimliklerini doğrula. Önsel eğitim örtüşmesini araştır.
- [x] [Hazır ZIP ve yerel tek örnek](shapenet_flow_20261226.md) ile Point-MAE, CF9, CF30, XYZ t0 ve PM akışını doğrula. Tekrar filtresinde P×P tahsisi önlendi. LiDAR 5163'te ön işleme ve kNN sonlu.
- [x] Kullanıcının Drive'a yüklediği paket için [`--drive-zip` seçeneğini](shapenet_flow_20261226.md#bağlı-drivedan-çalıştırma) ekle. Yerel ZIP ile temiz test dosyasını, ortak etiketleri, yeni ve mevcut klasörleri ve aynı Gaussian örneğini doğrula.
- [ ] Colab'de Drive kopyasının boyutunu ve SHA-256 değerini denetle, aynı Gaussian örneğini CUDA ile doğrula. LiDAR 5163 dahil farklı nokta sayılarında tam FPS, adaptasyon ve sınıflandırma sonlu mu? Geniş kapsamda kaynak, hizalı giriş, 3DD-TTA, CF9, CF30, XYZ t0 ve PM'yi ayrı ölç.
- [ ] [Dört korunan PointDA yönü](plans/submission_20261218.md) için yöntem ve etiketsiz ön işlem sabitlendiğinde M → S ve ScanNet → S'yi diğer yönlerle birlikte ölç. Yazarın plant istisnasını ayrı göster.

## 23 Aralık 2026 · [CF9 ve Sıfır XYZ PM'nin bileşenleri](cf9_components_20261223.md)

- [x] [Proksimal SCD esin kaynağı, yakın Chamfer kontrolleri ve kesin çözümün sınırı](proximal_scd_origin_20261223.md) incelendi. Daha erken birebir uygulama bulunursa katkı iddiası yeniden değerlendirilmeli.
- [ ] Aynı DGCNN üzerinde PM'nin CF9'a göre bozuk ve temiz farkları ve gecikmesi nedir?
- [ ] Dönüşsüz, yüzey onaysız ve gözlemden PCA sonuçları ne kadar ayrışıyor?
- [ ] SCD'yi kaldırınca ve sabit katsayılı gradyanla değiştirince sonuçlar nasıl değişiyor?

## 23 Aralık 2026 · [Yazım ve kararların ayrıştırılması](plans/xyz_next_20261223.md)

- [x] Kayıtlı skorlar üzerinden beş ağda XYZ t0, PM ve koşullu kararın etkisini ayır. [Yeniden sayım](evidence/xyz_three_20261222/readout_audit.csv) temiz ve bozuk girdileri ayırır. Üç ek ağda t0 süresi açık.
- [ ] Sıfır XYZ PM, aynı dokuz gürültü giderici çağrısına sahip CF9 karşısında doğruluk, temiz koruma ve tekil süre bakımından nasıl sonuç veriyor? Eski D pilotu bu soruyu yanıtlamıyor.
- [ ] Yöntem seçiminde kullanılmamış nesne ve sahnelerde, bozulma etiketine erişmeden temiz kaybı azaltırken dört gürültü türündeki kazancı korumak mümkün mü?

## 22 Aralık 2026 · [Üç ek kaynak model](xyz_three_20261222.md)

- [x] [İki çalışmanın tamamını yeniden say](xyz_five_20261223.md#arşiv-denetimi). 64 ZIP ve 878.112 karar doğrulandı. Üç ek modeldeki eski CF30/D ölçümleri ve zamanlama tekrarları ayrı tutuldu.

- [x] Önceki sonuçlar ve yeni referans seçimini ayır. Eski A100 oturumu etkin değil.
- [x] L4 ve ilk iki hücreyi doğrula. Aynı VM üzerinde Conda tekrar bağlandı. [Tarihsel sayımlar](xyz_three_20261222.md#tarihsel-referanslar) ayrıştırıldı.
- [x] Telefonla Drive izni ve aynı makinede üçüncü hücre. Drive ve VM kopyalarının SHA-256 değerleri eşleşti.
- [x] Hücre 4–7 için CUDA, EMD, Chamfer ve PointNet++ derleme kayıtlarını doğrula.
- [x] Hücre 8–10 için GPU işlevleri, ModelNet40-C ve model makbuzlarını doğrula.
- [x] ScanObjectNN-C arşivini ve ek modellerin ayrı ortamını doğrula.
- [x] ScanObjectNN-C üç ek ağda 16 koşul ve 55.776 karar. [Beş model ve tarihsel eşleşmeler](xyz_three_20261222.md#scanobjectnn-c-nihai-sonuçları) doğrulandı.
- [x] [ModelNet40-C ve beş modelin sonuçları](xyz_three_20261222.md#modelnet40-c-nihai-sonuçları) 23 Aralık 2026. 32 ZIP, 1.552 blok ve 292.704 yeni karar doğrulandı.
- [ ] [Background farkının](xyz_three_20261222.md#background-etkisi) hangi kısmı ortak ağırlık, okuyucu, B1 ve tohumla bağımsız veride tekrarlanır? Bu karşılaştırmada yeni CF30 çalıştırılmadı.

## 20 Aralık 2026 18.30 UTC · İki sınıflandırıcıyla sınama

- [x] [Ön kayıt ve ilk çalışma](paired_final_20261220.md). 139 Drive parçası, 34 dizi, sınıflandırıcı ve önsel kontrolleri, ısınma ile ilk bloğun bağımsız kararı doğrulandı.
- [x] [581 temiz Scan test nesnesi](paired_final_20261220.md#scanobjectnn-c-temiz-test-bölümü) tamamlandı. Koşullu yöntem CF30'a göre temiz veri sınırını iki mimaride de karşıladı. CurveNet ham kaynak karşısında −1,72 puan.
- [x] [ScanObjectNN-C tam 304 blok](paired_final_20261220.md#scanobjectnn-c-tamamlandı). Koşullu ilgili üç ölçütü karşıladı. CurveNet ortalama hız artışı zayıf, p95 yükseldi. Önceki ilk dört tür sonucu tam ortalamayı temsil etmedi.
- [x] ModelNet40-C temiz ve [iki bozulma](paired_final_20261220.md#modelnet40-c-ara-sonuçları-ve-son-durum) tamamlandı. İki yerel kopya ve tekrar hesapları doğrulandı.
- [x] [r5 A100 ve Drive](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5) kimliğini, ilk 3 hücreyi ve önceki yapılandırmayı doğrula.
- [x] Hücreler 4–10, 19 arşiv ve 47 Impulse dosyası doğrulandı. Kurtarılan 585 blok ve 18.204 girdi.
- [x] [A100 kalibrasyonu, ilk iki süreli ve ilk paralel blok](paired_final_20261220.md#r5-a100-ölçümü) doğrulandı. 588/1.552 blok.
- [x] [Impulse, 78 blok](paired_final_20261220.md#impulse-tamamlandı-ve-upsampling-başladı) için arşivler, r1/r5 kimlikleri ve ayrı B1 süreleri doğrulandı.
- [x] [Upsampling ve ortak dört tür](paired_final_20261220.md#modelnet40-c-ilk-dört-gürültü-türü) tam doğrulandı.
- [x] [Background kararları ve arşiv](paired_final_20261220.md#background-kararlarının-denetimi) doğrulandı.
- [x] [Rotation ve altı tür](paired_final_20261220.md#rotation-ve-ilk-altı-bozulma) için sıralar, kararlar ve Background katkısı doğrulandı.
- [x] [Shear ve Cutout](paired_final_20261220.md#shear-ve-sonraki-modelnet40-c-arşivleri) ve ilk sekiz tür ortalaması doğrulandı.
- [x] [Density ve Density Inc](paired_final_20261220.md#shear-ve-sonraki-modelnet40-c-arşivleri) ve ilk on tür ortalaması doğrulandı.
- [x] [Distortion ve Distortion RBF](paired_final_20261220.md#distortion-ailesi) ve 12 tür doğrulandı. Aynı A100'de kalan süre ve maliyet yeniden hesaplandı.
- [x] Distortion RBF Inv ve [r5 planlı süre sonu](paired_final_20261220.md#aynı-a100-üzerinde-kalan-blokların-planı) doğrulandı. 30 arşiv ve 18 Occlusion bloğu.
- [x] [r6 kalibrasyonu ve 1.415. blok](paired_final_20261220.md#aynı-a100-üzerinde-kalan-blokların-planı) aynı atamada doğrulandı.
- [x] [Occlusion](paired_final_20261220.md#occlusion-tamamlandı) iki çalışma ve 78 blok olarak doğrulandı.
- [x] [LiDAR ve iki veri kümesinde nihai karşılaştırma](paired_final_20261220.md#iki-veri-kümesinde-nihai-karşılaştırma) tamamlandı. 32 ZIP, 48.784 girdi, ayrı süreler, son çıkış ve tam sayım doğrulandı. Her iki kümede ortak üstünlük yok.
- [ ] Yeni bir yöntem çalışması açılırsa Background ve LiDAR kayıplarını eğitimden ayrılmış veride incele, test sonuçlarına göre ayar seçme. Bu çalışma için yeni GPU işi planlanmadı.

## 20 Aralık 2026 18.02 UTC · DGCNN ile karar

- [x] [Tek nesnede iki hız pilotu](dgcnn_gate_20261220.md). Koşullu XYZ t0 + LION G her iki eğitim örnekleminde ortalamada hızlı. LiDAR'da her ikisinde yavaş. Kararlar 512/512 girdide her zaman iki önselin de çalıştırıldığı kuralla eşleşti.
- [x] [384 Scan taramasında doğrudan karşılaştırma](evidence/dgcnn_gate_20261220/scan_pairs.csv). Koşullu eksi PM +1,36 [+0,60, +2,15] puan. Gürültüde −2,67. [Tek nesne yürütümünde](evidence/dgcnn_gate_20261220/scan_sensitivity.csv) farklılık var. Gözlenen bozuk doğruluğu aynı yürütümde tekrar ölç.
- [x] [İki veri kümesinde son karşılaştırma](plans/finish_20261220.md) [22 Aralık'ta tamamlandı](paired_final_20261220.md#iki-veri-kümesinde-nihai-karşılaştırma). Altı yöntem aynı sabit protokolde sınandı. Koşullu yöntem ScanObjectNN-C'de başarılı oldu, ModelNet40-C'de bozuk doğruluk ölçütünü geçemedi.
- [ ] Seçimden sonra aynı kimliklerde VAE, LION G ve XYZ'nin düzeltme ve kayıplarını, çağrılmayan örnekleri de dahil ederek incele. Önsel eğitim verisi ve girdi işlemi farklarının etkisini mimariyle karıştırma.

## 20 Aralık 2026 16.34 UTC · Tezi bitirmeye yönelik karar

- [x] [XYZ t0 eksi PM](scan_preserve_20261220.md) yeni 384 eğitim taramasında +0,18 [−0,22, +0,60] puan. Eski keşif doğrulanmadı. Eğitim satırları ayrık, sahne bağımsızlığı açık.
- [x] Kaynağa dönme kuralı +0,68 puan, gürültüde −3,56. [Süre](evidence/scan_preserve_20261220/latency.csv) tam birleşimde 1841 ms, koşullu yürütüm 973 ms, yerel CF30 1051 ms, XYZ PM 473 ms. [Tekrarlar](evidence/scan_preserve_20261220/cf_repeats.csv) özgün CF30 yeniden üretiminde aynı tohumun aynı sınıfı garanti etmediğini gösterdi.
- [x] [Temiz farklar](evidence/scan_preserve_20261220/cf_paired.csv) XYZ PM eksi yerel CF30, CurveNet −1,07, DGCNN −1,58 ve PointNeXt +0,44 puan. 1 puanlık önerilen sınır güvenle sağlanmadı.
- [ ] [Son doğrulama](plans/finish_20261220.md). Aynı mimaride, tek aday, iki kümede 15 tür ve temiz, ham kaynak, CF30, D, eşli aralıklar ve B1 hız. D referans. Yeni sonuç görmeden hangi karşılaştırmanın birincil olacağını ve hangi iddiadan ne zaman vazgeçileceğini belirle. Eski test kullanımını açıkça raporla.
- [ ] Yöntem seçimine girmemiş taramalara ve kullanıcı izinleri çerçevesinde sahne kimliklerine erişim mümkün mü? Yoksa iddiayı mevcut veri ve protokolle sınırla.

## 20 Aralık 2026 · LION posterior ortalaması

- [x] [15 tür ve temiz, önceki 240 satırdan ayrık 384 tarama](scan_mean_20261220.md). 60 sınıf ve ön plan tabakasının tümü temsil edildi. CurveNet G eksi D −0,07 [−0,44, +0,30]. Yalnız VAE'nin genel üstünlüğü de desteklenmedi.
- [x] İki deterministik işlem ile aynı A100'de ilk 32 Rotation ve Upsampling taraması tekrarlandı. İki tam geçişin skorları ve dönüş kararları eşit. Aşağıdaki tam paneli iki kez çalıştırma maddesi açık kalır.
- [ ] [Son adım okuması](evidence/scan_mean_20261220/readout.py). Bağımsız gerçek tarama ve kilitli bir protokolle XYZ için t0 ile geç PM farkını yeniden ölç. Bu örneklemde CurveNet −0,61 puanlık PM farkı sonradan incelendi. Kaynak ve yöntem seçimi bağımsızlığı hâlâ açık.

## 20 Aralık 2026 · İlk hareket ve kalan aktarım sorusu

- [x] [Yerel mesafe sınırı](scan_guard_20261220.md). CurveNet'te 60 satırda temiz kayıp 1 → 0, Rotation kaybı 5 → 3, diğer 11 türde +2,27 puan. Dört gürültüde −3,33 puan. Başarı koşullarının biri karşılanmadı. Üç tohumlu A100 referans tekrarı bu nedenle açılmadı.
- [x] [Background ve ayrı Rotation satırları](evidence/scan_guard_20261220/paired.csv). Background'da ilk ve son sınıf geçişleri 60 satırda sayıldı. Ayrı 120 satırda Rotation için 94 → 103 doğru, kaynak 108. İlk tahmin ve son karardaki hatalar kısmen örtüşüyor.
- [x] [Aynı hareket toplamında nokta seçimi](scan_adapt_20261220.md). CurveNet yerel eksi sabit nesne ağırlığı +0,67 [−0,33, +1,67] puan. Yerel ayırmanın katkısı gösterilemedi.
- [x] [H5 çakışması ve kaynak kökeni](evidence/scan_priors_20261220/overlap.json). Girdi sırasından bağımsız tam nokta kümesi çakışması sıfır. Ham listelerde ortak 230 sahne var. İki eğitim panelinin satırları ayrık.
- [x] [Ortak gözlemde XYZ ve LION](scan_priors_20261220.md). Üç başlık, yalnız ara değerleme, yalnız VAE ve ortak FPS kontrolleri tamamlandı. CurveNet diğer 11 türde LION − XYZ +1,82 [0,00, +3,79]. İlk kayıtlı başarı koşulu sağlanmadı.
- [x] [İkinci 120 grubunun kalan beş türü](scan_shared_20261220.md). 600 kararda CurveNet'te XYZ %82,17 ve LION %82,06. Tek koşudaki beş tür için ayrı rapor var. Eski LION tekrar denetimi başarısız kaldığı için ortak 10 tür betimsel.
- [x] [A100 ve L4](evidence/scan_shared_20261220/devices.csv). 3.600 kaynak kararı aynı, XYZ sınıfı altı kez farklı. En büyük gözlenen doğruluk farkı 0,17 puan.
- [x] [Aynı A100'de iki işlem](scan_scd_20261220.md). Sabit voxel ortalaması yalnız kodlamayı ve VAE'yi eşitledi. SCD de sabitken 32 taramada dört kontrollü geçiş iki ayrı süreçte tam eşit.
- [ ] LION ana karşılaştırmaya girecekse, önce aynı sürümde iki işlem sabitken farklı bozulmaları ve tam paneli iki kez doğrula. Önceki iki koşunun tam eşlik hatasını geriye dönük değiştirme. Bu bir ölçüm kontrolü. Üstünlük kanıtı için yeni nesneler gerekir.
- [ ] [Dış gerçek tarama kanıtı](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı). 1.083 ham adayın H5 satırlarına güvenilir eşlemesini veya kimlikleri bağımsız yeni bir gerçek tarama kaynağını araştır. Kaynak başlıklarının eğitiminde görülmüş olabilecek satırları bağımsız doğrulama sayma. 581 tarihsel testini, saklı dört PointDA yönünü ve P1'i yöntem kilitlenene kadar kapalı tut.

## 19 Aralık 2026 · İlk tahmin deneyi

- [x] [CPU, sıfır çekim](scan_pca_20261219.md). 120 Rotation örneğinde F, ilk tahmin ve ilk SCD önerilerinin hata hesabı tamamlandı. İlk tahminle daha az açı hatası gözlenmedi.
- [x] [A100 eşlemesi ve sınıf etkisi](scan_pca_20261219.md). 32 + 24 duman kontrolü ve 72 blok tamamlandı. Kaynak 6.480/6.480, kabul 2.880/2.880 aynı. İlk tahminden PCA almak iki başlangıçta da açı hatasını azaltmadı.
- [x] [L4 ile farklı karar içeren bloklar](scan_pca_20261219.md#a100-ile-l4-arasındaki-fark). Arşivdeki kodla 22/22 blokta A100'de 7.752 sınıf kararı, 960 kabul ve 19.272 ortak skor vektörü eşleşti. İki GPU'daki iç hesap farkının kesin nedeni açık.
- [x] [Koruma kuralı](scan_guard_20261220.md). Aynı ilk hareket sınırı temiz, Rotation, 11 tür ve dört gürültüyle birlikte incelendi. Sonuç yukarıda.

## 19 Aralık 2026 · Kaynak doğruları ve PCA girdisi

- [x] [Oturum devri](scan_handoff_20261219.md). Yedi arşiv ve dokuz türetilmiş CSV yeniden doğrulandı. Önceki L4 fazı tamamlandı. A100 için yalnız kaynak bilgisi okundu.
- [x] [Devirdeki ilk karşılaştırma](scan_pca_20261219.md). 11 koşulun eski tohum anahtarları korunarak dört PCA girdisi ve dönüşsüz kontrol ölçüldü.

- [x] [CF30 ve sıfır başlangıç](scan_retention_20261219.md#kaynağın-doğru-bildiği-nesneler). 240 temiz ve aynı 60 nesnede 15 bozulma. Düzeltme ile kayıp oranları farklı paydalardan hesaplandı. CF30'un da temiz kaybı var.
- [x] [Gözlem ve t50](scan_retention_20261219.md#f-ile-d-karşılaştırmaları). ModelNet40-C tek tohumda birbirine yakın. İlk 60 satırda F yalnız Rotation, Background ve temiz girdide sınandı. 120 satırlık son karşılaştırmada ayrıca dört gürültü var. Varsayılan değişmedi.
- [x] [İlk ağ tahmini PCA'yı iyileştiriyor mu?](scan_pca_20261219.md) Kalan açı ilk tahminde F'ye göre olağan +0,350°, sıfır +0,319°. CurveNet Rotation'da kaynak koruması artmadı.

## 19 Aralık 2026 · [Pilot kapsamı ve bağımsız doğrulama](scan_publication_audit_20261219.md)

- [x] Üç yazar sınıflandırıcısında 10 tür ve kalan beş türün tam test katkılarını, ilk t80 ile PM kayıplarının örtüşmesini ve temiz alt küme farkını say. Bunlar geçmiş arşiv tanıları.
- [x] Dokuz ModelNet40-C panelinin birleşimi ve dışında D − CF30’u karşılaştır. Fark +0,07 [−0,54, +0,68] puan. Testin geneline uyumu dışlamıyor.
- [x] [FFD, RBF ve ters RBF](scan_development_20261219.md#1719-utc--ayrı-deformasyon-deneyi-tamamlandı). İlk adımın hareketi yarıya inince ayrı 60 eğitim satırında tek tohumlu CurveNet kaybı 23 → 4 ve yarım − D +11,11 [+5,00, +18,33] puan. Kaynağı geçmedi.
- [x] [Üç deformasyonda tohum kontrolü](scan_corruptions_20261219.md#1746-utc--deformasyon-tohumları-ve-240-özgün-tarama). Yarım hareket CurveNet'te D'yi üç tohumda da geçti. [İkinci örneklemede](scan_corruptions_20261219.md#nokta-alt-kümesine-duyarlılık) Cutout ve Density sıfır başlangıçta kaynak altında kaldı.
- [x] [Kaynak ve temiz koruma](scan_corruptions_20261219.md#kısa-karar). Sıfır başlangıç için her bozulmada artış ve temiz kayıpsızlık yok. Üç başlıkta da gürültü dışı 11 türde ortalama kaynak altı.
- [ ] Dış önselin son veya doğrulama kaybına göre seçilmiş sürümü doğrulanabilir mi? Yeni nihai panelde nesne ve sahne çakışması, önceki etiket kullanımı ve sabit yöntem sürümü belgelenebiliyor mu?

## 19 Aralık 2026 · [ScanObjectNN-C ve aktarım geçerliliği](scan_mechanisms_20261219.md)

- [x] [Yazar ağırlıklarıyla kaynağı ölç](gsd_scan_20261219.md). Eski DGCNN farkının çoğu ağırlıkla ilgili. Üç yazar modelinde D kaynak altında. GSDTTA’nın CloudFixer satırı yerel CF30’dan farklı protokol.
- [x] [Örnekleme](scan_fps_20261219.md) ve [PCA retleri](transfer_validity_20261219.md) tek başına yeterli açıklama sağlamıyor.
- [x] [Yazar modellerinde F’nin etki alanı](gsd_scan_20261219.md#pca-önerisinin-değişebileceği-kararlar). Tek başına PCA girdisi değişirse erişilebilecek iyimser ortalama %52,81. Mevcut kaynağın altında.
- [x] [İlk kestirim, PCA, SCD ve çekim](scan_steps_20261219.md). PCA açıkken sıfır ilk çekim denendi. İlk t80’de kalan 11 türde kaynak kararları hâlâ kayboluyor. SCD faydalı, başlangıç gürültüsü etkisi gruplar arasında farklı. Küçük pilotta CurveNet’in tam veri sonucunun işareti bile değişebiliyor.
- [ ] GSDTTA’nın Scan dosyaları ve örnek sırası için birebir kimlik kanıtı var mı? DGCNN Background açığı 12,73 puan. Etiket, nokta sırası, veri üretimi, eğitim reçetesi ve kaynak sürümünü ayrıştır.
- [x] [İlk gürültü × PCA ve ilk hareket](scan_development_20261219.md#1709-utc--120-nesnede-tekrar-tamamlandı). Ayrı 60 ve 120 eğitim satırında CurveNet yarım hareket − D +7,22 ve +8,69 puan. Kaynak yanlışlarına ek düzeltme ilkinde −3, ikincide +43. Kazancın çoğu mevcut doğruları koruyor. Sıfır başlangıçta on türdeki kaynak kazanımı dört gürültüyle sınırlı, diğer altı türün toplamı kayıp.
- [x] [Rastgele başlangıç eklenmediğinde ağ neyi değiştiriyor?](scan_development_20261219.md#1715-utc--tahmin-edilen-hareket-gerçek-bozulmayı-geri-alıyor-mu) İlk hareket özgün taramada da sıfırdan farklı. Nokta eşlemesi bilinen üç bozulmada 179/180 çiftte referans yönünde bileşen, yalnız 76/180'inde RMS iyileşmesi var.
- [x] [Birleşik kontrol](scan_corruptions_20261219.md#1735-utc--birleşim-sonucu-ve-ikinci-iş). İlk 60 satırın on türünde sıfır çekime yarım hareket ekleme üç modelde de ortalamayı azalttı. Kaynak kararıyla sabit ortalama da ayrı bir deneyde gürültü kazancını azalttı.
- [x] [Rotation hata izi](scan_corruptions_20261219.md#1812-utc--rotationda-kaç-doğru-bozuldu) ve [ayrı 60 nesnede PCA kararı](scan_corruptions_20261219.md#1833-utc--pca-girdisi-ve-dönüş-aralığı). 120 satırda 18 kayıp, dört düzeltme. 60 satırda CurveNet sıfır başlangıçta F ve 60° kabulü Rotation'da ek doğru üretmedi. Geniş aralık iki ek temiz hata üretti.
- [ ] Sıfır başlangıçtaki 18 kaybın 17'si t20'de zaten görülüyor. İlk t80 ve t50 öncesi/sonrası hangi sınıf değişimleri ve hangi geometrik hareketler var? Dört gürültüdeki artışı koruyup kaynak doğrularını ne ölçüde koruyabiliriz? [Çalışma planı](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı).
- [ ] [Güncel P1–P5](plans/submission_20261218.md). Dondurulmuş tek sürümle hedefleri bir kez ölç. Dört eksik PointDA yönünü şimdilik kapalı tut. ModelNet40-C tekrarları en son.

## 2026-12-18 — [Hakem değerlendirmesi ve gönderim planı](plans/submission_20261218.md)

- [x] [Küçük B1 panellerinde açı ve Background ayrımı](submission_review_20261218.md). CF30 doğru ve D yanlış olan Rotation örneklerinden yalnız kabul üst sınırını 60°’ye çıkarmak 1/36, 7/30 ve 4/36’sını düzeltti. Background’da kaynak hatalarının düzeltilmesindeki net açık 14, 20 ve 16 karardı.
- [ ] Aynı B96 ve son okuma tohumlarıyla kaynak kararı eklendiğinde Background farkının ağırlığı yine hataları düzeltmede mi?
- [ ] Yerel B1 Point2Vec ile CloudFixer Tablo 1 arasındaki Rotation farkı yeniden üretilebiliyor mu? Donmuş yöntemle ayrı bir doğrulamada D − B diğer 14 kazanımı korunuyor mu?

## 2026-12-17–18 — [Gönderim öncesi](submit_controls_20261217.md)

- [x] Tek geçişte 2.304 girdide arşiv seçimiyle aynı poz ve logitler. Yeni 64 nesnede x ve z ±60° için doğruluk kaybı sıfır. Önceki z örnekleminde Point2Vec kaybı sürdü.
- [ ] Daha geniş bağımsız bir nesne kümesinde z ±60° için bir puanlık zarar sınırı savunulabilir mi? (3,2,1) ±60° kalan açı kötüleştiği için sınıflandırma ve geometri ayrı kalmalı.
- [x] Eşli Scan P3 ilk panelinde LION t50, XYZ’ye göre +3,33 puan. CF30'a göre −5,21 ve eski LION'a göre −1,22 puan.
- [x] [P3 farkı nereden geliyor?](submit_controls_20261217.md#scan-p3te-doğruyu-koruma-ve-hatayı-düzeltme) LION t50, XYZ’ye göre kaynak doğrularını daha iyi korudu. CF30’a göre 161 daha az kaynak hatasını düzeltti.
- [ ] Kalan 517 Scan nesnesinde aynı protokolün yönü korunuyor mu? Ağırlık etkisini izole etmek için mimari ve örnekleme sabit bir kontrol mümkün mü?
- [x] [Tam ModelNet40-C, tohum 0](submit_controls_20261217.md#tam-modelnet40-c-sonuçları). D ve F, Point-MAE dahil üç modelde CF30 ve CF10 ile aynı bloklarda ölçüldü. D, CF30’u iki modelde ve CF10’u üçünde geçti. D − F aralıkları sıfırı içerdi.
- [ ] Tohum 1 ve 2’de Point-MAE kazancı, Point2Vec kaybı ve D − F farkının küçüklüğü aynı B96’da tekrarlanıyor mu? Sonuçları modele göre ortalama ve standart sapmayla ver.
- [ ] Background’da üç modelde görülen 9,81–14,71 puanlık CF30 açığının ne kadarı doğruyu korumadan ve ne kadarı hata düzeltmeden geliyor?
- [x] [Dönüş kararını ayırınca açık nerede?](submit_controls_20261217.md#dönüş-uygulanan-ve-uygulanmayan-örnekler) Rotation’da üç modelde de net kayıp dönüş yapılmayan grupta. Background’da 2.468 girdiden 15’ine dönüş uygulandı. Açı sınırı ile yüzey reddini ayırmak için yeni ölçüm gerekli.

## 2026-12-17 — [Ayrık nesnelerde doğrulama](publication_confirm_20261217.md)

- [x] Point2Vec ve DGCNN'de D−A artışı Rotation'a özgü. D−B diğer 14 türde +2,27 ve +1,64 puan. D−F farkı +0,03 ve 0,00.
- [x] Çift yönlü açı ve dengeli süre deneyi tamamlandı. Eksen seçimi z ±60° kaybını azalttı. İki modelde de sıfırlayamadı. 5–30° değişmedi.
- [x] Scan Point-MAE LION−XYZ farkı t0 +4,69, geç PM +4,78 puan. Tek tohumlu arşiv kontrolü nedenselliği ayırmıyor.
- [ ] Tam panelde Point-MAE CF30 ile çoklu tohum, iki ek mimaride D / F ve aynı maliyet kontrolü. Eksen seçimi tek geçişte denenmeli. Scan'de eşleşen FPS ve temiz test bekliyor.

## 2026-12-17 — [Point2Vec pilotlarından sonra](publication_pilots_20261217.md)

- [x] Kabul aralığı ve gerçek hareket sınırını ayır. Çapraz 45° ve z 60° için genişletmenin etkileri ters. Simetriye duyarlı uzaklık ve SO(3) açısı birlikte sayıldı.
- [x] Yüzey onayını kaldırmak diğer 14'te net 85 kayba yol açtı. Gözlemden teklif aynı 15 tür toplamını verdi.
- [x] ScanObjectNN-C’de XYZ önseli × yöntem etkileşimini aynı girdiler üzerinde sınadık. Fark −0,94 [−5,56, +3,65] puan.
- [x] Ayrık örneklerde Point2Vec ve DGCNN için D, F, veto, 60° kabul / 30° hareket, çift işaret ve sıra dengeli maliyet kıyası.
- [ ] Aynı mimari ve eşli nesnelerle XYZ ve LION aktarımını, temiz zararı ve girdi korumayı ölç. Önceki LION ve ScanNet tablolarını ayrı raporla.

## 2026-12-15 — yöntem makalesinde hangi iddia destekleniyor?

- [x] [Eşli yeniden sayım ve literatür değerlendirmesi](publication_readiness_20261215.md) önceki SCD + PM, plain CF ve aynı yörüngenin gerçek t0 kararlarını ayırdı.
- [ ] Aynı PCA önerisi altında yüzey kontrolü kaldırıldığında veya normaller t50’den çıkarıldığında, Rotation dışındaki kayıplar artıyor mu? Kabul edilen R’yi yalnız çıktıya uygulamak yeterli mi?
- [ ] Önceden sabitlenmiş, eşit maliyetli çoklu tohum karşılaştırmasında ve bağımsız nesnelerde sonuç korunuyor mu? Point2Vec Rotation’da yayımlanan CF ile yerel CF farkı hangi koşullara duyarlı?

## 2026-12-04 — ScanObjectNN-C okuyucusu veya çıktı işlemi farkı açıklıyor mu?

- [x] CloudFixer'ın ayrı Scan test sınıfı ve BFTT3D'nin test sınıfı aynı 8.715 bozuk ve 581 temiz girdinin XYZ baytları ile etiketlerini koruyor. adapt.py içindeki veri kümesi seçimi ve başlık çağrıları izlendi.
- [x] Sabit gözlem/düzeltme olasılık ortalaması tam arşivde iki yönteme de uygulandı. Beş başlıkta t50 %46,65 ve CF %50,27 verdi. [Okuyucular ve eşli kontroller](scan_axis_20261204.md)
- [ ] Aynı anda ModelNet40-C ve ScanObjectNN-C'de CloudFixer'a yakın veya daha yüksek doğruluğu, ayrı geliştirme verisinde kilitlenen tek yöntemle ve birden çok üretim seed'iyle göster.

## 2026-12-02 — Scan doğruluk açığı ve koordinat ölçeği

- [x] İki kaynak referansı, makro recall ve iki fiziksel çerçeve DGCNN kontrollerinde ayrıldı. 43.575 kararda referans farkı +0,61 puan, CF−t50 +7,24 puan. [Yeniden sayım ve ölçek müdahalesi](scan_cloudfixer_accuracy_protocols_20261202.md)
- [x] Aynı 8.715 geometri beş başlıkta her iki çıktı çerçevesinde A100 üzerinde okundu. Merkez ve yarıçapın geri verilmesi 7,24 puanlık açığın 0,43 puanını kapattı. [Tam eşli sonuç](scan_native_frame_replay_20261202.md)

## 2026-12-02 — Eski LION ile yeni yüzey onaylı LION ScanObjectNN-C’de nasıl karşılaştırılıyor?

- [x] Bağımsız A100'de eşli tam test başlatıldı, ilk 64 özgün ID'nin iki kolu Mac'e indirildi ve kontrol edildi.
- [x] 8.715 eşli tahmin arşivden doğrulandı. Aynı Point-MAE ile eski LION PM %37,61, yüzey onaylı LION PM %36,41. [Tam test ve bozulma başına rapor](lion_scan_surface_pm_20261202.md)

## 2026-12-02 — Eğitim alanı, sınıflandırıcı ve LION'un alanlar arası kazancı

- [x] LION N8'in ham kaynağa katkısı, aynı üç mimari üzerinde her iki tam testte karşılaştırıldı.
- [x] Dört resmî XYZ ağırlığı aynı ağ, çizelge ve çekimle temiz nesnelerde ve DGCNN'in sabit bozulma panelinde sınandı.
- [x] 581 nesnelik temiz DGCNN testinde kaynak H5'in kendi arka plan maskesi ve aynı sayıda rastgele nokta kontrolü ölçüldü.
- [ ] İlk temiz kestirim, gürültüsüz LION kodlama/geri açma ve sonraki ters adımların doğru/yanlış tahmin geçişlerini nesne düzeyinde ayır. Tam XYZ arşivinde t20 → terminal net +218 doğru. [Yörünge kaydı](scan_cause_20261202.md#doğru-kararlar-yörüngenin-hangi-kısmında-kayboluyor)
- [ ] Beş başlığın tam Scan açığının ne kadarının gözlenen noktalardan uzaklaşmaya, eklenen gürültüye veya eğitim alanına bağlı olduğunu ayrık nesneler ve birden çok çekimle belirle. [Bulgular ve sınırları](scan_cause_20261202.md)

## 2026-12-02 — ScanObjectNN-C doğruluk açığının hangi kısmı t50 dönüşünden gelebilir?

- [x] Tüm 8.715 geometride poz, etiket ve beş modelin kararları eşlendi. Net kaybın %93,69'u dönüş uygulanmayan girdilerde. PCA'yı kapatmak tek başına ortalama CloudFixer skoruna ulaşamaz.
- [x] Sınıf eşlemeli temiz gürültü deneyi ve sabit DGCNN pilotunda PCA, çerçeve ölçeği ve eklenen gürültü ayrı kontrol edildi.
- [ ] Test dışında seçilen nesnelerde, iki alanda ortak ayar ve birden çok çekimle gözlenen noktayı korumanın ve başlangıç gürültüsünün katkılarını ayır. [Bulgular ve yanlışlama koşulu](scan_gap_20261202.md)

## 2026-12-01 — t50 baseline’ı doğal ScanNet alan kaymasına taşınıyor mu?

- [x] CloudFixer Tablo 5’te ScanNet’in hedef olduğu iki PointDA-10 yönü ve kaynak ağırlık eşleri belirlendi.
- [x] Resmî ScanNet 1.769 test ID’si, iki kaynak DGCNN/prior hash’leri, sınıf sırası ve hazırlanan XYZ/maske/ind manifesti doğrulandı.
- [x] ModelNet → ScanNet ve ShapeNet → ScanNet source-only, CUDA smoke, tam t50/PM ve Drive geri sayımı. Yerel DGCNN %52,97/%44,88, PM %7,46/%6,11, t0 %7,97/%6,78. [Tam test sonucu](pointda10_scannet_t50_20261201.md#tam-test-sonucu)

- [x] Merkez ve birim standart sapma düzeltmesiyle 1.769 eşli nesnede ModelNet → ScanNet t50/CF %50,14/%52,23, ShapeNet → ScanNet %44,43/%42,85. [İki kaynaklı eşli karşılaştırma](pointda_plain_cf_20261202.md)

## 2026-11-30 — Hangi hızlı aday Point2Vec tam testinde t50 baseline’ını geçiyor?

- [x] T50 + eşit geç üçlü PM referansı arşivdeki 37.020 karardan tekrar üretildi (28.261 doğru).
- [x] Tam eşli panelde N6/t53 −0,42 puan ve yaklaşık %15 kısa çıkarım süresi verdi. Ağırlıklı PM ile N8/t40 +0,06, N8/t60 +0,11 puan. Önceki 160 pilot nesnesi çıkarıldığında üç farkın yönü korundu. Eşit geç PM ile N8/t60 +0,19 puan (%95 GA −0,01 ile +0,40). [Deney kaydı](point2vec_full_candidates_20261130.md#tam-test-sonucu)

## 2026-11-30 — XYZ/SCD/PCA/PM taramasındaki gelişme bağımsız nesnelere taşındı mı?

- [x] 54 geometri × 204 PM kuralı yeniden sayıldı. Kilitli N6/K100/t50 adayı ayrı 96 nesne, 15 bozulma ve iki seed'de N8/K80/t50'ye karşı −0,38 puan verdi. Mevcut baseline korundu. [Aday seçimi ve doğrulama](surface_grid_pilot_20261129.md#ayrık-doğrulama-ve-baseline-kararı)
- [ ] Aynı iki geometrinin Background ve Rotation farklarının ScanObjectNN-C'ye ve dört-model hedefi dışındaki Point2Vec'e taşınabilirliği ölçülmedi.

## 2026-11-28 — Yüzey onaylı t50 PCA dört modele taşınıyor mu?

- [x] 29 Kasım’da kullanıcı yüzey onaylı t50 PCA + geç PM’yi yeni tez baseline’ı olarak seçti. [Karar, yöntem ve çalıştırma](current_baseline.md)
- [ ] Tam ModelNet40-C karşılaştırmasında ek bağımsız seed’ler ve ScanObjectNN-C’de aynı yüzey politikasının tam taraması açık. Rotation kazancı ve Background kaybı bu koşullarda yeniden ölçülebilir.
- [x] DGCNN, CurveNet ve PointNeXt için 15 tam CF ve SCD referans hücresi model başına doğrulandı. Point-MAE için tam Background ve 128 özgün ID’lik eşli panel elde edildi.
- [x] Dört donmuş modelde aynı geometrinin üç okuması GPU’da denetlendi. Üç stres koşulunda B1 seçildi. İlk Drive blokları ayrı CPU sayımını geçti.
- [x] 60 hücrenin her birinde 2.468 özgün ID doğrulandı. Rotation, diğer 14, ortak ve model başına süreler raporlandı. Ham ZIP ve teslim paketi Drive’dan geri okundu. [Tam deney ve tablolar](cloudfixer_surface_four_models_20261128.md#tam-test-sonucu).
- [ ] Yerel tarihsel Point-MAE all-15 plain CF referansı eksik. 128 ID’lik eşli panel, tam Background ve Cutout’un kapanmış 960 ID’si kendi paydalarıyla değerlendirildi. [Tam deney ve tablolar](cloudfixer_surface_four_models_20261128.md#tam-test-sonucu).

[Deney ve doğrulama kaydı](cloudfixer_surface_four_models_20261128.md)

## 2026-11-23 — CF-XYZ N8 PM / aynı N8 terminal, üç alternatif source model

- [x] DGCNN/CurveNet/PointNeXt donmuş checkpoint/prior/data sınıf-ID kimlikleri eşleştirildi.
- [x] Canonical10, gerçek native GPU, smoke, bağımsız process recovery ve sayısal golden geçti.
- [x] Kaynak ölçümüyle B96 seçildi; B128 Upsampling OOM korundu; tamtestte tek batch kullanıldı.
- [x] 2468×15/s5/seed0,390blok,15ham ZIP; actual workerexit0 ve iki bağımsız ham sayım geçti.
- [x] PM–terminal ve PM/terminal–CF object-ID paired sayıları; 45corruption/model accuracy ve ayrıntılı bulgular kaydedildi.
- [x] Son406.9MB raw/source bundle Drive→freshhost SHA/CRC/141safeüyekontrolü geçti.
- [x] Code/knowledge primary7b438d9 publication, packetDrivefreshproof, officialcloudflush ve yalnızownedr25stop; poststop0CUh/0assignment.
- [x] [15 corruption’ın ayrıntılı doğru/yanlış eşleşmeleri](cloudfixer_baseline_corruption_diagnostics_20261123.md): 45 hücre, 135 çift karşılaştırma, source-only zararları ve eşit accuracy içindeki örnek değişimleri doğrulandı.
- [ ] Bağımsız seed tekrarı ve üç head'de PM etkisinin belirsizlik aralıkları ölçülmedi; yeni GPU görevi olarak başlatılmadı.
- [ ] Gelecek pose/background müdahalesini ayrı geliştirme nesnelerinde kilitle; source-only zararını ve diğer13 sonucu korumayı ölç.

[Tam sonuçlar](cloudfixer_baseline_multibackbone_results_20261123.md) · [Yürütme](cloudfixer_baseline_multibackbone_20261123.md).
Önceki tarihli açık kurulum/test kayıtları bu tam kampanyanın güncel durumu değildir.

## 2026-11-21 — CloudFixer XYZ rotation validation

- [x] Compare single t80, fixed-target three t80 fits and progressive t80/t50/t20.
- [x] Compare shared t20 selection output and feedback versus equal-query controls.
- [x] Verify synthetic inverse errors, clean/corruption harms, clustered intervals and synchronized GPU cost.
- [x] Apply extension gates. No arm was eligible for the full benchmark.
- [x] Complete independent pilot of spectral proxies for rigid fits. All schedules missed the Background screen.

[Gradient-free result](cloudfixer_rotation_pilot_20261121.md) · [Spectral registration](cloudfixer_spectral_rotation_pilot_20261121.md).

## 2026-11-12 — CloudFixer denoiser transfer remains untested

[Paper/Code/Inference/Open] [Training/model audit](cloudfixer_denoiser_transfer_audit_20261112.md).

- [x] Identify XYZ-only Point-E-derived Transformer and author source-training recipe/checkpoint link.
- [x] Separate physical XYZ from LION latent/style and source-domain training from architecture claims.
- [ ] Verify released checkpoint bytes, raw/EMA identity, training/selection provenance and applicable dataset before reuse.
- [ ] Establish physical-space proximal+PM effectiveness with matched frozen-head/normalization and compute controls; no run authorized or launched by this review.

ModelNet40 and PointDA ScanNet recipes do not establish a ScanObjectNN-trained
prior. Published clean-test checkpoint selection is preserved as a split caveat.
Current LION baseline and existing peer experiments remain unchanged.

## 2026-11-10 — terminal/logit WAIT_USER on connection loss

[Run/Failure/Open] [Exact incident](terminal_logit_pilot_study_20261108.md#2026-11-10--connection-loss-after-user-drive-authorization):
user Drive consent reported, CLI prelude connection lost before verification
file submission. Same endpoint still assigned; kernel unknown. No cell3–10 or
scientific phase ran. Local raw archive/receipt verified, Drive backup pending.
No further remote cell/retry/replacement/restart until a new explicit user command.

## 2026-11-10 — bounded terminal/logit pilot active

[Code/CPU/Run/Open] [Study](terminal_logit_pilot_study_20261108.md) is current.

- [x] Implement true terminal cheapN5/N8, locked five-arm runner and same-logit LM/PM reducer; CPU/independent review.
- [x] Freeze32pilot+4smoke disjoint IDs and source identity before accuracy.
- [x] Allocate owned A10080High-RAM, canonicalcell1/reconnect/cell2Python3.8 verification.
- [ ] User Drive consent; canonicalcell3–10/current source/native/assets; GPU smoke and fresh-repeat pilot.
- [ ] Actual all15/macro14/per-corruption paired accuracy, latency/memory and verified raw archives; native repeat floor and uncertainty.

No default change, full-data expansion, auto retry/replacement or teardown authorized.

## 2026-11-08 — promoted proximal baseline and registered next comparisons

[User decision/Code/Open] [Current executable baseline](current_baseline.md)
is proximal/cheapN8+PM for all15. This supersedes the earlier no-promotion
status, not its historical source/results. CPU integration does not certify
the new host's GPU speed or near-tie PM parity.

- [x] Promote fixed tau=.1/N8/PM2/4/6/terminal and preserve explicit historical profile.
- [ ] Fresh technical GPU validation and matched timing of the integrated artifact host; no runtime started here.
- [ ] [PM-off terminal acceleration](plans/proximal_terminal_without_pm_20261108.md): matched classic/cheapN5 andN8, single terminal decode/head, no PM; N5cheap/readout-free path needs future implementation.
- [ ] [Logit Mean versus Probability Mean](plans/logit_mean_readout_20261108.md): on identical saved candidate logits compare softmax(mean logits) with mean(softmax logits), all15/corruption-level paired accuracy and scale diagnostics. First audit/reuse common-N8 cheap archives; no new inference just to change reduction.

[Paper/Open] Li et al. arXivv3 appendixB.4/D explicitly averages timestep-probe
logits. Our plan reuses a single frozen head on decoded point clouds; LM
superiority and novelty are not established. Both future comparisons are
**PLANNED / NOT_RUN**; the25October question below is refined, not duplicated
as a completed result. Failed lowband evidence and all archived histories remain.

## 2026-11-08 — LION integration originality separated from effectiveness

[Paper/Code/Inference/Open] [Primary-paper and executed-code audit](lion_integration_originality_audit_20261108.md).

- [x] Explain LION/3DD inherited architecture, latent SCD and actual local/style gradients.
- [x] Separate retrospective PM precedents from documented historical inspirations.
- [x] Trace trimmed bidirectional latent quadratic, fixed-epsilon DDIM transport and real executed source; distinguish Spin pixel-space optimization and CloudFixer transformation variables.
- [x] Map GSD/PxP, sparse, KL/H, density, correspondence and causal-feature variants without relabeling null/negative outcomes successful baseline components.
- [x] Keep two-dataset/four-head PM transfer separate from the accepted one-head full macro14 speed record; B128 amortized time is not B1 latency.
- [ ] Establish nonzero cheap correction benefit against a same-style unguided control before attributing the speed result specifically to the proximal mechanism; no new run authorized here.
- [ ] Locate source/protocol-bound eight-endpoint cheap-speed evidence if the user-reported broader result is to enter the run-backed record.
- [ ] Extend the closest-prior comparison before any first-use or strong algorithmic novelty claim; generic PM/proximal/PCGrad primitives are established.

## 2026-11-07 — conversation-wide completion and unrun stages clarified

[Run/CPU/Inference/Open] [Chronological inventory](gsd_session_test_inventory_20261107.md) is the current cross-phase accounting; dated checklists below retain their original scope/history.

- [x] Record all twelve stages from mathematical/native/H8 checks through P0/P1/P2, the actual32-ID/all15/seed0 PM pilot, zero-weight repeats, H5, shared-state H1/H2/H3/H6/H7, H4 and exact-RNG prior localization.
- [x] Distinguish complete mandatory diagnostics, failed numerical controls, repaired initial analyzers and conditional NOT_ADVANCED/NOT_RUN experiments. PM313/315/313/312of480 is the real trajectory accuracy pilot; shared4/6 results are one-next-prediction diagnostics. H5 AUROC.2713 ranks geometric benefit, not classification accuracy.
- [x] Separate hardM100/M200 PM-only halfmix bounded tests completed later on Nov7:33accepted runs, frozen alpha, five-arm16-ID/all15pilot and fresh timing. [Result](gsd_lowband_halfmix_results_20261107.md): attribution failed, native instability remains; no default promotion.
- [ ] Alternative-anchor A/B, actual graph-refresh/sham, new guidance correspondence, feature/style-specific decoder perturbations and deterministic voxelization repair remain untested. Module localization is not a unique-kernel diagnosis or repair.
- [ ] Applied H5/object-disjoint ranking, wide H6/H7 accuracy, eigenfree full-pipeline and new full/multi-seed confirmation did not advance. V5's three applied/timing arms were not launched after its fixed forward-gate rejection; no retrospective rescue.

[Decision] No new GPU, raw reacceptance, coefficient tuning or default change. Preserve [publication priorities](publication_readiness_20261107.md) and [verified own-runtime closure](evidence/gsd_comprehensive_20261106/closure.json).

## 2026-11-06 — GSD diagnostic gates resolved for this campaign

[Run/CPU/Decision] [Comprehensive results](gsd_comprehensive_results_20261106.md) supersede the earlier remaining-test/setup-pending status. H0: exact-input/full-RNG prior repeat reproduces drift; first covered differing module is voxelization (features differ, coordinates equal); unique kernel/binary-source cause and deterministic repair remain open. H1 does not establish universal causal suppression. H2 operator drift/H3 decoder mixing measured; beneficial refresh untested and not advanced. H4 all four native-equivalence gates fail; no full-pipeline candidate. H5 ranking fails frozen advancement (AUROC.2713, CIbelow.5) plus native repeat failure; no score inversion/application. H6/H7 no consistent fixed-fraction benefit or accuracy increase on three eligible B2 states; conditional applied stages NOT_ADVANCED. Reuse accepted H8/null all15 and spectral-z/reencoding records. This closes mandatory bounded diagnostics, not universal method questions or peer halfmix. Baseline remains C+PM; no new benchmark/heldout claim. Raw/derived scientific evidence and807CPUtests are linked in the report; ownr4 was closed22:04UTC after verified final backup/publication under user authorization; server absence and monitor stop are recorded.

## 2026-11-04 — same-observer repeat gate completed

[Run/Inference/Open] [Results](gsd_zero_repeat_20261104.md).
- [x] Same-observer fresh-process repeats on failingBackground and passingGaussian: Backgroundbotharms0/3within-gates, Gaussianboth3/3.
- [ ] Capture earliest prior/SCD divergence and fixed-input native VJPs; observer switching is not necessary, but exact kernel remains unassigned.
- [ ] Anchor/correspondence accuracy tests remain gated; selected repeat PM predictions did not change.

## 2026-11-04 — applied decoded physical accuracy: complete pilot, failed numerical attribution

[Run/Inference/Open] [Results and next gates](decoded_physical_accuracy_20261104.md).

- [x] Preserve narrower controlledP0 repeat success and96/96same-state H8 direction witnesses; keep mixed-origin anchor oracle limitations.
- [x] Freeze coefficient802.5000841164167 and32newIDs/all15/seed0 before accuracy; prebuild all240pairedstates; fourarms/16mainruns complete.
- [x] Recount PM313/315/313/312 of480(control/live0/full/H8), pairedobjectCI and allcosts;20rawbundles/local/Drive accepted.
- [x] Preserve negative/null result and failedzero gate45/240B2cases; all240physicalFtriplesequal; no default promotion or timing cherry-pick.
- [ ] Diagnose same-observer zero repeats on fixed failingBackground/LiDAR cases, tracing earliest prior/SCD/discrete-index divergence; controlledcuDNN is insufficient acrossthiscohort.
- [ ] After numerical control, isolate corrupted-X versus frozenencode/decode anchor and vertex correspondence, withlabel-free scale calibration.
- [ ] Only after a useful objective is established, compare exactheat/sparse approximation and fresh totaldeployment costs; multi-seed confirmation remains unexecuted.

H8's11.66%lowerrecordedreconstructionthanfull does notbeatoperationalcontrol;
graph+reconstructionis9.30%higher. Confidence intervals include0 anddo notcover
unquantifiednativeinstability. Preserve historicalchecksbelow asdatedscope,
notcurrentglobalstabilitycertification. No furtherGPUphasewaslaunched.

## 2026-11-03 — H7/H8 native physical decoded guidance: bounded pilot complete

[Run/Code/Inference/Open] [Final results and evidence](decoded_physical_spectral_results_20261103.md).

- [x] Shared physical-X graph objective/slot-correspondence limits and residual-freeze derivative derived.
- [x] Default-off single-PM-forward observer and joint SCD/physical backward; CPU486tests/1skip.
- [x] Own A100/canonical10 setup, Drive and strict CPU/source/model/data/native proofs accepted.
- [x] Native decoder FD and all6H8post-denoiser update gates accepted on two Gaussian IDs.
- [x] Freeze rho.1 coefficient before accuracy, run full/surrogate/lightweight controls; singleB2times and all2/2 do not establish gains.
- [x] Independent raw/source/state/physical-cache/five-native-payload acceptance and recovery archive.
- [x] Reject and revert extra graph-free decoder-input optimization after predeclared RMS gate failure; preserve negative bundle.
- [ ] Establish a backend/numerical repeat protocol before attributing small cross-run changes to guidance.
- [ ] Test H8 directions and target bias on separate objects/corruptions; measure true total cost including graph construction.
- [ ] Only after those gates, freeze a candidate and plan disjoint multi-seed accuracy confirmation with approval if its whole GPU phase exceeds60min.

Baseline/default unchanged. Science38.31min within55min cap; runtime/monitor
remain open without teardown permission. No further research GPU phase launched.

## 2026-11-03 — GSD objective bias, fixed graph, decoder and eigenfree loss

[Paper/Code/Run/Inference/Open] [Mathematical diagnosis and six falsifiable hypotheses](gsd_guidance_math_efficiency_20261103.md).

- [x] Reconcile current integration, accepted N8 baseline and latest spectral-z null/cost result.
- [x] Check GFT/inverse, dynamic frozen-metric derivative and encoder/decoder domain distinction against11primary references.
- [x] Repair duplicate diagnostic loss/GFT/Chamfer calculation and invariant metric cutoff; verify pinned toy state/RNG parity and full CPU suite.
- [x] Assert sparse square-root heat loss/gradient approximation, posterior-risk and decoder counterexamples on synthetic CPU data.
- [ ] H1: measure whether actual spectral updates resist useful clean-reference/margin movement, with valid paired sampling/correspondence.
- [ ] H2: quantify old/current graph operator mismatch before proposing a single refresh; avoid independent-basis coefficient matching.
- [ ] H3: measure actual LION decoder mode leakage/physical metric distortion; toy witness is not causal evidence.
- [ ] H4: compare exact heat and same-graph polynomial heat end-to-end on GPU/B1+B32; hard-M legacy is a separate objective.
- [ ] H5/H6 conditional: establish clean-free reliability or a driving objective for low-band motion before a new accuracy search.

No GPU phase launched or scheduled by this report. Do not repeat existing accepted
accuracy runs or infer an accuracy gain from lower computational complexity.

## 2026-11-01 — Registered SCD-h / smooth spectral-z native acceptance; authorized scientific continuation

- [x] Read the full handoff/plan; isolate from current integration and preserve peer/user work.
- [x] Add opt-in route/label-free calibration, deterministic finite grid and CPU witnesses.
- [x] Register64development/disjoint128confirmation excluding812 prior subset IDs; retain full-benchmark exposure limit.
- [x] Finish canonical own-A100 native/data/checkpoint setup and sealed CPU deployment.
- [x] Independent branch review/fixes, sealed source/assets/IDs; explicit whole-phase4h-cap GPU approval received13:19UTC.
- [x] Preserve failed native ordering/FD evidence; paired sorting and live-forward/gradient-direction fixes; three accepted controls reused under exact inactive-audit source proof.
- [x] Full repaired Gaussian/Background native physical/FD acceptance (8/8); retain native repeat PM disagreements1/32 and5/32.
- [x] User explicitly authorizes continuation without further duration questions; tested immutable amendment retains original start and completed slots (controller e19d7a4, frozen worker1f631d4).
- [x] Technical phase and frozen b_M; all30A/B conditions complete (29accepted,1numerically unavailable); winnerM400/rho1/h.03 frozen.
- [x] Newr2canonical setup/source/model/data recovery after r1loss; explicit two-binary native transport preserves original calibration and common new-build C controls. Accepted A/B and failed128-ID/900s attempt retained.
- [x] Freeze local SCD step at.03 per user; spectral step stays independent, no more alpha tuning.
- [x] Fixed128-ID/seeds0–1–2 confirmation complete:9accepted conditions, spectral−C −.01736pp/CI[−.39931,+.36458], no reliable gain.
- [x] Matched fresh costs complete:3.338×Gaussian/2.810×BG. Two native synthetic GFT/kNN cases and all51raw conditions/232physical caches pass local NumPy1.
- [x] Final result and reproducible derived-analysis archive recorded; no default/full-benchmark expansion.
- [x] Necessary code/results pushed as e11626b; ownr2 closed22:42UTC after push, server assignment absent; local monitor/collector stopped.

[Execution, technical-zero ruling, stage pairing and setup state](scdh_spectralz_execution_20261101.md).

## 2026-11-01 — Graph spectral transfer and correct contribution boundary

[User report/Paper/Code/Run/Inference/Open] [Retrospective audit](graph_spectral_retrospective_audit_20261101.md)
uses current integration and preserves the positive old Point-MAE pilot.

- [x] Separate matched CS−C terminal/PM cohorts and fixed/calibrated readouts;
  dataset-only success/failure does not fit mixed within-dataset head signs.
- [x] Inspect venue equations/figures and verify GFT/layout/loss gradient;
 29existingCPU tests plus new asserted coefficient/operator witnesses pass.
- [x] Extend real-cache graph replay to15corruptions of one object/dataset,
  plus four scale counterfactuals; record hashes, CPU-native limitation and
  known isolate defect without claiming its accuracy causality.
- [ ] Determine whether spectral directions resist useful clean-reference
  changes or classifier margins on actual matched states; no causal test yet.
- [x] Bounded native kNN Euclidean/top-k/self-edge and duplicate-distance-valid selection, realized Laplacian/GFT and coordinate-gradient checked on4synthetic graphs; [executed witness and limits](scdh_spectralz_results_20261101.md). Exhaustive tie ordering/full LION Jacobian remain uncertified.
- [ ] If reopening spectral contribution on promoted N8 baseline, compare
  matched same-host/readout on/off; old10/30 contrasts cannot answer it.

No new run/default change; choosing cheaper C for the tested legacy variant
is distinct from rejecting graph spectral methods in general.

## 2026-10-31 — Operational baseline promotion

[User report/Decision/Code] The user selects
[Chamfer + PM N8/.003/.03/.95](current_baseline.md) after the accepted
140-object/three-seed transfer. This updates earlier no-default-change notes.

- [x] Adopt the exact8/35/B32/original-style/raw-LION policy through a named
  entrypoint; report PM accuracy and retain terminal diagnostics.
- [x] Preserve original reproduction, historical CSVs, calibration records,
  GSD findings and the source/data identities of accepted GPU evidence.
- [ ] Establish full-data and externally unseen performance, per-model/global
  optimality and an unknown-corruption horizon policy if future work requires
  those claims. Promotion alone does not answer them or launch those tests.

## 2026-10-25 — further GSD loss and parameter sensitivity requested

[User report/Open] Reopen the accepted bounded study for additional parameter/
loss evidence and original3DD comparison; no definitive universal ranking.

- [x] Register L2/Huber/true-power formulas and equal six-config budgets per
  C/C+S/S family, including accepted baselines; no outcome-directed retry sweep.
- [x] Reserve new140 object IDs/dataset excluding BOTH earlier70-ID sets;
  54coreCPU/2calibration/5controller tests and184config previews pass.
- [x] Seal consumer8169271 with v2source/native/protocol identities; actual
  same-VM16strictload CPU/no-forward/no-CUDA proof and Drive roundtrip pass.
- [ ] Obtain one approval for the whole approximately4.19h campaign,
  upper scenario5.37h, hard5.5h; no new research GPU executed yet.
- [ ] Validate actual label-free GPU calibration/parity, smoke then bounded
  development; freeze before new140-ID three-seed confirmation.
- [ ] Report loss/method/parameter failures, all15/macro14/percase/perseed,
  measured cost and uncertainty. Full GSDTTA and universal proof remain outside
  what this finite protocol can establish.

[Scope, batch source and exact plan identity](guidance_component_sensitivity_study_20261025.md).

# Open Questions and Research Backlog

## 2026-10-30 — Scan DGCNN source gap: checkpoint and input contract

[User report/Code/Run/Open] [Focused audit](scan_dgcnn_checkpoint_audit_20261030.md)
prioritizes model provenance while preserving accepted581-object main_split/s5.

- [x] Redownload the public SVWA ScanDGCNN release: exact evaluated SHA matches;
 15-class head/70state entries strict-load; no missing/unexpected/nonfinite state.
- [x] Explain zero stored validation metrics from the disabled upstream
 validation branch; do not mistake them for measured zero accuracy.
- [x] Bound last-batch omission: first576archive mean33.0093%; any5omissions
 alter this fixed-prediction macro by at most0.8606pp, insufficient for5.1174pp.
- [x] Recover published OBJ_ONLY/main_split_nobg training path and required
 initializer; retrieve two alternative15-class PyG checkpoints without using
 corrupted accuracy to select them. Different implementation, not a drop-in fix.
- [ ] Establish file-linked training log/initializer, split and preprocessing;
 verify exact Scan source point count. Author's512point issue is ModelNet TTA.
- [ ] Scope a matched-author-evaluator diagnostic, then inspect the complete
 OpenPoints DGCNN checkpoint/config before considering a new source condition.
 Exact SVWA37.9/GSDTTA55.72 reproduction remains unresolved; preserve old rows.

## 2026-10-25 — parallel guidance component study selected

[User report/Open] Assign a second isolated agent to test whether selective
Chamfer, spectral guidance, both or neither gives the best supported
accuracy/cost tradeoff across datasets and frozen heads. Small predeclared
method/eta/gamma/p development is in scope after fixed matched controls.

- [x] Prepare [separate branch/worktree/runtime ownership](parallel_colab_agent_contract_20261025.md)
  and [two updated prompts](parallel_agent_prompts_20261025.md). Planning only;
  no task worktrees, runtimes or background monitors have been created here.
- [x] Agent B: inventory/reuse prior Point-MAE component experiments and peer
  combined results only with compatible provenance; keep Agent A's locked
  ModelNet completion separate and untouched.
- [x] Implement opt-in component switches, strict40/15-class observation and
  fixed-ID/paired-state controls;43CPU tests and the accepted32-bundle GPU smoke pass.
- [x] Run the fixed same-GSD-host C+S/C/S/U development matrix with terminal/minimum
  entropy/probability mean, paired preparation/noise where verified, both
  datasets and DGCNN/CurveNet/PointNeXt/Point-MAE. Start with a budgeted
  development screen;32 raw ZIPs/96 policy rows accepted. Full benchmark remains unrun.
- [x] Verify opt-in inactive graph/Chamfer/backward skips and measure actual
  shared reconstruction/job time and peak memory. Fresh-encode smoke is distinct
  from development cache replay; standalone deployment latency remains unmeasured.
- [x] Register development/held-out IDs and equal zero tuning opportunities;
  freeze C probability mean before three-seed C/C+S reserved-ID confirmation.
  Use balanced case macros, report negative cases and seed uncertainty.
- [x] Complete the frozen confirmation and report each seed;48raw ZIPs/90cache NPZs accepted. No full benchmark,
  broad stability or calibrated-spectral claim from the accepted seed0 screen.
- [ ] Determine whether spectral guidance has incremental value conditional
  on Chamfer, whether spectral alone is useful, and whether a component can be
  removed for a measured accuracy/cost advantage. No necessity/optimality claim yet.
  Fixed coefficients now support lower-cost C probability mean with no established
  accuracy gap; calibrated spectral/global necessity remain open. See the
  [accepted frozen confirmation](guidance_component_confirmation_results_20261025.md).

[Code/Run/Open] Agent B activated2026-10-25 on `gsd-guidance-components` from `4c5be0e`. Twelve historical original-host component ZIPs pass fresh SHA/CRC checks; they are reference evidence, not matched current controls.70 development and70 object-disjoint heldout IDs/dataset are sealed. Own A100 runtime is in setup; no research inference launched. See task-local `result/preparation/guidance_component_study_20261025/` records.

[Detailed Agent B batches, parameter semantics and gates](guidance_component_study_handoff_20261025.md).
No GPU phase is activated by preparing these instructions. The prior same-flow
spectral-off question is now assigned to B, but remains unexecuted.

## 2026-10-25 — ModelNet three-head trajectory scope completed

[Run/Code] Agent A completed all9 same-run policy rows on all15/severity5/
seed0/2468 IDs. Shared integration on2026-10-30 freshly reproduces9 macro/
135 corruption rows and retains all negative/zero deltas. The planning-only
barriers at this location are superseded by the
[accepted study](modelnet_multibackbone_trajectory_handoff_20261025.md).

- [x] Implement/verify40-class ModelNet observation and output geometry without
  changing the fixed policy or accepted Scan/default terminal behavior.
- [x] Record whole-phase approval, stopped duration gate and subsequent explicit
  duration-limit removal; smoke+full87.885149min, no tuning/extra seed.
- [x] Obtain9 full policy rows, original-ID/label/state/source/native guards,
  physical Drive/local SHA and complete raw/report archives. No requested row
  remains; Point-MAE ModelNet and four-head Scan were not repeated.
- [x] Close only Agent A runtime/monitor with user permission after archival;
  preserve Agent B as ofOct25. Agent B's later closure is separately recorded.

One seed; probability mean improves own terminals+0.734738/+0.913020/
+0.886008pp but all3 remain below separate original3DD. Per-corruption losses,
historical source gaps and attribution limits remain. Logit averaging stays
a separate open question; complete three-head40-class candidate logits now
also exist for an offline comparison without repeating diffusion.

## 2026-10-25 — logit mean versus probability mean

[User decision/Open] Refined on2026-11-08 into the
[registered proximal N8 readout plan](plans/logit_mean_readout_20261108.md).
Status remains NOT_RUN; no test result is inferred from its prior registration.

[User report/Open] **Could averaging classifier logits across the same GSD
diffusion checkpoints yield higher accuracy than averaging class probabilities?**

- [ ] Compare `argmax(mean_j logits_j)` with the existing
  `argmax(mean_j softmax(logits_j))` on exactly the same saved candidates,
  original IDs, frozen checkpoint, temperature1 and terminal reference.
  Preserve all15/macro14 distinctions, paired corrected/harmed counts and
  per-corruption results. No new labels may fit weights or temperatures.
- [ ] First reuse the archived Point-MAE and Agent A three-head ModelNet traces
  and four-head Scan main_split trace where complete logits exist; record missing
  coverage rather than rerunning diffusion just for this comparison.
- [ ] Inspect whether differing logit magnitudes across steps dominate the
  logit mean. Any normalization or temperature variant is a distinct policy,
  not a silent change to this fixed comparison.

[Paper/Inference] The related Li et al. study averages timestep-specific
classifier logits in a different representation-learning setup:
[Understanding Representation Dynamics of Diffusion Models via Low-Dimensional Modeling](https://papers.nips.cc/paper_files/paper/2025/file/9a3b1949b6da9b8facfdc28e1b4722ed-Paper-Conference.pdf),
NeurIPS2025, appendixB.4. It motivates this question but does not establish
superiority in our frozen-head decoded-point-cloud setting.

[Code/Open] Historical logit averaging of two separate legacy/offdiag
trajectories is already recorded in `gsd_accuracy_research_plan_20261011.md`;
that result does not answer this within-trajectory checkpoint comparison.
Status: question recorded only; no new policy computation, experiment or
accuracy result in this update. Retain the current single-seed limits.
[Full paper reading list](gsd_trajectory_attribution_20261025.md#reading-list-requested-by-the-user--2026-10-25).

## 2026-10-25 — trajectory attribution and contribution boundary

- [x] Trace the local proposal: dated2026-10-11 trajectory/advisor notes
  explicitly record intermediate predictions, averaging and low-entropy
  selection as the user's idea. This does not prove first invention.
- [x] Verify primary timestep-aggregation precedents: Rosnati et al.(2023),
  section4/equation9; Wang et al.(2025), section4.1/equation4; Li et al.(2025),
  appendixB.4. Verify related minimum-entropy selection in Purge-Gate,
  section3.3.1/equations20–21. Preserve differences from the frozen-head pipeline.
- [ ] Incorporate these references into any future thesis/manuscript's method
  and related-work bibliography; do not claim generic temporal averaging or
  entropy selection as new. No manuscript bibliography was edited in this task.
- [ ] Establish whether the particular GSD-inspired decoded-point-cloud
  application has a distinct contribution through a broader prior-work review
  and the previously open controls/seed replication. No absence/priority claim.

[Primary citations, provenance and safe wording](gsd_trajectory_attribution_20261025.md).
No new GPU work or runtime allocation; existing accepted results stay unchanged.

## 2026-10-19 20:44 UTC — reconciled completion and future tests

[Run] All requested recent cases are complete:18 source/original3DD/GSD
accuracy rows for three backbones/two datasets and12 GSD-only Scan readout
rows for four heads. ModelNet DGCNN GSD retains its13+2 composition qualifier.
Earlier incomplete/running/monitor-alive statements below describe their dated
stage; they do not reopen completed cases or identify an active runtime.

- [x] Recheck server inventory: zero active sessions. Confirm no task CLI,
  monitor, evaluation worker or `caffeinate`; known former task PIDs absent.
  Preserve the pre-existing idle interactive shell with no child processes.
- [x] Recheck23 local ZIP SHA/CRC/path identities and independently recalculate
  all18 method and12 readout accuracies from90/180 per-corruption count rows.
- [x] Consolidate final positive and negative findings, policy confounds,
  same-trace limits, paper gaps, exact artifact identities and closed lifecycle.
- [ ] Run the previously proposed same-flow spectral0/SCD1 control for the new
  backbones, holding the GSD batch/horizon/scheduler/style and assets fixed.
  Existing original3DD comparisons change the whole reconstruction policy.
- [ ] Repeat a locked method/readout policy with seeds1/2 before claiming
  repeatability; retain paired input/noise evidence and native nondeterminism.
- [ ] Obtain exact GSDTTA checkpoint/protocol/corruption identities before
  claiming paper reproduction. This is an asset gap, not a missing accepted run.

[Decision] The first two unchecked experiments are future validation, not
unfinished requested jobs. A full uninterrupted ModelNet DGCNN GSD rerun is
optional provenance cleanup, not missing corruption coverage. Matched full
Point-MAE Scan source/original rows, original3DD trajectory selection and
measured online early stopping are outside this completed recent scope.
No runtime is allocated for any of these follow-ups.

[Detailed synthesis and fresh evidence](gsd_multibackbone_final_findings_20261019.md).

## 2026-10-19 - Final operational closure

- [x] Complete all three residual DGCNN jobs and the18-row six-case matrix;
  verify all raw/analysis andfinalreport actualDrive/local SHA beforecleanup.
- [x] Apply user conditional shutdown after requested tests complete: r9
  terminated; server0active sessions; all3monitors/hostawakeprocess stopped.
- [ ] Additional seeds/isolatedspectral controls and exactpapercheckpoint
  reproduction remain future studies, separate from completed requested scope.

[Final results and lifecycle](gsd_multibackbone_dgcnn_residual_20261019.md).

## 2026-10-19 - Scan four-head trajectory selection

- [x] User selected only GSD-inspired guidance, four frozen heads, Scan581
  main_split/all15/s5/seed0. Fixed3/5/8 (Background8/15/23) plus terminal;
  minimum entropy and equal class-probability mean; no label tuning/early stop.
- [x] Implement shared probe decoding, terminal-matched Scan coordinates,
  guarded Point-MAE legacy checkpoint loading and per-batch Drive trace data.
  Local52 focused CPU tests pass; actual four-head CUDA pilot and all15 now pass.
- [x] Seal fresh v8 source/asset manifest preserving v7 and verify actual r9
  four-head CPU proof. GPU pilot passes2240candidate predictions, purity,
  memory35.484GiB, physical Drive receipts andlocalSHA. Whole-phase estimate
  29.923min/upper42.505min; shared3600s job cap. Completed16:05:18UTC.
- [x] Complete four-head all15 observation:135shared batches,8715 IDs/head,
  139440candidate predictions and12 policy rows independently verified.
  Both fixed policies improve allfour terminals for seed0; mean deltas
  +1.3425/+1.4573/+1.2507/+1.5605pp (CN/PN/DGC/PMAE). RawZIPs and
  540batch/60corruption/4final Drive receipts plus local SHA all pass.
  Accepted evidence659325bytes SHAa85ca9c6…6852e97; GPUphase24.66min total.
- [x] Keep missing full DGCNN original3DD and ModelNet guidance separate from
  this Scan observation task.

See [trajectory study](gsd_scan_trajectory_selection_20261019.md).

## 2026-10-18 - Multibackbone study gates

- [x] Create `gsd-multibackbone-study` at requested2684f11; preserve concurrent
  user edits. Audit main/supplement, six published alternatives and strict CPU
  load compatibility. Exact GSDTTA checkpoint identity remains unavailable.
- [x] Verify the selected released ScanObjectNN-C uses581-example `main_split`:
  labels/order match and all1024 clean points per object exactly belong to its
  corresponding official2048-point cloud. Do not substitute no-background data.
- [x] Build/import PointNeXt native batch extension in prepared r7; archive
  actual remote source/environment and verify Drive/local SHA and CRC.
- [x] Seal/deploy the distinct local source snapshot and six-weight/data asset
  manifest; real r7 Python3.8/torch2.1.2 CPU compatibility passes for all6, with
  no CUDA initialization/forward. Revision2 corrects an inferred label shape;
  failed v1 and passed v2 bundles are preserved with verified Drive/local SHA.
- [x] Record comprehensive approval for the8-hour-capped GPU campaign: user
  “Tamam başlatabilirsin”. Added per-corruption and final per-model Drive
  persistence per user steering; numerical protocol unchanged. First parity
  stopped before forward on legacy NumPy metadata; diagnose and retry safely.
- [x] Run real Point-MAE CUDA boundary parity: all6 conditions pass exact
  logits/predictions/RNG/state checks after pinned legacy metadata loading fix.
- [x] Run six source-only GPU smokes: finite logits/classes/IDs/strict weights
  and frozen-state hashes pass; all6 ZIPs verified on Drive and locally.
- [x] Run six complete source-only all15 evaluations and six clean controls;
  independently verify137205+9147 indexed predictions, Drive/local SHA and
  frozen states. Record per-corruption gaps, source training/preprocess/data
  confounds and clean Scan DGCNN68.67%; no unique quantitative cause claimed.
  Published-alternative matched guidance is eligible; paper reproduction remains open.
- [ ] Obtain exact GSDTTA weights/protocol/corruption bytes to causally resolve
  paper gaps; severity alone is not established. Earlier Point-MAE/3DD severity1
  only matched Gaussian, not the full corruption profile. Do not conflate tables.
- [x] Park DGCNN; implement and validate PointNeXt+CurveNet frozen
  guidance on both datasets (user explicitly confirmed PointNeXt+CurveNet).
  Compare to each own source-only row; fixed prior legacy800 configuration,
  no new target-label tuning. CurveNet/ModelNet is not paper-equivalent.
  Both heads pass3-corruption/70-example CUDA smokes,840 indexed predictions;
  batch Drive receipts, native bindings, RNG/geometry and frozen states verified.
- [x] ModelNet two-head full15: CurveNet+1.1750pp and PointNeXt+0.6402pp
  versus own source;74040 predictions, frozen/RNG/geometry and Drive/local SHA
  independently verified. Both improve6/worsen9 corruptions; one-seed descriptive.
- [x] Finish Scan two-head full15: CurveNet+2.9375pp; PointNeXt-3.8784pp.
  Full91470 predictions/675 shared batches and Drive/local4 final ZIPs,1350
  batch receipts and60 corruption receipts independently verified/archived.
  Mixed backbone effects are descriptive for seed0; no universal gain claimed.
- [ ] Replicate the locked policy across seeds before repeatability claims;
  explain Scan PointNeXt harm with matched controls, without test-label tuning.
- [x] User selects original3DD-TTA for CurveNet/PointNeXt then DGCNN GSD/
  original on both datasets. Revision7 preparation/47CPU tests and actualr7
  CPU strict8models/6source links/native4/noCUDA/DDIM5-35 proof accepted.
- [x] User approves prepared extension “Devam et”; immutable activation
  receipt verified Drive/locally. CUDAsmokes launched06:16UTC.
- [x] Independently accept selected smokes:996predictions/18shared batches,
  8final/24batch/24corruption receipts verified Drive/locally.
- [x] ModelNet originalCNPN full15 accepted:67.0719/68.2928%, GSD below
  original by1.8855/1.8206pp;74040predictions and immutable matched analysis verify.
- [x] Scan originalCNPN accepted55.2381/49.6845%; GSD is0.2295/4.4750pp
  below original. Combined91470 original predictions/4triplets verified.
- [x] Finish DGCNN GSD/original bothdatasets; full8newrows/182940predictions
  and6whole-policy triplets now have full coverage (18:33UTC acceptance),
  with the qualified13+2ModelNetGSD composite. Historical interruption: r7
  vanished around08:05UTC
  after13 ModelNet GSD corruptions plus Occlusion490/2468 were observed.
  Drive shards recovered/verified13full+Occlusion910; reassess whole
  remaining GPU phase against approved4h cap; no exact RNG resume is available.
  DGCNN remains in scope; preserve its weaker source caveat. New Scan GSD
  full15 terminal36.075731% is accepted16:07UTC through the trajectory study;
  ModelNet GSD13+2 composite63.833063% accepted17:57UTC and ModelNet
  original65.586170% accepted18:25UTC; Scanoriginal36.442915% accepted
  18:33UTC. No requested missing case remains. No exact RNGresume/oldfinal
  LION proof for the old13 GSD; keep the composite qualifier.
- [x] Preserve unexpected r7-loss evidence locally:62808byte immutable ZIP,
  CRC/member hashes verified. No runtime teardown requested; sole monitorLOST.
- [x] Recover/verify physical r7 partial DGCNN evidence:13full corruptions plus
  Occlusion910,481batch receipts/32994predictions. Raw and independent validation
  immutable ZIPs pass actualDrive/local SHA, member/CRC and indexed-logit checks.
  Original r7-loss ZIP is backed up unchanged inside the raw recovery archive.
- [x] Finish fresh r8 ten-cell setup: sole deferred Cell2fastrlock, actual
  A100-80GB/Python3.8.20/Torch2.1.2+cu121/nativeGPU/data/weights pass.
  Complete3045275byte evidence SHA f1590dc9…be81f81 passes actualDrive/local.
- [x] Finish fresh r9 setup, exact pinned r7native restoration and strict
  v7CPUproof. All10cells/GPU/native/data pass; eightstrictCPUloads, sixmatched
  source and no-build proof accepted. Newv8 four-head CPU/pilot/all15 also
  accepted. No teardown; same monitor70119/63241, SDKtimeout60 and bounded
  hostsleep prevention. See dated recovery and trajectory evidence.
- [x] Revise residual DGCNN scope/time to50671events, omitting now-accepted
  Scan GSD8715events from the old59386-event proposal. Preserve the declared
  interruption/RNG strategy and refresh controller/whole-phase duration gate.
  User authorized17:44UTC; expected49.8–58.8min/shared3600s cap. Exactv7
  smoke admission and622asset/4native hash proof pass Drive/locally.
  [Active reduced phase](gsd_multibackbone_dgcnn_residual_20261019.md);
  [Prepared scope](gsd_multibackbone_dgcnn_recovery_plan_20261019.md) retains13
  full corruptions, freshOcclusion/LiDAR; exact mid-run continuation is unavailable.
  New >60min phase requires one
  concrete approval after setup/proof/preparation, without repeating completed
  source/CNPN studies. Partial DGCNN is not a full15 result.
- [ ] A same-flow spectral0 control and additional seeds remain separate
  unexecuted studies for spectral attribution and repeatability.
- [ ] Exact SVWA Scan training log linkage and GSDTTA point count/FPS/normalization,
  checkpoint bytes and corruption bytes remain unknown. Published PointNeXt
  PB_T50_RS and alternative CurveNet OBJ_ONLY training differences must be shown.

Study and identities: [research note](gsd_multibackbone_study_20261018.md),
[provenance JSON](gsd_multibackbone_provenance_20261018.json).

## 2026-10-18 - ScanObjectNN Table3 provenance conclusion

- [x] Complete the r7 no-background diagnostic. r4 and r6 vanished
  during combined Cell4, and r5 vanished during Cell2. r6 emitted no Cell4
  marker before its named server disappeared at about27 minutes. Fresh r7 uses
  the ten-cell notebook: Cell1 passed and Cell2 reached only the accepted,
  deferred `fastrlock` wheel failure. A TTY-backed CLI `drivemount` recovered
  the first Cell3 mount failure; Drive/KNN and the exact Cell3 wrapper marker
  now pass. r7 completed all separate Cells4–8 markers, Cells9–10 and the final
  verifier. Exact `main_split_nobg` results are clean504/581=86.747% and
  Gaussian-s5 248/581=42.685%; validated local/Drive artifacts are recorded in
  the experiment note. Do not count an orphaned local CLI wait as progress.
- [x] Finish the first fresh replay of the ten-cell setup notebook on r7. All
  split native markers and the final environment verifier passed. Preserve the
  full research notebook unchanged and retain r7 until explicit task-complete
  plus close authorization.

- [x] Replay the repaired six-cell environment on a fresh r3 A100/High-RAM VM;
  pinned PyTorch2.1.2+cu121, CUDA12.1 native checks, data and checkpoints pass.
- [x] Run the13 non-rendered ScanObjectNN-C corruptions at actual severity1,
  seed0, released generator order and the verified Point-MAE checkpoint.
  Mean49.2784%; only Gaussian60.5852% is within2pp of Table3. This falsifies a
  simple whole-table severity1 explanation.
- [x] Validate/download the seven-file artifact and state: local/Drive SHA
  `885a1f...6a79`, CRC and safe paths pass; 13 complete581-example rows and
  macro accuracy independently recompute.
- [x] Correct the diagnostic comparison's column mapping. The initial state
  zipped Table3 order to generator order; raw accuracies and macro were not
  affected. `corrected_table3_comparison.csv` uses corruption names, and the
  runner now has an explicit name-to-value mapping plus a regression test.
- [x] Use explicit severity5 as the available-code benchmark and retain the
  generator default fix from8 to5. Do not tune severity/seed to Table3.
- [ ] Obtain the authors' exact ScanObjectNN-C arrays and Point-MAE checkpoint
  byte identities, or a clarification of Table3's mixed provenance/protocol.
  Until then, the published source row is not reproducible from released
  protocol/assets; SVWA's independent severity5 source result supports ours.
  The official SVWA code was audited at commit `59935d6`: it explicitly uses
  severity5, the same corruption ordering, FPS(1024), 15 classes and the same
  Point-MAE inference call. Direct downloads prove its checkpoint differs from
  3DD's released `scanobject_jt.pth`: file SHA-256 differs, checkpoint epochs
  are100 versus93, classifier-head key names differ, and all225 common named
  tensors have different bytes despite matching shapes. Corruption-array byte
  identity and the actual Table3 experimental asset remain unknown. The
  official no-background split explains11.188pp of the Gaussian gap but still
  yields42.685%,16.315pp below Table3, so split choice alone is rejected as a
  complete explanation.
- [x] Start a fresh GPU runtime for the pending test: r7 is live. The Colab
  operator skill forbids teardown until the user explicitly states both task
  completion and close permission.

## 2026-10-17 - Current CUDA repair gate

- [x] [User decision] Defer cell2 fastrlock diagnosis unless later GPU work fails.
- [x] [User report/Code] Confirm fatal cell4 nvcc13.0/PyTorch CUDA12.1 mismatch.
- [x] [Code/Local] Prepare environment-local12.1.1 toolchain/build helper and
  synchronize cell4 in both notebooks; local syntax/version/architecture and
  notebook-preservation checks pass.
- [x] [User decision] Approve the A100/High-RAM setup retry. Subsequent approval
  is required only for GPU phases expected to exceed 60 minutes.
- [x] [Run] Complete Drive authorization and cell3 KNN wheel check.
- [x] [Run] Resolve Chamfer/pybind11 with GCC11.4, repair missing EMD cost
  symbols using the existing complete source, and pass native GPU/data/weight
  checks. Final cell5 and cell6 passed; archive and Drive SHA/CRC are verified.
  The original cell2 fastrlock failure remains explicitly deferred. This gate
  supersedes the older fastrlock-first proposal below. See the
  [current revision](colab_cli_setup_20261017.md#current-revision-cuda13--pytorch-cu121-build-mismatch).

## 2026-10-17 - Six-cell CLI environment setup gate

- [x] Save the original first6 code cells unchanged in
  `scripts/colab_environment_setup.ipynb` and route new-runtime setup there.
- [x] Allocate user-approved A100/High-RAM, execute cell1 and reconnect after
  its Conda kernel restart; cell2's check and clone/dev checkout pass.
- [ ] [Deferred/User decision] Diagnose cell2 fastrlock only if later GPU work
  exposes a dependency failure; current native/import/data checks passed.
- [x] Obtain approval for the r2 setup after the first VM disappeared; r2 is
  now validated and ready. Other browser assignments remain untouched.
- [x] Complete the repaired setup on r2, with the agreed cell2 exception.
  Save the consolidated six-cell notebook, helpers and raw evidence. No model
  evaluation was run; final combined notebook was not replayed on another VM.
  See the final status and historical
  [failed-attempt evidence](colab_cli_setup_20261017.md#later-six-cell-setup-explicitly-authorized).

- [ ] [Open] Validate the old ScanObjectNN Drive receipt and its actual archive
  before ScanObjectNN work. Restore failed `Invalid ScanObjectNN5 Drive receipt`;
  the dedicated research section remains separate from ModelNet base setup.

## 2026-10-17 - Colab CLI and cross-environment continuation

- [x] [User decision/Code] Add the Colab CLI skill and align the research skill.
  The latest rule requires approval only for GPU phases expected to exceed
  60 minutes, superseding the initial every-run requirement.
- [x] [Code] Transfer the user's Downloads/result folder into the project:
  1,087 files,1,351,309,810 bytes, size/SHA-256 verified; delete the Downloads
  copy only after verification. Existing files preserved; incoming README's
  newline variant retained beside the
  [transfer manifest](../result/import_receipts/downloads_20261017T102815Z/transfer_manifest.json).
- [ ] [Open] Validate relevant transferred archive contents before new research
  conclusions; filesystem transfer verification is not experiment validation.
- [x] [Code] Reconcile source delivery after the checkout update: the full
  33-cell notebook and severity5 helper are present at e955799; the earlier
  12-cell/missing-helper snapshot is superseded.
- [x] [Code] Verify OAuth identity and backend session listing after the user's
  Terminal sign-in. One A100 High-RAM assignment is visible as `[?]`, not
  locally registered; no remote code was executed. See the
  [CLI setup record](colab_cli_setup_20261017.md).
- [x] [Run] Resolve CLI execution-session access; r2 A100 is validated/ready.
- [ ] [Open] Validate existing Gaussian5 package coverage and its invalid Drive
  receipt before the next research phase; obtain approval if the GPU phase is
  expected to exceed 60 minutes. Other browser runtimes remain untouched.
- Current checkout: `gsd-smooth-spectrum@e955799`. See the
  [Mac continuation amendment](colab_scanobjectnn_severity5_20261017.md#mac-checkout-and-cli-amendment).

## 2026-10-17 - ScanObjectNN severity5 is the current user-selected task

- [x] Verify prior Gaussian source-only result: severity8,108/581=18.59%;
  selected data/label SHA match local archived arrays.
- [x] Audit main README versus generator: README layout says `_5.npy`,
  original generator hardcodes8; current generator requires explicit
  `--severity 5` because default remains8.
- [x] Prepare [Colab severity5 plan](colab_scanobjectnn_severity5_20261017.md).
- [x] Trace8 to initial upstream hardcode and fork default preservation;
  verify official ScanObjectNN evaluator loads `_5.npy`. Supplement AppendixA
  Gaussian sigma0.03 and several other parameters independently map to5.
- [x] Align plan with user's existing first6 preparation code cells;
  note `dev` checkout and separate ScanObjectNN-checkpoint preflight.
- [x] User selected Gaussian+clean first and prioritizes author-protocol
  reproduction. Added source-pinned generation/Drive/download cells and
  fifth-cell verified restore. Preserve Uniform->Gaussian RNG order;
  author seed and exact original dataset byte identity remain unavailable.
- [x] Six focused synthetic CPU tests, Python3.8 syntax, embedded source
  identities and original notebook-cell preservation checks pass.
- [x] Original-H5 Gaussian-s5 generation, exact replay, Drive validation and
  complete clean/Gaussian source evaluation: clean71.43%, Gaussian-s531.50%.
- [x] Quantify severity contribution: severity8 18.59% -> severity5 31.50%,
  a+12.91pp recovery that does not reach the paper's59.0%.
- [x] Reject point permutation, clipping and PB_T50_RS split substitution as
  explanations using matched complete controls.
- [x] Complete Gaussian severity1–5 sweep:60.59,50.95,42.69,36.14,31.50%.
  Severity1's numerical proximity to59.0% is not protocol evidence.
- [ ] Obtain/check the authors' exact ScanObjectNN-C array and Point-MAE
  checkpoint byte identities, or author clarification of the Table3 protocol.
  Until then, classify the remaining gap as unpublished asset/protocol
  mismatch; do not relabel severity1 or tune seed to the target.
- [x] Archive small state/manifests and all runner ZIPs locally; SHA-256
  `eab1be...d9a7`, CRC pass. User requested the investigation pause; the named
  A100 and orphan CPU runtimes were released, with no active server/local
  sessions in the final check.
- [Open] Expansion to13 array corruptions follows input/Gaussian review;
  occlusion/lidar require a separately validated mesh pipeline.
- [Open] Sampling-consistency v2 smoke remains pending from the previous task.

## 2026-10-06 Phase 6 preparation authorized

- [x] User explicitly authorized preparing P_PC versus C_SCD all15 after
  the Phase5 decision; this supersedes the pending-authorization item below.
- [x] Reuse existing `all15` runner support; new frozen selection source
  is `replicate`, candidate P_PC, comparator C_SCD. Preserve old selection.
- [x] CPU preview:45 paired blocks,90 arm archives,222120 classifications;
  no inference attempt created. Existing full-screen SCD archives lack
  matching prepared-input identities, so new paired C_SCD is required.
- [x] Packaging verification preserves all51 original Phase5 entries,
  including48 ZIPs; CRC passes. Notebook download stays in the Colab kernel.
- [ ] User reviews and runs the four [Colab cells](gsd_phase6_colab_handoff_20261006.md).
- [ ] Ingest the complete/partial output ZIP, report macro15/macro14,
  Background/per-corruption and paired seed differences without retuning.

## 2026-10-06 Phase 5 replication decision

- [x] Ingest `replicate/attempt-0001.zip`: 48 complete arms, 12 matched
  blocks, next256 indices and seeds0/1/2; 12,288 classifications.
- [x] Apply unchanged gates: mean P_PC-C_SCD +0.8464pp; seed deltas
  +0.6836/+0.9766/+0.8789pp; Background +2.0833pp; mean P_PC-P_SUM
  +0.6185pp and P_PC-P_NORM +0.6836pp. All development gates pass.
- [x] Report per-corruption clustered paired uncertainty; no pooled
  cross-corruption bootstrap. Keep partial/failed arms separate (none here).
- [Open] Whether the advantage generalizes beyond these four development
  corruptions remains untested. Any all15 evaluation requires a separate
  explicit decision; this pass does not launch or authorize it automatically.
- [Open] Positive means against additive and norm-matched controls support
  the candidate at this scope, but do not establish a unique directional
  causal mechanism. P_PC loses to P_SUM in seed0; per-corruption intervals
  for the two mechanism contrasts all include/touch zero.
- Evidence: [validation and fixed gates](../result/modelnet40_c/gsd_guidance_composition_v1/replicate/attempt-0001/analysis_ingested/validation.md).

## 2026-10-05 pilot review — current next actions

- [x] Reconcile the projection interpretation with the registered gate:
  positive aggregate contrasts are required; pilot significance is not.
  The earlier stop recommendation below is superseded by this review.
- [x] Implement explicit control-completion support for
  C_SCD/P_SUM/P_PC/P_NORM using the same first64/seed0/four-corruption block
  and shared preparations. The complete 1,024-classification run is validated
  at `control_completion/attempt-0001`; see its `analysis_ingested/` report.
- [x] Evaluate all three paired pilot contrasts. P_PC leads C_SCD by2.3438pp,
  P_SUM by1.1719pp and P_NORM by1.9531pp in the four-corruption macro.
  Per-corruption effects are mixed and intervals touch/include zero; this is
  a pilot gate pass, not proof of stable benefit.
- [x] Freeze P_PC with C_SCD/P_SUM/P_NORM and prepare the original Phase5
  next256/seeds0-2 plan; selection manifest and no-inference preview are ready.
- [x] User ran Phase5 in Colab; original per-seed, Background and mechanism
  gates evaluated on 2026-10-06. All pass; see the decision above.
- [Open] Prepared-input hashes differ across routing/projection despite equal
  draw keys/source/runtime/native identities. Cause and numerical magnitude
  are unknown; log component hashes in future blocks, do not infer causality.
- Details and implementation handoff:
  [pilot review and action plan](gsd_pilot_review_action_plan_20261005.md).

## 2026-10-05 Phase 5 preparation

- [x] Confirm `replicate` and the selection-manifest schema are already
  supported; use the complete projection pilot as the phase reference and
  preserve `control_completion` as the final pilot-gate evidence.
- [x] Freeze P_PC with C_SCD/P_SUM/P_NORM comparators; selection fingerprint
  `56a256da5b4c5d789f83ce8ea4230b8746ec4f9db242ad22597c436decceaa2d`.
- [x] Run no-inference `build_plan` preview: 12 paired blocks, four arms,
  256 indices, seeds0/1/2, exactly12,288 classifications.
- [x] User completed the GPU phase in Colab; full attempt ZIP retained.
- [x] Validate ZIPs, indices, prepared component hashes, runtime/assets/native
  identities and source hashes; compute paired seed contrasts and apply the
  unchanged Phase5 gates before discussing any later evaluation.
- Colab cells and post-run audit:
  [Phase 5 handoff](gsd_phase5_colab_handoff_20261005.md).
- [x] Correct the post-run cell's process boundary: use one normal notebook
  Python cell for audit/analyzer subprocesses, packaging and `files.download`;
  keep analysis in `3dd_tta_env`. See the 2026-10-06 findings entry.

## 2026-10-05 style projection pilot ingested

- [x] Validate all12 P_SUM/P_PC/P_NORM archives, four complete paired blocks,
  seed0, first64 indices; see `projection/attempt-0001/analysis/analysis.json`.
- [x] Compare P_PC with P_SUM and P_NORM using paired predictions and
  per-corruption bootstrap intervals. Four-corruption macro deltas are
  +0.7813/+1.1719 pp respectively, but cell signs are mixed and intervals
  touch/include zero. Selection awaits the missing matched C_SCD comparison.
- [x] Confirm projection activates on hard-v1 style conflicts; no projection
  update was skipped. Activation and prediction changes alone do not establish
  useful accuracy repair.
- [x] Audit cross-phase pairing: route and projection runtime/source/native
  identities match, but actual prepared-input hashes differ in all four
  corruptions despite common draw keys. Do not pair with R_S0. Diagnose C_SCD
  remains incompatible as well.
- [ ] A practical matched C_SCD comparison is still absent. The current review
  proposes a predeclared same-runtime/same-input control-completion block;
  see the action plan above. Replication remains conditional.
- Details: [projection validation](../result/modelnet40_c/gsd_guidance_composition_v1/projection/attempt-0001/validation.md).

## 2026-10-05 routing pilot ingested

- [x] Validate all16 routing arm archives and four complete paired blocks
  for first64 indices, seed0; see `routing/attempt-0001/analysis/analysis.json`.
- [x] Evaluate `R_SG-R_S0` and `R_GS-R_G0` per corruption with paired
  transitions and per-corruption bootstrap intervals. R_SG macro delta is
  +1.1719 pp with mixed corruption signs; R_GS +1.9531 pp is dominated by
  Background while Gaussian/Impulse decline.
- [x] Audit diagnose reference compatibility: no arms reused; runtime/native
  and prepared-input hashes differ. Existing C_SCD/C_SPEC/C_SUM cannot be
  treated as paired controls for this routing run.
- [x] Hard-v1 style conflicts are frequent along R_SG nonterminal trajectory
  (31.25-56.4% across corruptions), meeting the condition to consider style
  projection as a separate mechanism pilot.
- [x] Run projection pilot P_SUM/P_PC/P_NORM after routing diagnostics showed
  style conflicts. It compares projection to additive style guidance and an
  applied-norm control; result is inconclusive and does not promote PCGrad.
- [ ] Resolve a compatible C_SCD control before any candidate replication;
  do not rerun diagnose blindly or interpret old-runtime scores as paired.
- Details and exact values: [routing validation](../result/modelnet40_c/gsd_guidance_composition_v1/routing/attempt-0001/validation.md).

## 2026-10-05 Shear scale continuation accepted

- [x] Copy the five newest Downloads files unchanged into
  `result/modelnet40_c/gsd_guidance_composition_v1/scale/attempt-0004/`;
  validate phase manifest, four ZIPs, hashes, predictions/counts and steps.
- [Run] Weights0/1/100/1000:47/49/47/46 correct out of64. No nonterminal
  guidance/DDIM>2 observations (0/256 per arm). Weight1000 reaches median
  local/style spectral-to-SCD ratios94.39%/105.82% without accuracy gain.
  Larger scale is not promoted; weight1's two-example lead is exploratory.
- [x] Audit old/new identities before pooling: settings/assets/indices and
  seven inference source hashes agree, but three native binaries differ;
  diagnose Shear prepared-input hash differs despite matching draw keys.
  No cross-attempt paired reuse or pooled scale result is accepted.
- [x] Ingest the new Background1000 attempt manifest. It records attempt-0005
  as partial with zero completed examples and `bundle_path: null`; no arm ZIP
  or accuracy exists. User supplied traceback reports `GSD nonfinite gradient`.
  Preserve as a failed attempt and exclude1000 from any further repeat.
- [ ] Obtain available Colab console traceback/log if desired for locating the
  failing local/style gradient and step. The manifest alone cannot do so.
- [ ] Before Phase3 routing, resolve matching controls using existing
  diagnose evidence; do not rerun diagnose. If exact compatibility cannot
  be restored, explicitly scope a minimal matched-control block before launch.
  Current artifacts do not justify silent reuse or an automatic new run.
- This supersedes older Shear-unrun statements below. Details:
  [validation](../result/modelnet40_c/gsd_guidance_composition_v1/analysis_20261005_shear/validation.md).

## 2026-10-04 guidance ablations accepted

- [x] Validate all six full15/seeds0-2 ZIPs and both supplied JSON summaries;
  raw predictions, CSVs and stdout agree, and raw archives remain unchanged.
- [x] Compare unguided61.2021% and smooth-only61.3596%: +0.1576 pp mean,
  all three seeds positive, 12/15 corruption means positive. Record corrected/
  broken predictions and runtime/memory, without a common-draw causal claim.
- [x] Confirm actual Background35-step execution in all new runs; unguided
  local/style guidance norms are zero. Background means23.6224/23.8790%.
- [x] Reuse the six SCD-only/same-smooth combined controls; disclose native
  binary differences between new arms and source/package changes versus old.
- [ ] Reuse existing common-state graph/update/style probes to identify the
  next missing mechanism observation; no automatic all15 rerun or tuning grid.
- [Open] Binary functional equivalence and common random-draw pairing remain
  unproven. Independent confirmation and broader smooth-only strengths remain
  separate questions; do not claim them from this fixed-alpha development run.
- Evidence and exact raw paths: [accepted results](gsd_guidance_ablation_results_20261004.md).

## 2026-10-04 v1 Background completion

- [x] Ingest and validate the complete Background seed0 spectral-only M100
  ZIP: 572/2468, 23.1767%; reuse it without rerunning inference.
- [x] Recompute the archived 14 rows plus Background as a descriptive
  14+1 composite: 61.1967%, 22655/37020. Record changed source/native binaries
  and the large descriptive Background deficit versus archived SCD-only.
- [ ] Resolve the parent launcher's graph-source compatibility guard / obtain
  its final log or Colab summary if available. A local derived analysis exists;
  it does not claim that the official combiner passed all current-data checks.
- [x] Ingest the unguided and smooth-only six ZIPs/two summaries; their
  Background rows are now recorded above, while causal attribution stays open.
- [Open] V1 spectral-only still lacks 13 corruption cells at each of seeds1/2
  (26 total); no repeat or automatic expansion is scheduled.
- Evidence: [Background validation](../result/modelnet40_c/gsd_latent_spectral_v1/analysis_20261004_background/validation.md).

## 2026-10-03 next experiment proposal

- [x] Audit all 144 result ZIP metadata/CSV records and standalone run configs;
  read [existing coverage and the correction](gsd_existing_runs_audit_20261003.md).
- [x] Withdraw the blanket 12-new-run execution proposal. Reuse SCD-only,
  spectral-only and combined results; user does not want repeated completed tests.
- [ ] Prepare explicit unguided diffusion support and missing measurements.
  Minimal main proposal: only unguided all15/seeds0-2 (three new full runs).
- [ ] Before any scope extension, subtract existing corruption/seed coverage
  and check host/environment compatibility; do not claim retrospective common draws.
- [ ] Reuse existing probes first; capture only missing direction/graph metrics
  in parallel and recover the actual successful legacy command/bundle.

## 2026-10-01 smoothing mechanism diagnosis

- [x] Recompute full Gaussian/Impulse deltas: -.0540/-.1486 pp for the two
  selected smooth candidates, so adding other corruptions is not the sole issue.
- [x] Audit weighted contribution, profile mass and shared-state cosine evidence;
  see [smoothing diagnosis](gsd_smoothing_diagnosis_20261001.md).
- [ ] Recover the successful legacy command/bundle and isolate legacy host-off
  versus spectral-on with matched per-example random draws.
- [ ] Distinguish corrupted-anchor/graph effects from profile and conditioning
  effects on fixed states, with paired predictions and margin/displacement logs.
- [ ] Obtain a matched hard-versus-smooth comparison before attributing the
  full-screen null specifically to smoothing. No new run is launched.

## 2026-10-01 all-15 archive comparison

- [x] Audit local ModelNet40-C result ZIPs and compile completed full-file
  severity-5 results into
  [the all-15 results matrix](modelnet40_c_all15_results_matrix_20261001.md).
- [x] Keep incomplete/pilot coverage, the 14/15 GSD v1 ablation, the earlier
  2-corruption interaction, and external references distinct from all-15 runs.
- [x] Record archive integrity, per-corruption results, paired effects and
  limitations without changing raw result archives.

## 2026-09-28 approved full-test-set GSD screen

- [x] Define the next comparison as full-file evaluation over all 15
  ModelNet40-C severity-5 corruptions, seeds 0/1/2; retain the existing
  all-corruptions test examples and file order.
- [x] Lock SCD-only, beta .5/rho .001 and beta 2/rho .01 to the raw
  113047 calibration config and its SHA-256; preserve batch 32 and all other
  inference controls.
- [x] Implement the distinct `full_dataset_development` stage, strict
  seven-file ZIP analyzer, and sequential resumable Colab launcher.
- [x] Run the nine conditions in the existing Colab environment; do not
  restart the completed Colab job or rerun calibration.
- [x] Ingest all nine raw ZIPs and the compact summary; verify 15/15 full
  counts, same assets/data/environment, per-seed deltas, macro and sample SD.
- **[Limit]** Labels are used only after predictions for accuracy. Candidate
  selection on the full ModelNet40-C test set is descriptive development
  evidence; the selected score is not independent confirmation.
- [ ] After inspecting this comparison, freeze the choice before any
  independently sourced or disjoint confirmation experiment.

The former 512-example-per-corruption proposal below is superseded by the
user-approved full-test-set screen; it was never run.

## 2026-09-28 current interaction restart

Read the [restart review](gsd_interaction_review_20260928.md) and
[next-agent handoff](gsd_interaction_handoff_20260928.md).

- [x] Prepare `c1c7467 --rebuild-prerequisites`: one new calibration, four
  required comparison runs, then the beta .5/rho .01 arm and compact analysis.
- [x] Ingest all six raw ZIPs and summary for reference 20260928-113047;
  checks pass and raw recomputation matches the supplied summary. Do not relaunch.
- [x] Inspect fresh diagnostic scales and quantify 113047 versus old report:
  beta .5/2 alpha changes +.01298%/+.00513%; no missing denominators.
  This does not identify the earlier failing reference or explain the cause.
- [x] User reports restored Diffusers .11.1 / Hub .11.1 with Torch2.1.2+cu121,
  CUDA=True and DDPMScheduler import=OK. New raw six-ZIP environment evidence
  is now validated; packages/binaries match within this block but differ from
  the historical block. See [accepted results](gsd_interaction_results_20260928.md).

## 2026-09-28 historical Colab setup/runtime incident

- [ ] Inspect `20260928-092752_gsd-cal-diagnose-reference-seed0-n64.zip` for
  GPU model, Python/PyTorch build, and PointNet2 extension identity.
- [ ] If the FPS error recurs, inspect the actual installed extension/device
  and test that failing operation. The vendored setup hard-codes architecture
  8.6; that alone does not establish the loaded binary's identity. Later user
  reports reached calibration coefficient validation. Do not rebuild a working
  environment merely to resolve this historical incident.
- [ ] Keep `env.yaml` and `requirements.txt` identical to `dev` per user
  direction. Do not rebuild/relabel the failed attempt as a calibration result.

## NEXT TEST 2026-09-27: SCD scale diagnostics and fixed GSD calibration

See [execution plan](gsd_calibration_execution_20260927.md) and
[Colab handoff](colab_gsd_calibration.md).

- [x] Declare beta .5/2/8 and local rho 1e-4/1e-3/1e-2 before accuracy inspection.
- [x] Implement shared-eigensystem probes on unchanged SCD-only reference states.
- [x] Log per-sample state/SCD update RMS, local DDIM displacement, gradient
  ratios and cosines; keep zero denominators explicit.
- [x] Implement fixed shuffled development indices and traceable staged commands.
- [x] Reject incomplete/degenerate calibration and mismatched source/assets/weights.
- [x] Run and ingest the 64-example/corruption seed-0 diagnostic report; the
  report JSON is available, but its complete raw run ZIP remains missing.
- [x] Assess SCD displacement; retain weight 1 and defer a separate
  weight-.5 ablation.
- [x] Compare SCD-only and beta2 at three calibrated weights on 128
  indices/corruption; rho .001 is the exploratory winner.
- [x] At rho .001 compare beta .5/2/8 and matched hard. Beta2 ranks first
  on this same development pool; details and limits are in the findings log.
- [x] Harden analyzer shared CLI/manifest/count/CSV consistency checks. The
  stricter reader rejects reviewed invalid variants and preserves the current
  seven-archive results; see the 2026-09-28 findings entry.
- [x] Restore the planned beta/rho interaction check, retaining beta .5 and 2.
  Registered extension: beta .5/rho .01 completes a 2x2 development comparison.
  After a reported fresh/old alpha mismatch, the user authorized rebuilding
  SCD-only and the other three cells under one new reference. The current
  `--rebuild-prerequisites` invocation produces its own matched five-arm
  summary; all six raw artifacts are now ingested. New best observed condition
  is beta2/rho .01 (+1.171875 pp); beta .5/rho .001 is one prediction behind.
- [x] Historical proposal: expand promising candidates and matched controls
  across a shuffled 512-example subset and seeds0/1/2. Superseded by the
  user-approved full-test-set screen above; no 512-subset run was made.
- [ ] Specify and implement a separate disjoint confirmation path with frozen
  coefficients; current development guards intentionally require calibration
  pool overlap. Repeated seeds on reused objects remain development evidence.
- [ ] Verify cross-corruption object identities and reserve every selected
  index before making any held-out claim.
- [ ] Only after validation, assess broader corruption coverage with the
  selected settings locked; do not retune on the final evaluation.

These stages supersede the earlier mandatory q95/v1-scale calibration recipe.
They do not establish an optimum or a 1 pp accuracy gain.

## 2026-09-26 implementation review blockers

See [the review and corrections](gsd_smooth_review_20260926.md); its historical
failures are resolved, and the second review passes 111 actual-source CPU tests.

- [x] Restore basis allocation after rank selection; v1 and v2 tests pass on disk.
- [x] Compare PSD eigenvalues and tolerance in the same Laplacian units.
- [x] Implement persistent v2 algebra, protocol, trajectory and launcher tests.
- [x] Restore v1/hard-v2/smooth-v2 arms; SCD-only is not a substitute for v1.
- [ ] Declare calibration data/statistic, beta grid and common-draw verification.

## 2026-09-26 proposed spectral mathematics

- [x] Re-read local GSDTTA equations and distinguish learned low-band shifts
  from fidelity-to-reference; record [the mathematical decision](gsd_guidance_math_20260926.md).
- [x] Specify common node/basis correspondence, symmetric graph, smooth
  spectral weights, loss reduction and full denoiser chain rule.
- [x] Check mathematical derivatives/invariance on CPU synthetic graphs.
- [ ] If implemented, compare smooth versus hard profiles under matched graph
  and controlled loss scale; do not combine graph-rule changes in that test.
- [ ] Validate reference topology and slot correspondence on real latent states;
  smooth weights cannot make corrupted components trustworthy.
- [ ] Select beta/alpha on declared validation data and test repeated-seed
  accuracy before any claim; this design does not establish an optimum.

## NEXT GSD TEST — `gsd_smooth_spectrum_profile_pilot` (implementation added; validation pending)

- [x] Implement a separately versioned smooth-spectrum method while preserving
  `gsd_latent_spectral_v1` and baseline dispatch. The shared allocation
  regression is repaired and both versions are covered by passing CPU tests.
- [x] Complete CPU formula/protocol checks and review the new v2 implementation
  before Colab evaluation; see [the v2 test plan](gsd_smooth_spectrum_test_plan_20260926.md).
- [ ] Keep the reference graph, signals, SCD, DDIM schedule/rates, decoder,
  classifier and preprocessing identical. New objective uses scaled-Laplacian
  weights `exp(-beta*lambda)` on all active modes and denominator `3*N`.
- [ ] Compare unchanged v1 hard-M to the new-host hard-M and smooth arms.
  Calibrate the latter two to a predeclared equal aggregate spectral-gradient
  scale on declared calibration data; freeze alpha and beta candidates before
  scoring. B vs C compares profile shape at calibrated scale; A vs B includes
  the denominator and any coefficient change, unless alpha is held fixed.
- [ ] Log paired seed/common-draw deltas, all per-corruption accuracy, effective
  spectral weight mass, active graph/components, local/style spectral and SCD
  gradient/update norms, runtime and peak memory.
- [ ] First scope: exploratory ModelNet40-C severity-5 Gaussian/Impulse,
  batch 32, seeds 0/1/2, raw LION eval, EMA off, frozen Point-MAE, lambda
  `.95`, unchanged v1 scheduler, rates, decoder and preprocessing. Do not
  promote from this two-corruption pilot or tune from all-15 evaluation.
- [ ] Before evaluation, record beta grid, calibration source/statistic,
  acceptance rule and exact run identity in the protocol. A null/negative
  scale-matched profile comparison falsifies the proposed accuracy advantage.

See the detailed [mathematics and test-case specification](gsd_guidance_math_20260926.md#9-difference-from-the-current-gsd-code-and-next-test-case).

## 2026-09-23 legacy/current GSD diagnosis update

- [x] Verify current spectral-loss derivative analytically and on a synthetic
  CPU graph; no detached-prediction/sign error found.
- [x] Demonstrate that boundary-expansion tolerance can include distinct
  eigenmodes in a CPU example; see the comparison's spectral-math follow-up.
- [ ] Capture real latent Laplacians and compare current boundary policy with
  float64/eigenpair-residual references; preserve true repeated eigenspaces.
- [ ] Separate projector changes from actual-rank normalization changes;
  inspect sample-dependent rank and graph-degree weighting.
- [ ] Inspect connected components and selected-projector localization versus
  vertex degree under matched current/legacy graphs; numerical zero-mode
  counts alone are not component counts.

- [x] Compare current `761f47f`, dev `a458cd4`, pxp `53ba252` source defaults;
  record [the comparison](gsd_branch_comparison_20260923.md).
- [x] Inspect all M100/240/400 three-seed pilot gradient aggregates: local
  spectral/SCD mean-norm ratios are approximately .04--.10% at weight1.
- [x] Recompute archived pilot deltas; none has a positive three-seed mean.
  This supersedes pilot/graph-diagnostics-pending statements below.
- [ ] Obtain successful legacy command and complete raw run ZIPs; distinguish
  eval GSD, fast, main/spectral-only, dual, dynamic and PxP entry points.
- [ ] Compare the successful legacy host with all spectral weights off/on
  under matched controls before assigning its improvement to spectral loss.
- [ ] If its spectral increment survives, isolate graph filtering and
  low/mid-band loss with batch-adjusted weights on the same host.
- [ ] Diagnose current weight sensitivity and gradient alignment on validation
  data; a tiny nonzero norm does not imply that a larger weight helps.
- [ ] Same-process common-draw GPU prediction parity and all-15 GSD evidence
  remain open. Current lambda is .95; .96 is a separate SCD control.

## GSD v1 current gates - 2026-09-23

- [x] [Code] Add opt-in GSD-only method with raw/eval, EMA-off, frozen
  classifier and original-style decoder contracts; preserve baseline paths.
- [x] [Paper] Visually check GSDTTA Eq. 10 and declare graph distance,
  symmetrization and isolation choices; see [design](gsd_design.md).
- [x] [Code] Cover tensor layout, both gradient routes, batch sum scaling,
  zero-weight parity, graph invariance and artifact/worker failure handling
  with CPU tests. Include the review's float32 eigenspace regression.
- [ ] [Open] Validate native CUDA Chamfer/DDIM/LION execution in Colab and
  compare spectral-off predictions with matched original eval/raw runs.
- [ ] [Open] Measure N=2048 graph/eigendecomposition runtime and GPU memory,
  isolates, actual ranks, effective tolerances and reference energy fraction.
- [ ] [Open] Inspect spectral/SCD gradient scales for both local and style
  inputs; initial weight1 and delta.1 are uncalibrated latent-space settings.
- [ ] [Open] Validate complete three-seed pilot ZIPs and apply the declared
  promotion rule before all-15; retain null/negative/OOM evidence.
- [ ] [Open] Full GSDTTA reproduction, physical/dynamic graph alternatives,
  and classifier adaptation are not implemented by this method.

[User report] Earlier GSD deferral is superseded by this task; PxP and
combined-method work remain out of scope. No GPU result is added here.

## EMA inventory result — 2026-09-13

- [x] Inspect checkpoint: 462/462 prior EMA entries, 0 VAE EMA entries.
- [x] Add opt-in, shape-validated `--lion-ema-mode`; default raw loading is unchanged.
- [x] Run eval+raw versus eval+EMA on complete Gaussian and Impulse severity 5, seed 0: EMA +.4862 pp Gaussian, +.4052 pp Impulse, +.4457 pp macro; see findings log.
- [x] Repeat EMA at seeds 1 and 2 on Gaussian+Impulse: three-seed macro +.2431 ± .3865 pp, Gaussian mean -.0540 pp and Impulse +.5402 pp.
- [x] Screen all 15 corruptions under matched eval+raw/eval+EMA conditions: completed at seeds 0/1/2; see EMA result below.
- [x] Complete all-15 EMA screen at seeds 0/1/2: +.1035 ± .1639 pp macro; EMA remains an ablation, not selected baseline. See `ema_inventory_20260913.md`.
- [x] Complete matched all-15 legacy+raw versus eval+raw screen at seeds 1/2: eval is +.7577 +/- .1203 pp macro and higher on 13/15 corruption means. See `dropout_eval_mode_20260913.md`; eval is the provisional baseline, not a causal/common-draw result.

Priority meanings: **P0** blocks trustworthy comparison; **P1** blocks method interpretation; **P2** is valuable after the foundation is stable.

## P0 â€” Reproduction blockers

- [ ] Obtain a complete archived Colab run for `3dd_original` at the user's approximately 63% result.
- [ ] Confirm exact ModelNet40-C files, severity, sample counts/order, and hashes.
- [ ] Confirm Point-MAE and LION checkpoint paths and SHA-256 hashes.
- [ ] Record the resolved environment and compare `requirements.txt`, `env.yaml`, and notebook installations.
- [x] Establish fixed seeds and measure baseline variance over at least three runs (completed for source-only: zero variance across seeds 0, 1, 2).
- [ ] Recompute both macro per-corruption mean and micro total accuracy from raw counts.
- [ ] Explain whether the intended reference is the published 65.7 or README 66.1 protocol and why the tables differ.
- [ ] Resolve Table 2 severity attribution: the paper omits it; released 3DD-TTA code hard-codes severity 5, whereas official ModelNet40-C evaluation spans levels 1--5. Run a labelled source-only severity 1--5 matching probe before treating a lower-severity explanation as plausible.

## P1 â€” Baseline implementation questions

- [x] Compare original LION inference modes: trainer evaluation disables dropout; the inherited demo wrapper and current TTA setup do not. Accuracy causality is still open; see `code_audit_20260912.md`.
- [x] Broaden the LION mode A/B beyond Gaussian/Background: matched-commit all-15 seed-1/2 screen favors eval by +.7577 +/- .1203 pp and 13/15 corruption means. `dropout_eval_mode_20260913.md` records the full evidence. A common-random-number pair remains open if a causal dropout estimate is required.
- [x] Rerun the eval-mode Gaussian full Gaussian evaluation after the PVCNN autograd repair: it completed at 74.68% versus legacy 73.99%, with priors/VAE eval confirmed. This is a one-seed, non-common-draw pilot only; repeat seeds 1--2 and background before selecting the mode.
- [x] Create clean main-based branch reference: baseline-repro-clean at 107305fd7baf40b359f31c07d235599198be7324; legacy checkout/files unchanged.
- [x] Finish same-folder clean-branch checkout and preserve curated skill/knowledge/protocol plus source PDFs; user selected in-place development. Tracked code matches main; existing stash untouched.
- [x] Restore missing Point-MAE ChamferDistance import exposed by Batch 1 Colab smoke; this prevents model construction before TTA. Await rerun artifact.
- [x] Implement Batch 1 original-TTA smoke artifact runner, without old-variant imports or mode/math changes; local structural/protocol checks passed. See `colab_baseline_smoke.md`.
- [x] Receive and validate the Batch 1 Colab smoke ZIP: safe seven-file archive, correct count-based CSVs and intended runtime modes; Level 0 only, not accuracy evidence.
- [x] Implement and archive Batch 2 source-only all-15-corruption identity evaluation: 53.69% macro, 3.91 pp below README 57.6%; see findings log.
- [x] Compare source-only FPS/classifier preprocessing against upstream reference: identical direct load -> FPS(1024) -> `classification_only` path; no added normalization/augmentation. The downloaded ModelNet40-C package also has expected array/label structure. Author asset hashes remain unavailable.
- [x] Run and archive the standalone `data_original.npy` clean Point-MAE control: 90.64% (2237/2468), same checkpoint/labels/FPS as the corruption run; see `20260912-115021_clean-control_seed0`. This rules down an obvious clean-path failure.
- [ ] Locate a checkpoint-appropriate author-published clean reference or independent canonical reproduction; the current clean control is internal evidence, not external parity proof.
- [ ] With clean-path failure ruled down, investigate the remaining corrupted-source gap through corruption-asset/version provenance and runtime/FPS extension sensitivity before treating an adaptation delta as causal.
- [x] Audit internal source-only provenance manifests: complete severity-5 runs share the same 15 corruption hashes, Point-MAE checkpoint/config hashes, and label hash across their differing run commits. Canonical archive/checkpoint byte identity remains open because the Colab assets are not present locally.
- [x] Implement the opt-in preprocessing identity control: direct corruption loading -> TTA preprocessing/output contract -> FPS(1024) -> frozen Point-MAE, with LION bypassed and the source-only comparator preserved. No GPU result yet; see the 2026-09-19 findings entry.
- [ ] Run and validate the locked preprocessing identity control on Colab: ModelNet40-C severity 5, all 15 corruptions, batch 32, seed 0, direct files, frozen Point-MAE, exact seven-file ZIP.
- [x] Run and validate the locked preprocessing identity control on Colab: ModelNet40-C severity 5, all 15 corruptions, batch 32, seed 0, direct files, frozen Point-MAE, exact seven-file ZIP. Result: 55.0243%, +1.3344 pp versus source-only; see findings log and raw ZIP.
- [x] Implement the locked pure VAE encode/decode control: raw VAE `encode` -> `decompose_eps` -> `sample`, with priors, scheduler, and guidance bypassed; no GPU result yet.
- [x] Run and validate the locked pure VAE encode/decode control because the identity delta is positive but modest. Result: 54.7947% (+1.1048 pp versus source-only, -0.2296 pp versus preprocessing identity); see findings log and raw ZIP.
- [x] Implement the opt-in pure VAE seed-stability diagnostic; it accepts only seed 1 or 2 and preserves the seed-0 pure VAE method contract. No GPU result yet.
- [x] Run and validate pure VAE seed 1 and seed 2 as separate complete seven-file ZIPs, then combine with seed 0 for mean/std analysis. Seeds 0/1/2 mean 54.8469%, sample SD 0.0790 pp, +1.1570 pp versus source-only; pure VAE is below matched preprocessing identity by 0.2296/0.1297/0.1405 pp at seeds 0/1/2; see findings log.
- [x] Implement the opt-in preprocessing identity seed-stability diagnostic; it accepts only seed 1 or 2, fully bypasses LION, and preserves the seed-0 identity contract. No GPU result yet.
- [x] Run and validate preprocessing identity seed 1 and seed 2 as separate complete seven-file ZIPs before interpreting pure VAE seed variance. Seeds 0/1/2 mean 55.0135%, sample SD 0.0602 pp, +1.3236 pp versus source-only; see findings log.
- [x] Diagnose and fix the first preprocessing seed-stability Colab routing failure: the new method reached the old TTA `process_batches` branch with `lion=None`; the failed ZIP is preserved as non-evidence. Rerun is pending.
- [ ] Decide whether a matched common-draw or separately isolated decoder/protocol control is needed before attributing the remaining source-to-TTA gap to diffusion guidance. Keep GSD/PxP, EMA, and other datasets parked.
- [ ] Optional P1: implement and run a same-commit common-draw pure-VAE versus eval/raw 3DD-TTA control with preprocessing fixed only if a causal diffusion/guidance thesis claim is required. Deferred for now because existing results already establish the accuracy ordering and the test is not expected to change it.
- [ ] Serialize and compare the complete DDIM scheduler config between `tta.py` and `tta_gsd.py`, including `set_alpha_to_one` and installed `diffusers` behavior.
- [ ] Determine the correct final decode input: raw global `shape_latent`, processed/updated `style_cond`, or another LION representation.
- [x] Implement the opt-in shared-trajectory original-versus-updated final-style decoder control. It reuses one local trajectory and records both decoder branches plus paired diagnostics; the Gaussian/Impulse pilot result is validated in the findings log.
- [x] [Code] Repair shared decoder control gradient context, metadata type collision and failed paired artifact rows; add CPU regression coverage including the actual trajectory loop.
- [x] Run and validate the shared-trajectory decoder control on complete Gaussian/Impulse severity-5 files at seeds 0/1/2. All three seven-file ZIPs are complete, eval/dropout inventories are closed, and the updated-style arm is better in 3/6 paired rows and worse in 3/6; all-15 confirmation is not supported. See findings log.
- [x] [Code] Extend the shared decoder-control scope guard to accept the complete canonical all-15 list while rejecting arbitrary partial scopes; preserve the original pilot scope and all eval/raw controls.
- [x] Run and validate the user-requested all-15 shared-trajectory decoder confirmation at seeds 0/1/2: 15 complete rows per seed, 111,060 paired examples total, pooled updated-style delta -0.0315 pp, with mixed corruption/seed signs. See findings log.
- [x] Implement the opt-in `scd_normalization_control` path. It preserves the original-style decoder, raw LION/eval mode, EMA-off policy, existing scheduler and locked gamma/eta/lambda values; it normalizes SCD by the original point-set cardinality and rejects arbitrary partial scopes.
- [ ] Run the Gaussian/Impulse SCD-normalization pilot at seeds 0/1/2, then decide whether an all-15 confirmation is justified.
- [ ] Verify gamma/eta global/local semantics with unequal values and gradient norms.
- [ ] Confirm that checkpoint loading reports no missing/unexpected keys in every entry point.
- [ ] Quantify batch-size effects under fixed seeds/common random numbers.
- [ ] Require spectral-off tensor/prediction parity with the selected baseline before enabling new guidance.
- [ ] Test complete/default/partial loss-weight dictionaries; short-circuit direct-key access can hide failures.
- [ ] Validate count-based aggregation and immutable fresh-run schemas; prevent duplicate/config-mixed resume (new runner starts without resume).

## P1 â€” Spectral correctness

- [ ] Visually verify the GSDTTA outlier-threshold equation and map every symbol to `graph_spectral.py`.
- [ ] Validate the recorded gamma/(N*k) versus gamma/N threshold discrepancy with the same adjacency before correction; see the audit.
- [ ] Log spectral/SCD gradient and update scales with actual batch/band/channel counts; raw mean/sum loss numbers are not comparable fidelity measures.
- [ ] Test whether `knn_cuda` returns Euclidean or squared distances in this installed build.
- [ ] Test and, if necessary, exclude self-neighbors.
- [ ] Validate graph symmetrization, degree thresholding, isolated-node treatment, and numerical jitter on small known graphs.
- [ ] Measure spectral energy concentration of LION local latents by corruption/class.
- [ ] Replace raw eigenvector tracking diagnostics with band-projector/subspace measures near degenerate eigenvalues.
- [ ] Validate or repair `spectral_analyzer.py` before trusting it.

## P1 â€” Gradient projection mechanism

- [ ] Log per-sample conflict rates; compare with current batch-flattened conflict decisions.
- [ ] Log raw/weighted/projected gradient norms and cosine distributions.
- [ ] Correct and validate symmetric PxP CSV schema, including delta fields and reduction.
- [ ] Compare no projection, spectral-priority, Chamfer-priority control, and symmetric projection with common random numbers.
- [ ] Test whether conflict predicts harmful next-step loss/accuracy behavior rather than assuming it.

## P2 â€” Research extensions

- [ ] Deferred by user: sum spectral loss plus smaller eta/gamma after baseline/spectral-off parity, including reduction-equivalence controls and explicit SCD effects. Earlier mean advantage is [User report], not [Run].
- **[2026-10-04 update]** A supplied legacy-default all-15 CSV is 64.3868% (15 corruptions) / 64.7459% (Background excluded), descriptively above the current smooth-v2 SCD-only means, but it lacks seed/config/environment provenance and differs in graph, bands, batch, and reverse steps. Test spectral batch-mean scaling in smooth-v2 as one isolated development ablation; see the newest `findings_log.md` entry. Do not infer causality or promote it as confirmation.
- [ ] Compare static versus dynamic eigenbasis at matched compute and several update intervals.
- [ ] Validate physical-to-latent point correspondence before interpreting physical-basis results.
- [ ] Evaluate global/local sequential and synchronized diffusion after resolving style decoding.
- [ ] Explore sparse/approximate eigensolvers if the dynamic graph is beneficial but too costly.
- [ ] Extend beyond ModelNet40-C only after the core protocol is locked.

## P2 â€” Thesis reporting

- [ ] Predefine final primary/secondary metrics and statistical tests.
- [ ] Separate hyperparameter-development corruptions/data from final reporting.
- [ ] Record compute budget and sustainability/feasibility constraints.
- [ ] Prepare an ablation table that distinguishes algorithmic effects from scheduler/reduction changes.

### 2026-09-12 batch-size audit note

- **[Code]** In the original tta.py, the SCD scalar is summed across examples (sum_i l_i), but the optimized local latent is per example. Absent batch-coupled operations, d(sum_i l_i)/d(h_i) = d(l_i)/d(h_i); therefore this reduction alone does not multiply an individual example's guidance update when batch size rises. This conclusion does not automatically extend to legacy GSD/spectral variants with different reductions.
- **[Inference]** Batch size can nevertheless change the realized TTA accuracy: it changes random-number consumption/grouping, can interact with legacy train-mode dropout or batch-stat layers, and may select different CUDA kernels. Evaluate batch size as a separately recorded protocol factor after the current fixed-batch dropout A/B, not as an unqualified method improvement.

### 2026-09-12 background dropout A/B status

- **[Run]** Complete Background severity-5 legacy/eval pairs at seeds 0, 1, 2 are archived under `result/modelnet40_c/3dd_original/20260912-171041...` through `20260912-175310...`; all six have the required seven files and complete 2,468-example records.
- **[Run]** Eval minus legacy is +0.1621, -1.1750, and +0.6888 pp (mean -0.1080 pp). This contrasts with Gaussian's +1.2966 pp mean and all-positive seed deltas.
- **[Decision]** Eval mode cannot yet be selected globally. Broaden the paired corruption coverage with batch 32 before choosing a baseline mode; retain the non-common-draw caveat.


### 2026-09-13 15-corruption seed-0 mode screen

- **[Run]** All 15 ModelNet40-C severity-5 corruption pairs are now complete at seed 0 and batch 32. The 30 selected full-run artifacts are valid seven-file ZIPs with complete 2,468-example CSV rows.
- **[Run]** Macro: legacy 63.0578% (23,344/37,020), eval 63.8817% (23,649/37,020), delta +0.8239 pp. Eval is higher for 13/15 seed-0 corruptions and lower for Rotation and Shear.
- **[Superseded by Run]** The seed-1/2 all-15 repeat is complete under one commit and selects eval provisionally; see `dropout_eval_mode_20260913.md`. It is still not common-draw paired and does not justify a paper-parity claim.

### 2026-09-15 main/LION audit - queued after severity results

Full evidence and staged tests: `code_audit_20260915.md`. No new accuracy run.

- [x] Recheck remote/local main refs and inherited LION sources: 99/100 overlapping model/utility/operator files are identical after line-ending normalization.
- [x] Visually verify 3DD-TTA Eq. 11, Algorithm 1 and Table 2; fix the still-stale corruption headings in `papers/3dd_tta.md`. Paper source mean is 57.6%.
- [ ] P0: inspect installed Pointnet2 FPS indices for Density (649 points), Cutout (724), LiDAR (768) and Gaussian (1024): repeated indices, origin filter, unique group centers and extension identity. The source path requests 1024 for all; runtime kernel behavior remains to be measured.
- [ ] P0: add a separately labelled preprocessing identity control (TTA preprocessing with LION bypassed), then pure VAE reconstruction if needed. Preserve the original direct-loading source comparator.
- [x] P0: add and run the separately labelled preprocessing identity control (TTA preprocessing with LION bypassed); it gives 55.0243% versus source-only 53.6899%. Preserve the original direct-loading source comparator.
- [ ] P1: compare old versus updated final decoder style using one shared denoising trajectory per input, full Gaussian/Impulse at seeds 0/1/2 after source-data gate review. Historical trial/reversion has no matched archived effect.
- [ ] P1: test Eq.-11-equivalent guidance scale (.01/2048 for both existing rates), separately from lambda .95/.96. This concerns baseline SCD, not the deferred spectral mean/sum study.
- [ ] P1: isolate NumPy RNG when adding paired classifier calls: current all-token Point-MAE inference still generates unused random masks. Demonstrate fixed-input logit parity before any mask-removal optimization.
- [ ] P2: quantify missing coordinate derivatives in inherited PVCNN operators using fixed-draw directional finite differences; account for neighbor/grid discontinuities before proposing a kernel change.
- [ ] P1: establish checkpoint-specific provenance for scale 3.3885 and all55 normalization; public PointFlow loader alone does not establish the historical all55 training path.

Existing eval/raw baseline and EMA/GSD/other-dataset decisions remain in force.

### 2026-09-16 source-only severity probe

- [x] Complete all-15 source-only severity 1--5 at seed 0, batch 32, frozen Point-MAE and direct loading. Macro: 75.8806%, 73.2739%, 68.5062%, 62.0205%, 53.6899%.
- [x] Validate five ZIPs: seven files, 15 complete rows, 2,468 examples/corruption, 37,020 total, config/CSV/file severity agreement and no traceback.
- [x] Confirm severity 5 reproduces the prior 53.6899% source-only result and the same classifier/label hashes are used across levels.
- [x] Record metadata caveat: all five `notes.md` files retain old generic smoke wording. Raw artifacts are preserved and not rewritten; the results remain complete with documented metadata debt.
- [x] Descriptive conclusion: severity strongly affects source accuracy (-22.1907 pp from s1 to s5), but no tested severity is a provenance match for paper source 57.6% (s4 +4.4205 pp, s5 -3.9101 pp).
- [ ] P0 next: inspect installed Pointnet2 FPS extension indices for Density/Cutout/LiDAR and Gaussian, including unique counts, repeats, origin-filter candidates and extension identity.
- [ ] P0 next: identify corruption archive/generator version and checkpoint provenance; seek a paper-specific severity statement or canonical asset hashes.
- [ ] P0 next: run a preprocessing identity control that follows TTA normalization/interpolation/scale/rotation then bypasses LION, separating preprocessing from generative adaptation.
- [x] P0 next: run a preprocessing identity control that follows TTA normalization/interpolation/scale/rotation then bypasses LION, separating preprocessing from generative adaptation. It gives 55.0243% and closes 13.32% of the source-to-TTA gap.

Severity 5 remains the operational benchmark. No lower severity may be reported as
the paper's benchmark without new provenance evidence.

### 2026-09-19 FPS diagnostic runner

- **[Code]** `run_baseline.py` now accepts opt-in `--fps-diagnostics` for
  `source_only`. It runs the same legacy PointNet2 FPS/gather path and records
  aggregate unique-index, duplicate-slot, near-origin and index-bound statistics
  in `config.json`; the default path and classifier input are unchanged.
- **[Open]** Colab evidence is still required. The first diagnostic is predeclared
  for severity 5, seed 0, batch 32, complete `density cutout lidar gaussian`.
No alternate resampling policy is implemented or benchmarked yet.

### 2026-09-19 rollback of diagnostic runner

- **[Code] Superseded:** The opt-in `--fps-diagnostics` implementation was
  reverted in `cc52437` before any valid diagnostic run. The source-only runner
  is intentionally back to its pre-diagnostic behavior while the Colab
  environment is rebuilt.
- **[Open]** Revisit FPS diagnostics only after the historical dependency pins
  and source-only import path are restored and an import smoke passes.

### 2026-09-19 dependency failure before FPS evaluation

- [x] Identify the failed run's import source: `diffusers` evaluates
  `torch.xpu.empty_cache` while the installed PyTorch lacks `torch.xpu`.
- [ ] Record Colab versions for `torch`, `diffusers`, and `huggingface-hub`.
- [ ] Restore the historical compatible pins (`torch==2.0.1+cu121`,
  `diffusers==0.11.1`, `huggingface-hub==0.11.1`) or isolate source-only imports
  from unused LION/Diffusers dependencies before rerunning FPS diagnostics.

### 2026-09-19 re-enable after smoke

- **[Code]** The opt-in `--fps-diagnostics` flag was re-enabled after the user
  reported a successful environment-rebuilt source-only smoke. It still runs
  legacy FPS/gather and records only aggregate diagnostics.
- **[User report]** Smoke execution passed; the complete seven-file ZIP remains
  pending, so the environment gate is not yet archived as `[Run]` evidence.

### 2026-09-19 completed legacy FPS diagnostic

- [x] Validate the complete seven-file archive
  `20260919-122509_source-only-fpsdiag-s5-seed0.zip` without changing the raw
  artifact.
- [x] Confirm that diagnostic accuracies exactly match the prior source-only
  predictions for the four tested severity-5 corruptions.
- [x] Confirm the origin-filter/padding signature for Density, Cutout, and
  Gaussian; treat LiDAR as a separate unresolved case.
- [ ] **P0 next:** extend diagnostics with per-input finite/NaN/Inf counts and
  coordinate-unique counts, prioritizing LiDAR, before changing any resampling
  policy.
- [ ] Keep alternate resampling policies unimplemented until the LiDAR cause
  is localized and a predeclared comparison is approved.

### 2026-09-19 FPS diagnostic v2 implementation

- **[Code]** Added finite/non-finite point, scalar NaN/Inf, finite-coordinate-
  unique, and selected-point finite/non-finite counters to the opt-in legacy
  FPS diagnostic. Classifier inputs remain unchanged.
- **[Open]** Run the predeclared severity-5, seed-0, batch-32
  `density cutout lidar gaussian` Colab command and request the complete
  seven-file ZIP. Interpret LiDAR only after these counters are archived.

### 2026-09-19 stale-code v2-named archive

- **[Run]** `20260919-133003_source-only-fpsdiag-v2-s5-seed0.zip` is complete
  and reproduces v1 accuracy, but its recorded commit is `36a2d60`; it lacks
  the v2 schema and all new finite/NaN/Inf and coordinate-unique fields.
- [ ] In Colab fetch the remote branch at `ceb9576` or newer, verify
  `git rev-parse HEAD`, then verify `config.json` contains
  `legacy_fps_v2_finite_coordinate_unique` before uploading the next ZIP.

### 2026-09-19 valid FPS diagnostic v2 result

- [x] Verify provenance: the archive records commit `0003743` and the v2
  schema, so its new counters are admissible `[Run]` evidence.
- [x] Establish that LiDAR has zero NaN/Inf points but approximately 371.77
  exact coordinate-duplicate slots per input example; FPS-index uniqueness and
  coordinate uniqueness nearly coincide.
- [x] Locate a repository-level candidate mechanism: the LiDAR generator
  samples 768 rows with NumPy's default replacement behavior at
  `datasets_mate/create_corrupted_dataset.py:655` `[Code]`.
- [ ] Reconcile the historical `.npy` generation provenance before treating
  replacement sampling as the definitive source-data explanation.
- [ ] Keep inference resampling changes and contribution claims parked; this
  result diagnoses the input artifact, not an FPS implementation fix.

### 2026-09-19 upstream LiDAR generator cross-check

- [x] Compare the forked generator with the canonical ModelNet40-C
  `data/generate_c.py`: both sample 768 LiDAR rows with NumPy's default
  replacement behavior.
- [x] Downgrade the `replace=False` explanation from a suspected local bug to
  an upstream-consistent benchmark construction detail.
- [ ] Preserve archive/Zenodo byte identity as a provenance question, but do
  not regenerate LiDAR or change inference FPS based on duplicate counts alone.
- [ ] Resume the broader source-only gap investigation after this gate; LiDAR
  duplicates are not by themselves a proposed contribution.
- [x] Identify the canonical ModelNet40-C Zenodo archive from the reported API
  metadata: `modelnet40_c.zip`, 1,970,686,633 bytes, MD5
  `c4a7fffaa52c80b33f7b3a0ac7782d3b`.
- [x] Extract the canonical archive outside the repository and compare all 15
  corruption-file sizes/SHA-256 values with the Colab source-only manifest.
  The supplied provenance report confirms all 15 archive members and all 15
  current Colab files match.
- [ ] Compare the Colab Point-MAE checkpoint hash with an author/canonical
  checkpoint hash; keep this separate from the corruption-archive gate.

### 2026-09-20 SCD normalization CPU/GPU verification boundary

- **[Code]** Local tests cover the pure SCD reduction, locked CLI scope,
  numeric denominator/retained-count metadata, and method configuration.
- **[Open]** Validate the real CUDA/Chamfer trajectory in Colab with a complete
  `scd_normalization_control` run. Accept the integration gate only when the
  seven-file bundle is complete, traceback-free, records the new SCD contract,
  and reports raw LION eval mode with dropout disabled.
- **[Inference]** Do not treat the synthetic CPU trajectory test as evidence
  that the installed Colab CUDA extension produces the same gradients; it is
  only a control-flow regression check.

### 2026-09-22 SCD normalization all-15 confirmation

- [x] Validate the three all-15 SCD normalization ZIPs: seven-file contract,
  CRC, complete rows, traceback, commit and hashes.
- [x] Confirm raw LION eval mode and disabled VAE/prior dropout before and
  after every run.
- [x] Compare against the matched shared-trajectory original-style arms.
  The normalized control is lower by **2.4806 pp** mean across seeds.
- **[Inference]** Preserve the original unnormalized SCD baseline; do not
  retune normalized guidance on the final all-15 test set.
- [ ] Run the separately controlled `.96` lambda test with original summed
  SCD, if approved. Keep gamma, eta, decoder style, scheduler, eval mode,
  data, checkpoint and seed list fixed.

### 2026-09-22 SCD lambda=.96 control implementation

- [x] Add the isolated `scd_lambda96_control` method with legacy summed SCD,
  original-style decoder, raw LION eval mode and EMA disabled.
- [x] Lock the method to lambdaa=.96, batch 32, seeds 0/1/2, complete files,
  severity 5 and the Gaussian/Impulse or all-15 scope.
- [x] Verify locally with 33 tests, syntax compilation and diff checks.
- **[Open]** Run and validate the Colab Gaussian/Impulse pilot before any
  all-15 confirmation.

### 2026-09-22 SCD lambda=.96 pilot result

- [x] Validate the three lambda=.96 pilot ZIPs, including the seven-file
  contract, CRC, completion, traceback, commit, hashes and eval/dropout state.
- [x] Compare against the matched lambda=.95 original-style pilot. The mean
  delta is **+0.0068 pp** with mixed seed directions.
- **[Inference]** Reject lambda=.96 as an operational improvement and do not
  run all-15 confirmation under the current predeclared rule.
- **[Open]** Keep any scale-matched Eq. 11 test separate from lambda and do
  not interpret it as evidence for the paper's fixed-rate setting.

### 2026-09-22 SCD lambda=.96 all-15 confirmation decision

- [x] Approve all-15 confirmation as a predeclared paper-setting check,
  despite the null Gaussian/Impulse pilot.
- [ ] Run complete ModelNet40-C severity-5 evaluation for seeds 0/1/2.
- [ ] Compare macro mean, seed SD and all 15 per-corruption deltas against
  lambda=.95 original-style runs.
- **[Open]** Do not tune lambda or any other factor using the all-15 result;
  the confirmation answers whether the paper-reported fixed `.96` setting
  improves the general benchmark average under this repository protocol.

### 2026-09-23 SCD lambda=.96 all-15 confirmation result

- [x] Validate the three all-15 ZIPs: seven-file contract, CRC, completion,
  traceback state, 15/15 rows and 37,020 examples per seed.
- [x] Confirm shared commit, classifier/LION hashes, dataset manifests and
  raw/eval dropout-off metadata across seeds.
- [x] Compare against matched original-style lambda=.95 rows: all three
  seed deltas are positive and the mean delta is +0.1855 pp.
- **[Inference]** Keep lambda=.96 as the separate SCD control result only;
  retain lambda=.95 for the operational baseline and GSD method.
- **[Open]** The existing GSD `.95` pilot cannot be relabeled as `.96`; a
  `.96` GSD pilot requires a fresh matched weight-zero/weight-one run.

### 2026-09-23 GSD lambda baseline separation

- [x] Keep `gsd_latent_spectral_v1` locked to operational lambda `.95`.
- [x] Keep the separate `scd_lambda96_control` evidence isolated from GSD.
- [x] Reject implicit or explicit lambda `.96` for the current GSD method.
- [ ] If desired, declare and run a separate future GSD lambda `.96` ablation.
### 2026-09-26 spectral-only pilot

- [x] Validate the three spectral-only ZIPs: seven-file structure, CRC,
  completion, Gaussian/Impulse scope, commit, lambda `.95`, raw/eval LION,
  EMA off, and `gsd_scd_weight=0`.
- [x] Record the paired seed deltas against the supplied original-style
  baseline: mean **+0.2296 pp** over Gaussian/Impulse.
- **[Inference]** Keep this as an exploratory spectral-only latent guidance
  ablation. It is not a GSDTTA reproduction and does not qualify for all-14 or
  all-15 promotion.
- **[Open]** The current implementation intentionally has no no-SCD off arm;
  design a separately declared control before making a claim about removing
  SCD versus retaining it.

### 2026-09-27 smooth-profile smoke launcher fix

- [x] Trace the smooth smoke failure to decimal beta text (`2.0`) in the
  generated artifact run name, rejected by `RunBundle.create` validation.
- [x] Change only the run-name label to `beta2p0`; preserve numeric beta passed
  to inference. Add a regression test exercising the actual artifact writer.
- [x] Verify all 113 local CPU tests pass.
- [x] Pull commit `d75a32d` into Colab; smooth Gaussian smoke completes and its
  seven-file ZIP validates at
  `result/modelnet40_c/gsd_latent_spectral_smooth_v2/20260927-192156_gsd-smooth-v2-smoke-smooth-seed0-beta2p0.zip`.
- [x] Confirm smooth diagnostics have effective spectral mass 641.79,
  zero underflowed weights, and very small spectral/SCD aggregate gradient
  ratios (local .00873%, style .01380%) at guidance weight 1.
- [ ] Obtain/archive the hard smoke ZIP if a raw-artifact comparison is needed;
  its user-reported 26/32 prefix result is not itself an archived run bundle.
- **[Open]** Both smoke runs are partial prefixes (smooth 26/32, hard reported
  26/32) and do not support accuracy or equivalence claims. Before a pilot,
  predeclare beta candidates, calibration data, and the spectral-gradient
  scale-matching rule; freeze parameters before accuracy evaluation.

### 2026-09-27 calibration design proposal (not yet locked)

**Superseded:** This checklist is historical. Follow the revised calibration
review/checklist below instead of treating source-domain data or q95 as gates.

- [ ] Decide whether offline use of unlabeled ModelNet40 training-partition
  shapes is acceptable; disclose that this relaxes a strict source-data-free
  assumption. If not, identify a disjoint external unlabeled calibration pool.
- [ ] Fix object IDs and corruption-generation settings for the calibration
  pool; do not use the inspected ModelNet40-C smoke prefix to select parameters.
- [ ] Add/read out per-graph q95 for `q=lambda/mean_active_degree`; current
  smoke records only scaled-eigenvalue min/max.
- [ ] Predeclare attenuation targets (proposal: 0.5, 0.1, 0.01 at median q95)
  and derive beta values as `-ln(tau)/q_ref` without inspecting accuracy.
- [ ] Match hard-v2 and smooth-v2 aggregate update-space gradient ratios to
  the v1 weight-1 ratio on the same calibration inputs; log local/style ratios
  separately and freeze all coefficients before accuracy evaluation.
- [ ] Keep any accuracy-based validation set disjoint from final benchmark
  examples; use the all-15 ModelNet40-C test only for locked confirmation.

### 2026-09-27 revised calibration and SCD-scale review

- [x] Establish mean normalized graph eigenvalue=1; an initial beta grid can
  be declared without fitting q95. Proposed grid: .5, 2, 8.
- [x] Separate batch gradient norm from per-coordinate update RMS: the smoke
  local SCD norm113 implies update RMS about .002207 at gamma=.01, not a
  demonstrated overshoot. State/DDIM relative scales remain unmeasured.
- [ ] Define a fixed development split and its final-evaluation boundary;
  unlabeled target statistics are permissible under an explicit TTA protocol.
- [ ] Measure per-example local/style update-to-state ratios, local
  update-to-DDIM ratios and gradient cosines on common SCD-only states.
- [ ] Calibrate fixed alpha to a declared local relative-contribution grid
  (proposal: rho=.0001,.001,.01); monitor style separately. V1 strength is
  an optional comparator, not an established optimum.
- [ ] Reuse graphs/forward passes for unit-weight gradient probes, then run
  the small staged beta/rho screen and a beta/rho interaction check.
- [ ] Expand candidates only with sufficient development evidence; keep
  actual-trajectory diagnostics and paired seed/held-out confirmation.
- See [review and experimental sequence](gsd_calibration_review_20260927.md).

### 2026-10-01 full-test-set screen outcome

- [x] Validate the nine full-suite ZIPs: exact 3 arms x 3 seeds, seven-file
  structure, CRC/safe paths, full completion, all 15 severity-5 corruption
  rows and all 2,468 examples per row, config/log/CSV consistency, and matched
  data/assets/source/runtime/reference identities.
- [x] Recompute the supplied JSON summary from raw ZIPs; values agree within
  `2.22e-16` absolute floating-point difference, with only machine paths and
  JSON tuple/list representation differing.
- [x] Record matched macro deltas against SCD-only: beta .5/rho .001 mean
  `-0.0279 pp` with mixed seed directions; beta2/rho .01 mean `-0.0585 pp`
  with all three seeds lower. Neither candidate advances on this screen.
- **[Inference]** The full ModelNet40-C test outcomes were used for candidate
  comparison, so this is descriptive full-test-set development evidence, not
  independent confirmation. The proposed 512-example repeat is superseded.
- [ ] If continuing parameter selection, predeclare an independent data source
  or split before observing its outcomes; do not retune these candidates on the
  same ModelNet40-C test examples.

### 2026-10-03 requested missing ablations

- [x] Implement unguided DDIM and fixed beta=.5 smooth-only/SCD0 launchers;
  all15/fullfiles/seeds0-2, six new runs total; reuse completed controls.
- [x] Verify no guidance in unguided CPU trajectory, prediction/CSV agreement
  contracts, safe resume and historical archive compatibility.
- [x] Execute both scripts in Colab and ingest six complete ZIPs plus two
  summaries; accepted on2026-10-04 in the result note linked above.
- [x] Compare with archived SCD/combined results with scope, binary and
  randomization limits stated; v1/smooth is not a pure profile contrast.
- Handoff: [missing guidance ablations](gsd_guidance_ablation_handoff_20261003.md).

### 2026-10-04 Background reverse-step sensitivity (planned)

- [x] Record the accepted 35-step Background baseline by arm and seed.
- [x] Predeclare Background-only steps 5/10/15/20/25 for unguided and fixed
  beta=.5 smooth-only; use seeds 0/1/2 and all 2,468 examples per run.
- [x] Reuse the existing 35-step ZIPs as references; do not rerun them.
- [x] Diagnose the first launch failure: calibration verification also expects
  Gaussian/Impulse source-file hashes; no inference started in that attempt.
- [x] Run and ingest all 30 ZIPs plus summaries/logs; verify archive integrity,
  full-file counts, calibration/data hashes, and source/native identities.
- [x] Verify actual step counts using per-batch diagnostics, not the full
  100-point scheduler grid stored in `scheduler_timesteps`.
- [x] Report each seed, step-level mean/sample SD and delta against the
  same-arm/seed 35-step reference; preserve the failed pre-inference attempt.
- **[Inference/Open]** Scores remain about 23.8–25.0% and vary non-monotonically.
  Step 25 has the highest observed means, only +1.08 pp smooth-only and
  +1.38 pp unguided over 35 steps. This same-test-set scan is development
  evidence, not independent confirmation. Historical SCD-containing scores
  are much higher, but source/native-build differences prevent a causal claim.
  Do not launch another accuracy grid on these examples without a separate
  mechanism hypothesis. See
  [the experiment record](gsd_background_step_sensitivity_20261004.md).


### 2026-10-04 SCD / spectral composition research

- [x] Review PCGrad, PixelAsParam and CAGrad primary sources against current
  code; distinguish ordinary sum from legacy batch-level projection.
- [x] Reconstruct weighted-sum angles from archived smooth common-state
  probes; local dominance and style conflicts are separate mechanisms.
- [ ] Obtain missing hard-v1 local/style geometry on a small fixed subset;
  do not treat smooth-profile probes as hard-v1 evidence.
- [ ] Capture paired SCD/v1 predictions and quantify complementary correct
  examples; archived SCD full runs lack per-example predictions.
- [ ] If supported by v1 geometry, compare per-example style-only symmetric
  projection with ordinary and magnitude-matched sums; SCD-priority is a
  control and does not guarantee spectral progress.
- [ ] Consider CAGrad or separate trajectories only if the diagnostic outcome
  supports that mechanism; no repeated full15 grid is currently justified.
- [Inference/Open] Equal aggregate scores do not establish cancellation or
  useful complementary information. Existing smooth probes are seed0,
  Gaussian/Impulse, three timesteps on SCD-only states. See the
  [evidence, equations, sources and decision tree](gsd_scd_gradient_composition_review_20261004.md).


### 2026-10-04 block-routing and global-style planning handoff

- [x] Evaluate local-SCD/style-spectral and reverse routing, including why
  spectral low frequencies do not establish semantic style suitability.
- [x] Separate existing conditioning gradients, final decoder style and
  currently inactive global diffusion; reuse the null decoder-style result.
- [x] Write exact core implementation batches, algebra/parity requirements,
  Colab phase counts, selection gates and next-agent handoff.
- [x] Implement core Batches 1-3, preserving old-method behavior and raw data.
  Focused CPU suites pass and the independent code review is approved; Colab
  smoke and GPU evidence remain outstanding.
- [x] Run Colab smoke, hard-v1 diagnose and routing pilot. Diagnose-to-routing
  control reuse failed the runtime/prepared-input identity gate; see the
  2026-10-05 accepted routing result above.
- [x] Compare routing arms with their within-phase style-off anchors. R_SG's
  four-corruption macro delta is +1.1719 pp with mixed signs; no matched
  standard C_SCD comparator exists for this runtime.
- [ ] Compare projection with both same-route sum and matched applied-norm
  control; the conditional P_SUM/P_PC/P_NORM pilot is now prepared because
  hard-v1 style conflicts were observed on nonterminal steps.
- [ ] Replicate one selected mechanism before any new full15 comparison.
- [ ] **Can the small GSD gradient scale explain its limited accuracy gain?**
  Isolate scalar guidance strength with v1 SCD+GSD coefficients 0/1/100/1000
  in a separate common-draw pilot, then replicate one candidate if evidence
  supports it. Record local/style-to-SCD and guidance-to-DDIM ratios; do not
  mix this with routing, PCGrad, smooth-loss or mean-reduction changes.
  [Run, 2026-10-04] Attempt-0001 is incomplete: Gaussian/Impulse finished all
  four scales; Background failed at SCALE_100; Background SCALE_1000 and
  Shear remain unrun. Do not select a scale from these partial results; see
  the [findings log](findings_log.md). The partial Background/SCALE_100 ZIP
  confirms 32 samples completed all 35 steps before failure in batch 2;
  guidance/DDIM ratio exceeded 2 on 26/32 samples at the first step, though
  only 2.94% across all persisted nonterminal sample-steps. The failing
  sample/step was not recorded.
  [User report/Decision, 2026-10-05] Background/SCALE_1000 was subsequently
  attempted and failed during SCD gradient extraction with `GSD nonfinite
  gradient`; the runner caught the arm error. This supersedes its unrun
  status above. Apply the predeclared nonfinite gate: exclude SCALE_1000
  from replication. Continue the planned Shear 0/1/100/1000 pilot cell;
  do not rerun Background 100/1000 or change inference settings.
  [Open] Obtain both new complete attempt directories as ZIPs; validate
  manifest statuses, completed counts and cross-attempt identities before
  any aggregation. Failing block/sample/step and root cause remain unknown.
- [ ] Consider global diffuse-denoise only after its representation audit and
  evidence gate; no train/unfreeze operation is included.
- Handoff: [implementation plan](gsd_block_routing_implementation_plan_20261004.md)
  and [Colab scenarios](colab_gsd_block_routing_20261004.md). Core commands
  are available on gsd-smooth-spectrum commit 83e06b3; GPU execution of the
  remaining scale cells and routing phase is pending.


## 2026-10-07 — Phase 6 completed and independently audited

- [x] Ingest the supplied all15 ZIP:45 blocks,90 arms,222120 classifications;
  outer/inner CRC, artifact/count/step coverage and component pairing pass.
- [x] Report macro15/macro14/Background, all45 corruption/seed rows, transitions,
  sample SD, clustered per-corruption uncertainty, runtime and provenance limits.
- [x] Reconcile packaged audit/analysis/accuracy summary with independent counts
  and unchanged analyzer calculations under a documented CPU streaming adapter.
- [Run/Inference] P_PC-C_SCD macro15 +0.036917pp, seed directions negative/
  positive/positive; macro14 +0.017365pp, Background +0.310643pp. All15
  corruption intervals include zero; broad stable improvement is unsupported.
- [Open] Independent generalization and full-scope P_SUM/P_NORM mechanism
  comparisons remain unestablished. Original runtime tensors/binaries, complete
  dependency/determinism records and cross-corruption object correspondence are
  not supplied. These limits do not authorize rerunning completed conditions.
- [Run/Code] Historical handoff commit/path text differs from actual consistent
  c18926f provenance; three working source files differ only in CRLF line endings.
  Three native binary hashes differ between Phase5 and Phase6, but not within
  Phase6's paired blocks. See the [audit report](../result/modelnet40_c/gsd_guidance_composition_v1/all15/analysis_20261006_independent/validation_20261007.md).
- The prior Phase6 pending-execution/ingestion checkboxes are historical and
  superseded by this dated evidence. No post-result gate or automatic promotion;
  preserve failed Background100/1000 and separate M_max=1800 work.


## 2026-10-07 ? Accuracy-first priority after Phase6

- [User decision] Target +1?2 absolute pp in all15 macro accuracy; a small
  style mechanism effect does not meet the current research objective.
- [Proposal] Park new P_PC/style projection variants and automatic routing
  control repetitions. Reopen only with a concrete performance hypothesis.
- [ ] Assess whether the separate smooth-integration M800 CSV signal can
  be tied to its exact executed source/protocol and existing controls. The
  CSV mean is64.532684%; M1800 is64.505672%. Both are descriptive CSV records,
  not three-seed matched gains over current C_SCD63.974428%. Preserve their
  raw files and historical M_max notes. Locate existing evidence before any
  new execution; do not select a per-corruption winner using test labels.
- [Open] The reason for large cross-branch Impulse/LiDAR differences and
  opposite Shear behavior is unisolated. Code/config/build/seed differences
  must be distinguished before proposing a performance-focused intervention.
- Future candidate acceptance/confirmation criteria must be fixed before new
  outcomes; no threshold is applied retroactively to Phase6.


## 2026-10-07 - Accuracy branch audit follow-up

- [x] Complete the bounded existing-source/CSV/control search above. See
  [report](gsd_accuracy_branch_audit_20261007.md). This closes the inspection
  task, not the missing executed-source or matched-control evidence.
- [Open] The M800 CSV cannot be bound to an exact executed commit, seed or
  environment. No matching legacy SCD-only result was located in searched
  paths; unprovided runs remain possible.
- [Proposal] Next performance candidate: current SCD normal10/Background35,
  holding all other settings fixed, evaluated across all15 rather than the
  old four-corruption pilot. Existing SCD-off Background step scans do not
  cover it. Shared encoded state/epsilon and matched runtime are required;
  stronger initial noising is part of the intervention.
- [Open] Freeze development indices, candidate acceptance criteria and cost
  budget before any new execution. No implementation/run has started; the
  report proposes a sequence, not a registered or completed experiment.


## 2026-10-08 - Legacy smooth restoration replaces the step-only proposal

- [x] User supplied the historical eval_gsd_tta_v2 command and source branch.
  Preserve its [User report] status; exact old commit/seed/build remain open.
- [x] Restore the legacy graph/trajectory and reported settings as a separate
  entry point in gsd-smooth-spectrum; CPU source/math/protocol tests pass.
- [ ] Run the documented user-operated Colab smoke, then the same M800
  configuration on all15; ingest the complete newly generated ZIP. No GPU
  execution has occurred locally and no reproduction score is established.
- [Open] Compare the new native/software/assets identities and corruption
  pattern against the old CSV. No old-seed recovery, automatic +1-2pp promise,
  common-draw causal claim or parameter sweep follows from CPU parity.
- The October7 SCD10/Background35-only proposal is superseded as the immediate
  action by the user's requested legacy restoration. Historical results and
  M1800/failed Background100/1000 records remain unchanged. See
  [implementation and Colab handoff](gsd_legacy_smooth_restore_20261008.md).


## 2026-10-10 - Legacy isolate control pending

- [Code] The legacy self-only isolation-mask error is demonstrated; opt-in
  offdiag correction and fixed-parameter Colab cells are ready. See
  `gsd_spectral_math_audit_20261008.md` and `gsd_isolate_control_colab_20261010.md`.
- [Open] Do real latent graphs contain enough affected vertices for the
  correction to change all15 accuracy? No GPU accuracy evidence yet.
- [Open] Recover legacy seed0 accuracy under B70/M800/10-30 and compare the
  offdiag-only control; retain per-corruption counts, prediction records,
  assets/native/source identities and failed runs. Do not claim historical
  bitwise reproduction or common-prepared-input pairing.
- [Open] Any positive seed0 observation needs further seed replication before
  a stable gain claim. No new numerical promotion threshold is defined.


## 2026-10-10 - Smoke passed; all15 pending

- [Run] Four seed0 two-batch smoke arms validate in `result/modelnet40_c/legacy_isolate_control/attempt-0001_smoke_seed0/`. Per-corruption prefix signs differ (+2 Background correct, -3 Gaussian correct for offdiag), so no accuracy conclusion.
- [Open] Validate legacy all15 seed0 first (Cell10), then offdiag all15 (Cell11). Smoke used ~60.8GiB peak allocated on A100 80GB.
- [Open] No prepared-input hashes exist for this runner; describe the comparison as seed-controlled separate runs, not verified paired inference inputs.

## 2026-10-10 - Legacy isolate all15 completed; no accuracy signal

- [Run] The seed0 legacy/offdiag all15 comparison is validated at
  `result/modelnet40_c/legacy_isolate_control/attempt-0002_all15_seed0/analysis_ingested/validation.md`.
  Legacy 64.5705%; offdiag 64.5543%; delta -0.0162 pp. Per-corruption signs are
  mixed; 872 corrected and 878 broken index-aligned predictions.
- [Inference/Open] The correction does not support the +1 to 2 pp target. Do not
  schedule seeds1/2 solely to promote offdiag for accuracy based on this result.
  Keep the mathematically corrected option available; pursuing a causal or
  stable effect would require repeated seeds and common stochastic inputs.
- [Open] The reported historical64.5327% still lacks exact seed, build/runtime,
  and source commit provenance. The restored legacy run is close descriptively,
  but reproduction parity is not established.
- [Open] Choose the next accuracy experiment from a separately justified
  hypothesis; no numerical promotion threshold is introduced after seeing this result.

## 2026-10-11 - Accuracy development after practical reproduction

- [x] [User report/Run] Accept legacy64.5705% as practical reproduction of
  historical64.5327%; exact old metadata remains missing but does not block
  the next development experiment. This supersedes the October10 priority.
- [x] [Run] Fixed-rule offline ensemble/selection evaluated on archived logits:
  probability mean64.8487% (+0.2782pp). One seed, two-run cost, exploratory.
  No automatic promotion and no oracle-label accuracy claim.
- [ ] [Open] Port PG-SF inference to our Point_MAE, preserving checkpoint,
  native grouping/FPS and purge0 parity; compare token filtering separately
  from episodic BatchNorm. No implementation has begun.
- [ ] [Open] Establish matched spectral-off SCD control in restored B70/10-30
  host alongside the new experiment; completed old-host C_SCD is not equivalent.
- [ ] [Open] Freeze280 development indices per corruption and seeds0/1/2,
  actual prepared-input/RNG hashes and accuracy/cost decision criteria before
  the proposed new pilot. Save decoded geometry for classifier-only reuse.
- [ ] [Open] If supported, test label-free consistency/entropy selection of
  prepared input, intermediate clean prediction and terminal reconstruction.
  Separate output selection from changing forward noise depth.
- [Open] Can the selected method beat legacy and prepared-input PG under
  matched costs/seeds? Does spectral guidance add measurable value? These
  outcomes determine the mechanism claim; a larger score alone does not.
- [Open] Locked all15 remains development evaluation; identify separate
  generalization evidence before a paper-level independent-validation claim.
  See [the research review and plan](gsd_accuracy_research_plan_20261011.md).



## Later 2026-10-11 - Advisor agenda and temporal inference questions

- [x] Create [advisor discussion log](advisor_meeting_log.md), with PG link and
  short summary plus trajectory/efficiency agenda. No meeting or approval claimed.
- [x] Record user proposal and realistic [technical assessment](gsd_trajectory_selection_20261011.md).
- [ ] Does clean intermediate prediction have useful complementary errors vs
  the true terminal decode in this legacy host?
- [ ] Do fixed min-entropy selection or equal probability averaging improve
  actual accuracy across all15/seeds, beyond fixed-step or equal-cost voting?
- [ ] Does entropy track correctness across steps; how often does confidence
  rise while accuracy falls? Does temporal agreement add useful information?
- [ ] Freeze sparse checkpoint timing, indices, seeds and latency budget before
  implementing a trajectory observer; verify probe-free terminal parity/RNG.
- [ ] If useful, develop causal prefix stopping with fallback; distinguish
  simulated step savings from measured latency/throughput under batch compaction.
- [ ] If useful, profile matched GSD+SCD/SCD-only/GSD-only/unguided trajectories
  and actually skipped components before deciding whether either can be removed.
- [ ] Discuss input-only scope, PG comparison, novelty and acceptable cost with
  advisor. No advisor response, stop threshold or accuracy-loss budget exists yet.

The earlier PG-first recommendation is no prerequisite for this experiment.
Current request authorizes documentation/assessment; no GPU run has started.


## 2026-10-11 - Fresh-session handoff and online timing

- [x] [User report] Freeze last accepted legacy B70/M800/10-30 baseline as the
  initial development host; [session handoff](gsd_trajectory_session_handoff_20261011.md).
- [x] [Inference] Clarify that B1 exits skip future work directly; B70 batch
  waiting is not an argument against single-sample online acceleration.
- [ ] Implement opt-in sparse clean-trajectory observer and CPU analyzer first,
  preserving terminal behavior, RNG and source-classifier state.
- [ ] Once selection is useful, measure matched B1 full-horizon vs causal early
  exit latency including probes; separately measure B70 throughput/accuracy.
- [ ] Define horizon without corruption identity for unknown-corruption online
  use, separately from preserved legacy10/30 benchmark convention.
- [Open] No new entropy threshold, guaranteed speedup or model result is recorded.


## Later 2026-10-11 — Trajectory infrastructure completion and pending evidence

- [x] [Code/CPU] Legacy opt-in clean probes with matching pre-update style,
  distinct original terminal, RNG/buffer preservation, per-index provenance,
  GPU-free analyzer and conda Colab cells. [Details](gsd_trajectory_implementation_20261011.md).
- [ ] [Open] User-run CUDA smoke: exact off/audit/observe terminal and audited
  state/noise/RNG parity, frozen model state, native/source/assets, finite outputs
  and peak memory. CPU mocks cannot resolve native-kernel parity.
- [ ] [Open] All15/280/seeds0–2 development pilot: actual selector/mean gains,
  corrected/broken balance, fixed-probe controls, entropy versus correctness,
  temporal instability, oracle headroom and added probe cost. No threshold set.
- [ ] [Open] If useful: same-cost terminal voting and independent evaluation;
  prefix-only locked early stop with fallback; onlineB1 actual net latency versus
  matched B1 full horizon including probes; B70 throughput separately.
- [ ] [Open] Unknown-corruption online horizon, live compute skipping and matched
  GSD/SCD ablations remain conditional. Preserve10/30 in this first observer.


## 2026-10-11 — Step-count evidence is motivation, not early-exit validation

[Run/Inference/Open] Archived Background no-SCD5-to10 improvements are positive
across seeds, while10-to20 worsens both arms. Larger cross-host normal5/10
contrasts are confounded. [Evidence audit](gsd_step_count_evidence_20261011.md).
Keep the missing question explicit: does an earlier clean candidate on the
same Legacy trajectory help, and can an unlabeled prefix rule identify it?
Changing horizon also changes initial noise depth; do not equate it with early
exit. Reuse the completed step scan; no new sweep is scheduled.


## Later 2026-10-11 — Seed0 screen precedes seed replication

[User decision/Code/Open] Current pilot: all15/280/seed0 only. Does any fixed
policy show a useful accuracy/cost trade-off without unacceptable corruption
losses? Review that first, then conditionally freeze the policy and evaluate
seed1/2. Existing three-seed pilot checklist entries are superseded in launch
order, not completed. No numerical gate or observed benefit is claimed.


## 2026-10-11 ? GPU smoke parity unresolved

- [x] [Run] Preserve and inspect six 140-example arms; terminal parity failed.
- [x] [Run] Same-mode Gaussian audit repeat with identical IDs: VAE latent
  hashes and 9/140 terminal predictions differed despite matching captured RNG.
- [x] [Code] Revised smoke contract to use per-arm artifact checks, same-RNG
  VAE encode replay diagnostics, and within-probe RNG/buffer invariants. New GPU
  smoke is still pending; pilot remains stopped until its ZIP is reviewed.
- [Open] Current evidence puts audit/observe latent divergence before the
  first probe; no conclusion about probe effect, accuracy, or speedup.
  [Diagnostic report](../result/modelnet40_c/diagnostics/legacy_trajectory_smoke_20261011/validation.md).

[Open] Does exact same-RNG encode replay reproduce sampled latents in the
Colab GPU runtime? If not, localize CUDA/operator variability before attributing
cross-process output differences to the trajectory observer. The smoke gate
change does not assert observer neutrality across independent processes or
support the policy hypothesis.


## 2026-10-11 - Recovered smoke and pilot resilience

- [x] [Run/CPU] Recover and validate the completed six-arm smoke ZIP; keep all 140-example results exploratory. See [implementation record](gsd_trajectory_implementation_20261011.md).
- [Open] Explain the same-RNG VAE latent replay mismatch (4/4 audit batches) before claiming cross-process terminal parity or probe neutrality.
- [Open/next] If the seed0 all15 pilot supports further work, compare entropy-weighted class-probability averaging on the same traces. Freeze a weight function and tau or calibrate separately; assess per-corruption failures and confidence/correctness, since entropy is not a correctness or temporal-stability guarantee.
- [Code check] Ordinary pilot exceptions preserve per-batch files, write failed status, seal an available ZIP and copy it to Drive; later CPU analysis failures happen after the ZIP backup. A hard Colab runtime reset may bypass `finally`, and no periodic Drive sync/resume exists. Preserve/pack partial outputs after ordinary errors; do not rerun an existing path blindly.


## 2026-10-11 - Pilot answered the first seed0 screen, not generalization

- [x] [Run/CPU] Complete and independently reanalyze all15x280 seed0 pilot outputs; provenance and unchanged model state validate. Detailed metrics, paired deltas and artifact hashes are in [trajectory implementation evidence](gsd_trajectory_implementation_20261011.md).
- [Run/Inference] Probability mean is+0.7619pp vs the same-trace terminal and minimum entropy is+0.5238pp on the selected subset, while both are-3.5714pp on Background. The conditional index-bootstrap interval includes zero for minimum entropy and is narrowly positive for probability mean; neither is a multi-seed or independent test.
- [Open/next] Compute entropy-weighted probability means from saved logits as an exploratory analyzer extension, with an explicit formula/tau sensitivity; do not choose tau confirmatorily on these same IDs. Then decide whether the modest seed0 signal justifies freezing a policy for seeds1/2 and independent evaluation.
- [Open] No early-stop rule or speedup was tested. Keep matched online B1 latency, B70 throughput comparison, unknown-corruption horizon, and conditional GSD/SCD ablations separate.


## 2026-10-11 - Full-data Colab preflight retry

[User report/Open] First preflight-cell execution reportedly completed without error; a second execution of the same cell raised a generic CalledProcessError. The cell intentionally stops if `/content/legacy_trajectory_full_session.txt` already exists. If the first pass printed `Preflight passed`, this is a rerun guard: preserve its session and proceed to the inference cell. The raw Bash stderr was not included, so confirm from the first output if uncertain. Full inference remains pending in the latest report; do not erase or recreate the session pointer.

## 2026-10-11 - Full-data run started; artifact review pending

- [x] [User report] Confirmed first preflight printed `Preflight passed` and
  full all15 seed0 inference is now running; previous launch-pending status
  is superseded. Preserve the active session and avoid repeat launches.
- [ ] [Open] After inference ends or an ordinary error, package and download
  the full/partial handoff; verify Drive backup and obtain complete logs.
- [ ] [Open] Validate 37,020-example coverage, source/assets and frozen state;
  then evaluate same-trace terminal/minimum entropy/equal probability mean,
  paired transitions, all15/macro14 and Background. No full-data result yet.
- [Open] Entropy-weighted analysis, policy lock and conditional seed1/2 remain
  later decisions; no tau, gain or speedup selected. See the updated
  [session handoff](gsd_trajectory_session_handoff_20261011.md).

## 2026-10-11 - Full-data trajectory screen reviewed

- [x] [Run/CPU] Complete handoff preserved and independently analyzed: all15 x
  2,468 IDs, seed0, complete provenance/source hashes, frozen model state.
- [x] [Run] Same-trace mean is+0.5646pp and minimum entropy+0.4592pp;
  conditional index-cluster intervals are positive. These are one-seed
  intervals, not seed stability. Probability mean regresses Background
  2.6742pp and regresses5 corruption rows. Keep Legacy as reference.
- [ ] [Open] Is the gain stable over seeds1/2 and does its tradeoff remain
  useful after explicitly reviewing Background and other losses? Seed runs
  establish repeatability on development data, not independent generalization.
- [ ] [Open] Explore entropy-weighted probability averaging only on saved logits;
  keep tau unselected or disclose any same-data sweep as exploratory. Does it
  improve paired accuracy without amplifying confidently wrong Background
  predictions?
- [ ] [Open] Compare to same-cost terminal voting before attributing the gain
  to temporal diversity. Current probe cost is material and full-trace policies
  do not early-stop; online B1 latency and B70 throughput remain unmeasured as
  matched comparisons.
- [Open] One-seed full-data result is+0.5646pp versus same-run terminal and
  +0.5862pp versus separate Legacy run descriptively, below the1pp lower
  development target. Do not claim1–2pp or external validation. See
  [validated artifact and analysis](gsd_trajectory_implementation_20261011.md).


## 2026-10-11 - Proposed bounded offline follow-up

[Run/Inference/Open] Background early probes are much weaker than terminal,
while Uniform/Gaussian benefit from early candidates. Recommend comparing a
parameter-free entropy-weighted probability mean (w proportional to1-H,
normalized H; equal fallback at zero total weight) and latest-clean-plus-terminal
equal mean on saved logits. Both are proposals, not implemented/evaluated.
Use one rule across corruptions, no tau/threshold fitting, paired transitions
against terminal and equal mean. Merely repairing Background's mean loss would
hypothetically raise macro gain from+0.5646pp to about+0.7428pp, still below1pp.
Freeze a supported candidate before conditional seeds1/2. See
[proposal and limits](gsd_trajectory_selection_20261011.md).


## 2026-10-11 - Common-horizon development focus (user decision)

[User decision/Run/Open] Prioritize the14 non-Background corruptions sharing
10 reverse steps. The user points out that selecting30 steps specifically for
Background assumes corruption identity at inference; Background repair is no
longer the next development objective or candidate-selection requirement.
Preserve and report the existing Background/all15 legacy results separately.
On the existing full-data seed0 trace, macro14 terminal/minimum entropy/equal
mean are64.960060/65.700972/65.755962% (+0.740912/+0.795902pp vs terminal).
Use one shared label-free policy across14; per-corruption reporting must not
become corruption-specific inference routing. These are macro14 development
results, not all15 improvements or demonstrated unknown-corruption deployment.
No horizon/model/code/raw-artifact change or new inference. Entropy-weighted
averaging remains a proposed offline candidate, with no tau/threshold selected.
See [updated decision and limits](gsd_trajectory_selection_20261011.md).

## 2026-10-11 - Entropy-weighted macro14 screen reviewed

- [Run/Inference] The fixed `1-H` normalized-entropy probability mean scores65.7270% versus terminal64.9601% (+0.7670pp), but the equal probability mean scores65.7560% (+0.7959pp). Direct pairing: entropy weighting corrects26 examples and breaks36 relative to equal averaging, net -0.0289pp. Do not choose it over the equal mean on this evidence.
- [Open] Does the modest equal-mean benefit repeat on seeds1/2 under the locked common10-step, macro14 protocol? This is still repeatability on development data, not independent generalization. Keep all15/Background records intact.
- [Open] Same-cost terminal-vote controls, causal online stopping, and B1 latency remain unmeasured. These policy analyses do not reduce denoising runtime. No tau or corruption-specific routing is approved.
- [Artifact] Full paired report: `..._ingested/macro14_policy_analysis_v2/analysis.json`, with per-corruption and per-example CSVs; source nested archive SHA-256 `1711d875d190e79e207f13960e97c131d12410541a1b6e8bbb1bbe176cf31ec7`.

## 2026-10-11 - Sampling-consistency follow-up questions

[Open/Inference] Can two input sampling views distinguish useful clean trajectory candidates better than entropy alone under a fully frozen classifier? Compare a predeclared normalized H+JS selector and equal eight-view mean against existing four-view mean, plus terminal voting with matched classifier-pass count and measured total cost. Reject the mechanism if consistency adds no benefit beyond voting. Shared wrong predictions (6,461 macro14 examples) show agreement alone is insufficient. Saved run has no decoded probe geometry, so new views require a new Colab run; no launch or implementation yet. A separate prepared-input prediction may add error diversity, but its gain is unmeasured. See `gsd_trajectory_selection_20261011.md` for exact evidence and sources. ModelNet40-C remains development data; conditional new seeds are repeatability, not independent generalization.

[Open/2026-10-11] Before implementing sampling consistency, specify and verify an external FPS view construction that genuinely changes sampled points at fixed1024 count and shared normalization while preserving classifier/token code and original A-view RNG. Attribute sampling diversity to Bahri et al. (WACV2025), confidence/augmentation consistency to MEMO (NeurIPS2022), and JS consistency precedent to AugMix (ICLR2020); do not attribute our H+JS selector formula or novelty to those works. Full source mapping is in `gsd_trajectory_selection_20261011.md`.

## 2026-10-11 - Sampling-consistency implementation gates

- [x] [Code/CPU] Reference titles, exact inspired components and unvalidated synthesis boundary recorded in `gsd_sampling_consistency_20261011.md`.
- [x] [Code/CPU] Deterministic external A/B sampling, frozen-state/RNG checks, six policies, same-trace terminal8 control and paired analyzer implemented;66 targeted CPU tests pass.
- [x] [Code/CPU] Hash-verified source snapshot and append-only Colab continuation prepared without Git writes; existing21 notebook cells preserved.
- [ ] [Open] User-run Gaussian140 smoke: inspect complete ZIP, native FPS start/indices/diversity, state/provenance/coverage and actual resource use. Source/archive identity is pinned in the implementation handoff.
- [ ] [Open] After smoke review, execute the separate macro14x280 seed0 pilot; compare H+JS against H alone, equal eight-view mean, existing four-A mean and terminal8 voting. No GPU result exists yet.
- [ ] [Open] If a policy is supported, freeze it before conditional seeds1/2; use independent evaluation for generalization. Acquisition runtime is not B1 policy latency; no early-stop/speed claim.


### 2026-10-12 - Sampling provenance closure

- [x] [Code/CPU] Standalone analysis rejects missing/changed checkpoint, config, labels and selected data identities; specification is tied to source delivery.67 targeted CPU tests pass.
- [x] [Code/CPU] v2 delivery validated by CRC/SHA and extracted CPU preview; notebook updated only in the new section, old21 cells preserved.
- [ ] [Open] Review complete Gaussian140 native CUDA smoke ZIP before macro14x280 pilot. Accuracy, B1 latency and seed stability are still unmeasured. See `gsd_trajectory_implementation_20261011.md` for the current v2 SHA.

## 2026-10-17 - Current next gate and new-agent context

- [x] [Code/CPU] Sampling-consistency v2 source delivery, Colab cells, strict
  CPU artifact analyzer and provenance checks are recorded. This does not
  mean the CUDA method has been validated.
- [ ] [Open/Run] Has the user-run Gaussian140 seed0 sampling smoke completed?
  First inspect current result handoffs. If present, validate its ZIP, source
  identity, native FPS starts/indices, view coverage/diversity, RNG/buffer and
  model-state invariants, then review outcomes and resources. If absent, the
  next action remains running only the new sampling-consistency preflight,
  Gaussian140 smoke and packaging/download cells in the prepared Colab
  notebook.
- [ ] [Open/Run] Consider the separate macro14×280 seed0 pilot only after
  smoke review passes. Compare the locked H+JS selector, H-only selector,
  equal eight-view mean, existing four-A mean, and matched eight-pass terminal
  voting control. Do not tune on labels or corruption identity. Reject any
  claimed consistency mechanism that does not add evidence beyond the controls.
- [Open] No sampling CUDA accuracy, matched latency, online B1 early-stop,
  seed replication, or independent-dataset generalization is yet recorded.
  The full-trace trajectory mean's +0.5646pp is below the user's +1–2pp goal
  and includes a Background regression; do not describe it as achieving that
  goal.
- Handoff and copyable fresh-agent prompt:
  [new agent handoff](new_agent_handoff_20261017.md). Keep the 2026-10-11
  pre-run notes below as historical records rather than deleting them.


### 2026-10-19 11:46 UTC — active r9 setup gate

[Open] Complete fresh r9 Drive consent (localTTY94406), verify actual mount,
resume suspended monitor70119/63241 and run Cells3–10 in order. Cell1/2 passed
with known fastrlock deferral only. Then restore unchanged v7 assets and exact
four pinned native binaries, pass CPU proof, verify Drive/local immutable
evidence, rebind remaining scope to r9 and request its single >60min GPU-phase
approval. No new accuracy inference; r9 preserved. See recovery note.


### 2026-10-19 12:33 UTC — r9 consent gate passed

[Run/Open] Fresh r9 consent/mount/Cell3 verified; supersedes11:46consent gate.
Same70119/63241 now runsCell4. Next validate preparemarker, archive mount/loss
ZIPs onactualDrive and localroundtrip, finishCells5–10, restore unchangedv7
assets/four pinned natives and passCPUproof. Then request single >60min
approval for r9v2scope70b19135…e8aa6c. No new accuracy or teardown.


### 2026-10-19 12:40 UTC — r9 archival gate passed

[Run/Open] r9mount andr8loss bundles nowactualDrive/localSHA/CRC/memberverified;
supersedes pendingbackup12:33. Cell4/native/toolchain setup remainsrunning.
Retain pip versionconflict warnings and require final actualimports/nativeGPU
checks and pinned-nativeCPUproof before longphase approval. No model reruns.


### 2026-10-19 12:53 UTC — r9 native progress

[Run/Open] Cells4–7 exactwrapper+actualmarkers verify; native partialZIP
668852b7…83be677 is Drive/localverified. Cell8 running, then9/10 and actual
nativeGPU/data/checkpoints remain. Exactpinned4binaryrestore and unchangedCPU
proof still required before r9v2 longGPUapproval. Same70119/63241 preserved.


### 2026-10-19 13:03 UTC — r9 setup gate passed

[Run/Open] All10cells/nativeGPU/data/checkpoints and fullsetup Drive/local
archive verify. Next complete assetsrestore91c680d6…27baef then exactpinned
4native restoration927abd09…692a5e/unchangedCPUproof and archive roundtrip.
Only after reviewable readiness request single >60min r9v2 researchphase
approval. Acceptedsource/CNPN/13DGCNNcorruptions retained; no new accuracy.


### 2026-10-19 13:13 UTC — sole remaining launch gate: r9v2 approval

[Run/Open] r9ten-cellsetup, fourpinnednative restoration, extraPointNeXt
dependency/exactlegacyScanasset,8strictCPUloads/6sourcebindings/no-build/CUDA
uninitialized/DDIM5/35 andfinalDrive/localproof/readiness allpass. No new
accuracy. Supersedes earliertechnicalsetup/CPUgates. Requestoneexplicit
65–90min/shared120min approval for r9v2scope70b19135…e8aa6c; afterreplysave
activation thensmoke63ffe4ee…6d2e72/independentvalidation before remaining
e304d301…83da18. Reuse13completeMN_GSD, wholeOcclusion/LiDAR freshseed0/newRNG
boundary. Same70119/63241 retainsr9; no shutdown. See reviewableplan/recoverynote.


### 2026-10-19 15:10 UTC — fresh DGCNN GPU smoke gate passed

[Run/Open] All4smokejobs/408predictions/8batches pass independentstate/RNG/
source/preprocessing/logit/receipt checks. User authorization4c2c4854…a4b139
is smoke-only, max1800s; fullphase70b19135…e8aa6c remainsunapproved.
Accepted rawZIPs/evidence/binding areactualDrive/localverified. No all15
accuracy yet. Reuse acceptedfreshsmokes after explicitfullphaseapproval via
transparent cross-scope admission with identicalsource/assets/configs, no
need to repeat solely for authorizationfileidentity. Remaining4fulljobs/59386
predictions andMN13+2 composition stillopen; same70119/63241 retainsr9.
See [smoke acceptance](gsd_multibackbone_dgcnn_smoke_20261019.md).


### 2026-10-25 — external reproduction provenance after citation audit

[Paper/Code/Inference/Open] See the [bounded15-work citation audit](3dd_tta_citation_reproduction_audit_20261025.md).

- [x] Attempt Google Scholar title/Cited-by and preserve actual responses and limitations.
- [x] Verify actual3DD references and distinguish author-reported new-backbone runs from exact reproduction.
- [x] Extract five later3DD rows, source rows for allthree datasets when present, and per-corruption fingerprints.
- [ ] Locate an independently auditable rerun of original3DD Point-MAE using matching paper assets; none found within this search.
- [ ] Obtain GSDTTA DGCNN3DD-specific hyperparameters, checkpoints, arrays, seeds and raw logs.
- [ ] Obtain Uni-Adapter3DD baseline code, selected step settings and asset hashes; shared authors/newVLFM/B1/search prevent exact original reproduction inference.
- [ ] Resolve paper severity/aggregation and data bytes: supplementGaussianσ.03 supports5, but explicit table-level label and author-array identity remain unavailable.
- [ ] Quantify corruption-draw variability only under fixed assets/protocol if separately requested; do not claim it explains the residual source gap.
- [ ] Complete inaccessible full-text numerical review for SA-P2SB, SAR denoising and robotics bin-picking if primary texts become available.

Repeated PG/LN/SATOR source fingerprints and LoTT's all-severity57.6/59.3 row
remain provenance-unspecified. Equal means are not proof of reuse or independent
reruns. No GPU/runtime work or further experiment was launched.

### 2026-10-25 — broader source families and numerical reporting provenance

[Paper/Code/Run/Inference/Open] [Expanded16-publication audit and tables](pointcloud_tta_reporting_audit_20261025.md).

- [x] Expand beyond3DD citations:823reported macro observations,128source rows,77paired reporting cases; native metrics and cohorts retained.
- [x] Locate SVWA CurveNet source64.0 (suppTable3p3) and CloudFixer full15Point-MAE53.70; both close to own ModelNet source rows.
- [x] Distinguish explicit inherited rows from author-reported reruns and unknown execution provenance; trace MATE64.3→SMART58.9→PG58.90.
- [x] Audit PointCache/BayesMM shared48row fingerprints and7/8term averaging; preserve14arithmetic flags beyond rounding allowance.
- [ ] Resolve remaining ScanDGC5.1174pp source gap toSVWA and source-training/checkpoint differences underlying other literature families; no causal attribution yet.
- [ ] Obtain baseline-specific SATOR/MAMVI execution history, assets and logs for changed PG/LN/SVWA values.
- [ ] Resolve LN-TTA generic MATE[17] prior-result attribution versus starred rerun flags for each method, including newer-than-MATE baselines.
- [ ] Clarify SMART compact/detailed single-/double-star source and adaptation variants where table presentation compresses different reproduction extents.
- [ ] Resolve original CloudFixer versus CF-O identity under GSD's plainCloudFixerlabel; do not infer variant from numerical closeness.
- [ ] Obtain author clarification/raw reduction evidence for PointCache/BayesMM14displayed-mean inconsistencies and unknown copied-versus-rerun provenance.
- [ ] Extend bounded discovery to unassessed TTAC/TMLR candidates if requested; no fabricated classification entries for PCoTTA or unrelated tasks.

A source-family match does not establish exact original3DD/GSDTTA reproduction.
No new runtime or accuracy experiment followed this literature review.
- [ ] Reconcile the released Point-MAE source's actual training regime with original MATE classification-only versus joint-trained sources. Our MN53.6899/CF53.70 family versus3DD57.6=MATEJoint is a checkpoint-training hypothesis, not demonstrated identity or a causal explanation.

### 2026-10-25 — reliability conclusion and causal limits

[Inference/Decision/Open] [Final interpretation](tta_accuracy_reliability_conclusion_20261025.md).

- [x] Record why source-family matches weaken a blanket local-evaluation failure explanation, while preserving case-specific open gaps.
- [x] Distinguish documented protocol/reporting heterogeneity from unverified universal corruption regeneration.
- [ ] Establish quantitative random-draw effects under a fixed protocol only if a separate experiment is requested; none measured here.
- [ ] Resolve remaining local/paper asset and preprocessing differences before claiming exact reproduction or declaring every local setting correct.

This conclusion adds no GPU work and does not change peer agents' authorizations.

### 2026-10-25 — paired source / original3DD reporting view

- [x] Publish all reviewed numerical papers' source-only and reported3DDaccuracy together with our selected4head/2dataset references;147settings in the [paired table](source_only_3dd_all_papers_20261025.md).
- [x] Include eleven supplementary source observations omitted from the earlier main823-row extraction, retaining original evidence IDs and protocol distinctions.
- [ ] Full15ScanPoint-MAE source/original3DD pair remains absent from the selected accepted-study inventory; no new GPU work is launched by this table request.

### 2026-10-26 — Agent B sensitivity duration gate cleared

[User report/Run/Open] Explicit “Tamam onaylıyorum” authorizes unchanged
plan4f633535…9289c1 and cumulative19800s cap. Approval is physically identical
in ownVM andDrive (SHA2f3e2a4f…5313da); sameA100/16-loadCPUproof verified.
Calibration submitted05:53UTC via52794. Remaining gates: actual label-free
calibration/parity;14-job smoke and measured original timing; independent
development acceptance/freeze; new140-ID/dataset three-seed confirmation.
No new accuracy or universal superiority claim; task/runtime closure unapproved.


### 2026-10-26 — Agent B runtime recovery gate

[Run/Open] Calibration independentlyaccepted, noGPUrepeatneeded. r1/r2/r3
A100assignmentslost; no newaccuracyrun, latestserver0assignments. Macsleep
logsproveCLIsupervisiongaps; serverterminationcauseunknown. Awaituserconfirming
Macawake/stable, thenfresh10-cellsetup+exactnative/assets recovery. Existing
5.5happroval staysvalid; carry155.866607sspent, notpre-seal155.460578s.
See sensitivitynote and recovery_20261026/runtime_recovery.json.


### 2026-10-28 — Agent B r4 Drive-consent gate

[User report/Run/Open] UserdirectsnewVMandcontinuation; r4A10080GBHighRAM
serververified, monitor5314live. Cell1restart/reconnect andcell2Python3.8.20
passed (onlyknownfastrlockdeferred). ActualDriveOAuthscreenopened; userconsent
needed, TTY37218awaitsconfirmation. No concurrentnotebookexec. Existing19800s
approvalvalid;155.866607sspentcarried byreviewednewplan14033563…c4d42.
Next: authTTYEnter→cell3retry→cells4–10→exactnative/assets/freshCPUproof→
CPUrecoveryinstaller→14jobsmoke. New9+existing5localanalysischecks pass;
ModelNetlabel.npy andnewactualstageartifactsremainpending. Noaccuracyclaim.


### 2026-10-28 — Agent B sensitivity development active

[Run/Open] Actual14jobtechnicalsmokeand56rawZIPs/4physicalcachesaccepted,
Driveconsent/setup/recoverycomplete. 32all15developmentjobsrunningfrom15:48UTC
inownr4/monitor5314. Registeredloss/rate/pchoicesunchanged;3oldbaselines
reusedwithparity. Post-smoke1105.891987sspent;manualconservativeprojection
19743.614653s<=19800scap. Next: retrieve/acceptallnewdevelopmentrows,freeze
oneglobalspectralcandidateandCcomparators,thenregistered140-ID/dataset,
3seedconfirmation. Noall15newaccuracy/superiorityclaimyet.


### Agent B sensitivity gate — 2026-10-28 17:49 UTC

[Run/Decision/Open] Development accepted all19trial rows/152raw ZIPs/30physical
caches; freezeCS calibratedL2rho.1,matchedC,tunedCeta=gamma.03,actualoriginal3DD.
Development C56.7857%,CS55.3452%,original55.2381% is selection evidence only.
New140IDs/dataset×three seeds×all15/fourheads confirmation is now running inr4
through5314; existing19800s campaign approval unchanged. Must verify rawDrive/
local archive plus180physical caches, exact freeze and object-cluster inference
before any confirmatory ranking. Universal or original3DD superiority is unproven.
See guidance_component_sensitivity_study_20261025.md for exact evidence.


### Agent B numerical failure gate — 2026-10-28 19:43 UTC

[Run/Open] Confirmation is failed/partial (20complete,slot20numericalfailure,
21–23unrun), superseding the earlier running gate. StrongC .03/.03 failed
ModelNetseed2Backgroundbatch1 before classifier on nonfiniteXYZ. Preservefailed
raw f5868702…be5e,originalproducer/ledger/log and180physical caches first.
Reviewedremaining-onlynewoutput continuation21–23 fits existing19800s cap;
neverrerun/replace20 or alter parameters. Needfailure-aware source/ID/RNG/Drive
analysis of complete paired grids; tunedC's three-seed endpoint is unavailable.
Complete-only validation/acceptance must not be weakened or falsely claimed.
See current sensitivity study note and confirmation_numeric_failure_diagnosis.json.


### Agent B finite sensitivity campaign recorded — 2026-10-28 20:35 UTC

[Run/Decision/Open] Resolved: all24slotsrecorded(23pass+numericfailed20),
remaining21–23complete,92full/4failedZIP/180physicalNPZ/source/state/ID/RNG/
Drive-localacceptance. CompleteCS/matchedC/original3seedcontrastsvalidated;
tunedCfullendpointlegitimatelyunavailable,notpendingautomaticrerun.
Originalwholepolicy+.8016ppvsCS withconditionalpositiveCI; matchedlossablation
+.0516ppforC withCIcrossing0. No universalChamfercausality/equivalenceclaim.
Openbutunrun: fullbenchmark/severity/seedgeneralization, exactfirstinvalidtensor/
objectdiagnosis, andnewmatched-rategrids(CS.03notcovered); requireseparatescope.
No scheduledGPUresearchremains; r4and5314liveuntil explicitcompletion+close
authorization. See guidance_component_sensitivity_results_20261028.md.


## Agent B runtime closed after accepted campaign — 2026-10-29 local / 2026-10-28 22:04 UTC

[User report/Run/Decision] The user authorized closing the completed campaign and
recording its results: “Colab oturumu kapatıp sonuçları knowledge dosyalarına
ekleyebilirsin”. Monitor5314 exited0 at22:02:52.511932UTC, then the explicit CLI
stop targeted `tta-guidance-components-a100-20261028-r4` (A100 High RAM,
endpoint `gpu-a100-hm-euw4a0-3s9zrjduwd03k`). A fresh server inventory by22:04:19UTC
returned `No active sessions found on server.` The exact server release timestamp
is not available. Four existing Drive-roundtrip archives were rehashed locally
before teardown; all bytes/SHA-256 matched `final_local_verification.json`.

Accepted scientific status remains `accepted_partial_confirmation_with_numerical_failure`:
23 successful jobs plus preserved numerical failure20. No retry, replacement,
new GPU work or changed metric/inference occurred during closure. Campaign time
remains14836.554263s under the19800s approved cap. Original whole-policy mean
53.763889% versus C+S52.962302% does not establish universal or isolated-loss
Chamfer superiority; the matched C−CS interval still crosses zero. No scheduled
GPU work remains. This entry supersedes prior live-runtime/monitor statements;
future generalization or failure diagnosis remains separately scoped.

[Accepted results](guidance_component_sensitivity_results_20261028.md) ·
[Closure evidence](../result/preparation/guidance_component_sensitivity_20261025/recovery_20261028_r4/runtime_closure_20261029.json). Scientific source remains
`8169271c9058995e8dc128062848a253baa13f10` plus the unchanged sealed snapshot;
closure documentation starts from operator HEAD `03416e8`.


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


## Shared thesis integration and Agent B selected outcome — 2026-10-30

[User report/Code/Run/Decision] User authorizes necessary completed agent work
on origin/thesis-integration, preserving main/upstream and peer/user edits.
Selective Agent B import retains code/tests, accepted reports, compact evidence,
negative/null outcomes and the tuned-C numerical failure. Operational dumps
remain on its source branch. Integrated345CPUtests and7extrafixtures pass;
no GPU/model rerun. See [scope/manifest/limits](thesis_integration_agent_b_20261030.md)
and [standing publication prompt](thesis_integration_workflow_20261030.md).


## Point-MAE / ModelNet comparison rechecked from raw heads — 2026-10-30

[User report/Run/Code/Inference] Independent17ZIP SHA/member/CRC/protocol/paired
initial-state check and direct readout recount reproduce three phase tables.
Development terminal CS−C+.857143pp becomes probability-mean tie; this earlier
positive observation must not be omitted. First confirmation seed1 terminal
CS−C+1.238095pp but three-seed mean−.063492pp. Latest calibrated confirmation
terminal−.222222pp,probabilitymean+.047619pp; latestCSmean−originalterminal
+1.142857pp is a distinct whole-policy/readout comparison. No count/arm/source
mismatch found; no new GPU or universal no-bug claim. See
[phase-by-phase correction and evidence](pointmae_guidance_comparison_recheck_20261030.md).


## 2026-10-30 — Probability-mean optimal depth/rate operating point

[User report/Code/Open] Does a bounded original-Chamfer depth1–10 search and
local/style/p retuning improve reserved-ID probability-mean accuracy versus
originaldepth5/default? [Design and precise next gates](chamfer_depth_tuning_study_20261030.md).
CPU code/source checks pass; freshColab setup, actual CPU/native asset proof,
final controller freeze and whole >60min phase approval precede research.
Background35 stays fixed; report macro14/all15 and full costs. Three seeds
repeat256objects, not768independent units. No accuracy conclusion exists yet.

[Run/Open] 2026-10-30T12:40:21.602463+00:00: depth-study setup, actual native/CPU strict load and
physical Drive/local proof now pass. The next required gate is one explicit
whole-phase duration approval (estimate2.6h,10800s measured active budget),
then technicalsmoke→development→frozen confirmation. No accuracy evidence yet.

[User report/Run/Open] 2026-10-30: user duration approval is now recorded
for unchanged plan3d6e42db…1e8a6. R1 unexpectedloss preceded research; r2
setup/reverification is the current next gate, not another duration question.

[Run/Open] 2026-10-30T14:25UTC: r2 canonicalcells1–7/Drive pass;
cell8 nativeGPU phase active, then cells9/10 and fresh r2 CPU/Drive proof.
User reaffirmed longphase authorization; monitor31219/hostawake43955 active.
No researchGPU result yet; see current study record for transport recoveries.

[Run/Open] 2026-10-30T14:45:31.040203+00:00: R2 all10setup/freshCPU/Drive proof and
3technicalsmokes now accepted independently locally. Remainingregistered
depth/rates/fraction/confirmation campaign running since14:44UTC, sole31219;
next gate is accepted finalraw/physicalcache analysis, not morepermission.
No optimaldepth or retunedaccuracy conclusion yet. Runtimepreserved.

[Run/Open] 2026-10-30T15:21:02.903277+00:00: all10depth endpoints accepted; defaultPM
selects8/9 on128dev objects/seed0;16newrate jobs active. Confirmationpending.
Backgroundnegativecontrol varies despite verifiedsameinitialcache/RNG/35steps;
sourceatomicAdds make nativeaccumulation variability plausible, not isolated.
Reportmacro14 and native repeatability limit; do not invent a cache/codebug.
Current source/plan/approval unchanged. See detailed depthstudy note/auditJSON.

[User report/Run/Code/Open] 2026-10-30T16:04:57.392066+00:00: numericfailureatN8eta.03/
gamma.003 Backgroundcleanprobeafter5acceptedrates; noall15score forfailed
prefix. Userapprovedexplicitinfeasibilitycontinuation, same32developmentsettings/atmost9confirmationjobs
and10800scap.69tests+realCPUproof/Drive/local pass; remaining
exact10rates resumed16:03UTC insole31219. Unknown/source/ID/transporterrors
stillstop;confirmationneedsfixedall3seeds. Rootcauseofnonfiniteprocessed
candidate remainsunisolated. See fullstudy/partialarchive/amendmentrecords.

[Run/Code/Open] 2026-10-30T16:42:07.533173+00:00: rategridcomplete16newattempts11finite/
5numericinfeasible; exactlocalfractionselectionreproducesN8/N9eta.003gamma.03.
Fractions3of6complete; finalselectedconditions/3seeds256objects remain
pending. N10wasdevelopmentonlyunderpredeclaredmax3conditionconfirmation,
so directN5/N10three-seedheldout superiority isnotestablishedbythisdesign.

[Run/Decision/Open] 2026-10-30 final acceptance: the selected N8/eta=.003/gamma=.03/p=.95 candidate improves all15 PM over N5 by +2.230903pp [1.623047,2.864583] and over default N8 by +1.041667pp [.685764,1.40625] on256 reserved objects/three fixed seeds. All39 accepted reports/five infeasibility receipts,78 comparisons and422 caches reproduce independently. This closes the registered candidate-validation gate, not global optimality, full benchmark generalization or N5/N10 heldout superiority. N10 remains development-only and the development winner had a one-event margin. No further GPU job is pending. Raw and derived Drive roundtrips passed; only owned r2 was closed18:06UTC, with the protected peer still present unchanged. [Accepted results and remaining limits](chamfer_depth_tuning_results_20261030.md).

## Chamfer-only independent guidance variants — 2026-10-30

[User report/Decision/Open] Test sparse real backward, fixed-X semantic KL and
marginal entropy as separate arms, and density-confidence weighted SCD;
exclude spectral/graph calculations. Do these independently improve
probability-mean all15 accuracy or the fresh reconstruction+classifier runtime
frontier on paired objects/noise? Coefficients were frozen label-free;
the accepted original study now gives a small conditional H signal and a sparse speed/accuracy tradeoff; weighted declines. Only independently useful arms may later combine.
Causal confidence/stability early exit remains a future-only test with true
loop exit/compaction and probe cost, not an implemented current intervention.
See [design/evidence](chamfer_guidance_variants_20261030.md).


## 2026-10-30 — literature review and prospective guidance experiments

[Paper/Code/Inference/Open] [Review, source evidence and minimum A/B designs](diffusion_guidance_literature_review_20261030.md).

- [x] Refresh forward-citation search; deduplicate3DD arXiv/WACV identity;
  verify six relevant citing-paper PDF bibliographies and author code pins.
  Record OpenAlex4, SemanticScholar429 and Scholar403; no exhaustive census.
- [x] Reconcile actual17dd87c code with7143ede math audit and accepted fixed/
  sensitivity evidence; preserve23successful jobs plus numerical failure.
  Older approval/run-pending checkboxes below are historical, superseded by
  the Oct28 result/Oct29 closure and Oct30 audit; they do not reopen that work.
- [x] Propose same-schedule sparse backward/style control and sparse semantic
  guidance/sham/readout controls; separate loss, host and inference policy.
- [x] User selected implementation and explicitly approved the original five-hour
  Chamfer-only campaign; it completed in4h42m. Earlier literature-only scope
  is dated history and does not override this later authorization.
- [x] Reserve/hash dev70 and held140 IDs per dataset; label-free coefficients,
  exact paired initial tensors/RNG, source/asset/native and whole-phase budget
  were fixed/verified. No practical noninferiority margin was predeclared;
  sparse's acceptable accuracy cost remains a user choice.
- [x] Verify actual decoder/preprocess/frozen-classifier input gradients and
  exact0H contributions under frozen state/RNG; Point-MAE and later CurveNet
  native gates pass. Discrete FPS/KNN/straight-through derivatives remain
  the existing implemented partial/surrogate derivative, not full differentiation
  through all selection indices.
- [x] Establish all15/macro14, corrected/harmed and140-object/three-seed
  conditional cluster intervals. Three fresh B70 G+B four-head pipeline repeats
  pass; startup/loading/archival excluded, no cache-replay deployment claim.
- [ ] B1/single-head and full15 deployment costs remain unmeasured; no new
  experiment is implied by this open item.

Existing H+JS sampling, entropy-weighted averaging, logit-mean and early-exit
questions remain prior local proposals; this review does not mark them newly
invented, implemented or experimentally validated.

## 2026-10-30 — accepted variants and alternate source-model control

[Run/Code/Decision/Open] Original H changes four-head MN+.3254pp, Scan+.0833pp
(CIs conditional; no multiplicity correction); sparse loses1.3571/.9683pp
while G+B inference pipeline costs fall about21%. Weighted accuracy declines
and KL intervals include0. [Full accuracy/cost scope](chamfer_guidance_variants_results_20261030.md).
The user requests only H on Scan with a stronger alternate source model.
CurveNet was selected from historical source-only52.0711%; its native gate
passes2100rows/30probes, fixedlambda3.15388558. Six matched C/H workers on the same140IDs/three seeds completed. Primary
CurveNet probability mean55.6667→55.9048%,+.2381pp conditional95%CI
[-.1587,+.6349]; all three seed deltas are positive but the interval includes0.
Four-head+.1944pp and PointNeXt+.4127pp are secondary. This is explicitly
posthoc/exploratory, not a fresh independent confirmation. New source+Scan calibration is a package, not pure
teacher-quality causal attribution. No spectral guidance or combined method.
After all required studies+Drive/local evidence complete, the user explicitly
authorizes closing only our exact owned session without another question;
peer/unknown sessions remain protected. [Current evidence](scan_curvenet_entropy_followup_20261030.md).

[Run/Decision] Yukarıdaki CurveNet running durumu güncellendi:13worker,
49head/90cache tamamlandı; CurveNet birincil+.2381pp CI[-.1587,+.6349],
fresh G+B maliyet+%8.5572. Mevcut test kapsamı tamamdır; yeni benchmark,
yöntem birleşimi veya source-model taraması başlatılmadı. Nihai Drive ve
sahipli oturum kapanış kaydı son arşivleme adımıdır.

[Run/Decision] Bu kapsamın deney, nihai Drive/local arşiv ve sahipli Colab
kapanış adımları tamamlandı (19:34:46UTC doğrulama). Peer'e işlem yapılmadı.
Açık kalan bilimsel sınırlar140nesne/3seed, keşifsel CurveNet CI0,
fullbenchmark/B1/tek-headdeploy ve yöntem birleşimlerinin test edilmemesidir;
bunlar mevcut görevin bekleyen GPU işi değildir.
[Nihai teslim](chamfer_guidance_final_handoff_20261030.md).

## 2026-10-31 — next requested audit and literature work

- [x] Link all reviewed methods/paper references to actual independent
  implementations, heldout accuracy/CI, timing and untested status in
  [the consolidated index](chamfer_guidance_methods_results_20261031.md).
- [x] Retain actual frozen0fd/95 core scripts and historical phase/native/
  calibration/analysis orchestration as byte-identical SHA-inventoried audit
  copies, separate from later integrated code. No raw/credentials published.
- [x] Prepare a short [current-branch starter prompt](chamfer_guidance_audit_literature_handoff_20261031.md).
- [x] Audit actual executed revisions for defects affecting results; demand
  file:line, affected-source/archive and a minimal CPU falsifier. Finding no
  defect is a valid outcome; intentional paper transfer is not itself a bug.
- [x] Refresh primary literature/3DD forward citations and author GitHub evidence;
  propose at most3new frozen-model Chamfer-only-compatible accuracy/time ideas.
- [x] Prepare the saved audit and proposed minimum experiments for presentation before production changes
  or GPU execution. Existing spectral exclusion/mean/frozen-state and peer
  runtime protection remain in force. No new GPU phase is authorized here.

## 2026-10-31 — Frozen N8 transfer prepared; new GPU results pending

[User report/Code/Run/Open] User requests promoting necessary accepted depth code/knowledge and testing only N8/eta=.003/gamma=.03/p=.95 on other source models and ScanObjectNN-C. daaa709 is already retained by latest origin/thesis-integration8dca857, so previous integration is a confirmed no-op. New isolated branch experiment/chamfer-depth-transfer-20261031 prepares original-Chamfer8/35, fixed probability mean clean2/4/6+terminal and9/18/27+35, both datasets/four independent heads, no parameter search or global baseline-default change.

[Code/Run] Entry point, immutable eight-job controller, CPU raw validator and source/native/eight-head preflight operators are prepared. General CPU suite491passed/61explicit skips/399subtests; pinned NumPy1 physical/campaign suite134passed; independent post-fix review60tests passes and clears two acceptance-gate regressions. Original sampler/archive math is unchanged. No real native/model transfer result yet. Full-data historical comparisons mostly cover only seed0 and different protocols; candidate-only transfer cannot establish global optimality.

[Run/Open] Owned A100 HighRAM tta-depth-transfer-a100-20261031-r1 / endpoint3ttqahttkpsyl completed canonicalcell1 restart/reconnect andcell2 Python3.8.20 check (only known deferredfastrlock failure). Real Drive account consent is pending in the user browser/CLI78954. Auth-aware monitor48454 andhostawake13547 remain live, no parallel kernel probes during authorization. Proposed full2468/581objects/all15/three-seed phase is estimated5–6h with8h conservative cap; scope/duration decision and actual setup/CPUproof remain pending. Previous10800s GPU approval is not reused. [Current study](chamfer_depth_transfer_study_20261031.md).


## 2026-10-31 — Frozen N8 transfer: reduced first phase

[Decision/Run/Open] See [current study](chamfer_depth_transfer_study_20261031.md). Drive mount independently passed10:02:57UTC. First phase is140existingIDs/dataset/all15/four heads/seeds0/1/2, fixed8/.003/.03/.95 and PM; expected30–50min/55min cap. Earlier full-data8h proposal remains unapproved; no automatic continuation.

- [x] Accepted old depth code/knowledge already integrated at daaa709, retained by8dca857.
- [x] Freeze transfer source and exact existing140-ID cohorts; verify actual Drive mount.
- [x] Finish canonicalcells3–10 and actual native/data/checkpoint verification (10:39UTC).
- [x] Retrieve strict eight-head CPU proof/Drive roundtrip; bind actual140-cohort plan9154038b and task authorization45ba8935 (10:44UTC launch).
- [x] Accept both technical smokes and all six bounded candidate jobs;8/8accepted, no failure/retry,2412.154642s.
- [x] Independently validate32headZIPs/454caches/1800researchshards/76jointCIs and historical whole-policy comparisons; preserve null/negative cases and no global-optimum/full-benchmark inference.
- [x] Persist fullraw andderived Driveroundtrip/local evidence; selected integration code/records prepared with verified combined-tree checks.
- [ ] Confirm transfer on full data or a newly reserved cohort before a global baseline/optimality claim; no automatic GPU continuation.
- [ ] Resolve current owned-runtime completion-and-close permission separately; Driveroundtrips already complete.

[Code/Run/Paper/Inference/Open] Completed audit/report preparation31Oct:
[findings and minimum prospective designs](chamfer_guidance_implementation_literature_audit_20261031.md).
144raw heads/4320batches reproduce scores and conditional CIs;304physical
caches and two sealed source ZIPs reverify. No confirmed result-invalidating
implementation defect; no universal no-bug/native-Jacobian claim. Remaining
questions: do wrong-X anchoring or per-object update tails cause harm, and can
semantic capping or gradient forecasting improve the matched accuracy/cost
frontier? Neither candidate is implemented/approved/run. Scan object-pool
availability must be reconciled across all existing study manifests before
claiming another object-disjoint confirmation. No peer-runtime operation.

## 2026-10-31 — shape latent follow-up

- [x] Audit LION encoder/global/local/decoder contracts against official code;
  distinguish clean global conditioning from noisy global state.
- [x] Recount the old decoder-only control and preserve its small/null effect;
  avoid inferring the 3DD authors' motivation from final decoder code alone.
- [x] Search older knowledge/history/notebook/result names for the user's dual
  trial; recover9Aug source, record failure to bind the exact old run.
- [x] Inspect real cached shape samples with SHA/ID checks and qualify the
  missing clean-reference and posterior-statistics limits.
- [x] Review LION/DPS/PSLD/DAPS and recent2026L-DPS/CLAMP; save a report with
  bounded global proposal and clean-estimate guidance as unimplemented ideas.
- [ ] Recover command/source/artifact for the older global-diffusion result
  if an external archive becomes available; no need to repeat the same search.
- [ ] Determine clean-global oracle headroom and fixed-h vs conditional-h
  compatibility under matched encoder noise/preprocessing.
- [ ] In a separately scoped experiment, determine whether a single bounded
  clean global proposal adds value over anchor-only and matched C, and measure
  the complete runtime. Neither this nor a longer guided global run started.

[Report and limits](shape_latent_tta_research_20261031.md). Radius0 freezes
style; global-off plus projection-off is the required C bypass. Initial z is
corrupted, so an anchor may block repair. No target-label/routing shortcut,
production implementation, launch or publication is authorized by this note.

### Shape-pilot authorization update — 2026-10-31

[User report/Code/Run/Open] Later user approves starting tests, superseding
the preceding report-only state for this bounded phase. [Execution note](shape_latent_tta_study_20261031.md).
- [x] Implement fixed five-arm N8/B35 pilot, CPU tests, independent review and
  full guided-transition/cap mutation proof; preserve unchanged default path.
- [x] Seal recoverable source/IDs and55min whole initial research budget;
  create own named A100, verify Cell1/sameVM hardware/reconnect.
- [x] Complete canonical setup/Drive/native/checkpoint proof and five GB32
  technical arms before the64-ID/all15/seed0 pilot.
- [x] Retrieve raw/physical caches and verify paired outcomes/source/state/RNG,
  separate decoder/anchor/prior effects, measured runtime and exposed-ID limits.
- [ ] Obtain task-complete+close permission before any runtime teardown.

### Shape pilot acceptance — 2026-10-31

[Run/Inference] [Results](shape_latent_tta_results_20261031.md) supersede setup/
pilot-pending statuses above.
- [x] Complete ten-cell setup, native/checkpoint proof, five technical arms
  and fixed64/all15/seed0 pilot; preserve administrative failure and reuse.
- [x] Independently verify150rawbatch/30physicalcache/source/state/RNG/PM and
  matched globalnoise; retain negative/null outcomes and timing limitations.
- [x] Test fixed proposal versus anchor:0pp; guided3 versus anchor+.104167pp,
  CIincludes0; no general gain versus original-style N8 reference.
- [ ] Before another solver/grid, identify clean-z oracle headroom and h-z
  compatibility; differentiate radius-induced perturbation from useful prior.
- [ ] Multiple diffusion seeds, unseen confirmation, other datasets/heads and
  matched fresh/replay timing remain untested, not implicitly authorized.
- [ ] Obtain explicit task-complete+close permission for own live r1.

### Clean-z oracle follow-up authorized — 2026-10-31

[User report/Decision/Open] [Recorded before launch](shape_latent_oracle_pilot_20261031.md).
- [x] Preserve preceding null results, h−z hypothesis and four-arm interpretation.
- [ ] Verify clean/corrupt object mapping and paired posterior/encoder RNG.
- [ ] Run only small four-arm pilot after CPU/native/source gates.
- [ ] Recount all paired outcomes and inspect clean-z benefit versus h compatibility.
- [ ] Decide further work with user after results; no automatic full-data phase.

### Clean-z oracle pilot accepted — 2026-10-31

[Run/Inference/Decision/Open] [Results](shape_latent_oracle_results_20261031.md)
supersede preceding clean-z/pilot-pending statuses only for this fixed host.
- [x] Verify same original-ID slices/asset identities and common Gaussian
  posterior/diffusion noise; preserve both physical prepared inputs and RNG.
- [x] Complete four-arm64/all15/seed0 pilot after GB32 gate; no full data sweep.
- [x] Recount raw PM/source/state/posterior/anchor/cache; all matches remote.
- [x] Find clean-global headroom: B−A+4.0625pp, C−A+2.1875pp, conditional95%
  above0; clean input is oracle information, not deployed-TTA validation.
- [x] Separate conditional reencoding: C does not exceedB; mismatch explanation
  and compatibility-guidance necessity remain unproven.
- [ ] Determine a clean-data-free way to obtain useful global information;
  no radius grid, additional solver, seed or full-data run authorized by result.
- [ ] User decides continuation after reviewing results; operational prior off.
- [ ] Explicit task-complete+close permission needed for live new oracle r1.

[Run/Failure/Open] Latest oracle runtime status supersedes live-r1 items above:
15:20UTC server inventory empty after raw retrieval; no agent teardown.
- [ ] If later requested and authorized access exists, copy the locally sealed
  derived/source/operator capsule to Drive and verify roundtrip; raw backups
  already complete. Browser Drive permission was denied, no workaround.
- [ ] Resolve unexplained runtime disappearance separately; no cause claimed.

[User report/Decision] User says local results are sufficient and no further
Drive connection is needed. Extra derived-copy recovery is user-deferred;
stop browser/Drive work. Completed raw/local acceptance remains authoritative.

### Clean-data-free global direction research — 2026-10-31

[User report/Run/Inference/Open] [Report and candidates](shape_latent_clean_free_research_20261031.md).
- [x] User requests continuation after oracle results; start literature and
  existing-artifact analysis, superseding only the earlier await-decision item.
- [x] Separate diagonal posterior mean/scale change: aggregate W2² mean share
  97.8677%, physical proofs/self-check/recount pass; no accuracy attribution.
- [x] Inspect seven primary papers and distinguish transferred ideas from
  missing measurement/training assumptions; keep operational global prior off.
- [ ] Select/finalize first method: recommended single denoise→global-mean
  refresh, original posterior noise retained, AE-only control; unimplemented.
- [ ] Measure whether proposed direction is better than ordinary VAE cycle
  toward clean mu; clean target remains diagnostic only, not inference input.
- [ ] If supported, measure matched Point-MAE PM accuracy and whole two-pass
  cost; no clean-label gate/radius tuning or unseen-confirmation claim.
- [ ] Test local denoiser conditional-energy direction only as separate
  candidate; calibration, timestep weighting and noise independence unresolved.
- [ ] Any fresh GPU phase needs concrete source/setup/budget gates; no new
  runtime or benchmark is implied by this report. Existing local raw sufficient;
  do not reconnect Drive for the previously deferred extra copy.

### Matched posterior refresh pilot accepted — 2026-10-31

[Run/Inference/Decision/Open] [Results](shape_latent_refresh_results_20261031.md)
supersede the preceding pilot-pending items.
- [x] Fresh canonical10setup, strictCPU source/native/data/checkpoint gates.
- [x] Complete32GB technical and64all15three-arm pilot within631.3478s/3300s.
- [x] RawDrive+localSHA/CRC;90batch/30common/30posterior/90selected physical
  state/source/RNG/probe/final/readout independent exact recount.
- [x] Mean+.833333pp, posterior+.3125pp; all95%conditional intervals include0.
- [x] Posthoc direction versus AE-only/oldcleanmean, no clean data in proposals.
- [ ] Any reliable gain across seeds/unseen objects remains unproven; no auto run.
- [ ] End-to-end two-pass deployment timing and native repeated-control variance
  unmeasured; current replay numbers cannot establish a speed advantage.
- [ ] User decides whether weak signal justifies continuation; global DDM off.
- [ ] Preserve own runtime until explicit task-complete+close authorization.

## 2026-10-31 — Proximal pilot handoff: execution remains pending

[Open/Code/Run] The current five-arm global DDIM pilot has no GPU result. See [the complete new-session prompt](shape_latent_proximal_handoff_20261031.md). Own replacement A100 tta-shape-proximal-a100-20261031-r1 is live; Cell1/2 and uploads completed, with only the user-deferred Cell2 fastrlock failure. Python/Drive/Cell3–10/strictCPU are pending. Fix the outside install wrapper's stale old-session assertion before deployment. The new four-by-32 distance/cluster-bootstrap summary is also pending. Baseline/global-off remains operational; prior refresh results are already published1bacabf. User requested continuity through a fresh Codex session, without runtime teardown.

## 2026-10-31 — Proximal study completed; no automatic expansion

[Run/Inference/Decision/Open] [Accepted result](shape_latent_proximal_results_20261031.md)
supersedes the preceding pending gates.
- [x] Same VM canonical setup and strict CPU deployment; stale wrapper assertion fixed.
- [x] GB32 technical smoke and fixed four-corruption32/five-arm pilot under one2400s cap.
- [x] Drive+local raw and independent physical vector/state/source/RNG/PM exact recount.
- [x] Clean-z distance, six paired object-cluster contrasts and per-corruption outcomes.
- [x] Preserve negative/null/oracle limits and observed smoke/pilot numerical variation.
- [ ] Reliable unseen/seed-stable baseline benefit remains unproven; no auto new run.
- [ ] End-to-end two-pass cost and native repeat variance remain unmeasured.
- [ ] Keep own runtime until explicit task-complete plus close authorization.
Final archival is accepted; publication verification and receipts are linked in the completed result record.

## 2026-10-31 — Clean-z condition gradient, fresh literature audit

[Paper/Code/Inference/Open] [Report](shape_latent_gradient_research_20261031.md)
reprioritizes prior clean-free candidate B; no new method/GPU run.
- [x] Inspect10primary full texts, explicit conditional-gradient equations and
  pinned Diffusion-TTA condition→prediction→MSE code with byte identities.
- [x] Separate CWGF condition-gradient idea from its full LCM/known-A pipeline;
  distinguish learned ANaLOG heads, P2L condition variable and SDS detach.
- [ ] Register a bounded conditional-energy direction diagnostic: detached
  baseline h* versus corrupted h_d, matched(t,epsilon), independent held-out
  bank, shuffled controls, finite-difference/frozen-state/RNG gates.
- [ ] Establish that direction carries clean-z information; no per-example
  oracle objective/selector/step tuning. MSE gain alone is insufficient.
- [ ] If supported, implement global clean-estimate Jacobian transport and
  matched fresh-baseline accuracy/cost study; schedule/weights/budget unselected.
- [x] Recheck runtime: CLI19:47:53UTC reports no active session. We did not
  close it; supersedes preceding keep-live/pending-close operational items.
- [ ] Native repeated-control variance and unseen/seed-stable gain remain
  unresolved; previous conditional bootstrap omits numerical repeat variance.

## 2026-10-31 UTC / 2026-11-01 local — Conditional pilot completed, objective still open

[Run/Inference/Decision/Open] [Accepted result](shape_latent_conditional_results_20261031.md)
supersedes preceding pilot-pending gates.
- [x] Both encoder-z and final-SCD-z starts, shared detached h*, fixed none/
  prior3/guided3 controls, same h0/noise/anchor/frozen model/own-z PM readout.
- [x] Canonical10/strictCPU and actual small CUDA derivative tests; failures
  retained and completed firstpass reused byte-identically in recovery.
- [x]32objects/fourcorruptions/seed0; Drive/local raw874-file physical acceptance,
  PM/latent independent exact recount and all seven object-cluster contrasts.
- [x] Measure clean-z MSE/cosines separately from accuracy; both final guided
  outputs farther than their starts, all accuracy intervals include0.
- [x] Observe existing technical/pilot native repeat differences; no extra run.
- [ ] A gradient/integration that reliably improves clean-z recovery and frozen
  classifier accuracy remains unproven; this prototype is not default.
- [ ] Pure conditional-energy small step without global prior may isolate the
  weak direction from DDIM drift; unimplemented, no coefficient/grid selected.
- [ ] Seed/unseen confirmation and full deployment cost/native repeat variance
  remain unresolved. No automatic GPU continuation.
- [ ] Runtime remains protected until explicit task-complete plus close consent.

## 2026-10-31 21:34 UTC / 2026-11-01 local — Scope question resolved; runtime closed

[Run/Inference/Decision] [Final conditional record](shape_latent_conditional_results_20261031.md).

- [x] Explain60.9375% versus42.96875% using the same old accepted predictions:
 64/all15 →64/same4=45.703125% →32/same4=42.96875%; current firstpass matches
 the aggregate. Keep both subset scope and native repeat limits explicit.
- [x] User explicitly requested closure of the completed task. Own conditionalr1
 CLI stop and server absence verified; monitor85488 stopped. Supersedes the
 earlier protected-runtime/pending-close item for this exact session.
- [x] Existing raw/source/operator/derived and publication receipt backups
 verified before closure; original dirty source worktree preserved.
- [ ] A useful clean-z gradient/integration remains unproven. Pure energy steps,
 additional seeds, unseen/full-data confirmation and native repeat diagnosis
 remain possible future work; none was launched or selected here.


## 2026-11-01 — Two-pass full z+h reencoding completed

[Run/Inference/Decision] [Accepted results](lion_reencode_results_20261101.md).
- [x] Full first N8/Background35, second3, no tuning;12CPU contracts/review fixes.
- [x] Canonical10/native/data/weights/strictCPU and physical CUDA32-ID technical gate.
- [x] Independent64/all15/seed0 acceptance; first PM60.5208, second58.0208, pooled59.5833%; no demonstrated gain.
- [x] Cycle-only and archived clean-z posthoc diagnostics: z MSE−5.14%, no accuracy benefit; no h pointwise claim.
- [x] N5/N8 second-pass depth tested; no gain. See [accepted follow-up](lion_reencode_depth_results_20261101.md).
- [ ] z-only/h-only/anchor separation, cost-matched longer single chain, repeated seeds/unseen validation and entropy weighting remain unrun.
- [x] Record reencode-r1 absence in the later2026-11-01 kernel/server probe; no teardown by this agent, cause unknown. See2026-11-05 closure appendix.


## 2026-11-01 — N5/N8 second-only replay

[User report/Code/Open] [Authorized follow-up](lion_reencode_depth_20261101.md).
- [x] Exact archived posterior/noise/RNG reference replay,7CPU contracts and review fixes.
- [x] Strict deployment and32-ID N3 replay/N5/N8 technical acceptance; strict numerical replay failure preserved, v2 physical gates and fresh N3 control added.
- [x]64objects/all15 N3/N5/N8 results, independent local raw recount and second-only cost; no gain.
- [ ] Extra seeds/unseen/multiplicity-aware confirmation remain outside this request.

[Run/Decision] N5/N8 horizon gate is now complete; [accepted follow-up](lion_reencode_depth_results_20261101.md) supersedes older unrun-N5 entries. Remaining z-only/h-only/anchor/fixed-noise/seed/unseen/entropy questions remain unrun. No runtime closure permission.

## 2026-11-01 — Spectral global/style distinction resolved

[Code/Run/Inference/Open] [Audited history](shape_latent_spectral_guidance_audit_20261101.md).

- [x] Confirm real local-spectral→conditioning-z derivatives and completed
  local-SCD/style-spectral routing pilot; do not label it global diffusion.
- [x] Confirm legacy dual_sync global update code; global Jacobian cut/noisy
  conditioning and missing run-bound accuracy remain explicit limitations.
- [x] Separate old spectral routing, later C+S, projection replication and
  recent epsilon-MSE global guidance outcomes; no cross-protocol ranking.
- [ ] A clean-estimate/global-Jacobian-correct spectral global-guidance accuracy
  experiment is not established by these records. No new GPU run selected.
- [ ] Separate h/z loss success still needs matched standard-SCD/style-off,
  gradient-scale and accuracy controls. Pure energy/no-global-prior isolation,
  reliable clean-z recovery and unseen transfer remain open.

## 2026-11-01 — Smooth h:SCD/z:spectral routing delegated for future execution

[User report/Proposal/Open] [Handoff](scdh_spectralz_agent_handoff_20261101.md),
[bounded plan](scdh_spectralz_search_plan_20261101.md).

- [x] Prepare readable startup prompt, actual code/baseline reconciliation,
  loss/profile/rate mapping, finite grid and paired controls for another agent.
- [ ] Next agent: implement opt-in route with CPU/source guards, prepare a new
  owned runtime/canonical setup and concrete source/asset/ID/budget manifest.
- [ ] Record explicit whole-phase GPU approval if expected >60min; draft2–4h
  is not an approval. No scientific technical/calibration run started here.
- [ ] Execute label-free calibration, fixed M/style-rate screen and local-rate
  refinement, then gated frozen stage-disjoint confirmation and honest timing.
- [ ] Test gain against operational SCD and matched-local SCD/style-off before
  claiming spectral-z contribution; smoothing/M/rates not presumed optimal.
- [ ] Preserve raw/failure/Drive receipts; no automatic global-prior/full-set/
  beta/graph-family expansion or runtime teardown.


## 2026-11-04 — Decoded physical spectral follow-up

[Code/Run/Open] [Fixed follow-up](decoded_physical_followup_20261104.md).
- [x] Strict manifest/backend/full-repeat/terminal-frame measurement support;492CPUtests/1skip and independent review.
- [x] P0all three pairwise process repeats; controlled allgatespass, legacyfails includingordinaryfull/full.
- [x] P1H8/full transfer96/96pass on8new mechanism IDs×four corruptions×three checkpoints.
- [x] P2mixed-origin exact-frame oracle64rows;42clean-CDincreases, including1actualGPUFcounterexample; failedCPUreconstruction remains explicit. Exact curvature/permutationcontrols passed.
- [x] Complete raw/derived Drive/local validation and integrate necessary evidence/code as45fad1d;500CPUtests/1skip accepted.
- [ ] Applied accuracy, unseen/multiseed confirmation and eigenfree speed remain gated future work.


## 2026-11-05 — Reencode study knowledge closure

[Run/Code/Open] [Accepted results and dated lifecycle appendix](lion_reencode_depth_results_20261101.md).
- [x] Preserve original N3 versus fresh replay N3/5/8 scope, PM/terminal/pooled results, CI and native-repeat limits.
- [x] Link final Git/Drive publication receipt and record the subsequent session-not-found/empty-inventory probe without attributing a cause.
- [ ] z-only/h-only/anchor/fixed-noise controls, entropy weighting and additional-seed/unseen confirmation remain unrun for this reencoding method.
No new Colab or model operation; older live-runtime statements for reencode-r1 are historical.

## 2026-11-05 — Lowband halfmix: CPU ready, Colab not allocated

[Code/CPU/Open] [Study and resume contract](gsd_lowband_halfmix_study_20261105.md).
- [x] Separate worktree/branch fromd5869c2; preserve peer H5 work.
- [x] True hard100/200, whole eigenspace boundaries, every-batch basis archive,
  prepared physical frame, full decoder gradient and clean-PM-only .5SCD.
- [x] Actual local/style update-norm probes and fixed-alpha reducer;514CPUtests/
  1skip, independent review68focused tests and isolated-graph self-check.
- [x] Freeze4calibration/16pilot IDs excluding582previous stage IDs.
- [ ] Allocate own A100: HighRAM503 and three Standard precondition refusals;
  no owned runtime/monitor, no setup/scientificGPU. Preserve peers.
- [ ] Canonical10/strictCPU/native FD/projection/frozen-state/fresh-process
  numerical gates, complete24ratio/M calibration and frozen source/alpha manifest.
- [ ] Five-arm all15/s5/seed0/B2 pilot, PM/terminal object-cluster analysis,
  aliases, fresh timing/peaks, complete SHA-verified Drive/local raw archives.
- [ ] Guidance accuracy/speed/repeatability remain unmeasured. Prior Background
  instability is unresolved; CPU passes do not establish native equivalence.

[User report/Decision] Wait for the user's session-availability notice before
any further allocation/setup/GPU work. Code preparation/publication continues.

## 2026-11-05 — Remaining GSD mechanism campaign (own H5 runtime)

- [x] Prepare/review opt-in H5 captures, frozen clean-free CPU features and posthoc set-oracle analysis; no fitted/applied reliability q.
- [x] Prepare/review default-off prior/SCD/update boundary trace; preserve baseline/default equations and record timing/scheduling limitation.
- [x] Reconcile comprehensive H1–H8 matrix and completed52condition spectral-z inventory; peer halfmix remains independently held.
- [x] Recover own A10080GB after unexplained setup-only r3 loss; canonicalcell1/reconnect and Python3.8.20 proof.
- [ ] Receive human new-VM Drive account consent, canonicalcell3–10/native/data/checkpoint proof and strictCPUdeployment. All task GPU phases already user-authorized.
- [ ] Execute3H5captures and independent real-artifact acceptance/oracle/repeat-floor analysis; cluster by8originalobjects, no rowwise significance.
- [ ] Sequential native trace/shared-state, graph/decoder transfer and eigenfree-heat technical tests; applied H2/H5/H6/H7 only if predeclared preceding gates survive. Mark blocked/unavailable distinctly from completed or falsified.
- [ ] Verify all required raw/derived Drive/local archives, publish necessary accepted outcomes, then close only own runtime under latest conditional instruction.

[Current status and exact next action](h5_reliability_study_20261105.md), [minimal remaining tests/gates](gsd_comprehensive_test_matrix_20261105.md). No new scientificGPU/accuracy evidence yet.


## 2026-11-07 — publication readiness priorities

[Inference/Open] [Evidence-based assessment](publication_readiness_20261107.md). This is a review, not a GPU authorization or cancellation of peer halfmix.
- [x] Reconcile completed same-host component controls, repeated seeds, ModelNet readouts and Nov6 mechanism results; older missing-control checklists are historical for those exact scopes.
- [x] Recheck TEDM primary section4/Eqs8–9 and separate attribution from algorithmic originality.
- [ ] Quantify timestep diversity versus fixed single-step and compute-matched terminal voting; use saved logits where available and label posthoc selection.
- [ ] Confirm frozen current N8/PM policy on full cohorts and independently unexposed conditions, preserving exposure history, native-repeat uncertainty and per-corruption harm.
- [ ] Measure full deployment costs and evaluate a corruption-identity-free horizon before unknown-corruption claims.
- [ ] Determine institution/advisor thesis requirements and target venue scope before a submission decision; no universal accuracy threshold or acceptance guarantee.


## 2026-11-07 — new guidance hypotheses after feature-history recovery

[Inference/Open] [Candidate report and closest methods](guidance_lion_candidates_20261107.md). Research proposals only; no implementation selection or GPU launch.

- [x] Recover historical `use_4d_gft` source and distinguish XYZ graph/four-channel signal; correct the unused-feature premise.
- [ ] Recover the exact old four-channel numerical run receipt if it exists; failure currently remains user-reported.
- [x] Check the symmetric-trimmed proximal algebra on synthetic CPU point sets; no model guarantee.
- [ ] Establish saved tensor coverage and native repeat floor before update/correspondence diagnostics.
- [ ] Test whether feature-assisted matches outperform XYZ, constant/shuffled feature and geometry-only soft matching; reject if the feature has no usable signal.
- [ ] Test cheap clean-latent correction against full, style-frozen and schedule-matched sparse-zero controls; measure total latency and paired accuracy, not backward count alone.
- [ ] Only if cheap corrections work, assess whether NN/trim turnover predicts approximation error sufficiently for adaptive refresh.
- [ ] Investigate feature-only causal-PM semantic correction only with teacher/error, geometry, cross-head and cost controls; lower priority.
- [ ] Lock any surviving method before exposure-aware all15/multiseed/transfer confirmation and closest-prior comparison. No novelty or publication claim yet.

## 2026-11-07 — Standalone Nov4–5 test inventory published

[Run/Code/Inference/Open] [Full inventory](gsd_hypotheses_test_inventory_20261107.md) distinguishes this study's local H1–H4 labels from the later comprehensive campaign.
- [x] Synthetic sparse/Huber/DDIM/toy-decoder and implementation witnesses.
- [x] H1/H2anchor/surface directions over392states/group; superiority unestablished.
- [x] H3lambda0/1:784converged solves and objective descent; uniform graph worse on cohort.
- [x] H4finite lift/actual scheduler,109supplement and56component timing records; identity-lift assumption fails.
- [x] Preserve failed VJP/API/launcher/analyzer attempts, unarchived supplemental intermediates and lost unsealed runtime state; complete missing matrix slots and record authorized closure.
- [ ] Exact VJP in the preparation eval backend: failed, finite differences do not close it.
- [ ] This standalone method's disjoint-validation full trajectory/PM/classifier and B1/B32 end-to-end cost.
- [ ] This standalone method's ScanObjectNN/backbone transfer, calibrated confidence and wider graph/strength search.
- [ ] Implement and validate final physical refinement or decoder-aware lift before deployment claims.
These open items are scoped to this standalone proposal at Nov5 closure. The separately completed Nov6 shared-state classifier/native/heat diagnostics remain in their own accepted records; no completed global test is marked unrun by this list.


## 2026-11-07 — PM hard-lowband halfmix bounded tests complete

[Run/Inference] [Accepted result](gsd_lowband_halfmix_results_20261107.md).
- [x] Own canonical standardA100 setup,807CPUtests/2skip,source/native seal.
- [x] True hardM100/M200,complete boundary eigenspaces,all-batch retained bases;
  actual rank100–223/200–235;no M100/M200 filter aliases in240operators.
- [x] Full-decoder FD gates,504independent projection checks,frozen24ratios/M.
- [x] Allfivearms on16newIDs/all15,s5/seed0/B2;separate5fresh timing jobs.
- [x] Raw/Drive/localbyteSHA and33run/136actualcache/10nativeELF acceptance.
- [x] Preserve failed native repeats and allcontrols; pilot remains descriptive.
- [ ] Native deterministic repair/independent repeat: zero-guidance gate fails
  30/120pilotB2cases/13corruptions. Small PM differences are not causal proof.
- [ ] No full/unseen/multiseed confirmation or default promotion established.

M100171/240 vs half0169 (+.8333pp,CI[-.8333,2.5]);M200166/240 vs half0169
(-1.25pp,CI[-2.9167,.4167]);cost about23%above operational. No new alpha/ID
search or conditional GPU expansion. Source and artifact identities in report.


## 2026-11-07 — LION guidance mechanisms (new sequential pilot)
[User report/Code/CPU/Open] See [owned runtime and staged evidence](lion_guidance_pilot_20261107.md). User authorizes all necessary GPU tests without further permission. Questions remain unproved: (A) can direct clean-latent bidirectional Chamfer proximal updates between exact backward steps improve total cost at matched PM accuracy; (B) does the fourth scalar improve geometry-only correspondence beyond beta0/shuffled controls; (C) can past-only PM feature repair improve over the same grad-enabled zero-step readout? Native repeat/equivalence gates precede attribution; small exposed cohorts cannot establish generalization.


## 2026-11-07 — LION guidance pilot outcome
[Run/Inference/Decision] [A/B/C results](lion_guidance_pilot_results_20261107.md): these locked settings did not qualify for wider validation. A/B both22/32 acrossallarms, with native failures14/16 and11/16pass; C48/64allarms,32/32conditional-readoutpass. Feature matching changes≈25–28%choices in CPU archived-tensor recomputation, causal-feature191/192steps accepted, but neither increases observed accuracy. This is not proof that every setting fails. Remaining research questions require a new explicit statistical/reproducibility design; no warmed/deployment/noninferiority/256×3 result exists. No default promotion.

### 2026-11-07 — full M100 confirmation running

[Open/Run] [Full study](gsd_lowband_full_study_20261107.md): do the pilot's
+2.50pp vs operational and+.8333pp vs half0 persist over2468/all15/s5? Frozen
>=1pp plus positive paired95%objectCI determines conditional separate
ScanObjectNN-C/Scan-trainedPointMAE stage. Native repeat gate still fails;
full observed improvement alone cannot establish isolated GSD attribution.
No full score yet; owned runtime/monitor retained and all partial/failed data
must remain archived.

[Run/Open]17:13UTCfull-studyfirst64-IDshardaccepted: M100621/960 vs
operational629/960(-.8333pp),half0619/960. No completefull result;39fixed
shardscontinue, externalgate remainsnull. Nativecausalattributionstillunresolved.

[Run/Failed/Open]18:39UTCownruntime lost with2fullpairedshards+thirdM100/
control preserved(3cache8inference). r2StandardA10040canonicalsetupatDrive
consent; do notrerunacceptedjobs/reset48hclock/weakenidentitygates.
Fullbenchmarkincomplete; conditionalScanstageunrun.


## 2026-11-07 — current bounded PM M100 screen

[Open] Can actual larger-batch A10080GB execution complete617/2468 official test
objects, all15/s5 and allthree matched arms within the four-hour whole-phase cap?
[Protocol](gsd_lowband_quarter_fast_20261107.md). CPU batching/tails are verified;
measured throughput, batch-specific frozen alpha and GPU comparison are pending.
No additional accuracy expansion follows a nonpositive completed617 contrast.
Small gains remain descriptive while native-repeat failures are unresolved.


[User decision/Open,2026-11-07T21:22UTC] Quarter617 work is WAIT_USER after cell10
CLI connection loss. No new remote action until a user command; actual cell10
execution and current runtime state remain unknown. The original four-hour
clock is not reset. See the dated quarter incident note for preserved state.


[User decision/Run/Failed/Open,2026-11-08] Fresh quarter-screen A100 High-RAM
allocation was rejected after authorized stale local-process cleanup. No VM or
monitor exists for r4; exact quota/entitlement cause is unknown. Await a user
command before another allocation/fallback. Fixed617 GPU tests remain pending.
See [retry record](gsd_lowband_quarter_fast_retry_20261108.md).


[User decision/Run/Open,2026-11-08] Explicit r5 retry supersedes earlier waiting
state. Own High-RAM A10080GB allocated; first canonical cell/reconnect pass.
Drive consent then remaining canonical setup, measured feasibility,384-row fresh
calibration and617 screen remain pending within07:08:21→11:08:21UTC. On a new
Colab session/connection failure, wait for a new user command before recovery.


[Run/Failed/User decision/Open,2026-11-08T07:37UTC] R5 hit the same CLI connection
error at fresh Chamfer cell6 after EMD passed. WAIT_USER again; no new remote
inspection or retry until a user command. Runtime state and cell6 execution
unknown; no scientific screen started. Existing r5 deadline11:08:21UTC unchanged.


[User decision/Run/Open,2026-11-08T08:52UTC] Live r5 continuation was explicitly
authorized and audited safe: two idle kernels, no active build. Supported local
REQUEST_TIMEOUT60 and fresh CLI succeeded on Chamfer; PointNet++ pending. No
proof of permanent transport repair or native numerical stability. Same fixed
budget/617 protocol retained, no new runtime or hidden clock reset.


[User decision/Run/Open,2026-11-08T10:05UTC] User removes the global time window
and requests the comparison. B32 resource selection is accepted; old time-fit
failure remains historical. Fresh alpha/technical gates and exact617/all15/three
arms remain mandatory; no method/numerical/archive guard is waived.

[Run/Code/CPU/Open,2026-11-08T11:12UTC] Owned R6 A10080/High-RAM is the
current comparison runtime; R5 is lost history, unknown/peer sessions protected.
Drive mount independently verified after consent. Canonical2 has only authorized
fastrlock0.8.4 failure, separate Python3.8 verification passes;3–10 serial gates
remain before deployment. R6 CPU fork independently reviewed,16core+4bootstrap+
5native+33consumer checks and40-job simulation pass. Fixed stale R5 output paths
before any deployment; all10 sealed staging inputs uploaded to R6. No old alpha/
cache reused; fresh64/384 calibration and617/all15/three arms still pending.
See gsd_lowband_quarter_comparison_r6_20261108.md for exact identities/current state.

[Run/Accepted/Open,2026-11-08T12:03UTC] Current R6 canonical10+deployment and
fresh64/384 B32 calibration are Drive+Mac accepted; alpha1004398.3843101977745
frozen. FD/actual41tail pass. Native repeat gate fails29/30 B32 batchcases
(control-within0/6,live0-within0/6,cross1/18); operationalSCD itself drifts.
This remains unresolved and forbids causal attribution from small gains.
Predeclared617/all15/three-arm descriptive screen now begins with bounded
40 transfers/Drive+Mac pre-ACK validation; no accuracy-based scope/weight change.
Current source918780b; compact receipts knowledge/evidence/gsd_lowband_quarter_fast_20261108_r6/.

[Run/Failed/Open,2026-11-08T12:35UTC] R6 screen stopped at shard001_half0
independent physical-basis loss1e-6 gate, despite worker success andsealed
DriveZIP. No617completion/no128paired; first64partial only. Diagnose actual
failedwitness beforefix; acceptedBG~8.7 makesFP32batchsum ULP~9.54e-7, but
precisionhypothesis notconfirmed withoutfailedcase. No relaxedgate/newGPUretry.
Runtime retained, failedarchive/journal/source preserved; see ownedR6 record.

[Run/CPU/Running/Open,2026-11-08T13:56UTC] Explicit posthoc validator-v2
admission now passed genuine Drive+Mac checks for all six completed jobs;
old v1 failure remains unchanged. Same-r6 screen resumes with34 remaining
workers, no completed-worker rerun, all scientific assets/alpha/cohort/B32 fixed.
Require all40 v2 receipts/617 paired objects and final raw rehash before a final
accuracy conclusion. Future v2 failure remains a hard stop; connection trouble
remains WAIT_USER. Native repeat instability is not solved by comparator repair.

[Run/Partial/Open,2026-11-08T14:09UTC] First128 paired objects: operationalSCD
andM100 both1250/1920=65.104167%;half01236/1920=64.375%. Primarydelta0pp,
conditional95%CI[-.885417,+.885417]; pilot+2.5pp has not replicated. Continue
fixed617, no stopping from partial coverage. Thirdshard M100 running; native
uncertainty and original v1 rejection remain. See currentR6 record and v2partial128.

[Run/Partial/Open,2026-11-08T14:32UTC] Current192 paired objects supersede
the128 interim as latest coverage: SCD1861/2880,M1001860,half01845;
M100-SCD−.034722pp, conditional95%CI[-.729167,+.659722]. No operational gain
established. Continue fixed617; original-v1 and native failure caveats remain.

[Run/Partial/Open,2026-11-08T14:53UTC] Current256 paired objects: SCD andM100
both2528/3840=65.833333%,half02513=65.442708%; primary0pp,95%conditionalCI
[-.572917,+.572917]. Testcoverage10.372771%, fixed617 notfinished. Continue
unchanged; no+2.5pp replication or native-stability claim.

[Run/Partial/Open,2026-11-08T15:11UTC] Latest320 paired objects:
SCD3176/4800,M1003173,half03158; primary−.0625pp,conditional95%CI[-.5625,.4375].
Still no operational gain; continue fixed617 with unchanged failure caveats.

[Run/Partial/Open,2026-11-08T15:34UTC] Latest384 paired objects:
SCD3745/5760,M1003740,half03726; primary−.086806pp,conditional95%CI
[-.538194,.364583]. Six all15 shards accepted, no gain; continue fixed617.


## 2026-11-08 — full macro14 efficiency outcome

[Run/Decision/Open] Frozen macro14 speed/noninferiority gates pass at 27.6721%
less time and −0.0492pp accuracy; independent full raw recount accepted.
[Report](lion_guidance_macro14_results_20261108.md). Same-trace N8 terminal
is 64.896388%; PM adds 1.241607pp, with no terminal-only N8 timing measurement.
Background N35/all2468/seed0 is separately running; preserve macro14 primary
conclusion when reporting an all15 extension. Additional seeds, an unguided
attribution control, corruption-independent horizon, held-out generalization
and algorithmic novelty remain open; this integration authorizes no new GPU phase.

[Run/Partial/Open,2026-11-08T15:55UTC] Latest448 paired objects:
SCD4438/6720,M1004426,half04410; primary−.178571pp,conditional95%CI
[-.610119,.238095]. No gain,169 objects remain. Legacyflags2/newv2error0 in
secondcounterfactualcase; originalv1/native29/30 caveats persist. Continue617.

[Run/Failed transport/WAIT_USER,2026-11-08T16:11:46UTC] Supersedes continue617
as immediate action: consumerexit3 on ACK007_M100 HTTP503. No further Colab
CLI/retry/reconnect/allocation until a new user command. Runtime/monitor kept;
existing controller16:14 waits at3-unACKed safeguard. Mac31 receipts/30ACKed,
448 paired objects only; pending M100 rawf2690b46 physically preserved. No512/
617final analysis. Recover pendingACK/consumer on same work before duplicate
GPU consideration, only after user command. CurrentR6 note gives exact paths.


## 2026-11-08T16:26:31.628374+00:00 — completed all15 extension; remaining research questions

[Run/Decision/Open] Requested all2468/all15/seed0/B128 scope is complete and independently accepted. Macro14primaryPASS; all15 accuracy-margin FAILS (delta−.2863pp,95%[−.4727,−.0972]), with Background−3.6062pp. [Finalreport](lion_guidance_all15_results_20261108.md). No automatic new phase/default promotion. Open: explain Background behavior and negative PM−terminal effect under the fixed N35 policy; unguided attribution; repeat-seed and held-out generalization; matched terminal-only N8 latency if needed; corruption-independent horizons. A future changed Background policy would need a separate frozen validation, not relabelled all15 evidence.


## 2026-11-08T17:15:39.099364+00:00 — common-horizon request completed

[Run/Decision/Open] BackgroundN5terminal/tunedN8terminal/N8PM/cheapN8PM now accepted and common-policyall15 recomputed: cheap−PM−.013506pp/95%[−.180983,.153971],27.673026%less time, allthree same-marginchecksPASS. [Report](lion_guidance_uniform_horizon_results_20261108.md). HistoricalN35/macro14history preserved. Open: severeBackgroundabsoluteaccuracy underfixedN8; repeatseeds/held-outgeneralization; matchedterminal-onlyN8latencyifneeded; unguidedattribution/novelty. Future horizon adaptation must be label-free and separately validated; this result does not authorize a new GPUvariant or silent baseline-default change.


## 2026-11-08T17:36:19.773973+00:00 — per-corruption record and remaining evidence gaps

[Run/CPU/Open] All15×four accuracy/count entries and15×three measured timing entries are now documented, with paired confidence intervals, PM contribution, corrected/harmed counts and source provenance. [Detailedreport](lion_guidance_uniform_horizon_results_20261108.md). Missing items remain explicit: separate terminal-onlyN8 latency; additional seeds/unseen validation; absolute Background repair under fixedhorizon; unguided attribution. Positive/negative corruption cells do not close those gaps. User-authorized runtime shutdown is being coordinated after archival.

[User decision/Run/Closed/Partial,2026-11-08T17:41UTC] Latest action supersedes
WAIT_USER recovery: user explicitly requested coordinated session closure.
Ownr6 archived and stopped0, ownmonitor stopped0, server absence verified;
33 raw archives and shutdown metadata Drive+Mac preserved. No research resume,
ACK emission or newGPU. Latest accepted coverage448/617, primary−.178571pp;
617/final decision/external replication remain unrun. No live runtime to resume;
future scientific work requires a new task. See currentR6 closure record/proofs.

## 2026-11-08 — PM lowband halfmix candidate closed: FAIL

[User decision/Run/Inference] The accuracy-improvement candidate is now closed
as FAIL, superseding earlier continue617/recovery suggestions for this study.
Latest accepted448 objects/all15: M10065.863095% versus SCD66.041667%,
delta−.178571pp,conditional95%CI[−.610119,.238095]. Pilot+2.50pp did not
replicate; no baseline promotion, further GPU continuation or conditional
different-dataset/source-model replication is scheduled. See the
[current disposition](gsd_lowband_quarter_comparison_r6_20261108.md).
617 coverage, repeat-seed evidence and native stability remain missing evidence,
not pending authorized tasks. They prevent a general efficacy/harm claim; they
do not reopen this candidate. The33 archived raw jobs and failed outcomes remain
available for a separately requested future research question. Runtimes stay closed.


[Open] 2026-11-10 — terminal acceleration and LM–PM are now in CPU preparation; [study and fixed32-ID scope](terminal_logit_pilot_study_20261108.md). Actual GPU scheduler/readout/source/native/repeat gates and accuracy/timing remain pending. No full expansion, no auto retry/replacement on loss.


## 2026-11-10 — terminal acceleration and LM–PM pilot answered within bounds

[Run/Inference/Open] T5329/480=68.5417%; P5324/480=67.5000%; T8334/480=69.5833%; P8325/480=67.7083%; P8-PM344/480=71.6667%; P8-LM345/480=71.8750%.
T5→P5 -1.0417pp,95%CI[-3.5417,+1.2500],32.1167%less time; T8→P8 -1.8750pp,95%CI[-4.3750,+0.6250],35.3848%less time; P8-PM→P8-LM +0.2083pp,95%CI[+0.0000,+0.6250]; P8→P8-PM +3.9583pp,95%CI[+2.0833,+6.0417],-42.0284%less time.
[All15/corruption/repeat-specific report](terminal_logit_pilot_results_20261110.md).
The prior pending GPU gates are complete for this fixed32-ID task, not the
full2468-object benchmark. Native floor fails55/80; same-state strict parity
and isolated guidance attribution remain unresolved. One exposed cohort,
seed0 and one VM cannot establish unseen benefit or the −.3pp noninferiority
criterion. Repeat1/2 are operational repeats, not additional inference seeds.
No expansion/default change or automatic next GPU phase is authorized.
Future confirmation, if separately requested, needs a frozen question and
scope; this task ends after archive/publication. Runtime closed under explicit
user authorization; [closure proof](evidence/terminal_logit_pilot_20261110/runtime_closure_20261110.json). Earlier connection-loss WAIT_USER was superseded only by explicit
user reconnect instruction; same restriction applies on a new loss.

## 2026-11-14 — full-test requested accuracy gate closed

[Run/Code] Uniform originalTerminalN5 versus proximalN8PM now complete for all
15corruptions/s5/full2468ModelNet and581Scanmain_split/four frozen heads/seed0.
All60groups/240raws/365880final outcomes independently recounted and cloud
flush confirmed. [Table, counts and limits](fulltest_n5_proximal_n8_results_20261114.md).
No pending GPU approval, result transfer or benchmark cell remains for this scope.

[Open] Multi-seed reliability, native determinism, exact author checkpoint/
Scan corruption-generation parity, separate horizon/reconstruction/readout
attribution and general speed remain open; these results do not close them.
VMr9is retained under separate task-completion-and-close authorization; Drive
was unmounted by final successful flush. No new tests or cleanup authorized
by completion alone. Older pending experiment entries are dated history.

## 2026-11-18 — What evidence would support a CloudFixer claim?

- [x] Verify which citing papers actually tabulate a higher classification
  accuracy and record the access model, adaptation state and arithmetic exceptions.
  [Literature synthesis](cloudfixer_citation_review_20261118.md).
- [x] Compare four-readout PM with its own N8 terminal on full LION data and
  compare accepted LION/XYZ predictions on their exact shared development IDs.
  [Recount and uncertainty](cloudfixer_thesis_readiness_20261118.md).
- [ ] On a locked independent cohort and multiple seeds, does the selected
  policy beat source-only, native single/voted CF, the best prespecified fixed
  readout and equal-budget terminal voting under the same input contract?
  Compare real latency and peak memory. Count harm on clean and difficult inputs.
- [ ] Can the author settings or raw predictions resolve the GSDTTA comparator
  identity and the inconsistent ShapeNet-C average for Uni-Adapter's CF row?
  A Scholar citing-list export would allow a coverage comparison to the
  [recorded index union](evidence/cloudfixer_citation_review_20261118/search.md).


## 2026-11-21 — A/B baseline decision and geometry questions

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

### 2026-11-21 — Gradient-free rotation inside the XYZ chain

- [ ] On distinct source-development objects with known applied rotations,
  does the pre-SCD clean estimate point toward the inverse pose? Compare trimmed
  and index-based rigid fits, an identity arm and symmetry-aware angle error.
- [ ] If the prior supplies insufficient signal, does fixed-budget head-based
  pose selection improve held-out classification relative to matched controls?
  Compare output-only rotation against feeding the same pose into the chain,
  with identical classifier query counts and identical FPS draws.
  [Sources, CPU geometry evidence and falsifiers](cloudfixer_gradient_free_rotation_20261121.md).

- [ ] Compare a single t80 fit, three re-matches on t80, and one incremental
  fit at each of t80/t50/t20. Log GPU latency, nearest-neighbor work, angles,
  and prediction changes under the same total motion budget.
- [ ] For each candidate publish all 15 paired outcomes, clean, non-Rotation
  macro14, repairs/harms, and the worst corruption. Predeclare harm tolerances
  and report whether the held-out evidence meets them.

- [x] Evaluate fixed-t80 direct SCD search with six axis-aligned candidates at each of
  ±15° and ±10°, matched N8 and three Kabsch controls. The 12-object pilot tied N8
  on Rotation, while Background improved only against Kabsch. The
  expansion gate is closed for this candidate. Evidence of a genuine
  independent Rotation gain without a Background loss would reopen it.
  [Verified pilot](cloudfixer_scd_rotation_pilot_20261121.md).

### 2026-11-21 — Background repair with nine denoiser and three classifier calls

[Open] Does observed-anchor reliability outperform uniformly weakening the same proximal pull? Can a stronger eight-step noise schedule or one support-filtered late view repair common-rival errors without harming Rotation or thin structures? Compare shared inputs, tail latency and the combined pose arm against each component. [Evidence, candidate definitions and pilot criteria](cloudfixer_background_guidance_pm_20261121.md)

[Run/Decision, 2026-11-22] The fixed-noise-start experiment and eleven-arm validation are complete. Higher starting noise improved Background terminals without a detected increase in late PM contribution. No method passed all gates. [Results and recovery record](cloudfixer_background_pilot_20261122.md).

[Open] Does the one filtered t10 view beat its count-matched random control on a larger disjoint cohort? Can wider-scale support identify clustered background points while preserving clean thin surfaces and p95 ≤1.10×?


## 2026-11-22 — ScanNet, ScanObjectNN-C and source-specific diffusion

[Paper/Code/Artifact/Inference/Open] [Provenance audit](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md)
confirms CloudFixer PointDA-10 ScanNet is a10class natural-shift domain,
not our15class ScanObjectNN-C. Source-specific PointDA priors and40class
ModelNet40 weights are separate; ScanNet as target does not select a ScanNet
prior. Fresh public Drive inventory25checkpoints/8diffusion includesScanNet,
notScanObjectNN; no evidence of a released dedicatedScanObjectNN denoiser.
Our acceptedScan pipeline pins ShapeNet-all55 LION SHA807f6732…a86c2 and
Scan-specific classifier53f6c2e4…35dac for Point-MAE. No model replacement,
training or GPU test. Dataset ancestry may overlap; disjointness is not proven.
Availability is a dated filename inventory, not weight/training-log validation.


[Run/Decision, 2026-11-22] The larger disjoint filtered t10 validation and k5/k16 SCD test are complete. Three-vote PM did not reach the registered minimum and matched-count superiority remains uncertain. The tested multiscale SCD missed the compact-cluster and Background classification targets. [Decisions](cloudfixer_background_followup_20261122.md).

[Open] Can a prospectively locked single filtered t10 read retain its observed Background benefit and protect remaining corruptions on separate IDs, with its actual one-classifier latency?

[Open, 2026-11-22] The seed-0 baseline comparison on 14 corruptions excluding Background fell by 0.53 pp. Can the single read improve overall accuracy on objects held out from the pilot while preserving performance on the other 14, particularly Density and Rotation, at its measured one-read latency? [Pilot breakdown](cloudfixer_background_followup_20261122.md#tek-filtreli-t10-için-bozulma-bazında-doğruluk).

[User decision/Open, 2026-11-22] Prioritize Rotation. Does single-pass prealignment from surface normals improve held-out N8 classification with acceptable non-Rotation accuracy and p95 time? Compare with known inverse pose (diagnostic), N8 and fixed Kabsch. Keep large-angle wrong-axis selection visible. [Rotation refocus and CPU diagnostics](cloudfixer_rotation_refocus_20261122.md).

[Open, 2026-11-22] At the same t50 clean estimate, does a single confidence-gated whole-cloud PCA rotation propagated to the next state improve paired Rotation accuracy over identity and SCD-based output alignment while preserving clean accuracy, all15 accuracy and latency? [Denoiser-side PCA proposal and geometry evidence](cloudfixer_rotation_refocus_20261122.md#denoiser-çıktısından-pca-ile-yön-kestirimi).


## 2026-11-22 — Multibackbone original CF: completed and remaining gates

- [x] AllModelNet40-C2468×15/s5/seed0 with accepted frozen DGCNN/CurveNet/PointNeXt,
  plainCF/vote1; B64 native/smoke/replay/capacity gates and585rawblock independent
  recount passed. OldL4B32 pilot remains separate; no head/checkpoint/window tuning.
- [x] All15 tables/control modes and oldLIONmatched-head scalar comparisons,
  including Density/Cutout/Occlusion losses, BackgroundPointNeXtrawsource
  superiority and Rotation gains; [complete report](cloudfixer_multibackbone_results_20261122.md).
- [x] Final15originalZIP/source/derivedbundle independently Drive→host SHA/CRC verified.
- [x] Record final official cloudflush, curated thesis publication and explicitly
  user-authorized ownedA100r16close; preserve old-account and peer runtimes.
- [Open] New CF-XYZ N8/K80/t20-t10-t0 baseline on these three heads is unmeasured;
  do not equate it with the oldLIONN8PM2/4/6/8 comparator. No PM-only conclusion.
- [Open] Attribution to prior, preprocessing, optimizer or readout requires matched
  controls/heldout development and independent seeds; no fulltest-selected routing.
- [Open] ScanObjectNN-C transfer can use verified ModelNet40XYZ priorb64841d0...5a5a,
  with explicitly cross-domain protocol and matched Scanheads; no dedicated
  ScanObjectNN diffusion checkpoint was found/released in the audited assets.
  Scan GPU evaluation is outside this completed ModelNet phase.

[Open, 2026-11-23] The paired denoiser-output SCD and PCA comparison is registered. Does the t50 or persistent update satisfy Rotation, clean, and B1 timing gates on 128 previously unused pilot IDs? [Registered study](cloudfixer_rotation_feedback_20261123.md).

[Run/Decision, 2026-11-23] The registered output-rotation pilot is complete. Both PCA placements pass Rotation and speed and miss clean preservation. Direct output-SCD gives no PM benefit. [Results](cloudfixer_rotation_feedback_20261123.md#odak-pilotu-sonucu). On new IDs, can a second geometric check reject clean false rotations after a single t50 proposal while retaining its Rotation gain and p95 budget?

[Run/Decision, 2026-11-23] The reserved all-15 question is answered on a 128-object seed-0 pilot. Both frozen global PCA arms reduced average accuracy despite improving Rotation. A selector that triggers only on likely misorientation would need independent validation to support a general baseline change. [All-15 result](cloudfixer_pca_all15_20261123.md#all-15-pilot-sonucu).

## 2026-11-23 — Yüzey onaylı t50 PCA

- [x] Tek adımlı PCA yolunun seçimini gözlenen yerel yüzeylerle doğrula, diğer 14 bozulmanın hiçbir satırında kayıp olup olmadığını yeniden say.
- [x] 512 ayrı nesnede donmuş kuralı, üç ortak seed, clean ve her 15 bozulmada doğrula. Eşlenmiş farkları ve A100 B1 p50/p95’i kaydet. Her bir non-Rotation satırını koruma koşulu, önceki izin verilen ortalama kayıp ölçütünün yerini alır. [Tekrar sayım, kanıt ve yeni ölçütler](cloudfixer_selective_rotation_20261123.md).

[Open, 2026-11-23] Yüzey onaylı t50 PCA’nın 512 nesne, üç eş seed, tüm 15 bozulma, clean ve gerçek A100 gecikme ölçütlerine etkisi [GPU doğrulama kaydında](cloudfixer_surface512_gpu_20261123.md) izleniyor. İlk genişletme çalışma baseline seçimini değiştirmez.


[Run/Decision, 2026-11-24] 512 nesnedeki doğrulama tamamlandı. Rotation, all-15 ve hız ölçütleri geçti. Dokuz non-Rotation satırındaki düşüş tam taramaya geçişi durdurdu. [Karar ve 15 satır](cloudfixer_surface512_gpu_20261123.md#512-nesnede-doğrulama-sonucu).

[Open] Rotation dışındaki 35 PM kaybının toplandığı dokuz nesnede hangi yüzey yamaları yanlış dönüşü destekliyor? Aynı nesnelerin üçünde Rotation kazancı da görüldü. Gelecek bir seçicinin bu ayrımı ayrı nesnelerde, aynı doğruluk ve hız koşullarında doğrulaması gerekir.

[Open, 2026-11-24] Kullanıcı isteğiyle tüm 2.468 ModelNet40-C nesnesinde sabit t50 adayının PM ve terminal doğrulukları, genel ortalama ve her bir bozulmada tarihsel referanslarla karşılaştırılacak. [Sabit kapsam ve tekrar kullanım protokolü](cloudfixer_surfacefull_gpu_20261124.md)

[Open, 2026-11-24] r34 High-RAM A100 üzerinde her bozulmada B1 ile uyumlu hangi batch_size en yüksek ölçülen örnek/saniyeyi veriyor? Seçim ve gerçek bellek kullanımı tam tarama ölçümleriyle birlikte kaydedilecek. [Donanım ve protokol](cloudfixer_surfacefull_gpu_20261124.md)

[Run] r34 tam test, donanımda batch seçimi ve kapanış tamamlandı. [Sonuçlar ve kaynaklar](cloudfixer_surfacefull_gpu_20261124.md#tam-test-sonucu)


[Open, 2026-11-28] Sabit t50 yüzey onaylı PCA, ModelNet40-C severity 5 üzerinde DGCNN, CurveNet, PointNeXt ve Point-MAE için Rotation kazancını ve all-15 doğruluğunu nasıl etkiliyor? Başlangıç referansında ilk üç head için tam plain CloudFixer var. Point-MAE’de tam on beş bozulma için yerel referansın arşiv kapsamı ayrıca doğrulanmalı. [Adayın tanımı ve Point2Vec kanıtı](cloudfixer_surface_walkthrough_20261128.md) [Uygulama ve karşılaştırma kapsamı](cloudfixer_surface_four_models_handoff_20261128.md).

[Open, 2026-11-28] Aynı nesne, seed ve sabit t50 PCA önerisiyle ham gözlem/t50 normalleri ve vetosuz kontrol nasıl ayrışır? Aynı kabul edilmiş R, yalnız sınıflandırma çıktısına uygulanınca zincir içi geri beslemenin sağladığı kazanç korunur mu? [Kanıtın sınırı ve ayırt edici deneyler](cloudfixer_surface_attribution_20261128.md)

- [Answered, 2026-11-29] ModelNet40 XYZ difüzyon ağırlığıyla plain CloudFixer’ın ScanObjectNN-C şiddet 5 etkisi beş modelde ölçüldü. Dört model iyileşti, Point2Vec 0,68 puan geriledi. [Beş modelin tam test sonucu](cloudfixer_scan_20261128.md#beş-modelin-tam-test-sonucu).

[Open, 2026-11-29] 32 geometri ve dört geç PM okumasında geliştirme kazananı, seçimden ayrılmış 96 nesnede tüm 15 bozulmada ve iki seed'de mevcut baseline'ın dört model ortalamasını yükseltiyor mu? Eşli nesne bootstrap aralığı ve model/bozulma bazında zararlar raporlanacak. [Kayıtlı arama ve erken sonuçlar](surface_grid_pilot_20261129.md)

[Answered, 2026-11-29] Sabit t50 geometrisinde 67 PM ağırlığı arasından seçilen 0,50/0,40/0,10, ayrı 128 nesnede eşit geç üçlünün 0,26 puan gerisinde kaldı. [Arşivde ağırlık seçimi ve bağımsız nesne paneli](surface_grid_pilot_20261129.md#sabit-geometride-ek-pm-ağırlık-taraması)

[Open, 2026-11-29] Önceki 32 geometri × dört okuma sorusu, ortak taramada 54 geometri × 204 okuma olarak güncellendi. Dört model için seçimde kazanmış SCD, PCA zamanı ve PM ayarının etkisi ayrık 96 nesne ve iki seed ile ölçülecek. [Ortak tarama kaydı](surface_grid_pilot_20261129.md#ortak-scd-pca-ve-pm-taraması)

[Open, 2026-12-01] ModelNet40-C’de Point-MAE için plain CF ham tahminlerinin
tam ID kapsamı 14 bozulmada eksik. İlk koşunun ilerleme CSV’si dört bozulmada
tam kapsam bildiriyor. Point2Vec ve PointNeXt’in makale farklarında Rotation
en büyük bileşen. Sabit varlıklarla ve makale koşullarına eşlenmiş kontrollü
karşılaştırma hangi protokol farkının bu açığı açıkladığını belirleyebilir.
[Tam test ve mevcut kanıtın sınırı](cloudfixer_paper_protocol_audit_20261115.md#2026-12-01--modelnet40-c-tam-testlerinde-makale-ve-güncel-baseline)

### 2026-12-01 — ScanObjectNN-C giriş ölçeği ve güncel t50 karşılaştırması

[Open] Temiz Point-MAE ve DGCNN’de dönüşüm kontrolünün kaybettiği doğrular, kayıtlı düzeltilmiş bulutlar ham nesnenin merkez ve yarıçapına geri taşındığında geri geliyor mu? Point2Vec’teki −0,68 puan birden fazla difüzyon seed’inde sürüyor mu? [Arşivden yeniden sayım ve ayırt edici kontroller](cloudfixer_scan_20261128.md#1-aralık-2026--düşük-doğruluğun-nedenleri-ve-tez-baselineı)

[Run, 1 Aralık 2026 21.16 UTC] Yüzey onaylı t50 + geç PM’nin plain CloudFixer’a karşı tam Scan panelindeki farkı beş modelde ölçüldü. Point2Vec −10,61, Point-MAE −8,77, DGCNN −2,42, CurveNet −5,63 ve PointNeXt −8,74 puan. Tek seed’de bu kaybın prior veya yöntem adımları arasındaki dağılımı açık. [Eşli sonuçlar](scan_t50_five_20261201.md#tam-test-sonucu)

[Open, 2 Aralık 2026] Aynı ScanObjectNN-C panelinde, ModelNet40 XYZ prior ve geç PM sabitken t50 PCA dönüşü doğruluğu ne kadar değiştiriyor? Tarihsel LION N8+PM ile dört ortak modelde ölçülen −3,60 puanda prior ve okuma adımları da değişiyor. [Doğrudan kontrolün durumu ve tam sonuçlar](scan_t50_five_20261201.md#pca-öncesi-baseline-ile-karşılaştırma)

[Open/Run, 2 Aralık 2026] PointDA ve Scan'in kaynak taramalarındaki örtüşmeden aynı fiziksel nesne olup olmadığı satır bazında çıkarılamıyor. PointDA'da eşli ölçek düzeltmesinin doğal, dengesiz 1.769 nesnede etkisi, ScanObjectNN-C'de ise aynı düzeltmenin zaten yapıldığı doğrulandığı için yalnız sınıflandırıcıdan önceki çerçevenin beş modelde katkısı ayrı sorular. İki tam kontrol için aynı A100 kullanılıyor. [Kaynak ve ön işleme denetimi](scannet_scanobjectnn_pipeline_20261202.md) · [GPU ölçümü](scan_native_frame_replay_20261202.md)

## 2 Aralık 2026 — LION ile ModelNet40-C'de rotasyon kazancı

[Run] Birlikte taşınan çizelge, t50 PCA ve geç PM eski LION'u +0,73 puan geçti. Rotasyon hariç ortalama −0,88 puan. [Tam deney](lion_surface_pm_20261202.md)

[Open] Aynı gürültü çizelgesi ve PM sabitken t50 dönüşünü kapatmak rotasyondaki +574 net doğrunun ne kadarını kaldırır? Aynı çizelgede kontrol kolu çalışırsa PCA'nın katkısı doğrudan ölçülebilir. Mevcut eşli karşılaştırma birleşik etkiyi, aynı yörüngedeki terminal karşılaştırması ise geç PM'nin etkisini ölçer.

[Run/Open, 2 Aralık 2026] PointDA-10 ScanNet'in tam merkez+standart sapma kontrolü tamamlandı. Ölçek/merkez farkı ModelNet yönünde uyarlamasız kaybın 755/805'ini, ShapeNet yönünde 678/686'sını geri getirdi. Tam testte merkez ve ölçeğin ayrı katkıları yalnız sınıf-dengeli 40 nesne pilotunda ayrıldı. 15 sınıflı ScanObjectNN-C'de ön işlem iki yönteme de zaten uygulanıyor; sınıflandırıcıya verilen çıkış koordinatlarının etkisi Point2Vec için tüm örneklerde sıfır, diğer başlıkların tam arşivinde çiftli olarak raporlanacak. [Sonuç ve protokol](scannet_scanobjectnn_pipeline_20261202.md)

[Open, 2 Aralık 2026] Aynı 1.769 ScanNet ID ve kaynak ağırlıklarında düzeltilmiş t50 ile plain CloudFixer farkı, iki yönteme de aynı giriş ölçeği verilince ne kadar? [Sabitlenen deney ve durum](pointda_plain_cf_20261202.md)

[Run, 14.11 UTC] Yukarıdaki PointDA karşılaştırması tamamlandı. Aynı standartlaştırmada t50, ModelNet kaynağında 2,09 puan geride, ShapeNet kaynağında 1,58 puan ileride. ShapeNet yönündeki net 28 doğru kazancın 23'ü sandalyede; makro recall’da t50 −0,32 puan. Seed’ler arası kararlılık ve özgün yayınla ham tahmin eşlemesi açık. [Doğrudan karşılaştırma](pointda_plain_cf_20261202.md)

[Run/Open, 15.10 UTC] ScanObjectNN-C sınıflandırma öncesi çerçeve etkisi 75/75 koşulda ölçüldü. Yalnız fiziksel merkezi ve yarıçapı geri vermek farkı 0,43 puan daralttı. Geriye kalan 6,81 puanlık açığın yörünge, gözleme uygulanan düzeltme veya prior kaynaklı payları açık. [Tam sınıflandırıcı paneli](evidence/scan_native_frame_replay_20261202/full_results.md)

## 22 Aralık 2026 · Kaynak parametreleri sabitken en güçlü karşılaştırıcı

- [x] [Paper/Inference] [CloudFixer taraması](cloudfixer_frozen_review_20261222.md) genel liderlik iddiasını desteklemiyor. DDA, Point-MAE ve PointDA-10'da daha yüksek ortalama bildiriyor. Bellek açıkken Uni-Adapter, Uni3D-Large üzerinde CF†'ı üç kümede de geçiyor.
- [ ] [Open] Aynı Point2Vec kaynağı, tüm 15 tür ve eşit bütçede düz CF ile beş oylu CF'yi hangi bağımsız yöntem geçiyor? Tek ve çoklu okuma, BN durumu ve test belleği ayrı tutulmalı.
- [ ] [Open] Uni-Adapter T1'de 3DD-TTA ve T2'de CF† için basılı ortalamayla hücre toplamı arasındaki farkın kaynağı ne? Özgün tahminler veya yazar düzeltmesi sıralamayı belirler. CloudFixer yazarlarının 3B DDA çalıştırma sürümü ve SATOR'un kullanılan BN/grup ayarları da doğrulanmalı.

## 22 Aralık 2026 · Atıf, özgünlük ve maliyet

- [x] [Paper/Code] [DDA ve diğer PM öncülleri](gsd_trajectory_attribution_20261025.md) ile [proximal SCD ve PCA eşleşmelerini](geometry_originality_20261222.md) yöntem düzeyinde ayır. Yüzey denetimi eksen işaret ve sıralamasını çözemiyor.
- [x] [Run] [Giriş + terminal, t10 + terminal, eşit PM](evidence/pm_geometry_cost_20261222/full.csv) aynı D üzerinde sayıldı. ModelNet ve Scan sonuçlarının yönü ters. İki ağda ve tam 15 türde karşılaştırma yapıldı.
- [x] [Paper/Run] [Uni-Adapter, Point-Cache, TDA ve BayesMM](adapter_accuracy_speed_20261222.md) için hız, doğruluk, kaynak, bellek ve deney koşullarını ayır.
- [ ] [Decision] Makale yazılırken DDA ve CloudFixer Voting'i, TEDM ve Li vd. (2025) ile birlikte PM anlatımına ekle. Tek yörünge tartışmasında Wang vd. de yer almalı. Geometri bölümünde 3DD-TTA, DiffPIR, Guess & Guide/Spin ve PCA için Li vd. (2021), yerel normal, düzlemsellik ve Manhattan çerçevesi kaynaklarını kullan. İlgili çalışmalarda PointDPS ve CanDO ile ayrımı belirt. Yazı ve kaynakça henüz bu notlarla güncellenmedi.
- [ ] [Open] Aynı XYZ önseli ve bütçede düzeltmesiz, tek gradyan adımı ve sabit komşuluk çözümü ayrışıyor mu? Eşit kabul sayısında yüzey denetiminin avantajı sürüyor mu? Yeni tohumlarda giriş + t0 kontrolüyle fark ne?
- [ ] [Open] Aynı Uni3D ve GPU'da her örnekte sıfırlanan, tür başına sıfırlanan ve karışık akış belleğiyle sonuçlar ne kadar değişiyor? Doğruluk artışı, ortalama, p95 ve bellek birlikte ölçülmeli.

## 23 Aralık 2026 · Yayına engel olabilecek itirazlar

- [x] [Run] 22 Aralık'taki eşit kabul sayısı sorusu [arşivde sınandı](evidence/publication_risk_20261223/README.md). Üç temel panelde sayı ve açı eşitken fark var. Tür bilgisi de verilince ve büyük açılı çift yönlü panellerde net avantaj gösterilmedi.
- [x] [Run/Inference] [Hızın kaynağını](publication_risk_20261223.md) eski LION N8, güncel XYZ B1 ve tam B96 için ayrı değerlendir. İki ağla tam ModelNet ve Scan sonuçları [yerel 7118875 üzerinden doğrulandı](evidence/pm_geometry_cost_20261222/README.md). 20 Aralık'taki kısmi durum ve kurtarma maddeleri bu iki ağ için tarihsel.
- [ ] [Open] Aynı XYZ üzerinde düzeltmesiz yol ve sabit katsayılı gradyan kontrolüne karşı proksimal güncelleme, çağrı sayısı ve okumalar eşitken ne kazandırıyor?
- [ ] [Open] Bozulma adını ve testteki kabul sayısını kullanmadan çalışan basit bir açı ve kararlılık kuralı yüzey onayı kadar iyi sonuç veriyor mu? Yöntem seçiminde kullanılmamış nesnelerde ve sabit bir adayla sınanmalı.
- [ ] [Decision] Gönderim metninde önceki test erişimi, birincil karşılaştırma, Scan kaybı, temiz ölçüt ve çağrı sayıları [değerlendirmedeki sınırlarla](publication_risk_20261223.md) birlikte verilmeli.

## 26 Aralık 2026 · Flow Matching için araştırma soruları

- [x] [Paper/Open] [Tarama ve sınırlar](flow_matching_20261226.md). FM ile testte uyarlama ve 3B nokta yoğunlaştırma sırasında çevrimiçi optimizasyon örnekleri var. Aynı sınıflandırma protokolünde doğrudan emsal doğrulanmadı. Yeni bir emsal bulunursa özgünlük değerlendirmesini güncelle.
- [ ] [Open] Yeni önsel eğitmeden, tek sınıf okumasıyla 5 çağrılı XYZ, 9 çağrılı XYZ t0’ın doğruluk ve temiz veri kaybını ne kadar koruyor? Eşit düğümlerde önce dönüştürülmüş adımın SCD ve poz dahil sayısal eşitliği kontrol edilmeli.
- [ ] [Open] Aynı temiz kaynak ve mimariyle eğitilen FM, kısa difüzyona karşı iki veri kümesinde de gecikmeyi azaltıp yeni hataları sınırlıyor mu? Bozuk-temiz çift kullanılırsa aynı çiftleri gören doğrudan regresyona karşı avantaj var mı? Bunlar öneri, çalıştırılmış deney yok.

## 26 Aralık 2026 · Proksimal SCD ile hız yönlendirmesi

- [x] [Paper/Code/Run] [Eğitim ve ağırlık denetimi](flow_matching_guidance_20261226.md). ModelNet40'ta sınıf koşullu WFM, ShapeNet'te üretim örnekleri var. CloudFixer'ın ModelNet40 eğitimi temiz H5 dosyalarını açıyor. Standart bozulmalar test kimliklerinden üretiliyor.
- [ ] [Open] ScanObjectNN'de eğitilmiş veya kaynak aktarımı açıkça tanımlanmış, sınıf etiketi istemeyen bir XYZ hız ağı için ağırlıklar, ön işleme ve eğitim kimlikleri doğrulanabilir mi?
- [ ] [User report/Open] Dört adımın yalnızca ikincisinde ve üçüncüsünde hızı yönlendirmek ne kazandırıyor? İlk iki, son iki, tüm adımlar ve SCD kapalı kollarıyla karşılaştır. Katsayı ve eşleşmeler eşitlenince XYZ ile tek adım aynı kalıyor mu? Temiz kayıp, yeni hatalar ve B1 süresi ilerleme eşiklerini karşılıyor mu?

## 26 Aralık 2026 · Geçici yörüngenin maliyeti ve hazır akışlar

- [x] [Run] [Tek ShapeNet-C izi](evidence/flow_matching_20261226/endpoint_check.json) üzerinde iki proksimal önerinin yönleri farklı çıkabiliyor. Etiketsiz geometri kontrolü tekrarlandı.
- [ ] [Open] Eşit toplam hız değerlendirmesinde geçici son şekil tahmini, yerel tahmine göre daha az yeni hata ve temiz kayıp getiriyor mu? [Önerilen kontrol](flow_matching_guidance_20261226.md#6--son-şekli-iki-farklı-yoldan-tahmin-etme).
- [ ] [Open] [Hazır model koşulları](flow_matching_guidance_20261226.md#7--hazır-ağırlıkla-başlama-kararı). WFM'nin eğitimli boş koşulu veya Hui'nin üretim önseli doğrulanırsa eğitim kimliklerini, normalizasyonu ve testte sınıf seçimi yapmadan aktarımı denetle.

## 26 Aralık 2026 · WFM ağırlıklarının izlenmesi

- [x] [Code/Run] [Tam WFM klonu ve erişilebilir geçmiş](flow_matching_guidance_20261226.md#8--wfm-deposu-ve-ince-ayar-kararı) denetlendi. İki veri kümesi için kullanıma hazır ağırlık doğrulanmadı.
- [ ] [Open] Güvenilir ağırlık edinilirse sınıfsız çıkarımı ve yeni Adam durumunun ilk adımdan önce aynı hızları verdiğini doğrula. Kaynak doğrulamasında ince ayar, donmuş önsele ek fayda sağlıyor mu?

## 26 Aralık 2026 · FM ve bozulma altında 3B sınıflandırma

- [x] [Paper/Open] [Üç veri kümesinin herhangi birinde doğrudan emsal taraması](flow_matching_20261226.md#üç-bozulma-kıyasına-odaklı-ek-tarama). Testte FM ile uyarlama ve bozulmuş nesne sınıflandırması sonucunu birleştiren çalışma doğrulanmadı. Makale gönderimi öncesinde sorguları yenile.

## 26 Aralık 2026 · Veri kümesinden bağımsız 3B FM ve TTA taraması

- [x] [Paper/Inference] [Görev ve veri kümesi kısıtı kaldırıldı](flow_matching_20261226.md#veri-kümesi-kısıtı-olmadan-3b-tta). UBone3D ve MRFM test örneğine göre akış çözümüne müdahale ediyor. FM ile dağılım kaymasına uyarlamayı doğrudan sınayan 3B nokta bulutu yayını doğrulanmadı.
- [ ] [Open] [UBone3D ile ortak son şekil tahminini](flow_matching_20261226.md#5-ubone3d-ile-son-şekilden-hız-düzeltmesi) sabit tutunca yönlendirmesiz, Chamfer gradyanlı ve proksimal SCD'li çözümlerde kaç yanlış karar düzeliyor, kaç doğru karar kayboluyor ve gecikme nasıl değişiyor?

## 26 Aralık 2026 · CloudFixer'dan hız ağına geçiş

- [x] [Run] [Sıkı ağırlık yükleme, zaman dönüşümü, dikkat başlıkları ve gradyan kontrolü](flow_matching_guidance_20261226.md#9--cloudfixer-ağırlıklarını-hız-ağına-aktarma). Sentetik girdi denetimi, ağırlık güncellemesi yok.
- [ ] [Open] Aynı ara zaman, kaynak, SCD ve çağrı bütçesinde son iki bloğa ve çıkışa ince ayar, donmuş çözücüye göre temiz kararları koruyarak başarıyı artırıyor mu? Rastgele başlangıcın aynı doğruluğa ulaşma maliyetini ve model seçimi geçmişini ayrıca raporla.

## 26 Aralık 2026 · Eğitim verisi ve açısal hız

- [x] [Run] [40 eğitim nesnesinde](flow_matching_training_20261226.md) bağımsız, tam OT ve hibrit eşleme, ayrıca temiz, X ve Z dönüşünde tek donmuş tahmin kontrol edildi.
- [ ] [Open] Aynı eğitim bütçesinde hibrit eşleme bağımsız Gauss'a göre yeni hata üretmeden daha az adımda doğruluğu koruyor mu?
- [ ] [Open] [Ortak açısal hız](flow_matching_training_20261226.md#açısal-hızla-dönüş-düzeltme) tek açı regresyonu ve PCA kontrolüne göre yeni bir yarar sağlıyor mu? Simetri, temiz sürüklenme, tek ve birleşik eksenler, yönü bilinen ve serbest nesneler ayrı ölçülmeli.

## 26 Aralık 2026 · Kaynak eğitimi ve uyarlama

- [x] [Paper/Code] [Uni-Adapter ve altı difüzyonsuz yaklaşımın](tta_training_20261226.md) eğitim, bellek ve test verisi ayrıldı. Resmî ModelNet40-C dosyalarının test kimliklerinden üretildiği doğrulandı.
- [ ] [Open] Kaynak eğitim nesnelerinden farklı şiddetlerde üretilen eşli FM, aynı bütçede doğrudan artık regresyonu ve Gauss kontrolünü hem görülmeyen şiddetlerde hem de tümüyle saklanan ailelerde geçiyor mu? Her ikisinde de SCD katkısı ve temiz doğruluk ayrıca ölçülmeli.

## 26 Aralık 2026 · Tek eğitim için veri ve SCD

- [x] [User report/Decision] [Tez kapsamı](thesis_scope.md#26-aralık-2026--flow-matching-araştırmasının-kapsamı) ve [deney protokolünde](experiment_protocol.md#26-aralık-2026--flow-matching-kararları) çevrimdışı ince ayar, testte sabit ağırlıklar, veri ayrımı ve sınanacak seçenekler kaydedildi.
- [x] [Paper/Code] [15 ve 7 bozulmalı kıyasların farklı kuralları, MATE ve veri artırma](tta_augmentation_20261226.md) incelendi. Uni3D ön eğitimi ve Uni-Adapter test belleği ayrıldı.
- [x] [Run] [Ters dönüşü bilinen 40 nesnede](flow_matching_pilot_20261226.md#dönüş-ve-scd-için-cpu-kontrolü) iki uç ve üç SCD seçeneği karşılaştırıldı. Temiz, X ve Z açısal sinyalleri kontrol edildi.
- [ ] [Open] [Uzun eğitimden önceki kontroller](flow_matching_pilot_20261226.md#uzun-eğitimden-önce-geçilecek-kontroller) geçildi mi? Nesne bölümü, üretici bağımsızlığı, sabit kontroller, yön ve ölçek denetimi, temiz kayıp sınırı, iki başlık, kısa öğrenme ve devam denemesi henüz açık.
- [ ] [Open] Gerçek açıyı bilmeden, büyük güvenilir dönüşte SCD kapalı ve hizalı SCD seçeneklerinden hangisi daha az doğru karar kaybediyor? Küçük veya kararsız dönüşte açısal kolu bastırma yararlı mı? Yeni üretici ve saklı aile sonuçlarını ayrı ver.

## 27 Aralık 2026 · FM eğitim donanımı

- [ ] [Open] [Ayrı TPU eğitim ortamı](flow_matching_pilot_20261226.md#27-aralık-2026--colab-tpu-uygunluğu) aynı grupta sayısal uyumu, kesintiden devamı ve GPU değerlendirmesine ağırlık aktarımını koruyarak gerçek süre veya maliyet avantajı sağlıyor mu? TPU oturumu açılmadı.
