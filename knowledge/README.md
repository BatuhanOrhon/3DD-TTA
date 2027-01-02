**[Run/Decision, 2 Ocak 2027] [Chamfer ile nokta seçimi ve gürültü](scd_noise_20270102.md)** · [Literatür](scd_noise_literature_20270102.md) · [Sonraki deneyler](plans/scd_noise_20270102.md). K=8 kapalı, 96 eğitim bulutu. Impulse'ta ters t52 mesafesiyle en yüksek %5'in seçim isabeti %96,03. Aynı indisli düzeltme %95,71. İki küçük sınıflandırma deneyinde bu noktalara gürültü vermek kazandırmadı. Sonraki öncelik, ortak satırlara aynı vektörü vererek t60→52 uzaklık dilimlerini karşılaştırmak. Referans ve kapalı paneller değişmedi.

**[Run/Decision, 1 Ocak 2027 UTC · 2 Ocak TSİ] [DRN-PnP Kaggle sınamaları](drn_kaggle_20270101.md)** · [İlk denetim](drn_review_20270101.md) · [İlerleme ölçütleri](evidence/drn_kaggle_20270101/gates.csv). Beş özel iş tamamlandı. Yüzey onaylı k=8 ve T60 kontrolüne göre ek satır ve eşleşme sınırı +2,67 / −2,00, taze gürültü −1,83 / −12,44, ağırlıklı proksimal +0,33 / −4,44 puan. ModelNet40 / Scan eğitim pilotu 40 + 15. Kör maske 880/880 kararı korudu. Ayrı 117 nesnelik yarı kesim deneyinde K sınırı serbest noktaları temiz yüzeyden uzaklaştırdı. Kontrol korunuyor. Ayrılmış örnekler ve resmî test kapalı.

**[Decision, 30 Aralık 2026] [XYZ sonuçları ve açık deney](xyz_session_20261230.md) · [Yeni oturum promptu ve CPU kontrolü](plans/xyz_handoff_20261230.md)** · [Filtre ve eksen denetimi](xyz_r5_sensitivity_20261230.md). Hibrit ×2, hibrite göre 0/600 ve +1/225 doğru ekledi. Filtrenin +3,50 / +4,44 puanının tamamı Background'dan geldi. Yüzey onaylı PCA kontrolü sürüyor. Ayrılmış örnekler ve resmî test kapalı.

**[Run/Decision, 30 Aralık 2026 12.29 UTC] [Üç L4 deneyi tamamlandı](xyz_r5_l4_20261230.md)** · [Zaman ve gürültü](xyz_r5_l4_20261230.md#cloudfixer-zaman-ve-gürültü-deneyi) · [İki CF30 ölçümüyle eşli karşılaştırma](evidence/xyz_r5_20261230/paired_cf30.csv). 28 kol, 96 blok, aynı 40 + 15 eğitim nesnesi. CloudFixer'da her turda yeni ε ilkini tekrara göre üç zaman kuralı ortalamasında +4,00 / +7,26 puan. Başlangıç ve adım seçimi güçlü sabitleri geçmedi. Yüzey onaylı büyütme açı hatasını azalttı. Kontrol t52 yüzey onaylı PCA. Ayrılmış nesneler ve resmî test kapalı. Aşağıdaki aynı güne ait ilk kayıt L4 öncesindeki CPU analizidir.

**[Run/Decision, 30 Aralık 2026] [R5, yüzey onaylı PCA ve gürültü seçimi](xyz_r5_20261230.md)** · [Deneyler ve sınırlar](xyz_r5_20261230.md#sıradaki-deneyler). Eğitim pilotunda ilk yönün yüzey desteğine göre R5 veya onaylı PCA seçimi, yalnız onaylı PCA'ya göre iki alanda dörder ek doğru verdi. Sabit R5'e karşı ortak koşul geçmedi. Yerel düzlem artığıyla T ve N birlikte seçilince −2,17 / −0,44 puan. Geliştirme kontrolü aynı, yeni GPU ve doğrulama yok.

**[Run/Decision, 29 Aralık 2026] [XYZ deneyleri tamamlandı, L4 r2 kapandı](xyz_next_20261228.md)** · [Sekiz arşiv](evidence/xyz_next_20261228/runs.csv) · [Aşama kararları](plans/xyz_next_experiments_20261228.md#uygulama-sonucu--29-aralık-2026). 235 blok. Pilot dışı ModelNet40 / ScanObjectNN'de SOR2, XYZ'nin mevcut koşullu ön işlemine göre −3,42 / −0,83 puan. Eş SOR2'li CF30'a karşı farkın iki sırada da artıda olması bu kaybı gidermedi. Dönüş, örnekleme ve SCD için iki alanın ortak koşullarını geçen yeni aday yok. Ayrılmış örnekler ve resmî test kapalı. Bu kayıt aşağıdaki 28 Aralık devir notlarının devamıdır.

**[Run/Decision, 28 Aralık 2026 22.09 UTC] [L4 r2 kurulumu, CF30 tanısı ve SOR2](xyz_next_20261228.md)** · 10/10 kurulum. [26 tanı girdisinde](evidence/xyz_next_20261228/20261228T215946Z_xyz_trace5_trace.csv) ilk fark Chamfer geri yayılımında. [2.804 değişen bileşenin](evidence/xyz_next_20261228/20261228T215946Z_xyz_trace5_collisions.csv) tümünde iki sonuç da farklı float32 toplama sıralarıyla üretildi. İki CF30 sırasını ayrı tut. Kullanıcı tüm oturum testlerinden sonra yalnız r2'nin kapatılmasını yetkilendirdi. Ayrılmış örnekler kapalı.

**[Run/Decision, 28 Aralık 2026] [XYZ yerel sonuçları ve kullanıcının açtığı L4 r2](xyz_next_20261228.md)** · [SOR2 maskeleri](evidence/xyz_next_20261228/mask_parity.csv) 4.352/4.352 aynı. Kalan 80 ModelNet ve 105 Scan eğitim nesnesinde [H eksi sıfır](evidence/xyz_next_20261228/paired.csv) +0,83 ve −0,06 puan. H elendi. CF30 sapmasının tanısı ve SOR2'li sınıflandırma açık. Ayrılmış örnekler kapalı.

**[User report/Plan, 28 Aralık 2026] [Yeni ajan buradan başlasın](plans/xyz_next_handoff_20261228.md)** · [Deney sırası ve kabul koşulları](plans/xyz_next_experiments_20261228.md) · [SOR2, CloudFixer ve girdiye bağlı örnekleme kaynakları](xyz_sor_rotation_noise_sources_20261228.md). Aynı çalışma ağacı ve dal. Eski L4 işleri tamamlandı, o atama artık listelenmiyor. Önce yerel eşleme, SOR2 ve arşivden genlik seçimi. Eş filtreli SOR2 sınıflandırması, CF30 son dönüş aktarımı ve değişken adım sayısı açık. Ayrılmış örnekler kapalı.

**[Run/Decision, 28 Aralık 2026] [Aynı filtreli CF30 ve başlangıç gürültüsü](xyz_l4_20261228.md)** · [Eşli sonuç tablosu](evidence/xyz_l4_20261228/comparison.csv) · [12 L4 arşivi](evidence/xyz_l4_20261228/runs.csv) · [Kurulum](xyz_setup_20261228.md) · [Tamamlanan L4 için ilk devir](plans/xyz_l4_handoff_20261228.md). Şiddet 5'te 120'şer geliştirme nesnesinde sıfır t60 + t52, eş filtreli CF30'a göre ModelNet40 / ScanObjectNN +0,56 / +2,28 puan. Tekrar +1,33 / +2,17. Seçimde kullanılmayan 80 ModelNet nesnesi iki ölçümde de ekside. Ayrı SHREC eğitim kontrolü +1,04. LION N8 yarım gürültü şiddet 1 ve 3'te tamı geçti, temiz skorlar düştü. Ayrılmış nesneler kapalı.

**[Run/Decision, 28 Aralık 2026] [XYZ ve LION oturum özeti](xyz_session_20261227.md#oturum-kararı)** · [Aynı 185 eğitim nesnesinde gürültü etkisi](xyz_session_20261227.md#aynı-nesnelerde-ek-gürültü-etkisi) · [Aynı tohum kontrolü](xyz_replay_20261228.md) · [11 tam arşiv](evidence/xyz_session_20261227/runs.csv). 105 Scan nesnesinde sıfır eksi tam, XYZ t80 +8,44, t60 +5,59 ve LION +3,68 puan. ModelNet'te tutarlı kazanım yok. CF30 karşısında üç alan hedefi açık.

**[Run/Decision, 28 Aralık 2026] [Sıfır t60 ve t52 onaylı PCA](xyz_pose52_20261228.md#karar--kısa-zaman-ve-yüzey-onayı)** · [Hareketler](evidence/xyz_pose52_20261228/t4/motion.csv). 120'şer eğitim nesnesinde dokuz çağrılı XYZ, CF9'dan +7,67 / +6,22 ve CF30'dan −0,17 / +1,72 puan farklı.

**[Run/Decision, 28 Aralık 2026] [LION kanal tekrarı](xyz_channels_20261228.md#karar--dördüncü-kanalı-ayıran-tekrar)** · [Etkileşim](evidence/xyz_channels_20261228/t4/interaction.csv). Başlangıçta ilk üç kanala ek gürültü koymamak 105 Scan eğitim nesnesinde +3,68 [1,59, 5,78] puan. 80 ModelNet nesnesinde −1,50. Temiz kayıp nedeniyle ortak öneri yok.

**[Run/Decision, 28 Aralık 2026] [Sabit kısa zamanlar](xyz_short_20261227.md#karar--kısa-zaman-tekrarı)** · [Katsayı uyuşmazlıkları](evidence/xyz_short_20261227/t4/parity.csv) · [LION kanal karşılaştırması](xyz_channels_20261228.md). Sıfır t60, 185 tamamlayıcı eğitim nesnesinde CF9'a +6,58 / +6,54 ve CF30'a −2,50 / +1,78 puan.

**[Run/Decision, 28 Aralık 2026] [LION ve başlangıç](xyz_lion_20261227.md#karar--lion-aktarımı)** · [Makbuz](evidence/xyz_lion_20261227/t4/receipt.json). N8 ve tek okumada dördüncü kanal sabitken sıfır eksi tam −1,50 / +11,11 puan. Çift ve ters işaret iki alanda birden kazanmadı.

**[Run/Decision, 28 Aralık 2026] [Ters işaret tekrarı](xyz_reverse_20261227.md#karar--ters-işaretin-tekrarı)** · [Oturum ve karar kuralı](xyz_session_20261227.md). 80 + 105 tamamlayıcı eğitim nesnesinde eş maliyette −1,42 / +1,08 puan. [LION aktarımı](xyz_lion_20261227.md) ve [kısa zaman](xyz_short_20261227.md) ayrı sınamalar.

**[Run/Decision, 27 Aralık 2026] [Poz ve yüzey onayı](xyz_pose_20261227.md#karar--poz-ve-yüzey-onayı)** · [Açı denetimi](evidence/xyz_pose_20261227/t4/recovery.csv). ModelNet'te onaylı PCA'nın +1,00 puanı Rotation'dan. Scan'de net sıfır. Yalnız dönüşü güncelleme iki alanda birlikte kazanmadı.

**[Run/Decision, 27 Aralık 2026] [Ayırt ediciyle XYZ zamanı](xyz_time_20261227.md#karar--zaman-seçimi)** · [Üretim](evidence/xyz_time_20261227/source_receipt.json) · [Eğitim ve alan ayrımı](evidence/xyz_time_20261227/fit_audit.csv) · [T4 sonuçları](evidence/xyz_time_20261227/t4/receipt.json). Seçici tam Gauss'ta %66,17 / %58,22, karıştırma beklentisi %66,09 / %60,30. İki alanda örneğe özgü fayda gösterilemedi. [Sabit t60](xyz_short_20261227.md) ve [ters yön](xyz_reverse_20261227.md) sonuç sonrası tekrar soruları. [LION aktarımı](xyz_lion_20261227.md) ve [poz](xyz_pose_20261227.md) ayrı.

**[Run/Decision, 27 Aralık 2026] [XYZ yön ve ilk guidance sonuçları](xyz_direction_20261227.md#karar--aynı-maliyette-yön-ve-guidance)** · [Kullanıcının mevcut T4 için uzattığı kapsam](xyz_extension_20261227.md) · [Ayırt edici](xyz_time_20261227.md) · [Poz kıyası](xyz_pose_20261227.md). 40 + 15 eğitim nesnesi. Sıfırdaki ilk tahmine yaklaşma iki alanda geride kaldı. Ters işaretin on çağrılı iyi sabite göre +1,83 / +1,78 puanı belirsiz. Sonradan görülen sinyal başka eğitim satırlarında tekrar edilecek.

**[Run/Decision, 27 Aralık 2026] [XYZ çift başlangıcı, iki T4 geliştirme paneli](xyz_pairs_20261227.md#karar--eş-bütçeli-t4-geliştirme-pilotu)** · [Makbuz](evidence/xyz_pairs_20261227/t4/receipt.json). 120 + 120 nesne, 15 tür. Çift yöntemi ModelNet %68,44, Scan %66,11. Önceden seçilen sabite göre −0,06 / −4,78 puan. Eş norm ve karıştırmaya karşı ortak üstünlük yok. Sonraki adım donmuş önselden yön.

**[User report/Run/Open, 30 Aralık 2026] [LION N8 tam testinin durdurulması](lion_n8_20261230.md)** · ShapeNet-C ilk dört türde P8 PM %62,00, varsayılan katsayılı yerel 3DD-TTA N8 son %59,11. Dört türün sonuçları 15 türe genellenemez. Upsampling kısmi. Yeni tam işler gönderilmedi. İkinci işin iptali doğrulandı. Upsampling'de 2.816 kısmi karar korundu. Eğitimden ayrılmış panelleri testten ayrı tut.

**[Run/Inference, 28 Aralık 2026] [LION eşli doğrulama sonuçları](lion_validation_20261228.md)** · Her kümede 128 nesne ve üç tohum. ModelNet40 / ScanObjectNN / ShapeNet'te P8 PM eksi yerel N5 son +2,38 / +3,04 / +2,95 puan. Eşit G8 PM'ye göre B1 süresi %48,6–48,9 kısaldı. Scan'in doğruluk alt sınırı −0,399 puan, ortak −0,30 hedefi geçilmedi. Temiz kayıpları ve sabit katsayı kontrolünü ayrıca oku. İki Kaggle işi kapandı.

**[Run/Inference, 28 Aralık 2026] [LION öncesi tam Point-MAE kaynağı](lion_source_20261228.md)** · ShapeNet-C %56,55 ile SMART-PC'nin 15 türü de tek ondalıkta eşleşti. Önceki %36,46 sınıf dengeli pilotla sınırlı. Scan %34,08, noktaları ikiye katlamak Gaussian farkını kapatmadı. Yerel N5 ve G8 kıyasları için üç yeni 128'lik panel ayrıldı.

**[User report/Run/Plan, 28 Aralık 2026] [LION makalesi için yeni oturumun görev metni](plans/lion_handoff_20261228.md)** · Aynı `lion-paper-20261226` çalışma ağacında ve `research/lion-paper-20261226` dalında devam et. İlk deney uyarlamasız Point-MAE ile Scan nokta sayısı kontrolü ve ShapeNet-C tam kaynak ölçümü. Önceki tablolar, doğrulama kimlikleri, yerel arşivler ve GPU kapatma talimatı devir metninde.

**[Code/Run, 28 Aralık 2026] [LION ve fork öncesi 3DD-TTA](lion_fork_audit_20261228.md)** · ScanObjectNN-C ve ShapeNet-C'de 15 bozulma, 162.630 nesne–bozulma çifti. Scan etiket biçimi uyarlandıktan sonra aynı dosyalarda LION girişleri ve temsili decoder çıktısından FPS öncesine dönüşler eşleşti. Yeni doğruluk ölçümü yok. Sonraki kontrol uyarlamasız Point-MAE ve veri üretimi.

**[Paper/Run, 27 Aralık 2026] [LION'da adaptif erken çıkış](lion_adaptive_pm_20261227.md)** · Üç kümede 32'şer nesne, 15 tür ve temiz. T4 B1'de sabit altı adıma göre %42–49 daha az ortalama süre, ShapeNet −1,04 puan. Üç kümede doğruluğu koruma hedefi doğrulanmadı. İki T4 kullanan tek oturum kapandı. [CD/SCD için gradyansız uygulamaların taraması](lion_gradient_free_prior_20261227.md) · Çift yönlü komşularla gradyansız yerel güncelleme için Quach vd. 2020'yi kaynaklandır. Özgünlük iddiasını LION'daki kırpılmış düzeltme ve DDIM'e aktarımıyla sınırla.

**[Run/Inference, 27 Aralık 2026] [LION ile üç kümede pilot ve doğrudan geri yayılım süresi](lion_pilot3_20261227.md)** · Point-MAE, 64'er nesne, 15 bozulma. Proksimal N8 PM eksi yerel N5 son, ModelNet +0,83, Scan +3,85, ShapeNet +1,77 puan. Aynı N8 ve PM ile gradyanlı SCD'ye göre T4 B1 süresi %48,36–48,81, SCD düzeltme süresi %98,73–98,78 azaldı. Tam test ve eşdeğerlik kanıtı sınırlı. GPU işi kapandı.

**[User report/Plan, 27 Aralık 2026] [XYZ ve LION için onaylanan deney sırası](plans/xyz_noise_initialization_20261227.md)** · [Literatür](xyz_initialization_literature_20261227.md) · [Üç alanda son ölçümler](xyz_karsilastirma_20261227.md). Önce geometriye bağlı başlangıç ve kaynak önselinden yön. Sonra ilk guidance adımı ve ayırt edici modelle zaman seçimi, dönüş kıyası, LION ve doğrulama. Yeni adaylar henüz ölçülmedi. Önceki T4/L4 oturumları güncel değil.

**[Paper/Run/Plan, 27 Aralık 2026] [Diffusion başlangıcının seçimi ve dönüş deneyi](xyz_initialization_literature_20261227.md)** · [Kaynak yüzeyleriyle çevrimdışı genlik seçimi](evidence/xyz_noise_20261227/README.md). İki geliştirme panelinde en iyi sabit ayar aşılmadı. Ana soru başlangıç gürültüsünün geometrik dağılımı. 6B dönüş ve yüzey denetimi için eşli kıyas henüz yapılmadı. Önceki XYZ referansı korunuyor.

**[Run/Inference, 27 Aralık 2026] [XYZ ve CloudFixer, eşit filtre, iki önsel ve özgünlük](xyz_karsilastirma_20261227.md)** · [Çalışma kaydı](xyz_repair_20261226.md). ModelNet40 ve Scan geliştirme, ShapeNet-C 64 test nesnesi. İkinci yön olmadan filtreli XYZ PM standart CF30'a karşı +2,44 / +3,89 / +1,77 puan, aynı filtreli CF30'a karşı +0,11 / −0,17 / −1,56. ModelNet40 önselini ShapeNet-C'ye taşıyınca son fark +1,35. Eşit işlemdeki dört aralık sıfırı içeriyor. Beş şiddetli eğitimde koşullu filtre SOR2'den düşük. Üretici kamerası yalnız tanı. Önceki ana taramanın F kaydı korunur, bu ek deneyler katkı değerlendirmesini günceller.

**[Run/Open, 26 Aralık 2026] [XYZ ve tek oylu CloudFixer](xyz_transfer_20261226.md) · [Eğitim alt kümesinde kayıp nedenleri](xyz_repair_20261226.md).** 64 ShapeNet-C test nesnesinde 15 bozulma, F %60,52, CF30 %62,08. O tarihte T4 açıktı. Güncel durum için üstteki deney sırasını oku.

**[Run/Inference, 26 Aralık 2026] [XYZ ve DGCNN geliştirme deneyleri tamamlandı](xyz_joint_classify_20261226.md).** 120 ModelNet40 ve 120 ScanObjectNN eğitim nesnesi, üç gürültü düzeyi ve üç PCA koşulu. Tam gürültü yerine sıfır başlangıç Scan’de +8,83 puan getirdi. PCA kapalıyken alınan sonuca göre yüzey onaylı PCA, ModelNet’te +0,78 puan getirdi. İki alanda ortak üstünlük henüz gösterilemedi. [Ayrılmış doğrulama ve açık kontroller](open_questions.md).

**[User report/Run/Open, 26 Aralık 2026] [XYZ için ortak eğitim örneklemi ve t50 pilotu](xyz_joint_20261226.md) · [Ayrı LION araştırması](lion_paper_20261226.md)**. Bu araştırma dalı iki alanda sıfır başlangıç ve yüzey onaylı PCA'yı sınar. 240 geliştirme ve 240 ayrılmış doğrulama nesnesi. 85 nesnede ilk geometri ölçümü yapıldı. Sınıflandırma sonuçları yukarıda, bağımsız doğrulama açık. Çalışma referansı değişmedi.

**[Run/Inference, 27 Aralık 2026] [LION'da eski yöntemler ve ICHORA değerlendirmesi](lion_legacy_20261227.md)** · [96 eşli arşiv karşılaştırması](evidence/lion_paper_20261226/legacy_20261227/replay.csv). Aynı N8 başlangıcında 2/4/6 okumalarını kullanmak Point-MAE'de 14 Kasım tam testinde dört okumaya göre ModelNet +0,146 ve Scan +0,356 puan verdi. Diğer üç modelde ortak fayda yok. Sonradan yapılan seçim, süre ölçülmedi. Sabit katsayı kontrolü proksimal paydanın bağımsız doğruluk iddiasını sınırlıyor. Yeni GPU çalışması yok.

**[Run/Inference, 27 Aralık 2026] [LION sabit N5/N8 geliştirme sonuçları](lion_kaggle_results_20261227.md)** · [Grafik](evidence/lion_paper_20261226/t4_20261227/figure.png) · [Kaggle kaydı](lion_kaggle_20261226.md). 672/672 blok doğrulandı, iki T4 kapandı. Eşit N8 ve dört okumada proksimal yol, Point-MAE B1 süresini ModelNet40-C ve ScanObjectNN-C'de %49,32 ve %49,11 azalttı. Stil adımını kapatmak tek başına kazanç vermedi. Sabit adıma göre ayrı proksimal üstünlük belirsiz. Yerel N5 son karara karşı N5 proksimal PM dört hücrenin üçünde güçlü, N8 proksimal PM dört hücrede +1,39–3,08 puan ancak adım bütçesi değişiyor. Her kümede 80 eğitim nesnesi. Önceki tahsis ve bekleme notları tarihsel.

**[User report/Code/Run/Open, 26 Aralık 2026] [LION için 15 türde sabit adım](lion_uniform_20261226.md)** · [Eşli sonuçlar](evidence/lion_paper_20261226/uniform.csv) · [r2 ön kaydı](lion_paper_protocol_20261226.md). Background dahil bütün türler aynı işlemi görür. Ana kontrol sabit N5. Arşivde proksimal N8 + PM eksi N5 son karar dört model ortalamasında ModelNet40-C +1,55 ve ScanObjectNN-C +2,01 puan. Tek tohum, farklı adım sayıları. Beşe beş ve sekize sekiz kontroller hazır. A100 isteği reddedildi. Aşağıdaki eski 5/35 ve geniş zaman önerileri yürürlükten kalktı.

**[Run/Inference/Open, 26 Aralık 2026] [LION için yöntem seçimi ve sonraki testler](lion_next_tests_20261226.md)** · [Eşli kayıp sayımı](evidence/lion_paper_20261226/coverage.csv). Gradyanlı 8/35 + PM, geçmiş 140’ar nesnede DGCNN ve CurveNet’te iki kümede de yerel 5/35’i geçti. Bozulma kimliğine ihtiyaç duymayan proksimal N8’de bu bulgu tekrarlanmadı. ModelNet Background’da bu iki mimarinin 5/35’e göre kayıplarının %90’dan fazlasında dört tekil kararın hepsi yanlış. Bu incelemenin geniş DDIM zaman aralığı önerisi yeni protokolde ertelendi.

**[Paper/Code/Run/Inference/Open, 26 Aralık 2026] [Bağımsız LION çalışması](lion_paper_20261226.md)** · [Eşli tablolar ve komutlar](evidence/lion_paper_20261226/README.md) · [GPU protokolü](lion_paper_protocol_20261226.md). Dört olasılık okuması proksimal N8’in sonuna göre iki küme ve dört modelde +0,45 ile +1,59 puan. GSD esinli spektral terimin ek faydası gösterilemedi. B128’de süre %27,67 azaldı, referans gradyanlı N8 + PM. Özel Background kullanan 3DD-TTA’ya karşı iki kümede üstünlük henüz doğrulanmadı. Eğitimden 80 + 80 nesne hazır. Colab tahsisi reddedildi.

**[User report/Code/Run/Open, 26 Aralık 2026] [ShapeNet-C ve Drive'dan okuma](shapenet_flow_20261226.md)** · [Tek nesne kaydı](evidence/shapenet_flow_20261226/smoke.json). Kullanıcı temiz test verisi, ortak etiketler ve 15 bozulmayı içeren ZIP'i Drive'a yükledi. `--drive-zip` yerel arşivle sınandı. Point-MAE ile CF9, CF30, Sıfır XYZ t0 ve PM, Gaussian şiddet 5 satır 0'da CPU'da çalıştı. Üç çalıştırmada 385 skor aynı. LiDAR 5163'te maske ve kNN geçti. Uzak ZIP, CUDA ve tam kıyas açık.

**[Paper/Code/Run/Open, 26 Aralık 2026] [Üçüncü veri kümesi olarak ShapeNet](shapenet_integration_20261226.md)** · [Dosya denetimi](evidence/shapenet_20261226/audit.json) · [Aday sınıf eşlemesi](evidence/shapenet_20261226/label_candidates.csv). 3DD-TTA için 55 sınıflı ShapeNet-C, CloudFixer Tablo 5 için 10 sınıflı PointDA. Hazır pakette 10.261 nesne, temiz veri ve 15 bozulma doğrulandı. Ortak Point-MAE dosyaları birebir aynı. Özgün test kimlikleri açık. İlk incelemeden sonraki CPU denemesi üstte.

**[User report/Paper/Run/Open, 26 Aralık 2026] [Tek eğitim için FM, gürültü, eğim ve SCD](flow_matching_pilot_20261226.md)** · [TTA ve veri artırma taraması](tta_augmentation_20261226.md). İnce ayar adayı temiz eğitim nesnelerinden bağımsız gürültü ve dönüşlerle eşli onarım. ModelNet40-C üreticisi ve hazır test örnekleri eğitim dışında. [40 nesnede CPU kontrolü](flow_matching_pilot_20261226.md#dönüş-ve-scd-için-cpu-kontrolü) bilinen dönüşle hizalanan SCD referansını sınadı. Sıfır XYZ PM değişmedi. Eğitim karışımı, açısal eşik ve uzun koşu açık.

**[User report/Paper/Code/Run/Open, 26 Aralık 2026] [Seçili adımlarda proksimal SCD ile hız yönlendirmesi](flow_matching_guidance_20261226.md)** · [Dört ek kaynak](evidence/flow_matching_20261226/guidance.bib). Önerilen hız kuralı, mevcut XYZ güncellemesi ve bunları eşitleyen katsayı. ShapeNet ve ModelNet40'ta eğitilmiş akışlar var. Tek etiketsiz nesneye uygun hazır ağırlık doğrulanmadı. ModelNet40-C test kimlikleri ile temiz eğitim kaynağı ayrı. [Tek ShapeNet-C izinde](evidence/flow_matching_20261226/endpoint_check.json) yerel tahminle son okumanın SCD yönleri karşılaştırıldı. [Bölüm 9](flow_matching_guidance_20261226.md#9--cloudfixer-ağırlıklarını-hız-ağına-aktarma) CloudFixer'ın 39.933.955 parametresini koruyan hız dönüşümünü ve kısmi ince ayar için CPU gradyan kontrolünü içeriyor. [40 eğitim nesnesinde eşleme ve açısal hız](flow_matching_training_20261226.md). FM eğitimi ve sınıflandırma kıyası açık.

**[Paper/Code/Inference/Open, 26 Aralık 2026] [Flow Matching ile 3B test zamanı adaptasyonu](flow_matching_20261226.md)** · [60 kaynak](evidence/flow_matching_20261226/references.bib) · [Tarama sorguları](evidence/flow_matching_20261226/queries.csv). [UBone3D](flow_matching_20261226.md#5-ubone3d-ile-son-şekilden-hız-düzeltmesi) son şekilden hız düzeltir. MRFM yerel adım sayısını uyarlar. [Veri kümesi kısıtı olmadan](flow_matching_20261226.md#veri-kümesi-kısıtı-olmadan-3b-tta) dağılım kaymasına yönelik doğrudan 3B FM-TTA emsali doğrulanmadı. Yeni önsel, eşdeğer çözücü ve eşli restorasyon ayrımı için bu notu oku. Sıfır XYZ PM değişmedi. Yeni GPU deneyi yok.

**[Paper/Code/Run, 23 Aralık 2026] [Proksimal SCD'nin kökeni ve katkı sınırı](proximal_scd_origin_20261223.md)**. 7 Kasım kaydındaki Guess & Guide görüntü sadakati, 3DD-TTA seçici Chamfer, PointDPS ekindeki iki ADMM kontrolü ve sabit eşleşme sınırını gösteren örnek.

**[Plan, 23 Aralık 2026] [DGCNN ile aynı bütçede CF9 ve Sıfır XYZ PM](cf9_components_20261223.md)**. Tek L4'te iki veri kümesi, bağımsız süre ölçümleri, t0, CF30, PCA, yüzey onayı ve proksimal SCD kontrolleri. Önceden erişilmiş test kümeleri.

**[Run/Inference, 23 Aralık 2026] [Beş modelde t0, PM, koşullu karar ve sonraki adımlar](plans/xyz_next_20261223.md)**. [Arşivlerden hesaplanan kararlar](evidence/xyz_three_20261222/readout_audit.csv) üzerinden PM eksi t0, ScanObjectNN-C'de +0,01, ModelNet40-C'de +0,12 puan. Koşullu eksi t0 aynı sırayla +0,36 ve −1,56 puan. Öneri yazıma geçmek ve varsa ek deney bütçesini eşit çağrı sayısındaki CF9 karşılaştırmasına ayırmak. Sıfır XYZ PM çalışma referansı, önceki birincil sınama değişmedi.

**[Run, 23 Aralık 2026 06.33 UTC] [Beş modelin tam sonuçları ve 64 arşivin denetimi](xyz_five_20261223.md)** · [496 satırlık sayım](evidence/xyz_three_20261222/session_totals.csv) · [15 tür](xyz_five_20261223.md#bozulma-türüne-göre-beş-model) · [Temiz](xyz_five_20261223.md#temiz-veri) · [Süreler](xyz_five_20261223.md#gecikme-ve-karar-değişimleri). İki deneyin toplam 878.112 kararı doğrulandı. Açık test veya bekleyen onay yok.

**[Run, 23 Aralık 2026] [Sıfır XYZ PM ve koşullu yöntemin beş modelde nihai sonuçları](xyz_three_20261222.md#son-doğrulama-ve-karar)**. [ScanObjectNN-C](xyz_three_20261222.md#scanobjectnn-c-nihai-sonuçları) %55,29 / %55,64, CF30 %53,62. [ModelNet40-C](xyz_three_20261222.md#modelnet40-c-nihai-sonuçları) %73,09 / %71,41, CF30 %73,53. [15 tür ve geçmiş kontroller](evidence/xyz_three_20261222/comparison.csv). 32 arşiv doğrulandı.

**[Run, 22 Aralık 2026 06.58 UTC] [İki veri kümesinde nihai karşılaştırma](paired_final_20261220.md#iki-veri-kümesinde-nihai-karşılaştırma)**. 48.784 girdi, 32 arşiv ve iki sayım doğrulandı. Koşullu yöntem CF30'a göre Scan'de +1,06 ve +1,27, ModelNet'te −2,04 ve −2,73 puan. Sıfır XYZ PM ModelNet'te −0,63 ve −1,78. Önceki açık durumlar tamamlandı. Yeni iş başlatma. Kullanıcının A100'ü açık kaldı. [08.25 UTC güncellemesi](paired_final_20261220.md#d-ve-sıfır-xyz-pm). Sunucu envanterinde etkin oturum kalmadı.

**[Run/Inference, 23 Aralık 2026] [Özgünlük ve yayın riski](publication_risk_20261223.md) · [Yedi arşivde hız ve yüzey denetimi](evidence/publication_risk_20261223/README.md)**. DGCNN B1 panelinde CF30'u dokuz çağrıya düşürmek CF30 ile D arasındaki süre farkının %97,53'ünü kapattı. D, CF9'a göre +3,82 puan. Yüzey onayının katkısı, dönüş sayısı ve açı aralığı eşitken sürüyor. Bozulma türü de eşlenince fark belirsiz. D referansı ve son karşılaştırmanın önceden seçilen adayı korundu.

**[Paper/Code/Run/Inference, 22 Aralık 2026] [PM atıfları ve giriş + t0 kontrolü](gsd_trajectory_attribution_20261025.md) · [Proximal SCD ve PCA özgünlüğü](geometry_originality_20261222.md) · [Uni-Adapter ile hız ve doğruluk](adapter_accuracy_speed_20261222.md)**. İki ağ için 15'er bozulmanın [tam arşivleri yeniden sayıldı](evidence/pm_geometry_cost_20261222/README.md). Yerel `7118875` iki veri kümesini de tamamlıyor. Aşağıdaki 21 Aralık kesintisi bu deney için tarihsel. Yöntem seçimi değişmedi.

**[Paper/Code/Inference/Open, 22 Aralık 2026] [Donmuş sınıflandırıcıyla CloudFixer karşılaştırması](cloudfixer_frozen_review_20261222.md)** · [27 atıf adayı](evidence/cloudfixer_frozen_20261222/search.md) · [44 satırın hesabı](evidence/cloudfixer_frozen_20261222/means.csv). CloudFixer güçlü bir Point2Vec referansı. Point-MAE ve PointDA-10'da DDA'nın, Uni3D-Large'ta bellekli yöntemlerin daha yüksek sonuçları var. Oylama, BN ve model güncellemesi ayrıldı. Yeni deney yapılmadı. Kesinti sonrasındaki tamamlanmış ölçümler için üstteki 22 Aralık tekrar sayımına bak.

**[Run/Open, 21 Aralık 2026 10.20 UTC] [ScanObjectNN-C tamamlandı](paired_final_20261220.md#scanobjectnn-c-tamamlandı) · [ModelNet40-C kısmi ve kurtarma](paired_final_20261220.md#modelnet40-c-ara-sonuçları-ve-son-durum)**. Tam Scan testinde koşullu yöntem iki sınıflandırıcıda da en yüksek doğrulukta. ModelNet40-C'de temiz, Uniform ve Gaussian tamamlandı. 19 arşiv ve ilk 46 Impulse bloğu, 18.172/48.784 girdi. İki Colab ataması da kayboldu. Çalışan GPU yok. Kullanıcının etkileşimli Drive izni gerekli. r2 bağlantısı geçersiz. Kalan 13 tür ve ortak karar açık.

**[Run/Open, 21 Aralık 2026 03.11 UTC] [ScanObjectNN-C test kümesi tamamlandı](paired_final_20261220.md#scanobjectnn-c-tamamlandı)** · [Türler ve iki sınıflandırıcı](evidence/paired_final_20261220/scan_difference.png). Koşullu XYZ t0 + LION G, yerel CF30 karşısında DGCNN %58,57 / %57,51 ve CurveNet %59,12 / %57,84. Ortalama hız 1,58× ve 1,014×. CurveNet hız farkı belirsiz. Temiz koruma ölçütü iki ağda geçti. ModelNet40-C aynı 20261220T182000Z_paired_final kapsamında çalışıyor. tta-scan-preserve-l4-20261220-r1 kullanımda. Tam karar bekleniyor.

**[Run/Open, 20 Aralık 2026 19.17 UTC] [DGCNN ve CurveNet ile altı yöntem](paired_final_20261220.md)**. [581 temiz Scan test nesnesinde](evidence/paired_final_20261220/scan_clean.csv) koşullu yöntem ve CF30 DGCNN'de %77,97 ve %75,04, CurveNet'te %77,11 ve %75,22. [İlk bozulma Uniform'da](paired_final_20261220.md#scanobjectnn-c-uniform-şiddet-5) Sıfır XYZ PM, CF30'dan +2,75 ve +3,44 puan yüksek, koşullu yöntem −4,30 ve −0,34 puan geride. Kalan 14 tür ve ModelNet40-C bekleniyor. 20261220T182000Z_paired_final, tta-scan-preserve-l4-20261220-r1 bu görevde. Başka çalışma başlatmadan önce devir kaydına bak. Birincil aday koşullu XYZ t0 + LION G, D referans. Tam sonuç bekleniyor.

**[Run/Decision, 20 Aralık 2026 18.02 UTC] [DGCNN ile iki B1 hız pilotu](dgcnn_gate_20261220.md)** · [Türlere göre süre oranı](evidence/dgcnn_gate_20261220/speed.png) · [Karar planı](plans/finish_20261220.md). ScanObjectNN ve ModelNet40 eğitim verilerinde 16'şar nesne × 15 bozulma. Yerel CF30'a göre XYZ PM 3,06× ve 3,09×, t0 3,21× ve 3,23×, koşullu 1,78× ve 1,60×. Üç aday da küçük B1 örneklemlerinde doğrulukta geride. Scan'in geniş eğitim panelinde koşullu yöntem CF30'a göre +2,09 puan ve temizde +0,80 puan. Ortak hedefler için öncelik artık koşullu yöntemde, hızlı tek önsel karşılaştırması PM. D tarihsel referans. Resmî testler bu pilotta açılmadı.

**[Run/Decision, 20 Aralık 2026 16.34 UTC] [Yeni 384 taramada XYZ, LION, CloudFixer ve süre](scan_preserve_20261220.md)** · [15 türde hız](evidence/scan_preserve_20261220/speed.png) · [Son çalışma planı](plans/finish_20261220.md). L4 CurveNet eğitim geliştirme paneli. Ham kaynak %73,70, yerel CF30 %78,48, sıfır XYZ PM %78,62, t0 %78,80, LION G %78,34 ve kural %79,48. XYZ PM hız oranı 2,22×, doğruluk farkı +0,14 [−0,67, +0,94] puan, temiz −1,07 puan. Koşullu kural 1,08×, p95 daha yüksek. D hâlâ referans. Yöntem aramasını durdur, resmî sonuçlardan önce birincil adayı kilitle. Geçmiş test kullanımı ve bağımsız gerçek tarama eksikliği sürüyor.

**[Run/Decision, 20 Aralık 2026 10.40 UTC] [384 ScanObjectNN eğitim taraması, 15 tür ve LION](scan_mean_20261220.md)** · [Örneklem](evidence/scan_mean_20261220/balance.png) · [Türlere göre doğruluk](evidence/scan_mean_20261220/accuracy.png). CurveNet kaynak %72,96, XYZ sıfır %78,15, örneklemeli LION %78,10 ve koşullu ortalamalı LION %78,03. Birincil fark −0,07 [−0,44, +0,30] puan. Dört gürültü dışında iki tam yöntem de kaynak altında. Resmî test açılmadı. [Bir sonraki araştırma adımı](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı).

**[Run/Decision, 20 Aralık 2026] [A100 tekrarları](scan_scd_20261220.md) · [L4 karşılaştırması ve beş ek koşul](scan_shared_20261220.md) · [Voxel denetimi](scan_voxel_20261220.md)** · Aynı 120 eğitim satırı ve 10 türde L4 ile A100 arasında kaynak sınıfları aynı. XYZ sıfır başlangıç farkı en fazla 0,17 puan. Beş ek türde CurveNet LION − XYZ −0,11 [−2,00, +1,83] puan. İlk LION tekrarında 5/288 son sınıf farklı. Voxel ve SCD birlikte sabitlenince aynı A100'de iki farklı süreçte 32 Rotation taramasında tüm skorlar birebir eşleşti. Önceki ortak tablo yalnız duyarlılık analizi. Resmî test açılmadı. [Bir sonraki araştırma adımı](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı).

**[Run/Decision, 20 Aralık 2026] [Yerel koruma](scan_adapt_20261220.md) · [XYZ ve LION](scan_priors_20261220.md)** · İlk 60 OBJ_BG eğitim satırında CurveNet 15 bozulmada kaynak %70,67, sıfır %76,89 ve yerel %77,89. Eşit toplam hareket kontrolüne göre yerel +0,67 [−0,33, +1,67] puan. Ortak FPS karşılaştırmasında XYZ %77,44 ve LION %76,89. Ayrı 120 satırda LION − XYZ Rotation +10,00, dört gürültüde −5,28 puan. Önsel değişikliği varsayılan olmadı. [Çakışma taraması](evidence/scan_priors_20261220/overlap.json) sahne ayrıklığını göstermiyor. [Gönderim planı](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı).

**[Run/Decision, 20 Aralık 2026 İstanbul] [ScanObjectNN'de ilk hareket sınırı](scan_guard_20261220.md)** · 60 eğitim nesnesi ve 15 tür, CurveNet kaynak %70,67, sıfır %76,89, sınırlı %77,67. Sınırlı eksi sıfır +0,78 [−0,89, +2,44] puan. Gürültü dışı 11 türde +15 doğru, dört gürültüde −8. Ayrı 120 Rotation nesnesinde 18 kaybın 10'u geri geldi, bir yeni kayıp var. Gürültü koşulu sağlanmadı. Varsayılan değişmedi. [Sayımlar](evidence/scan_guard_20261220/paired.csv) · [Güncel plan](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı).

**[Run/Inference, 19 Aralık 2026 UTC] [ScanObjectNN ilk adım ve PCA](scan_pca_20261219.md)** · A100'de 120 eğitim nesnesi, altı koşul ve 72 blok. Sıfır başlangıçta CurveNet dört gürültüde %59,58 → %89,79, Rotation'da %90 → %78,33. 18 kaybın 14'ü ilk ağ tahmininde başlıyor. İlk tahminden PCA almak açıyı veya korunan doğru sayısını iyileştirmedi. Eski kodla A100'de 22/22 blok eşleşti. [Yeniden sayım](scan_pca_20261219.md#arşivlerden-doğrulama). [Cihaz farkları](scan_pca_20261219.md#a100-ile-l4-arasındaki-fark) · [Bu aşamada planlanan koruma sınamasının sonucu](scan_guard_20261220.md).

**[User report/Plan, 19 Aralık 2026] [Önceki devir kaydı](scan_handoff_20261219.md)** · Yedi geliştirme arşivi ve [yeniden sayım](scan_handoff_20261219.md#kod-ve-ham-veriye-erişim). İlk PCA deneyi yukarıda tamamlandı. A100 tahsisine ilişkin bu eski durum kaydını yeni bir işlem öncesi tekrar doğrula.

**[Run/Inference, 19 Aralık 2026] [Kaynak doğrularını koruma ve PCA girdisi](scan_retention_20261219.md)** · [Kayıtlı PCA tasarımı](plans/submission_20261218.md#ilk-deneyde-pca-girdisini-başlangıç-gürültüsünden-ayır). Temiz taramada sıfır başlangıç − yerel CF30 +0,28 [−0,97, +1,44] puan. 15 türde doğruluk artışı ile korunan kaynak doğruları ayrı sayıldı. D t50 kestiriminden, F gözlemden yön çıkarır. İkisi de t50'de uygulanır. İlk t80 kestiriminin etkisi yukarıdaki deneyde ayrıca ölçüldü.

**[Run/Decision, 19 Aralık 2026] [ScanObjectNN'de 15 tür, temiz kayıp ve Rotation](scan_corruptions_20261219.md) · [Üç modelin grafiği](evidence/scan_development_20261219/corruptions.png).** Aynı 60 eğitim satırında CurveNet sıfır başlangıç %76,89, D %67,30, yerel CF30 %77,00, kaynak %70,67. Sıfır başlangıç D'yi 14 türde geçti. Kaynağa karşı beş türde artış, üç eşit, yedi düşüş. 240 özgün satırda CurveNet, DGCNN ve PointNeXt sırasıyla 3, 3 ve 7 kaynak doğrusunu kaybetti. 120 ayrı satırda Rotation'da CurveNet 18 doğruyu bozup dört yanlışı düzeltti. Kaynak kararıyla eşit ortalama 12 kaybı geri aldı, gürültü kazancı azaldı. Geliştirme bulguları. [Yayın planı](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı).

**[Run/Decision, 19 Aralık 2026] [ScanObjectNN'de sıfır başlangıç ve ilk hareket](scan_development_20261219.md) · [Üç deney grafiği](evidence/scan_development_20261219/effects.png).** 120 eğitim nesnesinde 10 bozulma, CurveNet kaynak %74,25, D %72,81, yarım hareket %81,50, sıfır başlangıç %84,83 ve yerel CF30 %85,33. Dört gürültüde sıfır başlangıç kaynağa göre 145 net doğru kazandırdı, diğer altı türde 18 kaybetti. Ayrı 60 nesnede üç deformasyonda kaynak %98,33, D %86,67, yarım %97,78, sıfır ve CF30 %93,89. Üç arşiv doğrulandı. Eğitim verisinde geliştirme sürüyor. [Daha sonra tamamlanan birleşik kontrol](scan_corruptions_20261219.md#1735-utc--birleşim-sonucu-ve-ikinci-iş) ek genel fayda göstermedi. Ana yöntem ve nihai testler korundu.

**[Run/Inference, 19 Aralık 2026] [Scan kaybı, son pilotun kapsamı ve test verisinin rolü](scan_publication_audit_20261219.md) · [15 bozulma grafiği](evidence/scan_publication_audit_20261219/scan.png).** Yazar modellerinin tam Scan testinde 1.031 net kaybın 665’i eğitim pilotunda bulunmayan beş türde. Sadece üç deformasyonda 581 net kayıp var. ModelNet40-C’de D − CF30 dokuz özel listedeki 1.168 nesnede +1,12, dışarıdaki 1.300 nesnede +1,05 puan. Her iki grup da önceki tam taramalarda görüldü. Bu CPU denetimi yukarıdaki geliştirme sonuçlarından önceki arşivleri kapsıyor.

**[Run/Inference, 19 Aralık 2026] [ScanObjectNN-C’de kayıp hangi adımda?](scan_mechanisms_20261219.md) · [Üç GSDTTA kaynak modeli](gsd_scan_20261219.md) · [32 nesnede adım deneyi](scan_steps_20261219.md) · [Point-MAE örnekleme kontrolü](scan_fps_20261219.md).** Yazar ağırlıklarında üç model ortalaması kaynak %53,34, XYZ t50 + PM %49,40, yerel CF30 %57,34. CurveNet kaynağı %53,07, D %51,03. Dört gürültü türünde D − kaynak +6,81, diğer 11 türde −7,85 puan. İki PCA önerisi de reddedildiğinde 1.031 net kaynak kaybının 993’ü sürüyor. Yalnız PCA girdisini değiştirmenin iyimser sınırı %52,81. İlk rastgele çekim sıfırken de kalan 11 türde t80’de kayıp görüldü. SCD kapatılınca kayıp arttı. Yedi arşiv doğrulandı ve A100 kapatıldı.

**[User report/Plan, 19 Aralık 2026] [Aktarım geçerliliği ve PointDA-10 Tablo 5](transfer_validity_20261219.md) · [P1–P5 sırası](plans/submission_20261218.md).** Yöntem seçiminde kullanılmış verilerle genelleme iddiası kurma. Önce ayrı nesnelerde geliştirme. Dört yeni PointDA yönü sabit sürüme, tam ModelNet40-C tekrarları en sona bırakıldı.

**[Run/Inference, 18 Aralık 2026] [12 testin sıralı özeti ve hakem kararı](submission_review_20261218.md) · [Gönderim planı](plans/submission_20261218.md).** 5–30° referansı korunuyor. Üç B1 panelinde 60° kabul ve en çok 30° hareket Rotation’da 4, 16, 6 ek doğru getirdi. z ±60° riski sürüyor. Background’da kaynak hatalarının düzeltilmesi öncelikli. Tam serinin tohum 1 ve 2’si açık.

**[Run/Inference, 18 Aralık 2026] [Tam ModelNet40-C, tohum 0](submit_controls_20261217.md#tam-modelnet40-c-sonuçları) · [15 bozulma grafiği](evidence/submit_controls_20261217/full_s0.png).** 390/390 blok doğrulandı. B96’da t50 + geç PM, 30 adımlı CloudFixer’a göre Point-MAE’de +3,53, Point2Vec’te −0,91, DGCNN’de +0,64 puan. CF30 süresi yöntemin 2,71–2,96 katı. Ham PCA önerisiyle ortalama fark +0,015 puan. Tohum 1 ve 2 açık. [Scan’de doğruyu koruma ve hata düzeltme](submit_controls_20261217.md#scan-p3te-doğruyu-koruma-ve-hatayı-düzeltme).

**[Run, 18 Aralık 2026] [Eşli Scan P3](submit_controls_20261217.md#scan-p3-sonuçları-ve-yorumu).** Aynı 64 nesne ve üç tohumda Point-MAE ile CF30 %43,92, eski LION %39,93, LION t50 %38,72, kaynak %38,02, XYZ t50 %35,38. LION t50 − XYZ +3,33 [1,08, 5,90] puan. Tam Scan protokolünden ayrı değerlendirin.

**[Run, 17 Aralık 2026] [Tek geçişli eksen sınaması ve Scan P3](submit_controls_20261217.md).** Yeni 64 nesne ve üç tohumda eğik ±45° kazancı 29,69–33,07 yüzde puan. X ve z ±60° doğru sayısı aynı, gerçek Rotation s5 farkı 0 ve +0,52. D 5–30° korunuyor.

**[Run/Inference, 17 Aralık 2026] [Beş L4 paneli ve Scan P3](publication_confirm_20261217.md) · [Dönüş grafiği](evidence/publication_confirm_20261217/signed.png).** 64 ayrı nesne ve üç tohumda yüzey kontrolünün Rotation dışındaki yararı Point2Vec ve DGCNN’de tekrarlandı. 5–30° korundu. Geniş aralık çapraz dönüşlere yardım ederken z ±60° kaybı sürüyor. CF10 karşısında doğruluk ve süre avantajı var. CF30 karşısında genel üstünlük kanıtlanmadı. Scan LION−XYZ farkı t0'da da mevcut.

**[Run/Inference, 17 Aralık 2026] [Dört Point2Vec pilotu tamamlandı](publication_pilots_20261217.md).** ModelNet40-C’de t50 + geç PM %75,00, CF30 %75,21, CF10 %68,37. Yüzey kontrolü gereksiz dönüşleri engelliyor. [Açı grafiği](evidence/publication_tests_20261215/pose_angles.png) 60°’ye genişletmenin eksene bağlı ters etkisini gösteriyor. ScanObjectNN-C’de iki XYZ ağırlığı arasındaki değişim açığı kapatmadı. 5–30° referansı korunuyor.

**[Run/Inference, 15 Aralık 2026] [Yayın kararı, katkıların kaynakları ve öncelikli deneyler](publication_readiness_20261215.md).** Tam ModelNet40-C referansı olan dört modelde t50 + geç PM, önceki SCD + PM’ye göre +0,97, plain CloudFixer’a göre −0,24 puan. Eşli 512 nesnelik panelde artışın neredeyse tamamı Rotation’da. Scan’deki kayıp sürüyor. Yöntem değişmedi. [Nesne düzeyinde yeni eşli sayımlar](evidence/publication_review_20261215/paired.json)

**[Run/Code, 4 Aralık 2026] ScanObjectNN-C için CloudFixer ve BFTT3D okuyucuları 8.715 bozuk ve 581 temiz örnekte aynı XYZ ve etiketleri verdi.** İki yöntemde de gözlem ile düzeltmenin olasılıklarını eşit ortalamak beş modelde t50'yi %42,86'dan %46,65'e, CloudFixer'ı %50,10'dan %50,27'ye taşıdı. [Çıktı kontrolü, difüzyon girişi ve yörünge deneyi](scan_axis_20261204.md)

**[Decision, 4 Aralık 2026]** PointDA giriş düzeltmesi, ModelNet40-C’deki yakın sonuçlar ve açık ScanObjectNN-C araştırma sorusu [güncel baseline kaydında](current_baseline.md#pointda-10-scannet-ve-scanobjectnn-c-için-ön-işleme) birlikte açıklanıyor.

**[Run, 2 Aralık 2026] PointDA-10 gerçek ScanNet hedefinde, aynı 1.769 nesnede standartlaştırılmış plain CloudFixer ve düzeltilmiş t50.** ModelNet kaynağında CF %52,23 ve t50 %50,14, ShapeNet kaynağında CF %42,85 ve t50 %44,43. Özgün giriş ölçeğinde plain CF sırasıyla %12,66 ve %22,95. ScanObjectNN-C’de de beş başlığın çıktısını özgün nesne merkezine ve yarıçapına döndürmek CF−t50 farkını 7,24 puandan 6,81 puana indirdi. [PointDA eşli A100 karşılaştırması](pointda_plain_cf_20261202.md) · [ScanObjectNN-C tam çerçeve testi](evidence/scan_native_frame_replay_20261202/full_results.md)

**[Run, 2 Aralık 2026] ScanNet kökeni, difüzyon giriş ölçeği ve ScanObjectNN-C açığı.** PointDA ve ScanObjectNN-C'de bazı kaynak sahneler ortak; kullanılan nokta dizileri ayrı. Tam A100 kontrolünde difüzyon girişini merkezleyip standartlaştırmak t50’yi ModelNet→ScanNet’te %7,46'dan %50,14'e, ShapeNet→ScanNet’te %6,11'den %44,43'e çıkardı. ScanObjectNN-C'de plain CF ile t50'nin difüzyon girdileri 8.715/8.715 eşleşti. Eski ve yeni LION'un aynı Scan A100 koşusundaki PM sonuçları %37,61 ve %36,41. [Veri ve kod denetimi](scannet_scanobjectnn_pipeline_20261202.md) · [Scan'de gerçek FPS ve A100 giriş çerçevesi](scan_native_frame_replay_20261202.md) · [Tam LION sonucu](lion_scan_surface_pm_20261202.md)

**[Run, 2 Aralık 2026] ModelNet40-C'de LION'a taşınan t50 yüzey PCA ve geç PM, aynı Point-MAE ile %64,44 verdi.** Eşli eski LION %63,71, tarihsel CloudFixer XYZ t50 baseline'ı %71,76. Yeni LION rotasyonda +23,26 puan, diğer 14 bozulmanın ortalamasında −0,88 puan verdi. [15 bozulmanın sayımı, güven aralığı ve süreler](lion_surface_pm_20261202.md)

**[Run, 2 Aralık 2026] ScanObjectNN-C'de eski ve yeni LION'un Point-MAE karşılaştırması ayrı A100'de başladı.** İlk 64 eşli nesne Drive'dan geri doğrulandı. Aynı gün plain CloudFixer ile XYZ t50 arasındaki 7,24 puanın ham/koordinat referansından bağımsız olduğu yeniden sayıldı. DGCNN pilotunda ise düzeltilmiş girdilerin ölçeğini gerçekten değiştirmek yöntemin göreli doğruluğunu etkiledi. [LION koşusu](lion_scan_surface_pm_20261202.md) · [CloudFixer referansları ve çerçeve deneyi](scan_cloudfixer_accuracy_protocols_20261202.md)

**[Run, 2 Aralık 2026] Eski LION N8 ham modele ModelNet40-C'de +3,85, ScanObjectNN-C'de +3,59 puan kazandırdı. Güncel t50'nin kazancı +11,16 ve +0,89 puan.** Üç ortak mimarinin tam testleri. Aynı XYZ ağında ShapeNet ağırlığı temiz Scan gürültü hatasını düşürdü. DGCNN'in 32 nesne × dört bozulmadaki doğru sayısı 42'den 33'e indi. [Ağırlık, sınıflandırıcı ve arka plan kontrolleri](scan_cause_20261202.md)

**[Run, 2 Aralık 2026] ScanObjectNN-C'deki CloudFixer açığının %93,69'u PCA dönüşü uygulanmayan girdilerde.** Ortak üç mimaride t50 / CF ModelNet40-C'de %74,06 / %74,08, Scan'de %45,54 / %51,14. Aynı sınıf ve gürültüyle sınanan temiz nesnelerde XYZ prior'ı Scan'de sekiz sınıfın tamamında daha yüksek hata verdi. [Tam arşiv ayrımı ve eşli deneyler](scan_gap_20261202.md)

**[Run, 2 Aralık 2026 TRT] ScanObjectNN-C tam testinde güncel t50 + geç PM beş modelde de plain CloudFixer’ın gerisinde kaldı.** Şiddet 5 ve seed 0’da 43.575 eşli tahmin üzerinden ortalama %42,86 ve %50,10, fark −7,24 yüzde puan. [Beş modelin sonuçları ve arşiv](scan_t50_five_20261201.md#tam-test-sonucu)

**[Run, 1 Aralık 2026] PointDA-10 ScanNet tam testi tamamlandı.** Seed 2 ve her yönde 1.769 nesnede, ModelNet/ShapeNet kaynaklı DGCNN %52,97/%44,88, kilitli t50 + PM %7,46/%6,11 ve gerçek t0 %7,97/%6,78 verdi. İki yönde de tahminler `plant` sınıfında yoğunlaştı. 224 Drive bloğu ve tam arşiv yeniden sayıldı. [Sınıf recall’u, süreler ve CloudFixer Tablo 5 referansları](pointda10_scannet_t50_20261201.md#tam-test-sonucu)

**[Run/Decision, 1 Aralık 2026] Point2Vec tam ModelNet40-C karşılaştırması tamamlandı.** Şiddet 5 ve seed 2’de üç adayın 111.060 tahmini doğrulandı. Mevcut t50 %76,34, arşiv CloudFixer %77,24. En yüksek yeni sonuç N8/K80/t60 + eşit geç PM ile %76,53 (+0,19 puan, %95 GA −0,01 ile +0,40). N6 yöntemi yaklaşık %15 daha kısa çıkarım süresinde −0,42 puan verdi. Mevcut t50 baseline’ının korunması önerildi. [Tam bozulma tablosu](evidence/point2vec_candidates_20261130/report.md) · [Deney ve arşiv kaydı](point2vec_full_candidates_20261130.md#tam-test-sonucu)

**[Run, 30 Kasım 2026] 11.016 ayarlık XYZ/SCD/PCA/PM pilotu ve ayrık doğrulama tamamlandı.** Dört modelin eşit ağırlığında N6/K100/t50 + eşit geç üçlü PM, geliştirmede mevcut N8/K80/t50'ye karşı +1,24 puan verdi. Ayrı 96 nesne × 15 bozulma × 2 seed'de baseline %69,24, aday %68,86. Eşli fark −0,38 puan (%95 GA −1,17 ile +0,39). Background +12,24, Rotation −10,55 puan. Mevcut baseline korundu. [Model ve bozulma sonuçları](surface_grid_pilot_20261129.md#ayrık-doğrulama-ve-baseline-kararı) · [54 geometrinin parametreleri ve PM sonuçları](evidence/surface_grid_20261129/development_by_geometry.csv)

**[User report/Decision, 29 Kasım 2026] Güncel tez baseline’ı `pose_pca_surface_t50` + geç PM.** Önceki SCD + PM’ye göre tam Rotation kazancı Point2Vec’te +16,90, DGCNN’de +11,95, CurveNet’te +5,15, PointNeXt’te +17,87 puan. Point-MAE için eşli panel ve kısmi tarihsel kapsam ayrı raporlandı. [Güncel baseline, beş modelin sonuçları ve çalıştırma komutları](current_baseline.md) · [Dört modelin bozulma bazında 60 sonucu](evidence/cloudfixer_surface_four_20261128/report.md)

**[Run] 2026-11-29 — ScanObjectNN-C üzerinde CloudFixer ve beş kaynak model.** 15 bozulmanın şiddet 5 taramasında kaynağa göre değişimler Point2Vec −0,68, Point-MAE +6,31, DGCNN +8,48, CurveNet +6,78 ve PointNeXt +4,21 puan. [Sonuçlar, checkpoint’ler ve arşiv](cloudfixer_scan_20261128.md#beş-modelin-tam-test-sonucu).

**[Run] 2026-11-29 — Dört modelde yüzey onaylı t50 PCA tam testi.** Dört modelde 148.080 PM/t0 kaydı ve 1.170 kapalı blok doğrulandı. All-15 aday PM doğrulukları DGCNN %71,92, CurveNet %74,68, PointNeXt %75,56, Point-MAE %71,76. [Tam deney ve tablolar](cloudfixer_surface_four_models_20261128.md#tam-test-sonucu).

**[Paper/Code] 2026-11-28 — Yüzey onaylı PCA için atıflar ve özgünlük sınırı.** [Li vd. ile kod karşılaştırması, düzlemsellik formülünün kaynağı ve tezde kullanılabilecek ifade](cloudfixer_surface_attribution_20261128.md) · [BibTeX](papers/surface_pca_references_20261128.bib).

**[Code/Run] 2026-11-28 — t50 yüzey onaylı PCA’nın sayısal açıklaması.** [25 nokta üzerinde PCA, SCD, yüzey kararı ve gerçek Point2Vec örnekleri](cloudfixer_surface_walkthrough_20261128.md). [Dört source model için yeni A100 oturumuna devir](cloudfixer_surface_four_models_handoff_20261128.md).

**[Run] 2026-11-24 — Point2Vec tam ModelNet40-C taraması tamamlandı.** Rotation PM %48,06 → %64,95 (+16,90 puan). All-15 PM %74,95 → %76,34 (+1,39 puan). CloudFixer all-15 %77,24. Diğer 14 bozulmanın 3 tanesinde adayın PM doğru sayısı tarihsel baseline’ın altında kaldı. r34 kapatıldı. [Tam tablo ve doğrulama](cloudfixer_surfacefull_gpu_20261124.md#tam-test-sonucu)

**[Run/Decision] 2026-11-24 — Yüzey normaliyle onaylanan tek t50 PCA, ayrı 512 nesne ve üç seed.** Rotation PM %46,09 → %64,58 (+18,49 puan), all-15 %73,90 → %75,14 (+1,24), clean %91,34. Rotation dışındaki 14 türün dokuzunda −0,07 ile −0,33 puan gözlendi. Her türü koruma koşulu geçilmedi, tam tarama açılmadı. Ortak A100 p50 +%2,16 ve p95 +%1,10. Drive arşivi doğrulandı ve A100 kapatıldı. [Tam tablo, belirsizlik ve karar](cloudfixer_surface512_gpu_20261123.md#512-nesnede-doğrulama-sonucu).

**[Run/Complete] 2026-11-23 — CF-XYZ N8, üç model, tam ModelNet40-C.**
Tam2468×15/s5/seed0/B96. Source / aynıN8terminal / PM:
DGCNN58.835764/70.680713/71.139924%; CurveNet64.011345/73.841167/74.243652%;
PointNeXt65.837385/73.987034/74.278768%. CF71.277688/75.931929/75.018909%.
PM terminali üçünde artırdı; CF toplamda önde. Background+Rotation dışındaki13
türün toplamında PM net+689/+120/+451doğru; iki türdeki kayıp toplamı tersine çeviriyor.
390blok/15ZIP, iki ham sayım, raw+knowledgepaketi Drive→freshhost SHA/CRC,
review0/0/0 geçti. Primarythesis-integration7b438d9; officialcloudflush12:27,
yalnızownedr25stop12:28UTC doğrulandı. Poststop envanteri0oturum/0CUh.
[Tam tablolar ve yorum](cloudfixer_baseline_multibackbone_results_20261123.md) ·
[Corruption bazında eşleşmeli sayılar ve yorumlar](cloudfixer_baseline_corruption_diagnostics_20261123.md) ·
[Yayın/kapatma](cloudfixer_baseline_multibackbone_integration_20261123.md) ·
[Yürütme/kurtarma](cloudfixer_baseline_multibackbone_20261123.md).
Aşağıdaki eski running/no-result ifadeleri tarihseldir; bu görev tamamlandı.

**[Run/Decision] 2026-11-23 — Yüzey normaliyle onaylanan tek t50 PCA.** Arşiv tekrarında Rotation %42,19→%62,50, all-15 %75,73→%77,24. Diğer 14 satırdan 12’si korundu, ikisi yükseldi. Ayrı clean paneli %92,97. Ayrı 512 nesnenin A100 doğrulaması yukarıda kayıtlıdır. [Kural, kontroller ve karar](cloudfixer_selective_rotation_20261123.md). [Geometrik ilham kaynağı, Straub vd. CVPR 2014](papers/straub2014_manhattan_frames.md).

**[Run/Decision] 2026-11-23 — Ayrık all-15 PCA pilotu.** 128 nesne × 15 bozulma, seed 0. Baseline PM %75,73, PCA t50 %73,44, sekiz adım %73,59. İki kol Rotation’da kazanıp kalan 14 satırın her birinde düştü; genel baseline korundu. [Bozulma tablosu, hız, belirsizlik ve arşiv](cloudfixer_pca_all15_20261123.md#all-15-pilot-sonucu).

**[Run/Decision] 2026-11-23 — Denoiser çıktısında PCA ve SCD rotasyonu.** Eşlenmiş 128 nesne × 3 seed üzerinde tek t50 ve sekiz adımlı PCA, Rotation PM doğruluğunu +11,20 ve +12,50 puan artırdı. Clean kayıpları −4,17 ve −4,43 puan. Kademeli SCD −6,25 Rotation puanı ve +%15,4 Rotation p95 verdi. Kayıtlı tüm15 genişletme koşulları geçilmedi. [Deney, arşiv ve karar](cloudfixer_rotation_feedback_20261123.md#odak-pilotu-sonucu).

**[Run/Complete] 2026-11-22 23:13 UTC — OriginalCF, üç alternatif head, tam ModelNet40-C all15.**
DGCNN/CurveNet/PointNeXt CF%71.277688/%75.931929/%75.018909; eskiLIONN8PM'e
+7.336575/+10.253917/+4.392220pp. All2468×15/s5/seed0/B64,585blok/135satır
hamID/etiket/logit/RNG sayımı ve son15ZIPDrive→host SHA/CRC geçti.
Density/Cutout/Occlusion kayıpları ve BackgroundPointNeXt rawsource üstünlüğü
korunuyor; farklıprior/ön işleme, tekseed, bütünpipeline kıyası. YeniCF-priorN8
buüçhead'de ölçülmedi. [Tam tablolar ve çıkarımlar](cloudfixer_multibackbone_results_20261122.md),
[çalıştırma/koruma/kapatma kaydı](cloudfixer_multibackbone_preparation_20261122.md).
Kod/knowledge thesis-integration@ad18e42; officialDrivecloudflush geçti, yalnızownedr16
23:12UTC kapatıldı ve serverenvanteri/0CUh doğrulandı. GPUişi tamamlandı.

**[User decision/Run/Inference] 2026-11-22 — Rotation is the research priority.** The current frozen N8/K80 late-PM baseline scores 48.06% against plain CloudFixer 69.49% on Rotation. Its existing three readouts have a 52.07% convex-reweighting upper bound. Surface normals and whole-cloud PCA both reduced moderate compound tilts on raw development clouds and worsened 60° rotations. The proposed denoiser-side comparison applies one PCA or SCD rotation at t50 before all three PM reads. [Rotation refocus and CPU diagnostics](cloudfixer_rotation_refocus_20261122.md).

**[Run/Decision] 2026-11-22 — Independent filtered-t10 and multiscale SCD follow-up.** On 256 new objects filtered three-vote PM gained 2.08 pp Background, 1.56 pp over the random-view control, and one net correct across 15 corruptions. p95 +2.81%. The two-scale SCD candidate lost two Background events on a separate 64 objects. Exploratory filtered t10 alone gained 6.77 pp Background versus baseline PM. [Completed experiment and verified archives](cloudfixer_background_followup_20261122.md).

**[Paper/Code/Artifact] 2026-11-22 — ScanNet / ScanObjectNN and prior training domains:**
[Dataset and checkpoint audit](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md)
separates PointDA-10 ScanNet (10classes/natural shifts) from ScanObjectNN-C
(15classes/corruptions). CloudFixer trains each source-domain prior separately;
ScanNet-target transfers use ModelNet/ShapeNet priors, ScanNet-source transfers
use its own prior. Fresh public Drive lists8diffusion checkpoints including
ScanNet, with no ScanObjectNN-named prior. Our accepted Scan tests use the same
ShapeNet-all55 LION with dataset-specific Scan classifiers. No new GPU/model run.

**[Run/Decision] 2026-11-22 — Background guidance and high-start-noise PM pilot complete.** On 128 paired objects K120 gained 3.39 pp on Background but its own terminal gained 4.43 pp. K160 PM interaction −1.30 pp, nominal 95% CI [−3.91, +1.30]. The separate all-condition pilot favored the filtered t10 view descriptively (+2.08 pp Background, +0.49 pp all15, p95 1.028×). No candidate met the full adoption gates. [Paired results, recommendations and verified recovery](cloudfixer_background_pilot_20261122.md).

**[Run/Inference/Open] 2026-11-21 — Background limit of late-PM reweighting.** On the full seed-2 Point2Vec trace, 779 of 856 Background errors share a strict rival across t20/t10/t0. Reweighting those probabilities can reach at most 68.44% versus plain CloudFixer 76.09%. [Recount and fixed-cost SCD/PM proposals](cloudfixer_background_guidance_pm_20261121.md).

**[Run/Decision] 2026-11-21 — CloudFixer gradient-free rotation pilot.**
Fixed-target Kabsch improved Rotation by +3.65 pp. Progressive gave +3.13 pp
and +0.17 pp all15. Classifier-selected output and feedback each fell 9.90 pp
on Background. No arm passed the registered continuation gates.
[Paired accuracy, timing, uncertainty and evidence](cloudfixer_rotation_pilot_20261121.md).
The [spectral correspondence follow-up](cloudfixer_spectral_rotation_pilot_20261121.md)
completed on 12 disjoint objects, 16 conditions and three seeds. All three
placements tied their matched Background counts at 18/36 and added 1.31–2.39%
B1 policy time. No arm passed its expansion screen.

The [direct SCD rotation pilot](cloudfixer_scd_rotation_pilot_20261121.md)
completed on another 12 objects with the same conditions and seeds. It tied
N8 on Rotation (21/36), Background (26/36) and all15 (441/540).
It gained 0.56 pp all15 over three fixed-target Kabsch updates. It missed
the preregistered Rotation improvement over N8 required for expansion.

**[Decision/Run/Code/Inference] 2026-11-21 — CloudFixer XYZ operational baseline and geometry focus:**
New development reference: N8/K80/tau.1/retained.95 equal late PM[20,10,0],
existing tested Point2Vec `proximal_pm` arm. A74.954079% trails plainCF77.244733%;
B supports shared-trajectory latePM, not Point2Vec whole-policy superiority.
Rotation/background account for795/848 net deficit; matching CF there leaves53.
[Baseline and falsifiable next-stage analysis](cloudfixer_baseline_rotation_background_20261121.md) ·
[Full A/B test record](cloudfixer_ab_detailed_tests_results_20261121.md).
[Gradient-free rotation literature and two testable updates](cloudfixer_gradient_free_rotation_20261121.md)
records the required method citations, single versus progressive denoising-step
pose updates, and per-corruption harm checks for both proposals.
[New-session rotation experiment handoff](cloudfixer_rotation_agent_handoff_20261121.md)
starts from the published research record in a new worktree.
Historical LION code/results retained. No new GPU/tuning.
[Selective integration record](cloudfixer_baseline_integration_20261121.md):
primary code/results commit `ab88723` published to `origin/thesis-integration`.

**[Run/Code] 2026-11-21 — A/B detailed tests and accepted results:**
[Detailed Turkish inventory](cloudfixer_ab_detailed_tests_results_20261121.md)
records full Point2Vec A and reserved256/three-seed Point-MAE B, all readout
families, negative outcomes and native/recovery limitations. Both studies are
complete; no new GPU phase. [Numerical evidence](evidence/cloudfixer_ab_record_20261121/verified_report_tables.json).

**[Paper/Code/Run/Inference] 2026-11-18 — Which methods outperform CloudFixer?**
The [Turkish citation review](cloudfixer_citation_review_20261118.md) compares the
actual CloudFixer variants in GSDTTA, Uni-Adapter, Point-Cache and SMART-PC,
with primary tables, methods, a search ledger and a conditional publication target.
The [local study](cloudfixer_thesis_readiness_20261118.md) recounts 240 LION
archives and compares the same 128 development objects to the XYZ system.
Four-readout averaging improves all eight LION terminals at seed 0, while on
the intersected Point-MAE objects LION PM trails native CloudFixer by 4.95 pp.

**[Run/Code/Complete] 2026-11-14 — full-data N5 versus N8+PM comparison:**
All60groups/240raw archives/365880predictions independently recounted: all15/s5,
ModelNet40-C2468 and accepted ScanObjectNN-Cmain_split581, four frozen heads,
freshseed0/B32/tailsretained, uniformBackgroundN5/N8. N8PM higher in all8cells
by0.6969–2.2949pp; one-seed descriptive whole-policy comparison. Host/Drive
persistence complete; final cloud flush verified. Owned r9A100 remains live,
Drive unmounted after flush; no runtime teardown authorization.
[Accepted table/proof/limits](fulltest_n5_proximal_n8_results_20261114.md),
[execution and recovery](fulltest_n5_proximal_n8_20261112.md).

**[User decision/Code] 2026-11-13 — no separate GPU duration approval:**
Requested Colab research runs proceed after documented preparation without an
extra GPU confirmation. This supersedes historical 60-minute approval gates.
Google account consent and runtime-close authorization remain separate.
[Current policy and validation](colab_gpu_task_authorization_20261113.md).

**[Paper/Code/Inference/Open] 2026-11-12 — CloudFixer denoiser and training provenance checked:**
[Model/training/transfer audit](cloudfixer_denoiser_transfer_audit_20261112.md)
identifies Point-E-derived XYZ-only `base40M-uncond` Transformer, source-trained
author weights and the published training/checkpoint paths. LION's ShapeNet
prior versus ModelNet40-source training is a comparison confound; raw XYZ
weights cannot replace a conditioned four-channel latent prior unchanged.
Physical-space proximal+PM transfer is plausible, not implemented or measured.
No checkpoint download, model/GPU run, baseline or peer-runtime change.

**[User decision/Run/Closed] 2026-11-10 — completed terminal/logit pilot runtime closed:**
User accepted completion and authorized closure. Owned
`tta-terminal-logit-pilot-a100-20261110-r1` stopped successfully; independent
server inventory confirms absence. Peer CloudFixer session preserved.
Pilot findings already published at `2eaa8e8`; raw/derived archives remain on
Drive and Mac, SHA/CRC reverified before closure. No new inference or expansion.
[Results](terminal_logit_pilot_results_20261110.md),
[closure proof](evidence/terminal_logit_pilot_20261110/runtime_closure_20261110.json).
Earlier retained/no-teardown statements below are historical and superseded.

**[Run/CPU/Inference] 2026-11-10 — terminal acceleration + same-logit LM–PM pilot complete:**
[Accepted results](terminal_logit_pilot_results_20261110.md),
[execution/provenance](terminal_logit_pilot_study_20261108.md).
Fixed32objects/all15/s5/seed0/B32,three fresh operational repeats; repeat0 primary.
T5329/480=68.5417%; P5324/480=67.5000%; T8334/480=69.5833%; P8325/480=67.7083%; P8-PM344/480=71.6667%; P8-LM345/480=71.8750%.
T5→P5 -1.0417pp,95%CI[-3.5417,+1.2500],32.1167%less time; T8→P8 -1.8750pp,95%CI[-4.3750,+0.6250],35.3848%less time; P8-PM→P8-LM +0.2083pp,95%CI[+0.0000,+0.6250]; P8→P8-PM +3.9583pp,95%CI[+2.0833,+6.0417],-42.0284%less time.
Native same-state floor fails55/80: descriptive results only, no isolated causal
attribution or noninferiority claim. LM/PM use identical saved four logits.
Raw/source/native/model/label/Drive→Mac SHA/CRC and independent recount/bootstrap
verified; all corruption/count/paired/time/memory tables preserved. No full-data
expansion, tuning or baseline change. Owned session
`tta-terminal-logit-pilot-a100-20261110-r1` closed under later explicit user authorization.
Earlier pending/WAIT_USER/consent headlines below are preserved dated history,
superseded by completed same-session recovery and this accepted bounded result.

**[User decision/Run/Open] 2026-11-10 — terminal/logit same-session recovery resumed:**
User explicitly requests reconnection. Same endpoint/kernel896/A10080 respond;
Drive mount and required file access pass, canonicalcell3 completes. Setup
backup then canonicalcell4–10/current-native deployment/smoke/pilot remain
ordered gates. No new runtime, reset or science result. Earlier connection loss
is preserved; no additional auto retry on another loss.
[Current execution](terminal_logit_pilot_study_20261108.md).

**[Run/Failure/Open] 2026-11-10 — terminal/logit pilot WAIT_USER after connection loss:**
[Current incident and exact next gate](terminal_logit_pilot_study_20261108.md#2026-11-10--connection-loss-after-user-drive-authorization)
records `Connection was lost` in the CLI working-directory prelude before the
Drive-verification file was submitted. User reports Drive consent complete;
actual mount/asset access is unverified. Server inventory still lists the same
owned A10080High-RAM endpoint, but kernel state is unknown. No cell3–10,
deployment, smoke or pilot ran. No retry/replacement/new cell/restart/teardown;
wait for the user's command. Raw failure/source/setup evidence is locally
SHA/CRC verified; Drive backup pending. Earlier setup/consent headlines below
are historical. Completed CPU code/tests remain published.

**[Code/CPU/Run/Open] 2026-11-10 — terminal/logit pilot implemented; Drive consent pending:**
[Owned execution record](terminal_logit_pilot_study_20261108.md) supersedes the
preparation-only handoff status below. Isolated source `c76d6b9` adds true
terminal-only proximal N5/N8 and five-arm pilot, plus same-logit LM/PM reducer;
888 project tests/2skip/564subtests pass, independent review resolved.
Registration fixes32IDs/all15/s5/seed0/B32/three operational repeats; no full
expansion or baseline change. Owned High-RAM A10080 session
`tta-terminal-logit-pilot-a100-20261110-r1` completed cell1/reconnect and cell2
Python3.8 verification (only user-deferred fastrlock pip failure). Await user
Drive authorization before cells3–10/deployment/smoke/pilot. No new accuracy,
latency or native-repeat result; no auto replacement/retry on loss. Runtime
remains live and is not closed.

**[User decision/Open] 2026-11-08 — separate-agent small-pilot handoff prepared:**
[Terminal acceleration + Logit Mean handoff](terminal_logit_pilot_agent_handoff_20261108.md)
requires a fresh worktree/experiment branch from latest `origin/thesis-integration`
and a new owned High-RAM A100 session. Proposed32-ID/all15/seed0 pilot compares
matched terminalN5/N8 classic/cheap pairs plus one cheapN8 PM trace for offline
LM–PM. Documentation only: no implementation, allocation or pilot run yet;
no automatic full-data expansion or default change.

**[User decision/Code/Run/Open] 2026-11-08 — accelerated baseline active; two future tests registered:**
[Current baseline and executable contract](current_baseline.md) now select
`lion_proximal_pm_n8_v1`: cheap/proximal tau=.1, N8 for every corruption,
equal PM2/4/6/terminal, controlled backend. B128 is default for single-head
ModelNet40-C/Point-MAE; other supported selectionsB32. Accepted all15 speed
evidence is27.6730% less time/−.0135pp versus tunedN8PM, one exposed seed.
Integrated artifact-host CPU checks are not a new GPU benchmark; cache/RNG/
observer overhead and float64-versus-float32 near-tie parity remain unmeasured.
Historical8/35profile remains explicit. **Planned, not run:**
[terminal acceleration without PM](plans/proximal_terminal_without_pm_20261108.md),
[Logit Mean versus Probability Mean](plans/logit_mean_readout_20261108.md).
The latter advances the existing25October question using the same saved four
class-logit vectors, with Li et al. v3 appendixB.4/D attribution. Accuracy
benefit is unknown; PM stays active. Both runtimes remain closed; earlier
no-default-promotion/live statements below are dated history.

**[Run/CPU/User decision] 2026-11-08 — detailed corruption record; Colab runtimes closed:**
[Common-horizon results](lion_guidance_uniform_horizon_results_20261108.md) contain
all15 corruptions × four accuracy/count entries, PM contribution, paired deltas/
95%CIs/corrected-harmed counts, three measured pipeline times per corruption,
amortizedms and time saving, plus original run/runtime provenance.
[Unrounded evidence](evidence/lion_guidance_speed_20261107/uniform_per_corruption_detail_20261108.json),
[comparison policy](current_baseline.md), [verified documentation backup](evidence/lion_guidance_speed_20261107/documentation_archive_receipt_20261108.json).
R5 and R6 were closed under explicit user authorization after archival;
server inventory is empty. [Shutdown receipt](evidence/lion_guidance_speed_20261107/colab_shutdown_20261108.json).
Earlier live/pending entries below retain their dated historical meaning.

**[Run/CPU/Decision] 2026-11-08 — common-horizon Background and new all15 complete:**
[Fixed-horizon report](lion_guidance_uniform_horizon_results_20261108.md).
All15 use N5terminal/N8candidates. Background:N5 24.9595%,tunedN8terminal30.0243%,
N8PM30.1053%,cheap30.5916%. Newall15:N5 61.4452%,N8terminal62.5716%,
N8PM63.7358%,cheap63.7223%; cheap−PM−.0135pp,95%CI[−.1810,.1540],
27.6730% less time. Same-margin checks pass under revised policy.
Absolute Background accuracy drops sharply versus historicalN35; preserve both.
User-directed afterN35result, one seed/development exposure, no unseen confirmation.
Independent111060rows/900times/37020terminalrecount passed; raw/source archives
Drive/local verified. Raw/source/derived archives Drive/local verified; runtime r5/monitor16794 retained.

**[Run/CPU/Decision — historical N35 Background policy] 2026-11-08 — all15 extension complete: speed benefit with Background accuracy loss:**
[Final all15 report](lion_guidance_all15_results_20261108.md). All2,468 IDs/seed0/B128:
tuned PM66.0157%,cheap65.7293%,29.5625% less pipeline time. Difference−.2863pp,
paired95%CI[−.4727,−.0972]pp: the −.3pp noninferiority criterion is not met.
Background alone loses3.6062pp. Frozen [macro14 primary](lion_guidance_macro14_results_20261108.md)
remains PASS (27.6721% less time,−.0492pp). Saved tuned N8/35 terminal64.9055%
is accuracy-only; no terminal-only latency. Independent full raw/count/time/CI
review passed. No retuning/default promotion. Owned speed r5 and monitor16794
remain live; source and complete raw archives are Drive/local verified.

**[Paper/Code/Run/Inference] 2026-11-08 — LION paper-to-code originality audit:**
[Step-by-step primary-paper and actual-source comparison](lion_integration_originality_audit_20261108.md)
separates PM's retrospective precedents, LION/3DD inherited behavior and the
specific frozen bidirectional-trimmed latent Chamfer solve/DDIM bridge.
Generic ensembling/proximal/backward-free principles are established; the
particular integration is a concrete adaptation, with no first-use proof.
Secondary GSD/PxP, sparse, semantic, density and feature experiments are mapped
separately. The accepted80/148/107ms record is Point-MAE/ModelNet macro14/B128,
not an eight-endpoint cheap-speed result. The later all15 extension saves29.5625%
with-.2863pp/CI[-.4727,-.0972], failing the frozen accuracy margin; macro14
remains qualified. No new GPU/runtime/default changes.

**[Run/CPU/Open] 2026-11-08 — full macro14 speed result accepted; Background extension running:**
[Validated report](lion_guidance_macro14_results_20261108.md): all 2,468 IDs, seed0,
common B128, three disjoint runtime groups. Cheap guidance uses 27.6721% less
pipeline time than tuned N8+PM, with accuracy 66.0888% versus 66.1380%
(delta −0.0492pp; paired object CI [−0.2200,+0.1245]pp). Frozen primary gates pass.
N5 terminal is 64.0513%; saved tuned N8 terminal is 64.8964% (accuracy only,
no separate latency). PM adds 1.2416pp on its own N8 traces. Cheap remains
33.45% slower than N5 terminal. Separate user-requested Background N35,
all 2,468 IDs/seed0/B128 is running on owned speed r5; no all15 result yet.
One-seed/development/native variation and unguided-attribution limits remain.
[Execution, failures and ownership](lion_guidance_speed_20261107.md).

**[User decision/Run/Inference/FAIL] 2026-11-08 — PM lowband halfmix accuracy candidate closed:**
[Current R6 record](gsd_lowband_quarter_comparison_r6_20261108.md).
User closes the PM SCD/GSD halfmix candidate as **FAIL: no demonstrated accuracy
gain over operational SCD in the tested M100 follow-up**. The16-object pilot's
+2.50pp did not replicate in the accepted448-object comparison below. No default
promotion or conditional external-dataset/source-model replication follows.
This is the candidate's research disposition; the617 screen remains incomplete,
and unresolved native variation prevents a universal or isolated causal claim.
Explicit coordinated user shutdown: ownr6 closed17:41UTC, monitor23310 stopped;
server inventory confirms no active sessions.33 raw archives/16789346159bytes
rehash on Mac; pending007control/008cache salvaged without scientific ACKs.
Shutdown metadata5732301B/14471f13 passes Drive+Mac SHA/CRC/all118member hashes.
Consumer503 at16:11 and subsequent ACK timeout17:13 remain failed history;
only archival/shutdown was authorized, no scientific resume or new GPU work.
Current448/all15/all3 are Drive+Mac accepted: SCD4438/6720=66.041667%,
half04410/6720=65.625%,M1004426/6720=65.863095%; M100-SCD−.178571pp,
conditional95%CI[-.610119,+.238095]. Fixed617 is incomplete; old partials retained.
Second-shard half0 originally failed v1's independent physical-basis loss
absolute1e-6 gate. Its v1 rejection remains; all completed jobs now have separate v2 receipts.
Failed raw and v1 rejection preserved. [Explicit post-hoc validator-v2 arithmetic
correction](basis_precision_validation_v2_20261108.md) qualifies all90 spectral,
30 control and two cache archives; numeric1e-6 remains, acceptance rule changes.
Separate v2 admission/controller recovery is CPU reviewed. Six actual Drive+Mac
imports passed; same-r6 GPU resume started13:55UTC with34 remaining workers.
Native repeat failure29/30 persists. Ownr6 closed; peer runtime untouched by this owner.

**[User decision/Run/Open] 2026-11-08 — existing r5 resumes after audited idle state:**
[Recovery evidence and current state](gsd_lowband_quarter_fast_retry_r5_20261108.md).
User authorizes same-VM continuation. Read-only console confirms both kernels
idle, no active build, and prepare+EMD markers only. Broken local client stopped;
new owner monitor30443 uses supported per-process REQUEST_TIMEOUT=60 and retries
incomplete canonical setup. Chamfer now passes; PointNet++ is running. No new runtime or peer operation; clock11:08:21UTC
unchanged. Earlier WAIT_USER entries remain dated history. No new accuracy yet.

**[Run/Failed/User decision/Open] 2026-11-08 — r5 connection loss, WAIT_USER:**
[Exact r5 incident and preserved preparation](gsd_lowband_quarter_fast_retry_r5_20261108.md).
Actual A10080GB/Drive/Conda/CUDA-toolchain/EMD checks passed; Chamfer cell6 CLI
reported `Connection was lost`07:37:23UTC, no completion marker. Per user boundary,
no retry/recovery/new allocation or new remote inspection until a new command.
Runtime not closed; actual execution state unknown. No research deployment,
profile/calibration/617 inference started. Clock11:08:21UTC unchanged; peer untouched.
Earlier running entries are dated history superseded by this incident.

**[User decision/Run/Open] 2026-11-08 — fresh quarter-screen r5 allocated:**
[Current runtime, clock and protocol](gsd_lowband_quarter_fast_retry_r5_20261108.md).
High-RAM A100 r5 allocation succeeded; cell1/reconnect pass and80GB verified.
Drive/Conda/CUDA-toolchain checks pass; monitor74712 runs native EMD build.
New separate four-hour attempt07:08:21UTC→11:08:21UTC. Frozen617/all15/three-arm
protocol retained, fresh actual-batch calibration required. Prior r3 connection
failure and r4 rejection preserved; peer untouched. No new accuracy yet.
Earlier WAIT_USER entries are dated history superseded by explicit user retry.

**[Run/Failed/User decision/Open] 2026-11-08 — fresh A100 retry rejected; WAIT_USER:**
[Cleanup, exact allocation error and retained preparation](gsd_lowband_quarter_fast_retry_20261108.md).
All verified own stale terminal processes are closed; server inventory had no
active runtimes. Colab rejected the new High-RAM A100 request, citing possible
quota/entitlement. No VM/endpoint or monitor was created, no fallback/retry,
no GPU research. Existing617 protocol and CPU code remain ready. Peer untouched;
waiting for a new user command. Earlier setup/running entries are dated history.

**[Run/Failed/User decision/Open] 2026-11-07 — quarter screen WAIT_USER:**
[Current incident and preserved CPU preparation](gsd_lowband_quarter_fast_20261107.md).
Own High-RAM A10080GB canonical cells1–9 completed with only the authorized
cell2 fastrlock deferral; cell10 CLI reported `Connection was lost`21:22:08UTC.
No cell10 completion marker. Per explicit user instruction, no retry/recovery,
new runtime or new remote inspection until a user command. Runtime not closed;
current execution state unknown. Deployment/profile/calibration/617 screen have
not started. Deadline00:33:04UTC remains unchanged; peer untouched. Previous
running/setup headlines below are dated history, superseded by this entry.

**[Decision/CPU/Run/Open] 2026-11-07 — bounded 25% PM M100 screen:**
[Current protocol, CPU checks and owned High-RAM setup](gsd_lowband_quarter_fast_20261107.md).
The user replaces the long B2 benchmark with 617/2468 test objects, all15/s5,
three matched arms and an entire new GPU phase capped at four hours. Larger
batches and exact tails passed826 CPU tests plus562 subtests; independent review
found no blocker. Source918780b is published as e1d445f. Own High-RAM r3 has
actual A10080GB; canonical setup is running, no new accuracy yet. Earlier full-run
continuation/recovery entries below are dated history, now superseded. Old raw
outputs and the unresolved native instability remain preserved; peer untouched.

**[Run/Failed/Open] 2026-11-07 — full-study runtime loss; recovery in progress:**
[Current state, preserved outputs and ordered recovery](gsd_lowband_full_study_20261107.md),
[accepted-prefix progress](gsd_lowband_full_progress_20261107.md).
Two fullpairedshards/128objects: SCD1298/1920,half01295,M1001290;
M100-SCD−.4167pp,conditional95%CI[−1.1979,.3125]. Threecache/eightinference
rawarchivespreserved; thirdhalf0lostafter93/480. Ownr1lost18:39UTC; new
StandardA10040r2canonicalsetupawaitsGoogleDriveconsent. No full conclusion
orScanGPU, nativeinstabilityunresolved. Peerretaineduntouched.

**[Run/Inference/Open] 2026-11-07 — first full-study shard accepted, full run continues:**
[Full protocol and interim evidence](gsd_lowband_full_study_20261107.md).
First64/2468IDs/all15: PMoperational629/960,half0619,M100621;
M100-operational-0.8333pp,conditional95%CI[-1.9792,.3125].
This unfavorable2.6%interim is preserved; full39shards remain fixed,
externalgate null. OwnA100/monitor/verifiedtransferconsumer live.

**[Run/CPU/Open] 2026-11-07 — full PM M100 confirmation RUNNING:**
[Protocol, technical acceptance and owned execution](gsd_lowband_full_study_20261107.md).
All2468ModelNet40-C IDs/all15/s5/seed0/B2; originalSCD/half0/M100, frozen
alpha4433.612924.817CPUtests/2skip; new technical source/cache/basis checks pass,
native repeat gate still fails. Full launched16:20UTC; estimate30–40h; no full
accuracy yet. Conditional ScanObjectNN-C581/separate Scan-trainedPointMAE only
after predeclared >=1pp and positive paired95%CI gate. No globally unseen
ModelNet stratum. Own StandardA100 and sole monitor remain live.

**[Run/CPU/Decision] 2026-11-07 — LION guidance A/B/C scoped pilots complete:**
[Final results, native failures and non-advancement](lion_guidance_pilot_results_20261107.md).
A/B all arms22/32; C all arms48/64. A/B repeat gates14/16 and11/16,
C frozen-readout32/32. Feature matching and feature repair are active but show
no pilot accuracy gain; no qualified joint speed/accuracy benefit or new baseline.
Four raw archives plus source/native supplement accepted;815CPUtests/2skip.
Conditional wider runs NOT_ADVANCED; owned runtime retained. Earlier running
entries are dated history.

**[Run/CPU/Inference/Open] 2026-11-07 — LION guidance technical controls completed:**
[Native failures, accepted artifacts and narrowed A/B/C continuation](lion_guidance_pilot_20261107.md).
Sampler repeat/equivalence5/8cases pass; Background and one Gaussian fail.
Frozen readout zero-controls8/8pass. A/B proceed only on numerically eligible
Density+Occlusion with per-case repeats; C tests conditional readout effects.
No new accuracy/contribution claim; owned runtime remains active.

**[User report/Code/CPU/Run/Open] 2026-11-07 — LION guidance A/B/C pilot in preparation:**
[Sequential experiment, owned runtime, setup and review](lion_guidance_pilot_20261107.md).
User authorizes necessary GPU phases without repeated permission. Own A10080GB
canonical cells1–4 verified; native build ongoing. Cheap latent Chamfer, feature
correspondence and causal PM repair are experimental; no gain or scienceGPU yet.

**[Run/CPU/Inference/Open] 2026-11-07 — PM hard-lowband halfmix completed; attribution failed:**
[Results, five controls, numerical failures and cost](gsd_lowband_halfmix_results_20261107.md),
[execution history](gsd_lowband_halfmix_study_20261105.md).
16newIDs/all15/s5/seed0/B2: PM operational165/240,live0164,half0169,M100171,M200166.
Actual-update alpha1004433.612924/alpha2004321.537947 frozen before pilot.
M100 versus half0+.8333pp,conditional16objectCI[-.8333,2.5];M200-versus-half0-1.25pp.
Zero-guidance compatibility fails30/120B2cases/13corruptions; native instability
remains. Graph+reconstruction costs about23%above operational; no established
joint gain or default promotion.33runs/136actualcaches/10nativeELFs/504basischecks,
Drive/local raw accepted; science40.33min,807CPUtests/2skip. OwnstandardA100/sole
monitor remain live. Earlier Nov5allocation/user-wait and inventory-unrun statements
are historical; the explicit Nov7resumption and completed result supersede them.

**[Run/CPU/Inference/Open] 2026-11-07 — full GSD conversation test inventory recorded:**
[Chronological tests, accuracy interpretation and unstarted stages](gsd_session_test_inventory_20261107.md)
connect Nov3 native/H8, Nov4 P0/P1/P2 and32-ID/all15 PM accuracy, and Nov5–6
H0–H8 diagnostics. Full trajectory PM and one-next-step4/6 readouts are distinct;
AUROC is not classifier accuracy. Mandatory diagnostics completed; conditional
applied runs did not advance in that campaign; separate hard100/200 halfmix
was unrun at inventory time and subsequently completed in the Nov7 report above. Existing
raw acceptance, closed-runtime and publication-readiness records are preserved;
this is a documentation synthesis, with no new GPU or experimental outcome.

**[Paper/Code/Inference/Open] 2026-11-07 — guidance/LION candidates reviewed:**
[Prior art, recovered four-channel experiment and falsifiable candidates](guidance_lion_candidates_20261107.md).
Historical `use_4d_gft` transformed XYZ+feature on an XYZ graph; its exact
numerical receipt is not recovered. The feature already participates in the
prior/decoder and receives indirect SCD gradients. Recommend investigating
cheap clean-latent Chamfer correction between exact backward steps and testing
feature-assisted correspondence before another fidelity loss. No demonstrated
novelty/model gain, implementation/default change or GPU operation; N8+PM retained.

**[Paper/Code/Inference] 2026-11-07 — thesis/publication readiness reviewed:**
[Assessment and focused priorities](publication_readiness_20261107.md) reconcile
completed controls and current N8 Chamfer+PM with Nov6 negative spectral evidence.
TEDM is a timestep-aggregation precedent; attribution does not establish novelty.
Current evidence supports an empirical thesis direction, not proven GSD superiority
or a submission guarantee. Full/unseen confirmation, compute-matched readout
controls and corruption-identity-free evaluation remain priorities. No new GPU run.

**[Run/Code/Inference/Open] 2026-11-07 — standalone Nov4–5 GSD/LION study integrated:**
[Step-by-step test inventory, failures and unstarted work](gsd_hypotheses_test_inventory_20261107.md),
[results/math](gsd_hypotheses_results_20261105.md),
[33-work literature synthesis](gsd_lion_spectral_literature_20261104.md).
392frozen states/group on8exposed objects/all15/three seeds plus timestep probes;
H1/H2 superiority unestablished, uniform graph1 worse than graph0, direct latent
identity lift unsupported despite correct sparse solve/DDIM algebra.38raw packages,
109supplement/56component-cost records; no standalone classifier/full-SCD benchmark.
Local H1–H4 identifiers differ from the Nov6 comprehensive H0–H8 campaign below.
Both reports remain dated, separately sourced evidence; Nov5 closure is historical.

**[Run/CPU/Decision] 2026-11-06 — comprehensive GSD diagnostics complete; no joint accuracy/speed gain:**
[Final result and H0–H8 decisions](gsd_comprehensive_results_20261106.md),
[H5 negative ranking](h5_reliability_results_20261105.md),
[decoder/graph/domain probes](gsd_shared_probe_results_20261106.md),
[eigenfree native equivalence/cost](h4_sparse_heat_results_20261106.md).
H5 combined AUROC.2713,95%8-object-clusterCI[.1376,.3861]; native repeat floors fail. Three eligible common B2 states/four exposed objects show identical4/6correct for all nonzero arms at both fractions. H2 graph drift and H3 decoder mixing are measured; K16/32 native gradients fail1e-6 equivalence and cached sparse VJPs are slower. Exact-input/full-RNG repeats bracket first covered drift in PVCNN voxelization features, not a uniquely proven kernel. Conditional applied runs NOT_ADVANCED; baseline retained.18Drive/local archives verified; clean integration807tests/2skip. Ownr4 was closed22:04UTC after final derived backup/publication; server absence and monitor53240 stop verified. Earlier setup/consent-pending entries are historical. Peer hard100/200 halfmix remains separate.

**[Code/CPU/Run/Open] 2026-11-05 — H5 reliability prepared; new runtime Drive consent pending:**
[Current H5 protocol/setup and next action](h5_reliability_study_20261105.md),
[comprehensive H1–H8 remaining matrix](gsd_comprehensive_test_matrix_20261105.md).
Frozen3-repeat diagnostics and separate baseline native trace pass CPU checks;
actual scienceGPU/accuracy remains unrun. Ownr4 A10080GB is assigned after
setup-only r3 loss; new Google Drive account consent gates canonicalcells3–10.
All researchGPU phases are user-authorized, with own closure only after completed
tests/verifiedarchives. Peer halfmix allocation/user-hold and prior results remain separate.

**[Code/CPU/Open] 2026-11-05 — PM lowband halfmix CPU ready; Colab allocation blocked:**
[Independent study and continuation](gsd_lowband_halfmix_study_20261105.md).
Opt-in hard100/200, clean-PM-only half-SCD and label-free update-norm probes
pass514CPUtests/1skip and independent review. Four A100 allocation requests
failed without assignment; no owned VM/monitor, setup or scientificGPU, frozen
alpha, accuracy or speed result exists. Peer work is preserved. Four calibration
and16pilot IDs are frozen; native numerical gates/calibration/five-arm pilot
and Drive/local evidence remain pending. User directs waiting for their free-session
notice before any new allocation/setup/GPU work. Baseline and prior instability stand.

**[Run/Code/Open] 2026-11-05 — LION iki geçiş test kaydı tamamlandı:**
Orijinal N3 ve kayıtlı latentlerden N3/N5/N8 testlerinin kapsamı, sonuçları ve sınırları
[sonuç/kapanış kaydında](lion_reencode_depth_results_20261101.md) birlikte izlenir.
İlk PM %60.5208; taze ikinci PM %57.9167/%56.5625/%55.3125; kazanç gösterilmedi.
2026-11-01 son kernel kontrolü session-not-found, ardından boş server envanteri
verdi; eski reencode-r1 canlı ifadeleri tarihsel durumdur. Neden bilinmiyor;
yeni koşu veya runtime işlemi yapılmadan knowledge güncellendi.

**[User report/Run] 2026-11-04 13:09UTC — own Colab runtime closed on user request:**
`tta-gsd-physical-spectral-a100-20261103-r1` terminated through Colab CLI;
server inventory reports no active sessions. Monitor34871 and its hanging
liveness CLI75359 stopped. Raw/derived Drive and local archives were verified
before closure; earlier retained-runtime statements below are historical.

**[Run/Inference/Open] 2026-11-04 — same-observer repeats isolate instability beyond GSD:**
[Repeat diagnosis](gsd_zero_repeat_20261104.md).12newfreshprocessruns/twoB2cases:
Gaussiancontrol/control3/3,live/live3/3,cross9/9pass. Backgroundcontrol/control0/3,
live/live0/3,cross0/9pass despiteidenticalstate/RNG/source/native. Thusobserver
switching/physicalgraphisnotnecessaryfortheinstability. No unique kernel identified;
nextgate traces prior/SCD boundaries. PMpredictionsremainunchangedinthese repeats.
Science408.11s;12rawbundles/Drive/local accepted. Runtime/monitor97932preserved.

**[Run/Inference/Open] 2026-11-04 — applied physical/H8 pilot complete; no PM gain and numerical gate failed:**
[Protocol, raw results, failed gates and next hypotheses](decoded_physical_accuracy_20261104.md).
32stage-disjoint development IDs/all15/seed0: operational control313/480(65.2083%),
live0control315/480(65.625%), full313/480(65.2083%), H8 312/480(65.0%).
Physical-versus-control paired32-object intervals include0. H8 reconstruction
11.66% belowfull, but graph+reconstruction9.30% aboveoperationalcontrol; no
simultaneous accuracy/speed win. SameF240/240passes, zero-guidancecompatibility
fails45/240B2cases, includingall16Backgroundcases. TwoPMpredictionschange
without guidance; firstcleanlatentsalreadydiffer beforedecoderprobe. No causal
kernel identified, no threshold relaxation/default promotion.20rawruns/241caches/
248sourcefiles/6nativeELFs/Drive/localverified; science41.63min<55mincap.
507CPUtests/1skip and16clean-integrationtests pass. OwnedA100/monitor97932
remain protected. Published83eb0b8; final publication/derived backup receipts
are in the report.

**[Code/Run/Inference/Open] 2026-11-04 — decoded physical spectral follow-up complete; objective bias remains:**
[Fixed P0/P1/P2 protocol and execution record](decoded_physical_followup_20261104.md).
Six repeats: controlled worstlogit5.58e-5 vslegacy2.4244; all controlled repeat
gates pass. H8same-state96/96pass, mincos.995612. Mixed-origin CPUoracle42/64
steps lower spectral loss while increasing clean-CD, including1/4actual-GPU-F
rows; other60rows use CPU metrics with scalar gates only. CPU/GPUF reconstruction
failed for both available objects and remains explicitly failed; V1preserved,
V2uses their archivedF directly. Seven raw bundles/source/native/cache/Drive/local
verified; science326.77s below55mincap. No applied accuracy/speed gain, coefficient
retuning or default promotion. Monitor97932 owns cells and runtime remains protected.
Clean integrated500CPUtests/1skip passed; published45fad1d. Raw and derived
Drive/local backup verified, including failed V1 and both failed reconstruction gates.

**[Run/Code/Inference/Open] 2026-11-03 — decoded physical spectral pilot accepted; no accuracy gain established:**
[Results, mathematical surrogate, native gates and falsifiers](decoded_physical_spectral_results_20261103.md).
Same encoder-input graph can guide decoded PM geometry. Native FD and all6
full-vs-residual-freeze update checks passed (mincos.999839). OneB2 Gaussian
live0/full/surrogate reconstruction1.869/2.017/1.896s, all2/2; no benchmark or
reliable speedup claim. Native zero-repeat drift is substantial. The later
input-detachment optimization failed its fixed forward-RMS gate and was reverted;
validated H8 remains default-off. Ten raw bundles, actual paired cache and five
native ELF payloads independently checked; final CPU486tests/1skip. Science38.31min,
no default promotion. Own A100 `tta-gsd-physical-spectral-a100-20261103-r1` and
monitor97932 remain open; no teardown permission. Final source/evidence publication
and archive receipts are in the linked report.

**[Paper/Code/CPU/Inference/Open] 2026-11-03 — GSD guidance mathematical and efficiency audit:**
[Eleven-primary-source review, derivations, six falsifiable hypotheses and minimal next tests](gsd_guidance_math_efficiency_20261103.md).
Fixed common U/inverse is valid; corrupted-anchor bias and decoder/operator mismatch
remain causal hypotheses. Synthetic sparse square-root heat loss/gradient witness
passes; no CUDA speed or accuracy gain claimed. Legacy/component sampler now reuses
live spectral/Chamfer scalars for metrics, removing duplicate work and repairing an
invariant metric cutoff mismatch;465CPU tests/1skip. This does not alter latest
spectral-z routing or invalidate its null result/3.338× and2.810× fresh cost.
N8 Chamfer+PM baseline retained; no new GPU/Colab/runtime action.

**[Run/Decision] 2026-11-01 22:42UTC — SCD-h/smooth spectral-z complete/published; ownr2 closed:**
128stage-disjoint IDs/all15/three seeds: spectral65.5729%, SCD65.5903%,
style-off65.4861%; both paired95%object-cluster intervals include0. Fresh B32
spectral cost3.338×Gaussian/2.810×Background. Baseline retained. All51successful
raw conditions,1unavailable candidate,232physical paired caches and native
operator witnesses passed independent local NumPy1 acceptance;163CPU+37fixture
tests passed in the clean publication checkout. Completed code/results pushed as e11626b to origin/thesis-integration before
user-authorized r2 closure at22:42UTC. Own monitor/collector stopped.
[Completed test inventory, results, protocol, math witnesses and limits](scdh_spectralz_results_20261101.md).
Earlier dated running/failed states below are historical and superseded here.

**[Run/Inference] 2026-11-01 21:59UTC — SCD-h/smooth spectral-z confirmation complete, no established gain:**
128stage-disjoint IDs/all15/three seeds: spectral65.5729%, C65.5903%, Z065.4861%.
Paired spectral−C −.01736pp (95%object-cluster CI[−.39931,+.36458]);
spectral−Z0 +.08681pp (CI[−.3125,+.46875]). All9confirmation conditions accepted;
local score/pairing/bootstrap recount matches remote. Fresh timing, bounded native
math witness and final portable-cache raw acceptance remain. Baseline unchanged.
[Execution](scdh_spectralz_execution_20261101.md),
[confirmation table](evidence/scdh_spectralz_confirmation_20261101.csv).

**[Code/Run/Open] 2026-11-01 20:45UTC — SCD-h / spectral-z A/B complete; r2 confirmation continuation:**
30development conditions finished (29accepted,1numerically unavailable).
FrozenM400/rho1/h.03 PM69.4792%, C_base68.8542%, style-off69.3750% on64IDs/all15/seed0.
No heldout gain established: first128-ID confirmation stopped at900s after58/60
batches. Then r1 unexpectedly disappeared from server inventory19:35UTC; no
teardown command issued. New ownA100 r2 passed canonical setup at20:23UTC; 36archives/94paired
states were restored and C/timing continuation launched20:45UTC. All accepted A/B
raw archives and freeze records remain locally/Drive verified. User explicitly
waives further duration questions for this study; complete accepted experiments
must not rerun. New monitor47363/exec51161 live; old LOST r1 monitor stopped20:37UTC.
[Execution record](scdh_spectralz_execution_20261101.md),
[development grid](evidence/scdh_spectralz_development_20261101.csv),
[compact evidence](evidence/scdh_spectralz_progress_20261101.json).

**[User report/Proposal/Open] 2026-11-01 — h:SCD / z:smooth spectral taraması başka agent'a devredildi:**
[Başlangıç promptu](scdh_spectralz_agent_handoff_20261101.md) ve
[test planı](scdh_spectralz_search_plan_20261101.md) hazır. Yeni agent ayrı
Colab ve opt-in routing kuracak; bu hazırlıkta runtime/GPU/kod çalışması yok.
Plan: beta2 truncated smooth, M200/400/800/1200/1800, label-free kalibre dört
z-step ölçeği, ardından ayrı local-step taraması; matched standart-SCD ve
style-off kontrolleri, stage-ayrık all15/üç-seed doğrulama. Eta/gamma yönü ve
modern all-active smooth'ta M'nin cutoff olmaması açıkça ayrılır. Taslak2–4saat
bütün GPU fazı için gerekli açık onay bu handoff ile verilmiş sayılmaz.

**[Run/Inference/Decision] 2026-11-01 — N5/N8 follow-up complete, no gain:**
Exact archived first/z1/h1/Gaussian/RNG;64exposed/all15/seed0. First PM60.5208%,
fresh N3 PM57.9167%, N5 56.5625%, N8 55.3125%; pooled59.8958/59.3750/59.4792.
Native prior repeat differences confirmed; strict technical failure preserved,
physical/host gates retained and fresh N3 control added. All6 phases independently
accepted; baseline unchanged. Runtime was retained then; later probe found no
assignment (see the2026-11-05 closure record above).
[Results, intervals, identities and limits](lion_reencode_depth_results_20261101.md).

**[Code/Run/Inference/Open] 2026-11-01 — spectral z-guidance geçmişi ayrıştırıldı:**
[Geçmiş deneyler ve ayrı-loss değerlendirmesi](shape_latent_spectral_guidance_audit_20261101.md).
Local predicted-clean h spectral loss'undan z/style'a gradient GSD/routing'de
uygulandı; global prior bu koşularda kapalıydı. R_SG%65.2344, kendi style-off
kontrolü%64.0625: +1.1719puan; matched standart-SCD üstünlüğü gösterilmedi.
Eski dual_sync global state'i local spectral/SCD gradientiyle günceller,
fakat global-denoiser grafiği kesilir ve ara noisy z koşul olur. Kod var;
o eski koşunun doğrulanmış accuracy/runtime makbuzu kurtarılamadı. Son
conditional pilot spectral değil epsilon-MSE kullanır. Ayrı h/z objective'i
makul bir hipotez; başarı veya yeni GPU çalışması olarak sunulmaz.

**[Paper/Code/Run/Inference/Open] 2026-11-01 — Graph spectral retrospective audit:**
[Primary-paper/GFT and historical accuracy review](graph_spectral_retrospective_audit_20261101.md) separates genuine
old Point-MAE positives from mixed matched confirmations; no universal spectral
harm or proven causal explanation.29CPU tests and coefficient/operator/gradient
witnesses pass.30cached graph cells represent only two original objects; fixed
raw-lambda filters differ markedly and known self-only isolates recur in Scan.
No production/default change or GPU/Colab operation; current N8 Chamfer+PM
baseline remains. The task uses latest integration6ff2e49, superseding an older
checkout-only conversational summary of missing component/ModelNet studies.

**[Run/Inference/Decision] 2026-11-01 — two-pass LION reencoding pilot complete:**
Same64exposed ModelNet objects/all15/seed0: baseline PM60.5208%, second N3
PM58.0208% (−2.5pp), combined PM59.5833% (−.9375pp); primary/pooled intervals
include0. Clean-z MSE improves5.14% posthoc, without accuracy benefit. Cycle-only
delta−.5208pp is smaller and uncertain. Full raw/physical/source/state/RNG/local
recount accepted; baseline unchanged, no new GPU expansion. Own r1 was retained
then; later probe found no assignment (see the2026-11-05 closure record above).
[Results, tables, archives and next questions](lion_reencode_results_20261101.md).

**[Run/Inference/Decision] 2026-10-31 21:34 UTC / 2026-11-01 Türkiye — conditional pilot kapatıldı:**
Kullanıcı tamamlanan Colab görevini kapatıp yalnız knowledge kayıtlarını
birleştirmemizi istedi. `tta-shape-conditional-a100-20261031-r1` CLI ile
kapatıldı; sunucu ataması yok, monitor85488 durdu. Ham/source/operator/
türetilmiş arşivler ve önceki yayın makbuzu kapanıştan önce doğrulanmıştı.
[Sonuçlar, kapsam denetimi ve kapanış](shape_latent_conditional_results_20261031.md).
Eski %60.9375 baseline aynı32 nesne/dört bozulmayla tekrar toplandığında
%42.96875 olur; yeni ilk SCD geçişi de55/128=%42.96875. Bu küçük pilotun
referansıdır; tam ModelNet40-C accuracy’si değildir. İki z başlangıcındaki
guidance için güvenilir kazanç/temiz-z yakınsaması gösterilmedi; default kapalı.
Aşağıdaki canlı/pending kayıtlar tarihsel olup bu kapanışla superseded edilir.
Yeni GPU deneyi planlanmadı; yalnız knowledge entegrasyonu yapılır.

**[Run/Inference/Decision] 2026-10-31 UTC / 2026-11-01 Türkiye — iki z başlangıcı test edildi:**
[Sonuçlar ve sınırlar](shape_latent_conditional_results_20261031.md).
32exposed/dörtbozulma/seed0/Point-MAE: encoder off%42.1875, prior%43.75,
guided%42.96875; SCD off/prior%42.96875, guided%41.40625. Guided−kendi-off
+.78125/−1.5625puan; bütün yedi koşullu95%CI0içerir. İki başlangıçta küçük
native gradient gate geçer, fakat final clean-z MSE kendi başlangıcına göre
%4.55/%4.58artar. Guidance prior driftini yaklaşık%1azaltır, net yakınsama
veya güvenilir accuracy kazancı sağlamaz. Default/global-off korunur.
Teknik807/pilot874dosya ham/source/RNG/decoder/PM yerel bağımsız exactkabul
geçer; operator API failures ve native repeat farkları saklanır. Scientific
faz970.09s, whole53.99dk; prospective59dkcap. Kendi conditionalr1 ve
monitor85488 korunuyor; ek source/CPU/derived arşiv ve yayın kaydı raporda.

**[Paper/Code/Inference/Open] 2026-10-31 — temiz-z gradienti için yeni literatür denetimi:**
[Koşullu denoising gradienti ve global diffusiona aktarımı](shape_latent_gradient_research_20261031.md).
10primary tam metin+official Diffusion-TTA pinned kod incelendi. Önceki
clean-free B adayı yeniden önceliklendi: donmuş local p(h|z) denoising
enerjisinin z-condition Jacobian'ından gerçek gradient. CWGF§3.2/Eq.21,
Diffusion-TTA ve Diffusion Classifier dayanakları; P2L alternatif geometry
condition-gradientini destekler. Hiçbiri LION'da temiz-z/accuracy garantisi
vermez. Önce yön/h* yanlılığı/ortak-noise ve native türev teşhisi, sonra
DPS-inspired noisy global guidance öneriliyor; yöntem/GPU henüz yok.
19:47:53UTC CLI server envanterinde aktif session yok; kendi proximalr1 artık
görünmüyor, biz kapatmadık. Önceki ham/derived/source arşivleri doğrulanmış
ve korunuyor; eski canlı-runtime kayıtları bu gözlemle superseded.

**[Run/Inference/Decision] 2026-10-31 — global proximal pilot tamamlandı:**
[Sonuç ve sınırlar](shape_latent_proximal_results_20261031.md).
32 exposed nesne/dört bozulma/seed0: original %45.3125, mean %46.875,
prior3 %42.1875, proxy3 %46.09375, oracle3 %50. Proxy3−original +.78125puan,
%95 object-cluster aralığı [−3.125,+4.6875]; güvenilir üstünlük yok.
Proxy3 temiz-z toplu MSE'yi %10.4213 azaltır; prior3'e göre mesafe ve accuracy
nokta tahmini daha iyi, accuracy aralığı sıfıra değer. Mean accuracy'de bir olay
öndedir. Oracle yalnız teşhistir. Tüm ham/source/state/RNG/PM bağımsız kabul
geçti; smoke/pilot sayısal tekrar farkı ayrıca korunur. Bilimsel faz 478.45s.
Default/global-off korunur; yeni GPU işi yok, runtime kapatılmadı.
Ek source/operator/derived Drive roundtrip geçti; seçici Git yayını tamamlanıyor.

**[User report/Code/Run/Open] 2026-10-31 — yeni oturuma devir, proximal GPU pilotu başlamadı:**
[Tam başlangıç promptu ve adım adım devam](shape_latent_proximal_handoff_20261031.md).
Önceki refresh sonucu `1bacabf` ile integration'da. Eski refresh runtime'ı
envanterden kayboldu; kapatma komutu verilmedi. Yeni kendi A100 oturumu
`tta-shape-proximal-a100-20261031-r1` / `gpu-a100-hm-ass1c0-zwl345mh6780`
envanterde canlı. Cell1 ve Cell2 tamamlandı; Cell2 yalnız ertelenmesine izin
verilen fastrlock hatasını verdi. Python doğrulaması/Drive/Cell3–10/strictCPU
bekliyor. Assets v1/operator v2 upload tamamlandı; install wrapper'daki eski
session assertion'ı çalıştırmadan önce düzeltilmeli. Yeni19test geçmesi GPU
sonucu değildir. Kullanıcı aynı görevi yeni Codex oturumunda sürdürecek;
bu turda yeni bilimsel iş başlatılmadı, runtime kapatılmadı.

**[User report/Code/Run/Open] 2026-10-31 — yeni global guidance pilotu hazırlanıyor:**
Önceki refresh çalışması1bacabf ile integration'a gönderilip doğrulandı.
[Kullanıcının yetkilendirdiği yeni tasarım](shape_latent_proximal_pilot_20261031.md)
original/mean/prior3/proxy3/oracle3 karşılaştırır; aynı eski oturumu kullanma
beklentisi aşağıdaki runtime kaybı ve yeni devir kaydıyla superseded edilmiştir.
Global diffusion üç adım açık; proxy/clean-oracle temiz tahminleri için sabit
quadratic guidance, oracle yalnız teşhis.32exposed nesne/dört bozulma/seed0;
19yeni/69ilgili CPUtest+16subtest ve4operator check geçti. Yeni GPU fazı henüz
başlamadı;2400s tek sınır. Önceki+.8333puan belirsiz sonucu/default korunur.

**[Run/Inference/Decision] 2026-10-31 — üç-kol posterior refresh pilotu tamamlandı:**
[Sonuçlar ve sınırlar](shape_latent_refresh_results_20261031.md).
64exposed/all15/seed0/Point-MAE: baseline%60.9375, mean_refresh%61.7708
(+.8333puan), fullposterior%61.25(+.3125puan). Bütün eşlenmiş koşullu95%
aralıklar0içerir; güvenilir iyileşme gösterilmedi, yeni yöntem default değil.
Global diffusion kapalıydı. Ortak X*/eps/h/noise/anchor/RNG ve90batch fiziksel
cache/source/readout kontrolleri Drive+local exactrecount ile geçer.
Temiz-ortalama yönü medyanda biraz iyileşir fakat bazı örneklerde bozulur;
AE-only yön kontrolü ve iki-pass maliyet sınırı raporda. Araştırma10.52dk;
yeniGPUişi yok, kendi runtime açık korunuyor. Eski sonuçlar/knowledge korunur.

**[User report/Run/Paper/Inference/Open] 2026-10-31 — oracle sonrası temiz-verisiz z araştırması:**
[Yeni rapor ve üç aday](shape_latent_clean_free_research_20261031.md).
30 fiziksel posterior/cache üzerinde yeni CPU hesabında, diagonal-Gaussian
W2² farkının %97.8677'si ortalama kaymasındadır; bu accuracy açıklama yüzdesi
veya kalibre bozulma hatası değildir. Yedi primary kaynak sabit sürümle incelendi.
İlk öneri local denoising çıktısından global ortalama yönünü bir kez çıkarmak,
AE-only çevrim kontrolüyle ayırmak ve ilk posterior noise'unu korumaktır.
Local denoiser koşullu enerji ikinci, DMPlug-inspired seed optimizasyonu
üçüncü adaydır. Hiçbiri uygulanmadı; yeni GPU/accuracy/Drive işlemi yok.
Kullanıcı araştırmanın devamını istedi; algoritma/katsayı/GPU fazı henüz seçilmedi.
Operasyonel global diffusion kapalıdır. Eski null ve pozitif oracle sonuçları korunur.

**[Run/Code/Inference/Decision/Open] 2026-10-31 — temiz-z oracle pilotu tamamlandı:**
[Sonuçlar ve sınırlar](shape_latent_oracle_results_20261031.md): aynı 64 nesne,
ModelNet40-C/all15/seed0/Point-MAE. A referans %60.8333; B temiz-z/eski-h
%64.8958 (+4.0625puan); C temiz-z/koşullu-h %63.0208 (+2.1875puan);
D temiz çift %77.7083 (+16.875puan). B−A ve ana C−A koşullu object-bootstrap
%95 aralıkları pozitiftir. C, B'yi aşmaz; z−h uyumsuzluğunu ana açıklama
saymak desteklenmedi. Temiz global bilgide fayda var, mevcut global denoiser
bunu sağlayabilmiş değil; operasyonel global diffusion kapalı kalır.
Tüm 960 temiz-z örneği önceki %5 sınırının dışında, ancak radius artışı denenmedi.
120batch/30common/30posterior/120selected cache, kaynak/state/RNG/PM bağımsız
NumPy1 recount geçer. D temiz local hazırlığı da değiştirir ve A-h anchor'ına
bağlıdır; üst sınır değildir. Oracle verisi gerçek TTA avantajı sayılmaz.
Tam veri/ek seed/yeni guidance açılmadı; ilerleme kararı kullanıcıya bırakıldı.
[Başlamadan önce kaydedilen plan/geçmiş](shape_latent_oracle_pilot_20261031.md).
Eski runtime listeden kayboldu, biz kapatmadık; kullanıcının onayıyla yeni
`tta-shape-oracle-a100-20261031-r1` kullanıldı. Hamlar alındıktan sonra15:20UTC
envanterinde o da görünmüyor; biz kapatmadık. Ek türetilmiş ZIP yerelde, Drive
kopyası kullanıcı kararıyla ertelendi, Drive bağlantısı yeniden denenmeyecek.
Bilimsel hamlar Drive+yerelde tam, rapor/kod/kompakt analiz Git yayınına alınıyor.

**[Run/Code/Inference/Open] 2026-10-31 — shape latent beş-kol pilot tamamlandı:**
[Sonuç ve sınırlar](shape_latent_tta_results_20261031.md): ModelNet40-C,
Point-MAE,64açığa çıkmış nesne/all15/seed0. All15 PM: baseline60.9375%,
updated60.729167%, anchor60.3125%, proposal60.3125%, guided3 60.416667%.
Genel iyileşme yok; proposal−anchor0, guided3−anchor+.104167puan (bir olay),
bütün koşullu object-bootstrap aralıkları0içerir.64nesne×15koşul bağımsız960
nesne değildir.30fiziksel cache/150batch kaynak/state/RNG/PM bağımsız yerel
recount geçer; hamlar Drive+yerelde doğrulanmıştır. Background style drift
medyan%6.75'ten%5sınırına iner fakat accuracy artmaz. Yeni yöntem default değil.
[Plan ve idari stop geçmişi](shape_latent_tta_study_20261031.md).
Kendi `tta-shape-latent-a100-20261031-r1` runtime'ı canlı; kapatma izni yok.

**[User report/Code/Run/Paper/Inference/Open] 2026-10-31 — shape latent araştırması:**
[LION mimarisi, eski dual kaynak ve yeni yöntem raporu](shape_latent_tta_research_20261031.md).
Local prior temiz global z ile eğitilir; local encoder da z'ye koşulludur.
9Ağustos dual kaynak bulundu fakat eski negatif run'ın artifact/commit bağı
kurtarılamadı. Sync'in noisy-z koşulu ve launcher'ın etkisiz lambdaa/p=.5
seçimi kaynak bulgusudur; eski accuracy kaybının nedeni kanıtlanmadı.
Decoder-only üç-seed kontrolü yeniden63.748424→63.716910% çıkar; global
diffusion deneyi değildir.180gerçek cache betimsel latent varyasyonu sağlar,
temiz-z hata ölçümü sağlamaz. LION/DPS/PSLD ve2026L-DPS/CLAMP bağlantılarıyla
önce tek düşük-noise temiz global öneri+uzaklık sınırı, sonra temiz tahminde
guidance önerildi. Bu report-only anının sonraki onaylı implementasyon ve
pilotla aşıldığı yukarıdaki sonuç kaydında belirtilir.

**[Code/Run/Paper/Inference/Open] 2026-10-31 — gerçek kaynak denetimi ve literatür yenilemesi:**
[Yeni rapor](chamfer_guidance_implementation_literature_audit_20261031.md)
P0/P1 kaynak ZIP'lerini,46audit dosyasını,144raw head/4320batch ve304cache'i
yeniden kontrol eder; accuracy/CI aynı çıkar. Denetlenen yollarda sonuçları
geçersiz kılan doğrulanmış implementasyon kusuru bulunmadı. Semantik .1
medyan hedefinin nesne bazlı tavan olmadığı ve sabit yanlış-X referansının
olası etkisi ayrı mekanizma hipotezleridir. Altı doğrudan atıflı primary PDF
yeniden doğrulandı; iki yeni prospective aday per-object semantic cap ve
gradient forecasting'dir.101CPUtest/91subtest geçer; tarihsel preview fixture
skip'i gerçek source yolunda ayrı kontrolle karşılandı. Yalnız rapor/kanıt ve
research memory değişti; üretim kodu, Colab/GPU ve yayın işlemi yoktur.

**[User report/Run/Decision] 2026-10-31 12:04 UTC — Baseline yayınlandı, Agent B oturumu kapandı:**
Yeni baseline `thesis-integration@f899442` üzerinde. Kullanıcının açık kapanış
talimatından sonra yalnızca `tta-depth-transfer-a100-20261031-r1` kapatıldı;
sunucu listesi artık aktif oturum göstermiyor. Monitor48454 ve bu görevin
hostawake13547 işlemi durdu. Ham/analiz arşivlerinin Drive ve yerel SHA'ları
kapanıştan önce yeniden doğrulandı; diğer agent/unknown oturuma müdahale yok.
[Kapanış kaydı](../result/preparation/chamfer_depth_transfer_20261031/runtime_closure_20261031/runtime_closure.json) ·
[Güncel baseline](current_baseline.md).

**[User report/Decision/Code] 2026-10-31 — Yeni tez baseline'ı seçildi:**
Kullanıcı, kabul edilen transfer sonuçlarından sonra **Chamfer + Probability
Mean, normal8/Background35, η=.003, γ=.03, λ=.95, B32** ayarını yeni
operasyonel baseline olarak onayladı. Yeni çalışmaların başlangıç noktası
[`scripts/eval_chamfer_baseline.py`](../scripts/eval_chamfer_baseline.py);
ana CSV artık bu girişte PM ölçer, terminal ayrıca korunur. Normal2/4/6+8
ve Background9/18/27+35 eşit olasılık ortalamasıdır. Önce
[güncel baseline sözleşmesi ve komutlarını](current_baseline.md) okuyun.
Bu karar aşağıdaki “varsayılan değiştirilmedi” tarihsel durumunu günceller;
orijinal makale/deney yolları ve sınırlı140nesne/üçseed kanıtı korunur.
Yeni GPU çalışması veya runtime kapatma yapılmadı.

**[Run/Code/Decision] 2026-10-31 — Sabit N8 transfer bulgusu kabul edildi:**
İki veri seti × dört source modelde normal8/Background35, η=.003, γ=.03,
p=.95 ve Probability Mean; mevcut140 nesne/veri seti, all15/severity5,
seed0/1/2 ile test edildi. Sekiz endpoint'in tamamı eski C kontrolünden
+1.000–+3.762pp yüksek; sekiz koşullu all15 güven aralığı da0'ın üstünde.
ModelNet Point-MAE'nin H/macro14 karşılaştırmaları ve Scan PointNeXt'in
PM−terminal katkısı kesin değil; PointNeXt Scan originalseed0 ile51%eşit.
Bu, bütün ayar paketinin keşifsel transfer kanıtıdır; global optimum veya tam
benchmark iddiası değildir ve varsayılan değiştirilmedi. Kampanya40m12s,
8/8iş,32headZIP/454cache; ham ve analiz Drive roundtrip'leri ve bağımsız
sayısal kontrol geçti. [Sonuçlar ve sınırlar](chamfer_depth_transfer_results_20261031.md) ·
[Protokol ve kayıt](chamfer_depth_transfer_study_20261031.md) ·
[Seçici integration kapsamı](thesis_integration_depth_transfer_20261031.md).

**[User report/Code/Run/Open] 2026-10-31 — yöntem–makale–sonuç ve yeni agent teslimi:**
Denenen sparse, ayrı KL/H, weighted ve CurveNet-H uygulamaları birincil
makaleler, mevcut scriptler, accuracy/CI ve gerçek süre sınırlarıyla
[tek rehberde](chamfer_guidance_methods_results_20261031.md) birleştirildi.
İncelenip uygulanmayan adaylar ayrı kaydedildi.43Python+3JSON tarihsel kaynak/
controller/plan dosyası byte-identik SHA manifest ile Git'e alındı;
[yürütülen kaynak audit paketi](evidence/chamfer_guidance_executed_code_20261031/README.md).
[Kısa başlangıç promptu](chamfer_guidance_audit_literature_handoff_20261031.md)
mevcut branch'te önce olası implementasyon hatalarını denetleme, sonra güncel
3DD-TTA forward-citation/literatür taraması ve yeni öneriler görevini tanımlar.
Bu teslim yeni hata tespiti, algoritma değişikliği, Colab/GPU veya yeni agent
çalıştırması değildir. Önceki gerçek runtime kapanışı ve tüm sonuçlar korunur.

**[Run/Artifact/Decision] 2026-10-30 — Chamfer variants complete; owned runtime closed:**
Original fixed-10/30 Chamfer study accepts120 confirmation heads and120 fresh
B70 Gaussian/background timing heads. Four-classifier accuracy mean (not an
ensemble) H changes ModelNet+.3254pp and Scan+.0833pp; sparse/weighted lose
accuracy. Sparse pipeline cost falls about21%; H/KL add7–8%, weighted less
than1%, excluding startup, loading and archival. The separate Scan CurveNet-H
posthoc check on reused140IDs/three seeds gives its own probability mean
55.6667→55.9048%,+.2381pp conditional95%CI[-.1587,+.6349]; all seed deltas
are positive but the primary interval includes0. Four-head+.1944pp and
PointNeXt+.4127pp are secondary. Three fresh G+B timing repeats add8.5572%
(median paired H/C ratios; C20.955446s/H22.759866s medians).
All407 raw ZIPs/304physical caches and both final Drive archive roundtrips
passed. Only the exact owned guidance session was closed;19:34:46UTC inventory
shows no active session, peer untouched. No variants were combined or made
default. Accepted GPU results belong to0fd2581/95a4997 (early failed/native
archives to a1d298a); the merged tree has CPU-only verification and preserves
strict calibration/source binding. The depth study below remains separate.
[Final results, archive and closure](chamfer_guidance_final_handoff_20261030.md) ·
[Original accuracy/cost](chamfer_guidance_variants_results_20261030.md) ·
[CurveNet evidence/limits](scan_curvenet_entropy_followup_20261030.md) ·
[Integration scope](thesis_integration_chamfer_guidance_variants_20261030.md).

**[Run/Code/Inference/Decision] 2026-10-30 — Depth tuning accepted and runtime closed:**
All32 development settings were attempted (27 finite/five numerical failures);
all nine frozen confirmation jobs passed. On256 reserved objects/three fixed
seeds, N5/default, N8/default and N8/eta=.003/gamma=.03/p=.95 have all15 PM means
66.510417%,67.699653%,68.741319%. Tuned N8−N5: +2.230903pp, conditional95% CI
[1.623047,2.864583]; N8 retuning: +1.041667pp [.685764,1.40625]. Independent
raw/cache/failure/CI validation and full raw plus derived Drive roundtrips pass.
Owned r2 closed18:06UTC; the protected peer remained present unchanged.
No GPU work remains. N10 was development-only; global optimality/full benchmark
transfer and native Background repeatability remain separate questions.
[Accepted results and limits](chamfer_depth_tuning_results_20261030.md) ·
[Protocol and execution history](chamfer_depth_tuning_study_20261030.md) ·
[Selective integration and checks](thesis_integration_depth_tuning_20261030.md).

**[Run/Code/Inference] 2026-10-30 — Point-MAE comparison recheck:**
17raw head archives independently reproduce the historical and latest tables.
An earlier development spectral terminal advantage became a probability-mean
tie; latest calibrated CS is slightly higher only under probability mean.
These phases/comparators must remain distinct. No new GPU or code correction.
[Exact phase tables and code/protocol checks](pointmae_guidance_comparison_recheck_20261030.md).

**[Code/Run/Inference/Open] 2026-10-30 — Scan DGCNN checkpoint audit:**
[Focused investigation](scan_dgcnn_checkpoint_audit_20261030.md) verifies a fresh
author download matches our evaluated15-class checkpoint byte-for-byte; strict
loading/head naming and last-batch omission do not explain the5.1174pp gap to
SVWA. OBJ_ONLY training provenance and input contract remain leading hypotheses,
not a solved reproduction. No new inference/GPU/runtime operation. Colab skill
now requires task-specific names and explicit peer/unknown-session protection.
[Selected integration and verification](thesis_integration_scan_dgcnn_20261030.md).

**[Code/Run/Decision] 2026-10-30 — Agent A ModelNet results integrated:**
Completed all15/severity5/seed0/2468-ID three-head readouts are now recorded:
probability mean64.5489/66.0832/67.2150% (DGCNN/CurveNet/PointNeXt), with
+0.7347/+0.9130/+0.8860pp versus own terminals, still below separate
original3DD. Regressions/ties and one-seed limits remain visible. Agent A
runtime/monitor closed with permission onOct25; Agent B's later closure and
results below remain intact. Shared production code already covers ModelNet;
only missing behavior tests and compact scientific evidence are added.
[Accepted study](modelnet_multibackbone_trajectory_handoff_20261025.md) ·
[Selective integration scope](thesis_integration_agent_a_20261030.md).

**[User report/Code/Run/Decision] 2026-10-30 — Shared thesis integration:**
`origin/thesis-integration` collects necessary completed code/knowledge from
independent agent branches. The user authorizes selective verified normal pushes;
main/upstream and peer work stay protected. Agent B's curated result/code/evidence
import passes345CPU suite tests plus7calibration/controller fixtures. Both the
base's citation audits and Agent B's dated scientific findings are retained.
[Integration scope and limits](thesis_integration_agent_b_20261030.md) ·
[Other-agent prompt and policy](thesis_integration_workflow_20261030.md).

**[User report/Decision] 2026-10-30 — Next-session literature task prepared:**
The user requests a new agent/session to review current point-cloud TTA,
especially forward citations of3DD-TTA, for useful guidance losses and
accuracy/cost improvements. This turn prepares the
[copyable research prompt](diffusion_guidance_literature_handoff_20261030.md);
no new literature search, implementation or GPU experiment was performed.
The completed mathematical audit and runtime closure below remain unchanged.

**[Code/Run/Inference/Open] 2026-10-30 — Guidance mathematics/execution audit:**
Sealed sources and32fixed+120newGSDconfigs match;29CPUtests pass. Smoothing was
active as legacy raw-lambda/M800 fidelity, distinct from normalized all-mode
smooth and full GSDTTA. Known isolate defect persists but accuracy causality is
unproven. S−U's small development deficit has a CI crossing0; calibrated S can
slightly exceed U. Prior positive and null evidence are retained. No newGPU or
algorithm change; user decides the method's role after this audit. Runtime
closure below remains valid. [Read audit](guidance_mathematics_execution_audit_20261030.md).

**[Run/Decision] 2026-10-29 (2026-10-28 22:04 UTC) — Agent B runtime closed:**
The user authorized closing the completed campaign. Monitor5314 exited cleanly;
`colab stop -s tta-guidance-components-a100-20261028-r4` was issued and a fresh
server inventory reported no active sessions. All four preserved archive hashes
were reverified before teardown. No planned GPU work remains. Accepted results
remain 23 successful confirmation jobs plus numerical failure20, with no replacement
or universal Chamfer-superiority claim. Earlier live/running entries below are dated
history superseded by this closure and the accepted results.
[Results and limitations](guidance_component_sensitivity_results_20261028.md) ·
[Closure evidence](../result/preparation/guidance_component_sensitivity_20261025/recovery_20261028_r4/runtime_closure_20261029.json).

**[Run/Decision] 2026-10-28 — Agent B sensitivity results accepted with one numerical failure:**
23/24confirmationjobscomplete; failedtunedCslot20preserved,no replacement.
Original53.7639%,matchedC53.0139%,selectedCS52.9623% onnew140IDs/dataset/all15/
fourheads/threefixedseeds. Original−CS+.8016pp conditionalCI[+.1488,+1.5576];
wholepolicycomparison. MatchedC−CS+.0516pp CI[-.125,+.2341],no isolatedloss
superiority.92full+4failedZIP/180physicalcache/280object proof andactualDrive/local
partialacceptancepass;14836.55sunder19800cap. No pendingGPU; r4+5314remainlive.
[Accepted results and limitations](guidance_component_sensitivity_results_20261028.md).

**[Run/Open] 2026-10-28 — Agent B failure preserved; only final originals remain:**
Failedraw+180physicalcachebytes andCPUtensor/RNGproof matchDrive/localSHA.
Reviewednew-output slots21–23 preservefailed20 andoriginalsource/freeze/cap.
Slot21 passed; originalMN/seed2 runs, thenoriginalScan. Overall21success+1numeric
failure sofar; tunedCthree-seedendpointstaysunavailable. Independentfailure-aware
partialanalysis isbeingchecked; no completefour-conditionclaim. SameA100/5314live.
[Current evidence and nextgate](guidance_component_sensitivity_study_20261025.md).

**[Run/Open] 2026-10-28 — Agent B confirmation stopped on numerical failure:**
20jobscomplete; tunedChamfereta=gamma.03/ModelNet/seed2 fails inBackgroundbatch1
withnonfinite classifierXYZ. Failedrawarchiveis onDrive; localraw/180-cache
retrieval and reviewedunrun-only21–23continuation are being prepared. Original
failedslot20will not be replaced; no completefour-condition confirmation claim.
SameA100/monitor5314live,14114.66sspent under19800sapprovedcap.
[Failure evidence and exact recovery](guidance_component_sensitivity_study_20261025.md).

**[Run/Decision/Open] 2026-10-28 — Agent B development accepted; confirmation running:**
All32new jobs/152raw ZIPs/19trial rows/30physical caches independently accepted.
Development bestC56.7857%,bestCS55.3452%,originalterminal55.2381% is selection
evidence only. Exact4condition freeze saved with physical Drive/local proof;
24-job all15/new140IDs per dataset/three-seed confirmation runs inr4/monitor5314.
Updated wholecampaign upper5.076h fits approved5.5hcap. Confirmation and280-object
cluster inference remain pending. [Evidence and live stage](guidance_component_sensitivity_study_20261025.md).

**[Run/Open] 2026-10-28 — Agent B sensitivity development running:**
All14technicalGPUjobs/56rawZIPs/4physicalcaches independentlyaccepted with
Drive/localSHA;acceptedcalibrationand30oldcachesretained. Currentwholecampaign
spent18.43min;conservativemargin+reserveprojection5.484hfitsapproved5.5hcap.
32all15developmentjobsnowrunninginr4/monitor5314; ranking/freeze/confirmation
remainpending. [Acceptedproofsandlivephase](guidance_component_sensitivity_study_20261025.md).

**[Run/Open] 2026-10-28 — Agent B r4 technical GPU smoke launching:**
All10setupcells,exactnative/assets,8+16strictCPUloads andphysicalDrive/local
recoveryproofaccepted. Originalcalibration/30devcaches/155.87sspentretained.
Registered14jobGaussian+Backgroundsmokesubmittedvia5314; resultspending.
Newplan14033563…c4d42 preservesapproved19800scapandscientificscope.
[Currentrunandacceptancegates](guidance_component_sensitivity_study_20261025.md).

**[Run/Open] 2026-10-28 — Agent B r4 Drive mounted; CUDA preparation running:**
UsercompletedactualDriveconsent;CLI mountedDrive,cell3KNNcopy/exactmarkerpassed
14:39UTC. SameA10080GBHighRAM/solemonitor5314nowruns cell4. Existingcalibration
and155.87sspentpreservedunder19800scap. No newaccuracyresult.
[Currentsetup/recovery](guidance_component_sensitivity_study_20261025.md).

**[Run/User action required/Open] 2026-10-28 — Agent B r4 awaits Drive consent:**
A10080GBHighRAMlive; cell1sameVMrestart/reconnect andPython3.8.20pass
(onlyknownfastrlockdeferred). ActualGoogleDriveauthorizationopened inuserbrowser;
TTY37218awaitsuserconsent, monitor5314preservedwithoutconcurrentcells.
CPUrecoverypackageverified; acceptedcalibrationand155.87sspentretained.
No newaccuracytest. [Exactresumeaction](guidance_component_sensitivity_study_20261025.md).

**[User report/Run/Open] 2026-10-28 — Agent B recovery r4 active:**
Userdirectsnewsession+continuation. ActualA10080GBHighRAM verified; solemonitor5314.
Cell1restart/sameVMreconnectpassed; cell2active. Acceptedcalibrationand155.87s
spentarepreserved;19800sapprovedcampaigncapunchanged. No newaccuracytest yet.
[Currentrecoveryandgates](guidance_component_sensitivity_study_20261025.md).

**[Run/Open] 2026-10-26 — Agent B calibration accepted; host/runtime recovery pending:**
All2100label-free ratios,30physicalcaches anddeclaredparitychecks pass independent
CPUreview+rootrevalidation. No newaccuracyresult. r1andtworeplacementA100s
vanished withoutteardown; latestserverinventory0activeassignments. Macsleep
recordsproveCLI supervisiongaps. Useraskedto confirmhostawake/stable before
anotherallocation; existing19800sGPUapproval remainsvalid,155.87s spentretained.
[Acceptedcalibration and exactrecoverygate](guidance_component_sensitivity_study_20261025.md).

**[Run/Open] 2026-10-26 — Agent B calibration preserved; A100 lost unexpectedly:**
CalibrationDrive/local archiveSHA/CRC verify;155.87s campaignspent, coefficients
recorded, independentacceptancepending. r1disappeared withoutteardown andsole
monitor52794reportsLOST. No newaccuracyrun. SameA100replacement/recovery is
being prepared under unchanged19800s approvedcampaigncap.
[Evidence and recovery state](guidance_component_sensitivity_study_20261025.md).

**[User report/Run/Open] 2026-10-26 — Agent B sensitivity approved; calibration launching:**
User explicitly approved the registered5.5h whole-campaign cap (“Tamam onaylıyorum”).
SameA10080GB/source/CPUproof and approvalDrivebytes verify; calibration submitted
through solemonitor52794. No new accuracy result. Development follows accepted
calibration and smoke; frozen new140IDs/dataset confirmation follows development.
[Scope, approval and live evidence](guidance_component_sensitivity_study_20261025.md).

**[User report/Code/Run/Open] 2026-10-25 — Agent B sensitivity prepared; GPU approval pending:**
User requests further GSD parameter/loss evidence and an actual original3DD
comparison. This does not establish or preselect Chamfer's universal superiority.
L2/Huber/true per-mode power and original Point-MAE terminal boundary are ready;
54CPU contracts,12exact default-config groups,2calibration integration tests,
5controller integration tests and184head-config previews pass. Same owned A100
passes16strict GSD/original CPU loads with CUDA/forward prohibited; actual
Drive/local proofSHA verifies. Six configs/family include3acceptedbaselines;
30new GSD dataset jobs plusoriginal control, then new140IDs/dataset and3seeds.
One whole campaign expects4.19h, margin+reserve5.37h, cap5.5h; explicit duration
approval was requested BEFORE any new GPU research. Runtime+monitor remain live.
[Concrete scope, formulas and acceptance gates](guidance_component_sensitivity_study_20261025.md).

**[Run/Decision/Open] 2026-10-25 — Agent B frozen confirmation accepted:**
C probability mean56.8929% versus C+S probability mean56.7222% across reserved70
objects/dataset, all15/four heads/seeds0,1,2. Primary difference+0.1706pp,
conditional95% interval[-0.0397,+0.3651]pp; no accuracy superiority/equivalence
claim. Frozen C+S entropy secondary56.6984%; no tuning or policy reselection.
All48raw ZIPs and90 physically downloaded cache NPZs pass independent local
source/state/ID/RNG/receipt checks. Fresh-encode smoke shared reconstruction is
24.94% lower for C; paired-cache confirmation costs are separately qualified.
Whole three-seed phase41.7519min under55min. Own A100+monitor remain live.
[Accepted confirmation, per-case signs and limitations](guidance_component_confirmation_results_20261025.md).

**[Run/Decision/Open] 2026-10-25 — Agent B fixed development accepted:**
All32 raw ZIPs/96 policy rows across both datasets, four arms/four heads,
all15 corruptions and70 development IDs/dataset pass independent local analysis.
C probability mean55.1905% nearly matches C+S entropy55.2024%; no accuracy
separation is established. Fresh-encode smoke measured24.94% lower shared
reconstruction time for C; cache-replay development timing is separately labeled.
Freeze C probability mean with zero tuning; a registered three-seed reserved-ID
confirmation began14:35UTC in the same owned VM, with all three seeds under one55min cap. Initial research phase34.89min completed under55min.
Raw Drive/local archive SHA and all30 physical cache files verify. Own A100 and
monitor remain live. [Results and limitations](guidance_component_development_results_20261025.md).

**[Run/Code/Open] 2026-10-25 — Agent B paired development running (historical):**
Own r1 completed the ten-cell setup,637-file sealed deployment and eight strict
CPU checkpoint loads without CUDA initialization. Four-arm/two-dataset/four-head
Gaussian+Background smoke passed32raw ZIPs/17920candidate predictions and actual
Drive/local SHA checks. Same-flow all15 development now runs70fixed IDs/dataset,
with common z0/h0/noise and post-preparation RNG cache. Four ModelNet jobs have
completed; Scan follows. No full benchmark, seed-stability or accuracy gain claim.
Measured active-phase expectation49.44min; separate uncertainty scenario57.64min;
the original3300s hard active cap remains. Raw original projection is preserved.
[Current study and evidence](guidance_component_study_handoff_20261025.md).

**[User report/Code/Open] 2026-10-25 — Agent B activated:**
User assigned this session to guidance components. Own `gsd-guidance-components`
worktree starts at committed `4c5be0e`; original user edits and Agent A remain
untouched. Historical12 component ZIP identities/CRC and70+70 object-disjoint
ID manifests verify. Own A100/High-RAM runtime setup is active under one monitor;
no research accuracy or speed result yet. Initial smoke+fixed development
screen estimate25–45min/cap55min; smoke projection gates launch. Full benchmark,
tuning/confirmation and >60min phases remain separately scoped decisions.
[Active Agent B study](guidance_component_study_handoff_20261025.md).

**[Paper/Run/Code/Open] 2026-10-25 — paired source-only / original3DD tables:**
[All reviewed numerical papers and our four heads](source_only_3dd_all_papers_20261025.md)
now have a dedicated paired view:147setting rows,139paper source observations
(including11supplementary additions) and8local settings. Original3DD values
are populated only where reported; missing values stay missing. Seven-type,
five-severity and macro-recall conditions remain distinct. No new GPU run.

**[Paper/Code/Run/Inference/Open] 2026-10-25 — expanded source and citation matrices:**
[Final reliability interpretation](tta_accuracy_reliability_conclusion_20261025.md):
source-family matches weaken a blanket local-failure explanation; documented
protocol/provenance variation limits comparability. Universal random regeneration
and complete local correctness are not established; residual gaps remain open.

Six additional TTA originals and the corruption benchmark expand the numerical
record to16 reporting publications,823 macro observations,128 source rows and77
paired original→later cases. These include repeated tables/variants, not823
independent experiments. ModelNet SVWA CurveNet source64.0 (supplementp3) now
matches our64.0113; CloudFixer full15 Point-MAE53.70 matches our53.6899.
Explicit reuse, changed-protocol reruns, uncertain provenance, six-versus15
corruptions and seven-versus-eight-term averaging are distinguished.
[Expanded audit and complete tables](pointcloud_tta_reporting_audit_20261025.md).
No GPU/Colab work or peer-session operation.

**[Paper/Code/Inference/Open] 2026-10-25 — 3DD citation/reproduction audit:**
A bounded Scholar/SemanticScholar/OpenAlex and primary-paper search verifies15
citing publications; five later3DD numerical rows are author-reported runs on
DGCNN or Uni3D-Large. No independently verified exact Point-MAE reproduction
was found. SVWA's Scan Gaussian32.5/source mean33.1 is a different-checkpoint
cross-check; repeated source cells are not rerun proof. Generator severity8
versus evaluator5 is real, but current severity controls do not close the paper
gap. [Audit, protocol matrix and limits](3dd_tta_citation_reproduction_audit_20261025.md).
No GPU/Colab operation; peer tasks remain separate.

**[User report/Code/Open] 2026-10-25 — two isolated future Colab agents:**
Agent A completes the locked ModelNet three-head readouts; Agent B studies
matched C+S/C/S/unguided components with terminal/entropy/probability readouts
and separately budgeted development. Each derives a new branch/worktree from
the committed study base and owns a clearly named runtime/monitor and distinct
Drive paths. No worktree/runtime is created by this handoff. Real component
speedups require skipped-computation verification and actual timing; spectral
weight0 alone still constructs the graph. No new accuracy claim.
[Ownership contract](parallel_colab_agent_contract_20261025.md),
[Agent B study](guidance_component_study_handoff_20261025.md),
[both copyable prompts](parallel_agent_prompts_20261025.md).

**[User report/Code/Open] 2026-10-25 — next session: ModelNet three-head readouts:**
The user selects the missing GSD minimum-entropy/probability-mean rows for
DGCNN, CurveNet and PointNeXt on ModelNet40-C. Planning/handoff only; no new
implementation, runtime query/allocation or GPU run. Existing ModelNet raw
terminal archives lack candidate logits. Runner observation is Scan-only;
observer/analyzer assume15classes and need a strict40-class ModelNet extension.
Previous ModelNet guidance already took69.421min before probes; prepare the
whole-phase duration/approval gate before GPU work. Historical accepted scope
below stays complete; the new six-readout scope is now pending.
[Next-agent scope, code references and acceptance](modelnet_multibackbone_trajectory_handoff_20261025.md).

**[Paper/Code/Inference/Open] 2026-10-25 — trajectory readout attribution reviewed:**
[User report/Open] The four-paper
[reading list with full titles, primary links and relevant sections](gsd_trajectory_attribution_20261025.md#reading-list-requested-by-the-user--2026-10-25)
is ready for later review. The requested
[logit-mean versus probability-mean question](open_questions.md#2026-10-25--logit-mean-versus-probability-mean)
is recorded as untested on the saved GSD checkpoint traces; no run is launched.

Primary literature includes timestep-prediction averaging (Rosnati et al.,2023),
single-trajectory answer voting (Wang et al.,2025), visual timestep-logit
ensembles (Li et al.,2025) and entropy-based point-cloud candidate selection
(Purge-Gate,2025). Cite these related precedents; the dated local user proposal
does not establish originality. No new accuracy run, runtime allocation or
change to the closed lifecycle below.
[Attribution audit and precise method differences](gsd_trajectory_attribution_20261025.md).

**[Run/Inference/Open] 2026-10-19 20:44UTC — final synthesis and fresh closure audit:**
Server inventory again confirms zero active Colab sessions; no task monitor,
evaluation worker or host-awake process remains. The existing interactive
terminal has no child work and is preserved. Fresh local checks validate23 ZIP
SHA/CRC/path identities,18 method accuracy values from90 corruption rows and
12 Scan readout values from180 rows. No new GPU run or allocation occurred.
[Final findings and handoff](gsd_multibackbone_final_findings_20261019.md)
consolidates complete tables, per-corruption errors, source/paper gaps,
same-trace versus separate-run limits, source/Drive provenance and the two
unexecuted follow-ups: same-flow spectral-off control and seed replication.
All earlier pending/running/live-session entries below are dated history;
use this synthesis and the18:40 closure record for current operational state.

**[Run/Artifact] 2026-10-19 18:40UTC — complete; Colab and task terminals closed:**
All requested source/original/GSD cases for three backbones and bothdatasets
are covered (18accuracy rows; qualified13+2ModelNetDGC GSD composite).
Finalreport238340bytes SHA22ca2442…e27735f and allraw/analysis evidence
verified actualDrive/local beforecleanup. User's prior conditional close
instruction applied: r9terminated, serverinventory0active sessions, three
monitors andhostawake process stopped. No requested GPU case remains.
[Complete results, hashes, caveats and lifecycle](gsd_multibackbone_dgcnn_residual_20261019.md).

**[Run/Artifact] 2026-10-19 18:33UTC — requested multibackbone matrix complete:**
Remaining DGCNN originals accepted65.586170% ModelNet/36.442915% Scan;
ModelNetGSD13+2composite63.833063%, ScanGSDterminal36.075731%. Six cases,
18source/original/GSD accuracy rows independently joined; all411615method-role
predictions match own checkpoint/labels/IDs. GSDterminal beloworiginal6/6,
abovesource5/6 inseed0; Scanprobmean beats original forCN/DGC, notPN.
New3jobs50671events/1527batches completed45.44min. ActualDrive/local rawZIPs
and1105309byte acceptedreceipt/analysis binder SHA227af658…1ead693f verify.
Old13 ModelNet GSD finalLION/RNG limitation remains explicit in composite.
No missing requested GPU cases remain; final report backup/lifecycle cleanup
is being finalized under the user's earlier conditional shutdown instruction.
[Complete values, provenance and limits](gsd_multibackbone_dgcnn_residual_20261019.md).

**[Run/Artifact/Open] 2026-10-19 18:25UTC — DGCNN ModelNet original accepted:**
Original65.586170%, source58.797947%, qualified GSDcomposite63.833063%:
GSD is1.753106pp below original in seed0.37020indexed predictions/1170batches,
actual originalDDIM/frozenstates/RNG/source binding andDrive/local rawSHA pass.
Raw18629467bytes SHAf6339944…943e698e; analysis11156bytes SHA6154f546…d25c3738.
Only Scan originalDGCNN remains; running since18:24:12UTC in same r9/63241.
[Active residual scope and immutable evidence](gsd_multibackbone_dgcnn_residual_20261019.md).

**[Run/Artifact/Open] 2026-10-19 17:57UTC — DGCNN ModelNet GSD coverage complete:**
Fresh Occlusion/LiDAR4936predictions plus verified old13corruptions compose
37020events/all15 at63.833063%, source58.797947% (+5.035116pp). Two attempts,
no exact RNG resume; interruptedold13 finalLION state unavailable. Allindexed
counts/labels/logits/checkpoint and oldper-corruption classifier states pass.
Derived5487419byte bundle SHA6298278e…a47cd4ea verifies actualDrive/local
andallmembers. Same r9 runs ModelNet original3DD, then Scanoriginal; sole63241.
[Composite, limitations and active residual phase](gsd_multibackbone_dgcnn_residual_20261019.md).

**[User report/Run/Open] 2026-10-19 17:44UTC — residual DGCNN phase starting:**
User authorized remaining tests in still-live r9. Reduced three-job50671-event
scope: MN GSD Occlusion/LiDAR, MN originalall15, Scan originalall15. Completed
ScanGSD/source/CNPN/trajectory rows are retained. Expected49.8–58.8min total,
shared3600s job cap. All622assets/four native/LION/accepted smoke reuse pass
actualCPU/hash preflight;14928byte evidence SHA4214776d…27f6158 verifies
actualDrive/local SHA. Same monitor63241; no newaccuracy accepted yet.
[Current reduced scope and executed identities](gsd_multibackbone_dgcnn_residual_20261019.md).

**[Run/Artifact] 2026-10-19 16:07UTC — Scan four-head trajectory complete:**
GSD-only main_split581/all15/s5/seed0: terminal→probability mean CurveNet
55.1348→56.4773%, PointNeXt45.3586→46.8158%, DGCNN36.0757→37.3264%,
Point-MAE34.1251→35.6856%; minimum entropy also improves allfour and is
highest for Point-MAE35.7200%. Same-run selection deltas only; one seed.
139440candidate predictions/135shared batches, allstates/RNG/geometry/labels,
raw4ZIP and540batch/60corruption/4final Drive receipts plus local SHA pass.
Accepted659325byte binder SHAa85ca9c6…6852e97. GPUphase24.66min total.
DGCNN Scan GSD is now complete; its original3DD bothdatasets and ModelNet
GSD Occlusion/LiDAR remain open. Old59386-event proposal must omit the now
covered8715Scan GSD events before reuse. r9 remains preserved/live.
[Results, exact provenance and limits](gsd_scan_trajectory_selection_20261019.md).

**[Run/Open] 2026-10-19 15:41UTC — Scan four-head trajectory all15 running:**
Fresh746bc30/v8 source and actualCPU proof pass. CUDA pilot validates2240
candidate predictions, sharedgeometry/RNG/frozenstates andDrive/local rawZIPs.
Acceptedanalysis+physicalreceipts SHA182a8f24…2e9cdd9 verifies locally.
Wholephase estimate29.9min/upper42.5min; shared3600s cap includespilot.
Four-head GSD-only Scan main_split581/all15/s5/seed0 started15:41:44UTC
in r9. Terminal/minimumentropy/equalprobabilitymean results remainpending.
[Live study and exact provenance](gsd_scan_trajectory_selection_20261019.md).

**[User report/Code/Open] 2026-10-19 — Scan trajectory study selected:**
The user selected GSD-inspired guidance only for CurveNet, PointNeXt, DGCNN
and Point-MAE on ScanObjectNN-C main_split. Fixed clean checkpoints plus
terminal compare minimum entropy and equal probability mean on the same trace.
Prior archives contain terminal logits only; no Scan trajectory accuracy is
claimed. Four-head CPU implementation/purity and existing regressions pass52
tests. New sealed-source CPU proof and real r9 GPU pilot precede all15 launch;
the separate long DGCNN completion phase remains pending.
[Current scope and acceptance gates](gsd_scan_trajectory_selection_20261019.md).

**[Run/Code/Open] 2026-10-19 15:10UTC — r9 DGCNN GPU smoke tests accepted:**
User authorized four short tests only. Bothdatasets × GSD-inspired/original3DD
pass408predictions/8batches, frozenstates/RNG/source binding/no-build native
checks. All4modelrawZIPs and actualDrive8batch/8corruption receipts verify
locally; immutableevidence SHAeacc97ac…07f4aa andbindingc519af6c…c8d81f pass
Drive/local roundtrip. Jobwall154.55s. No all15 accuracy conclusion or longphase
activation. r9 remainslive, same70119/63241.
[Accepted smoke tests/evidence](gsd_multibackbone_dgcnn_smoke_20261019.md),
[remaining fullphase proposal](gsd_multibackbone_dgcnn_recovery_plan_20261019.md).

**[Run/Artifact/Open] 2026-10-19 13:13UTC — r9 technically ready:**
All10setup/nativeGPU/data/checkpoints and unchangedCPUproof (eightstrictloads,
sixmatchedsource, no-build/CUDA-uninitialized/DDIM5/35) pass. FullCPUevidence
SHAa06fbba2…7df72a3 andreadiness11411412byteZIP SHAfa3cb67a…7222786 verify
actualDrive/locally. Same liveA100r9/monitor70119/63241 awaits one scoped
65–90min/120min-cap remainingDGCNN GPU-phase approval; no newaccuracy yet.
Acceptedsource/CNPN/13DGCNNcorruptions retained.
[Reviewable scope](gsd_multibackbone_dgcnn_recovery_plan_20261019.md),
[current ownership/evidence](gsd_multibackbone_recovery_20261019.md).
Older running/setup headlines below are datedhistory, superseded here.

**[Run/Open] 2026-10-19 — r8 lost; r9 setup in progress:**
r8 unexpectedly vanished after full setup but before successfulv7 CPUproof.
No teardown. NewCPUproof correctly rejected a fresh native.so differing from
pinnedr7 bytes; exactbinary restore prepared, not executed. Accepted32994DGCNN
predictions and complete setup/native evidence remain onDrive/locally. Mac
IdleSleep overlaps localmonitor gaps; server termination cause remains unknown.
New `tta-multibackbone-dgcnn-a100-r9-20261019` is A100 High-RAM, same ten-cell
setup; all10cells/nativeGPU/data/checkpointchecks pass; full evidence
SHA82737111…d0601e verifies onDrive/locally. Unchangedv7 assets restore running;
pinned-nativeCPUproof and longphase approval pending.
Monitor70119/63241 uses SDKtimeout60; bounded
hostsleep prevention active. No new researchGPU or remaining-phase approval.
[Latest recovery/ownership](gsd_multibackbone_recovery_20261019.md).

**[Run/Artifact/Open] 2026-10-19 — r7 DGCNN partial rescue verified:**
32994indexed predictions/481batch receipts/13complete ModelNet corruptions and
Occlusion910/2468 recovered through r8. Raw147769635byte ZIP SHAe4115951…f48bc8a
and independent13512byte validationZIP SHA84aca14c…f8bf35 pass actualDrive/local
roundtrip, manifests, logits/IDs/labels/source binding and frozen-classifier
checks. No full15 or exact RNG resume; interrupted final LION state proof is
missing. r8 A100/High-RAM completes all10 setup cells/nativeGPU checks;
3045275byte complete evidence ZIP SHA f1590dc9…be81f81 passes actualDrive/local
verification. Same63286/69569 now restores unchangedv7 assets/CPU strict proof;
remaining GPU phase is prepared only, not approved or launched. No new research
inference. [Current recovery handoff](gsd_multibackbone_recovery_20261019.md).

**[Run/Open] 2026-10-19 — r7 unexpectedly lost during DGCNN GSD:**
Repeated server inventories report no active runtime around08:05UTC. Last
file snapshot proves13 complete ModelNet corruptions plus Occlusion490/2468;
DGCNN full15 and its remaining3 jobs are incomplete. Four accepted CN/PN
source/original/GSD comparisons and their verified Drive/local artifacts remain
valid. Local loss ZIP62808bytes SHA68986b85…6853b3c verifies; its Drive backup
and DGCNN shard recovery await browser site permission. No runtime teardown
was requested; local monitor remains alive/LOST, no new GPU run launched.
[Current comparison and interruption evidence](gsd_multibackbone_method_comparison_20261019.md#unexpected-r7-loss--0805-utc).
Older running notes below are superseded by this loss record.

**[Run/Artifact] 2026-10-19 — original3DD CN/PN accepted on both datasets:**
ModelNet67.0719/68.2928%; Scan main_split55.2381/49.6845%. Historical
GSD is lower than original by1.8855/1.8206pp and0.2295/4.4750pp respectively,
for seed0/whole-policy comparison only.91470 original predictions, matched
source/GSD joins and immutable Drive/local evidence verify. DGCNN GSD is now
running on ModelNet; ScanGSD and both originalDGCNN jobs follow. A silent
primary CLI stream does not mean GPU stopped; file snapshots prove progress.
[Current comparison](gsd_multibackbone_method_comparison_20261019.md).

**[Run/Artifact] 2026-10-19 — original3DD ModelNet accepted:** CurveNet67.0719%
and PointNeXt68.2928%, versus own source64.0113/65.8320 and prior
GSD65.1864/66.4722. GSD is1.8855/1.8206pp lower than original for seed0;
whole-policy comparison, not isolated spectral effect.74040 predictions and
Drive/local immutable raw+analysis hashes verify. Scan original is running,
DGCNN GSD/original follow. [Current triplet results](gsd_multibackbone_method_comparison_20261019.md).

**[User decision/Code/CPU/Open] 2026-10-19 — original3DD/DGCNN extension ready:**
User requests original3DD with CurveNet+PointNeXt, then DGCNN with both
original3DD and GSD on both datasets. Opt-in implementation passes47 CPU tests;
actualr7 CPU proof passes8 strict loads,6source bindings,4native no-build and
realDDIM5/35 checks with CUDA uninitialized. Revision7 source/preparation and
CPU proof verify on Drive/locally. Prepared8new full15 rows,182940 predictions,
seed0; estimate2.5–3.5h/cap4h explicitly approved by user “Devam et”.
Six-job CUDA smokes accepted (996 predictions,8models,24batch/24corruption
receipts verified); fixed full15 is running from06:21:48UTC, originalCNPN first. DGCNN parking below is historical and superseded for this
requested phase. r7/monitor remain live; no setup rebuild or shutdown.
[Concrete plan, scope/hash and proof](gsd_multibackbone_3dd_extension_20261019.md).

**[User decision/Code/Run/Open] 2026-10-18 — multibackbone source study complete:**
`gsd-multibackbone-study` starts at requested2684f11. Real Point-MAE CUDA
boundary parity passes on both datasets (max difference0.0). Six full15
severity5 source rows and six clean controls pass independent indexed-logit,
strict-load, frozen-state and Drive/local SHA verification. Source macros
DGCNN/CurveNet/PointNeXt: ModelNet58.7979/64.0113/65.8320%; Scan main_split
581 objects32.7826/52.0711/49.0878%. Exact GSDTTA weights remain unidentified;
these are published alternatives, not paper reproduction. Clean Scan DGCNN
68.6747% already exposes weaker source performance. The discrepancy audit
records known checkpoint/training/preprocessing/data differences and unresolved
causal attribution. Retain fixed alternatives for exploratory matched-source
GSD-inspired guidance; no target-label tuning. Approved whole campaign cap8GPU
hours, per-batch/corruption/model persistence. Existing r7 remains live. User confirmed PointNeXt+CurveNet guidance only;
DGCNN parked. New isolated runner passes33 focused CPU tests; actual r7 loads
4 audited native binaries without a JIT build, repeats8 strict CPU loads and
validates4 matched-source links with CUDA uninitialized. Both-head CUDA smokes pass on both datasets (840 predictions); fixed full15
seed0/B70 is complete on both datasets. Batch-level Drive receipts and
corruption/final ZIPs are verified. ModelNet full15 is now independently accepted: CurveNet64.0113->65.1864%
(+1.1750pp), PointNeXt65.8320->66.4722% (+0.6402pp), both improve6/worsen9
corruptions. Scan full15 is accepted: CurveNet52.0711->55.0086% (+2.9375pp),
PointNeXt49.0878->45.2094% (-3.8784pp). All91470 predictions,1350 batch
receipts and60 corruption receipts verify on Drive/locally. Fixed policy has
mixed effects; one seed only. Original3DD-TTA remains a proposed next comparison. [Current guidance results](gsd_multibackbone_guidance_results_20261018.md).
[Source results and diagnosis](gsd_multibackbone_source_results_20261018.md),
[study](gsd_multibackbone_study_20261018.md),
[asset provenance](gsd_multibackbone_provenance_20261018.json).

**[Run/Inference/Open] 2026-10-18 — r7 no-background diagnostic completed:**
Fresh A100/High-RAM session `tta-scanobjectnn-nobg-a100-r7-20261018` passed the
ten-cell setup: Cells4–8 each emitted the exact wrapper marker and persistent
native-phase marker; Cell10 reported `status: passed` for CUDA12.1, native GPU
operators, datasets and checkpoints. The exact released Point-MAE checkpoint
then evaluated all581 official `main_split_nobg` examples. Clean is
**504/581 = 86.747%** and author-order Gaussian severity5 is
**248/581 = 42.685%**. Relative to `main_split`, no-background recovers
**+15.318pp** clean and **+11.188pp** Gaussian, but remains **16.315pp** below
Table3's59.0% Gaussian source row. The split mismatch is therefore a material
partial cause, not a complete explanation. Local ZIP SHA-256 values are
`f655a652...f22e1e` (clean) and `b07c50d3...602e3` (Gaussian); CRC, required
seven-file membership, state and summary values pass. Drive backup:
`MyDrive/thesis/result/preparation/scanobjectnn_nobg/20261018T180104Z/`.
Preserve r7 until the user explicitly declares the task complete and authorizes
closure.

**[User decision/Code/Run] 2026-10-18 — long native setup split validated on
r7:** The user approved replacing the extracted setup notebook's
single long Cell4 with five ordered phases. `scripts/colab_environment_setup.ipynb`
now has ten code cells: Cell4 prepares packages/toolchain/source patches;
Cells5–8 build EMD, Chamfer, PointNet++ and PVCNN plus the native GPU smoke;
Cell9 prepares ModelNet40-C and Cell10 performs final asset verification. Native
phases emit UTC progress heartbeats and persist completion markers so a confirmed
phase is not rebuilt. The full research notebook remains unchanged. Local
notebook structure tests, Bash syntax, JSON parsing, unknown-phase rejection and
embedded-script byte equality pass. The complete pre-run local suite passed266
tests in an isolated dependency environment, and official skill validation
passed. Fresh r7 then completed the entire ten-cell replay and final verifier.
A later monitoring audit found that bare notebook `subprocess.run` did not
forward the helper's two-minute heartbeats into the CLI stream; Cells5–8 now
reuse the existing streaming `_tta_run_checked` helper, with focused regression
coverage. r6 used the earlier combined Cell4 and was later lost as recorded
below.

**[Run/Code/Open] 2026-10-18 — no-background diagnostic runtimes lost during
setup:** r4 disappeared during Cell4; r5 later disappeared during Cell2 after
Cell1 and Drive mount passed. Neither emitted its active cell's completion
marker, and both server inventories returned zero sessions while the local CLI
continued waiting. The exact backend cause was not reported; r5 still had
106.16 compute units. No no-background inference was run. The Colab skill now
forbids meaningless print-cell/anti-idle workarounds and instead requires real
in-process progress heartbeats plus independent server-inventory checks. A
fresh runtime is required.

**[Code/Run/Inference/Open] 2026-10-18 — ScanObjectNN severity hypothesis
falsified and local protocol repaired:** A fresh r3 A100-SXM4-80GB/High-RAM
runtime completed the six-cell setup after Cell4 was changed to install the
final pinned PyTorch `2.1.2+cu121` stack only once. CUDA12.1, FPS/gather,
KNN, Chamfer, EMD, datasets and checkpoints all passed. The seed0 Point-MAE
source-only profile then evaluated all 13 non-rendered corruptions generated in
released-code order at actual severity1. Gaussian **60.59%** is close to
Table3's59.0%, but the full13 mean is only **49.28%**, versus Table3's69.0%
over those same13 columns; the other rows remain6.4–36.0pp lower. Therefore
Table3 is not explained by a simple global
severity5-to-severity1 swap.

Combined with the independently published SVWA Point-MAE source-only result
(Gaussian-s5 **32.5%**, mean **33.1%**) and our Gaussian-s5 **31.50%**, the
supported reproduction baseline is the released severity5 protocol, not
3DD-TTA's Table3 source row. An audit of the official SVWA code confirms
severity5, the same 15-corruption ordering, FPS(1024), 15 classes and
`classification_only(..., only_unmasked=False)`. The two official Drive
checkpoints were then downloaded and compared: 3DD's released file is exactly
our `53f6...35dac` asset, while SVWA's is `011a...a432`; all225 common named
model tensors have equal shapes but different stored bytes. Thus SVWA is an
independent same-protocol-family cross-check, not the same weights repackaged.
The implemented repair is to default the local
generator to severity5, record actual severity/provenance, and stop treating
the Table3 numbers as a target for the available assets. Exact authors' arrays,
checkpoint bytes or clarification remain required to reproduce that row.
Validated artifact:
[`result/preparation/cli_scanobjectnn_s1_20261018/scanobjectnn_s1_profile_handoff_r3.zip`](../result/preparation/cli_scanobjectnn_s1_20261018/scanobjectnn_s1_profile_handoff_r3.zip),
SHA-256 `885a1f16f866b64c179b0c48948f11d5ac534b5aef4d37322647c197f7486a79`;
7 files, CRC/safe-path checks and independent 13-row metric recomputation pass.
The first downloaded state's per-corruption comparison incorrectly zipped
Table3's column order to generator order; raw accuracies and macro are valid,
and the corrected derived table is adjacent to the artifact.
[Full severity record](colab_scanobjectnn_severity5_20261017.md#severity1-full-profile-falsification-2026-10-18).

**[User decision/Run/Inference/Open] 2026-10-17 — ScanObjectNN work paused after
severity diagnosis:** The fresh A100 run verified the 581-example
`main_split/test_objectdataset.h5` protocol with the released Point-MAE asset.
Clean is **415/581 = 71.43%**; exact author-order Gaussian severity5
(`sigma=0.03`) is **183/581 = 31.50%**, versus the old severity8
**108/581 = 18.59%**. Fixing severity therefore recovers **+12.91pp**, but does
not reproduce the paper's 59.0%. Point order and `[-1,1]` clipping change the
result by at most about 1pp in matched controls. Substituting PB_T50_RS is worse
(clean54.79%, Gaussian21.51%), so split replacement is rejected for this
checkpoint. A controlled same-noise sweep gives Gaussian severity1–5:
**60.59, 50.95, 42.69, 36.14, 31.50%**. Severity1 numerically resembles the
paper, but Appendix A specifies the severity5 `sigma=0.03`; relabeling
severity1 would not be a valid fix. The remaining issue is an unpublished
paper-asset/checkpoint/protocol mismatch, not a verified runner bug.

The user paused the investigation. Small state/manifests and all runner ZIPs
are preserved in
[`result/preparation/cli_scanobjectnn_s5_20261017T190028Z/scanobjectnn_pause_handoff_20261017.zip`](../result/preparation/cli_scanobjectnn_s5_20261017T190028Z/scanobjectnn_pause_handoff_20261017.zip),
SHA-256 `eab1be91726d5bb7f7aef3c957fdbd88c45936fec310e692597975b28083d9a7`;
CRC passed. Generated NPY arrays are excluded from that small archive; the
verified Gaussian5 package remains in Drive. After archival, the named A100
runtime and the sole orphan CPU assignment were released; final `colab sessions`
and `colab status` both reported no active sessions. Resume by establishing the authors' exact
ScanObjectNN-C arrays and Point-MAE checkpoint identity, not by tuning severity
to the published number. [Full run record](colab_scanobjectnn_severity5_20261017.md#validated-colab-results-and-pause-handoff).

**[User decision/Code/Run/Open] 2026-10-17 — Colab environment ready and archived:**
The A100-SXM4-80GB / High-RAM session `tta-setup-a100-20261017-r2` is ready
and idle. Environment-local CUDA12.1 / GCC11.4 / PyTorch2.1.2+cu121 passed native
FPS/gather forward/backward, KNN, Chamfer and EMD GPU checks. ModelNet40-C clean
and 15 severity5 arrays, imports and both checkpoints were verified. The user
confirmed ModelNet40-C is the required archive; the separate zero-byte original
ZIP was removed from Drive on request.

Use the corrected six-cell [setup notebook](../scripts/colab_environment_setup.ipynb)
for new runtimes. It includes the toolchain, PointNet++ arch, EMD cost-kernel,
ZIP and final verification fixes; original notebook prep cells are synchronized.
Raw logs/source snapshots and the SHA/CRC-verified Drive backup are recorded in
[the final setup handoff](colab_cli_setup_20261017.md#final-validated-status).
Only GPU phases expected to exceed **60 minutes** need explicit research approval.
Earlier every-run and pending-approval instructions below are superseded.

Limits: known cell2 fastrlock failure remains deferred; later checks passed.
The final combined notebook was not replayed on a second clean VM, and no model
accuracy run was executed. The old ScanObjectNN Drive receipt failed validation;
its dedicated research section remains separate, with no receipt bypass.

**[User decision/Code/Open] 2026-10-17 — Cell4 CUDA repair prepared:**
User defers cell2 fastrlock diagnosis. Actual cell4 error is CUDA13.0 versus
PyTorch CUDA12.1. Both preparation notebooks now use an environment-local
12.1.1 toolchain and the native build/GPU-check helper; system CUDA/driver
remain unchanged. Local guards/source checks pass; live rebuild and new
A100/High-RAM retry approval remain pending. See the
[current revision](colab_cli_setup_20261017.md#current-revision-cuda13--pytorch-cu121-build-mismatch).

**[User decision/Code/Open] 2026-10-17 — Six-cell CLI setup attempt failed:**
The user authorized A100/High-RAM allocation and the first six preparation
code cells. Exact cells are saved in
[`scripts/colab_environment_setup.ipynb`](../scripts/colab_environment_setup.ipynb)
and routed from AGENTS/the Colab skill. Cell1 passed, including Conda restart
and reconnection. Cell2 checked out `dev` but failed in its pip phase building
`fastrlock0.8.4`; cells3–6 were not run. A later diagnostic connection returned
404/401, and our exact VM endpoint is absent from the active assignment list.
User reports changing only their own browser sessions. No cause of VM loss is
established; other A100 sessions were untouched and no duplicate was created.
Logs and CRC-checked local archive are preserved; renewed allocation/diagnostic
approval precedes another attempt. See the
[setup evidence and next gate](colab_cli_setup_20261017.md#later-six-cell-setup-explicitly-authorized).
Current source checkout is `e955799`: the full33-cell original notebook,
severity5 adapter and transferred preparation snapshots are present now;
earlier missing-source notes below are historical snapshots.

**[User decision/Code/Open] 2026-10-17 — CLI authentication verified:**
The user completed OAuth sign-in in Terminal; separate CLI identity and backend
session-list checks succeeded. One existing A100 High-RAM assignment is listed
as `[?]` (not locally registered); no code was sent to it and no VM/GPU run was
started. New-runtime/setup execution requires a separate approved plan. See the
[setup record and next checks](colab_cli_setup_20261017.md).

**[User decision/Code/Open] 2026-10-17 — Mac / Colab CLI continuation:**
Colab work now uses the installed CLI, with explicit user approval before every
new run (including CPU generation, retries and VM allocation). Read the
[Colab operator skill](../.codex/skills/colab-research-operator/SKILL.md).
Current Mac checkout is `gsd-smooth-spectrum@7fcfef7`, not the older dirty
`a351e66` workspace described below. The user supplied the result folder through
Downloads: all1,087 files (1,351,309,810 bytes) are now present under `result/`,
with source/destination SHA-256 verification; the Downloads copy was deleted
after verification. Preparation snapshots/receipts are now available too.
[Transfer manifest](../result/import_receipts/downloads_20261017T102815Z/transfer_manifest.json).
Archive contents and research conclusions have not been revalidated in this
transfer. The documented severity5 adapter and updated notebook cells remain
absent from the source checkout: its guidance-ablation notebook has12 cells
and no severity5 section.
Do not execute it from the historical cell instructions. Next: reconcile the
source delivery and transferred artifacts, then prepare the next missing
Gaussian5 phase for approval. No remote session/authentication or run has
been verified/started in this continuation. See the
[current checkout amendment](colab_scanobjectnn_severity5_20261017.md#mac-checkout-and-cli-amendment).

**[User decision/Code/Run/Open] 2026-10-17 task switch:** The current user-selected
task is ScanObjectNN severity5 data preparation and source-only evaluation.
Prior Gaussian18.59% is confirmed as severity8 from command/config/CSV and
data SHA, not severity5. Main README shows `_5.npy`, but its generator
hardcodes8; current generator defaults to8 unless explicitly overridden.
See the [audit and staged Colab plan](colab_scanobjectnn_severity5_20261017.md).
Original data is on Drive per user report. No new run exists; sampling v2
smoke below remains pending and is temporarily deferred as the immediate task.

**[Code/CPU/Open] ScanObjectNN continuation implemented:** The notebook now
provides Gaussian severity5 + clean generation from the original main_split
H5 after the first6 preparation code cells, pinned author functions and
Uniform->Gaussian RNG order, and SHA-verified Drive backup. The fifth
preparation cell restores verified severity5 data in later sessions. Scope
is Gaussian+clean, not all15; author seed/file identity remains unavailable.
Six synthetic CPU tests and notebook/source checks pass; actual Colab data
generation and accuracy are pending. [Current cells and paths](colab_scanobjectnn_severity5_20261017.md#implemented-colab-continuation-current-supersedes-draft-commands-below).

**[Run/Code/Open] Current state snapshot — 2026-10-17:** Later records supersede
the older pending/“no GPU result” notes below; those entries are retained as
dated history. Accepted operational Legacy all15 seed0 is64.570502% (37,020
examples), a practical reproduction of the historical user-reported64.5327%
run, whose exact original provenance remains unavailable. The full all15
Legacy trajectory observation is complete for seed0: same-trace terminal
64.592112%, minimum entropy65.051324%, equal probability mean65.156672%
(+0.564560pp vs terminal; one-seed conditional original-index bootstrap
95% CI[+0.3431,+0.7915]pp). This is a post-hoc policy comparison on saved
trajectory logits, not seed-stable validation or a matched gain over the
separate Legacy baseline. Probability mean decreases Background by2.6742pp and
regresses5/15 corruption rows. The separate Phase6 P_PC-vs-C_SCD all15 result
is only+0.036917pp; Phase5 P_PC65.9505% was a four-corruption development
comparison and must not be relabeled all15. No all15 method has established the
target +1–2pp gain.

The next experiment is the separately staged **sampling-consistency v2**
Gaussian140 seed0 CUDA smoke in the new Colab notebook section. The smoke ZIP
must be reviewed before the distinct macro14×280 pilot. There is no sampling
consistency CUDA result yet. The current workspace has substantial uncommitted
and untracked user/research changes; branch `gsd-smooth-spectrum` is at HEAD
`a351e66ec58f08f3a2104e46cab2cb8b20cdf961`, while trajectory/sampling source
also exists as working-tree edits and a pinned source ZIP. Preserve both and
inspect their hashes; do not assume HEAD contains the delivered implementation.
See the [dated agent handoff](new_agent_handoff_20261017.md),
[trajectory evidence](gsd_trajectory_implementation_20261011.md), and
[sampling plan](gsd_sampling_consistency_20261011.md).

**[Code/CPU/Run pending] 2026-10-11 smoke gate revised:** the failed strict
cross-process logits equality was replaced by per-arm artifact/model-state
checks, same-RNG VAE encode replay diagnostics, and within-probe RNG/buffer
invariants. GPU smoke must be rerun from a fresh session/commit; pilot remains
stopped until that smoke ZIP is reviewed. See the implementation handoff.

**[Run/Inference/Open] 2026-10-11 trajectory smoke failed parity:** all six
140-example arms completed, but independently launched GPU runs produced
unequal VAE latent hashes before the first clean probe and mismatched terminal
predictions. Provenance/assets/environment match; deterministic CUDA settings
were disabled. A repeated Gaussian audit also changed encoded latents and 9/140
terminal predictions, confirming same-mode run variability. Pilot remains
stopped until the parity gate accounts for this. See [smoke investigation](../result/modelnet40_c/diagnostics/legacy_trajectory_smoke_20261011/validation.md)
and [implementation handoff](gsd_trajectory_implementation_20261011.md).

# 3DD-TTA Thesis Knowledge Base

**[User decision/Code/Open] Later 2026-10-11 — seed0 first:** Smoke and the
all15/280 pilot now run only seed0 (4,200 pilot examples). Seeds1/2 are deferred
until seed0 policy accuracy/cost is reviewed and the candidate is frozen.
No numerical promotion threshold or seed-stability claim is introduced. This
supersedes the initial three-seed launch plan below; see the updated
[implementation/Colab handoff](gsd_trajectory_implementation_20261011.md).

**[Code/CPU/Open] 2026-10-11 trajectory infrastructure implemented:**
Opt-in Legacy clean probes (3/5/8 and 8/15/23), distinct original terminal,
RNG/buffer isolation, indexed/hash-audited artifacts, CPU selection/averaging
analyzer and separate Colab continuation cells are ready in the working tree.
Read [implementation and Colab handoff](gsd_trajectory_implementation_20261011.md). This supersedes the older
preparation-only status below; no GPU result or gain is claimed. Baseline
remains Legacy64.570502% B70/M800. Smoke review precedes the all15/280/seeds0–2
development pilot. No early stopping, PG, model/BN/token changes or Git writes.

**[User report/Code/Inference/Open] 2026-10-11 next-session handoff:**
Continue from the accepted legacy64.5705% B70/M800 baseline with opt-in clean
trajectory observation and offline selection/averaging first. The
[implementation handoff](gsd_trajectory_session_handoff_20261011.md) records
code/artifact references, constraints and the user's online-use clarification:
at B1, an early exit directly skips remaining diffusion computation without
waiting for other samples. Measure its net latency against same-B1 full-horizon
inference, including added probes; report this separately from B70 throughput.
No new inference implementation or GPU run has started.

**[User report/Code/Inference/Open] 2026-10-11 trajectory-selection agenda:**
The user proposes clean point-cloud prediction at multiple diffusion steps,
minimum-entropy selection or temporal probability averaging, followed by
conditional early stopping and GSD/SCD accuracy/runtime ablations. See
[the technical assessment](gsd_trajectory_selection_20261011.md) and the new
[advisor discussion log](advisor_meeting_log.md). Purge-Gate is recorded as a
topic to discuss, not as advisor approval or a required first implementation.
The earlier PG-first recommendation below is superseded as the immediate
research emphasis. Low entropy, temporal stability and correctness are distinct;
no new method implementation, run, measured gain or speedup exists.

**[User report/Run/Code/Paper/Inference/Open] 2026-10-11 accuracy development:**
The user accepts restored legacy64.5705% as practical reproduction of the
historical64.5327% and prioritizes accuracy development. Earlier statements
requiring historical reproduction first are superseded operationally; exact
old-run provenance is still undocumented. New CPU-only analysis of archived
logits gives64.8487% for fixed50/50 probability averaging (+0.2782pp, one seed,
two inference costs). This is exploratory, not the1-2pp target or independent
validation. Read the [research review and proposed next experiment](gsd_accuracy_research_plan_20261011.md):
official PG-SF token filtering, separate BatchNorm controls, matched legacy
spectral-off control, then conditional sample-wise output selection. No new
adaptation implementation/GPU run has occurred. Preserve prior results below.

**[Run/Code/Inference/Open] 2026-10-10 legacy isolate correction, all15:** The
user-provided handoff ZIP is preserved at
[`attempt-0002_all15_seed0`](../result/modelnet40_c/legacy_isolate_control/attempt-0002_all15_seed0/20261010T114156946419Z_handoff_20261010T141536060023Z.zip)
(size: 12,277,729 bytes; SHA-256:
`534c8634ed16aa0a0787e3be2f92294268453029a0d0a175ebcd7b6618726968`). The
outer and all six inner ZIPs pass CRC/path checks. Both full arms cover 15 x
2,468 examples at seed 0; all 77 source hashes match run commit `80931d6` and
current HEAD `f670c07`. Legacy scores 64.5705%, offdiag 64.5543% (delta
-0.0162 pp); macro14 delta is -0.0145 pp and Background delta is -0.0405 pp.
Index-aligned transitions: 872 corrected, 878 broken. This is one
seed-controlled comparison without shared prepared-input/random-draw hashes;
there is no causal or stable-null claim and no accuracy promotion. Historical
64.5327% remains unmatched. See the [independent validation](../result/modelnet40_c/legacy_isolate_control/attempt-0002_all15_seed0/analysis_ingested/validation.md).

**[Run/Code/Inference] 2026-10-07 Phase 6 all15 independently audited:**
The 2026-10-06 completed ZIP passes outer and all90 inner CRC/schema checks:
45 matched blocks,222120 classifications, ordered indices0-2467 and seeds0/1/2.
Macro15 C_SCD is63.9744% versus P_PC64.0113%; paired mean +0.036917pp,
sample SD0.034310pp. Seed deltas are -0.002701/+0.056726/+0.056726pp.
Macro14 delta +0.017365pp; Background +0.310643pp. All15 per-corruption
index-clustered intervals include zero. This small, heterogeneous development
effect does not support broad seed-stable improvement or full mechanism claims.
See the [independent report](../result/modelnet40_c/gsd_guidance_composition_v1/all15/analysis_20261006_independent/validation_20261007.md) and its per-seed CSV, provenance and
analyzer comparison. The earlier preparation-stage “no full15 result yet”
and pending-ingestion statements below are historical and superseded by this
later artifact; they are retained. Do not repeat the completed run or invent
a post-result promotion threshold. Separate M_max=1800 notes remain unchanged.


**[User decision/Code] 2026-10-06 Phase 6 handoff:** The user authorized
preparation of the frozen P_PC versus matched C_SCD all15 comparison:
45 blocks,90 arm ZIPs,222120 classifications. Existing inference code is
reused. Reference recovery, pure preview and verified result packaging are
implemented in `scripts/gsd_all15_colab.py`; four Colab cells are in the
[Phase 6 handoff](gsd_phase6_colab_handoff_20261006.md).
GPU execution remains user-operated; no full15 result exists yet.

**[Run/Inference] 2026-10-06 Phase 5 replication accepted:** All 48 arm ZIPs
and 12 matched blocks validate (12,288 classifications). P_PC is 65.9505%
versus C_SCD 65.1042%, P_SUM 65.3320% and P_NORM 65.2669%.
P_PC-minus-C_SCD is +0.8464pp on average and positive in seeds0/1/2;
Background is +2.0833pp. Mean advantages over P_SUM/P_NORM are
+0.6185/+0.6836pp. All registered development gates pass. This is limited
four-corruption development replication, not statistical proof or automatic
all15 promotion. The pilot effect (+2.3438pp vs C_SCD) is smaller here;
most per-corruption intervals include/touch zero. See the
[Phase 5 validation](../result/modelnet40_c/gsd_guidance_composition_v1/replicate/attempt-0001/analysis_ingested/validation.md).
Preparation and pending-run statements below are historical and superseded
by this ingestion. Do not repeat the completed run.

**[Code/Run handoff] 2026-10-05 Phase 5 P_PC preparation:** The existing
`replicate` plan and selection-manifest schema validate. Frozen selection
fingerprint is `56a256da5b4c5d789f83ce8ea4230b8746ec4f9db242ad22597c436decceaa2d`.
A pure preview confirms four arms × four corruptions × 256 indices × three
seeds = 12,288 classifications. Colab branch/environment, preview, execution,
provenance audit and download cells are in the
[Phase 5 handoff](gsd_phase5_colab_handoff_20261005.md). GPU execution remains
for the user to start in Colab after reviewing its preview.

**[Run/Inference] 2026-10-05 pilot decision review:** The earlier permanent
projection-stop recommendation is superseded. P_PC has small positive means
against P_SUM/P_NORM; the registered pilot gate does not require intervals to
exclude zero. The complete matched control block at
`control_completion/attempt-0001` passes all three pilot accuracy gates:
P_PC is +2.3438pp versus C_SCD, +1.1719pp versus P_SUM and +1.9531pp versus
P_NORM. Nominate P_PC for the registered four-corruption/three-seed Phase5
replication; this remains development evidence, not thesis-level confirmation.
See its [validated analysis](../result/modelnet40_c/gsd_guidance_composition_v1/control_completion/attempt-0001/analysis_ingested/validation.md)
and the [review/action plan](gsd_pilot_review_action_plan_20261005.md).

**[Run/Inference] 2026-10-05 Shear scale continuation accepted:** Four complete
64-example seed0 arms at `scale/attempt-0004` give weights0/1/100/1000:
73.4375/76.5625/73.4375/71.8750%. Increasing spectral magnitude does not
improve this subset; no optimum or replicated gain is established. All four
have zero nonterminal sample-steps with guidance/DDIM>2. Background1000's
reported nonfinite failure still excludes1000 from replication; its raw
attempt's first failure is archived. Old diagnose versus new Shear has different prepared-input
and native binary hashes, so controls cannot be silently reused as paired.
See [validation and next-phase assessment](../result/modelnet40_c/gsd_guidance_composition_v1/analysis_20261005_shear/validation.md).

**[Run/User report] Background/SCALE_1000 repeat:** The manifest at
`result/modelnet40_c/gsd_guidance_composition_v1/scale/attempt-0005/phase_manifest.json`
records a partial failed attempt: nonfinite gradient, zero completed examples,
and no arm bundle. There is no accuracy result; do not repeat. The traceback
does not locate the failing sample, step or block. See the latest findings entry.

**[Run/Inference] Routing pilot accepted:** All16 arms at
`routing/attempt-0001` validate. Local SCD + style spectral (`R_SG`) is
65.2344% versus its local-SCD/style-off anchor (`R_S0`) at64.0625% across
four small corruption subsets; per-corruption signs are mixed and Background
falls1.5625 pp. Reverse `R_GS` improves its style-off anchor mainly on
Background while reducing Gaussian/Impulse scores. Diagnose controls are
incompatible by prepared-input/runtime/native hashes, so no matched comparison
to standard C_SCD is available. Frequent hard-v1 style conflicts supported
the conditional projection pilot; that pilot is inconclusive for accuracy
and does not promote PCGrad. See
[routing validation](../result/modelnet40_c/gsd_guidance_composition_v1/routing/attempt-0001/validation.md).

**[Run/Inference] Style projection pilot accepted:** All12 arms at
`projection/attempt-0001` validate. P_PC is +0.78 pp versus P_SUM and
+1.17 pp versus P_NORM on four 64-example subsets, with mixed corruption
effects and per-corruption paired intervals touching/including zero. This
does not establish reliable benefit; the missing matched C_SCD contrast
prevents evaluating the full replication gate. Projection inputs are matched within their
phase; actual encoded-input hashes differ from routing despite common draw
keys, so no cross-phase pooling is accepted. See
[projection validation](../result/modelnet40_c/gsd_guidance_composition_v1/projection/attempt-0001/validation.md).

**[User report/Code/Decision] 2026-10-05 scale continuation:** The user
reports Background/SCALE_1000 failed with a nonfinite SCD gradient; the
runner entered its `recording and continuing` handler. Under the predeclared
nonfinite gate, SCALE_1000 is unstable and excluded from replication.
Continue the already planned Shear four-arm cell; do not rerun Background
100/1000. The new attempt ID, runtime identity, completion counts and final
manifest status await the complete attempt ZIP. See the latest findings entry.

**[Run/Inference] 2026-10-04 GSD scale pilot partial:** The first Colab
attempt completed Gaussian and Impulse for weights 0/1/100/1000 and Background
for 0/1, then failed with a nonfinite SCD gradient in Background/SCALE_100.
Background/SCALE_1000 and Shear were not run; do not treat this as a complete
pilot or use it to select a promoted scale. Existing per-arm ZIPs and the
failed phase manifest are under
[`scale/attempt-0001`](../result/modelnet40_c/gsd_guidance_composition_v1/scale/attempt-0001/phase_manifest.json).
The partial SCALE_100 bundle shows 32/64 Background examples completed all
35 denoising steps; failure occurred in the second batch, whose current-step
diagnostics were not persisted. See the latest entry in
[`findings_log.md`](findings_log.md).

**[User report/Code/Planning] 2026-10-04 block-routing handoff:**
The user requests an honest assessment and implementation/Colab plan for
local-SCD/style-spectral routing, its reverse, and style-only projection.
Read the [design](gsd_block_routing_design_20261004.md),
[implementation plan](gsd_block_routing_implementation_plan_20261004.md) and
[Colab scenarios](colab_gsd_block_routing_20261004.md).
Style conditioning already receives SCD gradients; global diffusion is a
separate, currently inactive mechanism. Existing updated-final-style decoding
was null on average (-.0315 pp), which is not a style-off/global-prior test.
The plan preserves hard v1, original decode, matched inputs and frozen models;
global diffusion is conditional. The runner and analyzers are implemented;
the scale pilot has run partially, while routing and projection GPU phases
remain pending. Scale continuation filters and per-arm error capture are
documented in the Colab handoff.
The user also registered the hypothesis that the small spectral gradient
limits accuracy gains. A v1 coefficient pilot at 0/1/100/1000 is being
completed on common four-corruption draws, separately from routing. See
`open_questions.md` and the linked Colab scenario.

**[Paper/Run/Inference] 2026-10-04 SCD/GSD composition research:**
The [composition review](gsd_scd_gradient_composition_review_20261004.md)
separates magnitude dominance, conflict and prediction complementarity.
New offline arithmetic on existing smooth probes gives median local sum
rotation only .054-.568 degrees from SCD and no local negative cosines;
style conflicts are present. These are seed-0 Gaussian/Impulse reference
states, not hard-v1 or new guided-run results. The proposed next step is
missing v1 diagnostics, followed conditionally by per-example style projection
with a magnitude control. No adaptation algorithm or GPU run was added.

**[Run/Inference] 2026-10-04 Background step sensitivity ingested:**
All 30 Background-only runs (2 arms x 5/10/15/20/25 steps x seeds 0/1/2)
validate; one separate pre-inference hash failure is preserved and excluded.
Measured counts are 78 batches x requested steps. Scores remain about
23.8–25.0%; the best observed mean is step 25 (smooth-only 24.9595%,
unguided 25.0000%), only +1.08/+1.38 pp against same-arm/seed 35-step
references. Results are non-monotonic and do not resolve the low accuracy.
See the [validated analysis](../result/modelnet40_c/gsd_latent_spectral_smooth_v2/background_step_sensitivity_20261004/analysis_20261004_step_sensitivity/validation.md)
and [research record](gsd_background_step_sensitivity_20261004.md).

**[Run/Inference] 2026-10-04 unguided and smooth-only ablations accepted:**
All six full15/seeds0-2 ZIPs and both supplied summaries validate.
Unguided is **61.2021 +/- 0.1274%**; smooth-only beta .5/alpha8.140161 is
**61.3596 +/- 0.0721%**. The observed smooth-only increment is +0.1576 pp,
positive in all three seeds and 12/15 corruption means. Background stays
near24% in both, with actual35-step execution verified. Archived SCD-only
is63.8799%; same-smooth+SCD is63.8520%. Native binary identities differ
between the two new arms, and the historical controls also differ in source
and package inventory; no common-draw causal claim is established.
Read the [accepted results, provenance and next decision](gsd_guidance_ablation_results_20261004.md).
Reuse these completed conditions. The user-directed Background step scan is a
separate development sensitivity test; inspect its [predeclared plan](gsd_background_step_sensitivity_20261004.md).

**[Run/Code] 2026-10-04 v1 Background completion ingested:** Full seed0
spectral-only M100 Background is **572/2468 = 23.1767%**. Reusing the archived
14 rows yields a **61.1967%** descriptive 14+1 composite (22655/37020), not one
homogeneous all15 run. Source/binary differences and the launcher's graph-file
compatibility guard are documented in the
[validation report](../result/modelnet40_c/gsd_latent_spectral_v1/analysis_20261004_background/validation.md).
Do not rerun Background. No Colab composite JSON was supplied; the local
derived summary is explicitly separate. The subsequent unguided/smooth-only
ingestion above supersedes the earlier pending-output status.

**[User decision/Code] 2026-10-03 missing ablations prepared:**
[Colab handoff](gsd_guidance_ablation_handoff_20261003.md) provides unguided
diffusion and fixed beta=.5 smooth spectral-only (SCD=0), all15/fullfiles,
seeds0/1/2: six new runs total. Existing controls are reused. Scripts and
upload notebook are locally ready; no GPU results or push yet.

**[Run/User preference] 2026-10-03 reuse completed results:** The
[GSD/SCD coverage audit](gsd_existing_runs_audit_20261003.md) checks all 144
local result ZIP configs/CSVs. SCD-only/all15 and spectral-only/combined
results already exist at their recorded scopes. The 12-new-run proposal is
withdrawn; only unguided diffusion is a wholly missing main control. Inspect
existing coverage before every launch and honor the user's no-repeat preference.

**[Run/Code/Inference] 2026-10-01 smoothing diagnosis:** Read the
[historical versus smooth-gradient analysis](gsd_smoothing_diagnosis_20261001.md)
for full Gaussian/Impulse recomputation, weighted gradient scales, graph/profile
scope, conditioning conflicts and limits of attributing historical gains.

**[Run/Verification] 2026-10-01 all-15 test matrix:** See the consolidated
[ModelNet40-C 15-corruption results matrix](modelnet40_c_all15_results_matrix_20261001.md),
covering 40 complete local archives across source-only severity, reconstruction,
3DD-TTA controls and the full GSD screen. Incomplete/pilot runs and external
paper/reference scores are labeled separately.

**[Run/Inference] 2026-10-01 full-test screen ingested:** All nine ZIPs and the
derived summary for reference `20260928-113047_gsd-cal-diagnose-reference-seed0-n64`
pass strict archive and protocol checks. Across seeds 0/1/2, SCD-only is
63.8799% +/- 0.1326 pp; beta .5/rho .001 is 63.8520% +/- 0.0353 pp
(-0.0279 pp against matched SCD-only, mixed seed directions); beta2/rho .01
is 63.8214% +/- 0.1184 pp (-0.0585 pp, all three seeds lower). Neither spectral
candidate improves the full-set mean. This is a full-test-set development
screen with descriptive candidate selection, not independent confirmation.
Do not repeat candidate tuning on the same examples or promote a spectral
candidate from this result. See the latest entry in [`findings_log.md`](findings_log.md).

**[Run/Inference] 2026-09-28 rebuilt interaction ingested:** All six ZIPs under
the same calibration reference pass the recorded artifact/protocol checks; the
supplied summary matches raw recomputation. Read [the accepted results and
historical development proposal](gsd_interaction_results_20260928.md). New
SCD-only macro is 74.609375%; beta .5/rho .001 is 75.390625%, beta2/rho .01 is
75.781250%, while beta2/rho .001 is 73.828125%. This supersedes the earlier
screen and prevents treating the old beta2/rho .001 lead as stable. The new
block is internally matched; old/new package and extension identities differ.
Calibration alpha drift is small (.01298%/.00513% for beta .5/2), with cause
unisolated. The later full-test screen above supersedes its proposed 512-example
follow-up. No independent confirmation is available.

**[Code/Run/Inference] 2026-09-28 review: finish development before freezing.**
The fixed-state diagnostic and five-arm seed-0 development screen have now
run. Beta2/rho .001 ranks first (+1.1719 pp over SCD-only) on 128 Gaussian and
128 Impulse examples, but this is exploratory and not held-out confirmation.
The [implementation/plan audit](gsd_calibration_audit_20260928.md) corrects
the preceding immediate-freeze recommendation: beta .5 is only one correct
prediction behind beta2. Restore the planned small interaction check and
larger/repeated-seed development comparison, keeping both candidates.
Prepare object-disjoint confirmation separately; the current launcher requires
overlap with the calibration pool and cannot execute that confirmation yet.
Analyzer validation gaps are recorded in the audit; independent checks found
no corresponding mismatch in the current seven archives. The stricter analyzer
and the one-arm beta .5/rho .01 handoff are prepared; the latter has not run.
The original calibration config is missing from Colab. A regenerated reference
failed the coefficient-equivalence check against an old cell (user report);
the mismatch magnitude/cause remain unmeasured. At the user's request,
`c1c7467` adds `--rebuild-prerequisites`: one new reference, four regenerated
comparison cells, then beta .5/rho .01 and the five-cell summary. New results
must form their own matched block. No rebuilt result ZIP has been ingested yet.
Read the [current restart review](gsd_interaction_review_20260928.md) and
[copyable next-agent handoff](gsd_interaction_handoff_20260928.md) before
continuing. Do not restart an already running Colab invocation.
See
[`findings_log.md`](findings_log.md), [`open_questions.md`](open_questions.md),
and the exact run summary at
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/beta_screen_summary.json`.
The complete raw diagnostic ZIP is still needed for full provenance.
For compact analysis of the large report, use
[`scripts/analyze_gsd_calibration.py`](../scripts/analyze_gsd_calibration.py);
it ranks beta by observed development accuracy only after all five screen
bundles at the same rho are supplied.

**[Code/Inference] 2026-09-27 calibration review:** The
[revised proposal](gsd_calibration_review_20260927.md) uses mean-normalized
eigenvalue scale for a small fixed beta grid, measures SCD update sizes rather
than judging raw gradient norms, and calibrates fixed relative spectral
contributions on common reference states. It corrects the earlier blanket
restriction on unlabeled target-input statistics. The prior q95/v1-target
proposal is superseded; the diagnostic runner is now implemented, but no
new model experiment has been run.

**[Run] 2026-09-27 smooth-v2 smoke:** The fixed Colab launcher now completes
the Gaussian smooth-profile one-batch smoke at commit `d75a32d`; its validated
32-example ZIP and diagnostics are recorded in
[`findings_log.md`](findings_log.md) and beside the raw artifact. This is
execution/gradient evidence only, not an accuracy comparison. Beta/weight
calibration and the hard/smooth pilot remain open.

**[Code/Run] 2026-09-26 implementation correction:** The three blockers in the
[implementation review](gsd_smooth_review_20260926.md) have been repaired:
rank-sized basis allocation, raw-unit PSD tolerance, and the v1/hard-v2/smooth-v2
launcher matrix. Persistent algebra, protocol and launcher tests were added;
all 112 CPU tests pass, including a regression guard for the Colab Python 3.8
annotation failure. Launcher floats now
round-trip exactly, empty-filter storage is correct, and large finite beta
avoids float32 overflow at zero modes. This is CPU evidence only. Beta/alpha calibration and
Colab smoke/pilot evidence remain open; no accuracy claim is supported.

**[Paper/Inference] 2026-09-26 mathematical design:** Read the
[GSDTTA reread and guidance decision](gsd_guidance_math_20260926.md).
The paper learns low-frequency shifts, not a two-spectrum matching loss.
The next scalar guidance uses a fixed latent reference graph and common-basis
smooth spectral fidelity. The opt-in `gsd_latent_spectral_smooth_v2` code and
pilot runner are now on branch `gsd-smooth-spectrum`, based on
`gsd-development@9650770`; no model/Colab accuracy evidence is available.
The existing v1 code/results remain the comparator.
The next GSD test is registered as
[`gsd_smooth_spectrum_profile_pilot`](gsd_guidance_math_20260926.md#9-difference-from-the-current-gsd-code-and-next-test-case):
preserve v1, then compare hard and smooth profiles in the same new host with
the guidance scale calibrated. Beta and calibration values remain explicit
inputs; they must be fixed before evaluation.

**[Code/Run] 2026-09-23 branch-comparison update:** Read the
[current versus legacy GSD diagnosis](gsd_branch_comparison_20260923.md).
The M100/240/400 Gaussian/Impulse pilots are archived and have null/negative
mean increments; weight1 local spectral gradients are approximately
.04--.10% of SCD norms. Legacy eval defaults differ in trajectory, graph,
multiband objective and batch scaling, so reported old gains are not yet
isolated spectral effects. Current GSD lambda remains **.95** after `509b901`;
historical .96-lock and GPU-pending statements below are superseded for this
method. No all-15 GSD result or confirmed causal explanation is available.

**[Code] 2026-09-23 GSD development update:** The user authorized GSD-only
development on `gsd-development`, derived from current `baseline-repro-clean`
at `79cc027`. Read [the short GSD design](gsd_design.md),
[audit and plan](gsd_integration_20260922.md),
[verification record](gsd_verification_20260923.md) and
[Colab handoff](colab_gsd.md). The opt-in method is
`gsd_latent_spectral_v1`, named GSD-inspired latent spectral guidance.
Raw/eval LION, EMA off, frozen Point-MAE and original-style decoding remain
the operational controls. Earlier statements parking GSD are superseded for
this scope; PxP and combined-method work remain parked. **[Open]** GPU
validation and accuracy evidence remain pending; local tests are CPU-only.

This directory is the canonical, repository-local memory for the thesis. A new research session must start here instead of reconstructing the project from chat history.

## Current thesis in one paragraph

The project studies training-free test-time input adaptation for corrupted 3D point clouds. The base system is 3DD-TTA, which uses a pretrained LION latent diffusion model and Selective Chamfer Distance (SCD) guidance to reconstruct a classifier-friendly point cloud while keeping the source classifier frozen. This fork investigates whether graph-spectral structure constraints inspired by GSDTTA, dynamic spectral bases, global/local diffusion variants, and PixelAsParam-inspired conflicting-gradient projection can improve ModelNet40-C robustness. The immediate scientific priority is not another variant: it is first closing or explaining the gap between the published/repository baseline and locally observed Colab results under a controlled, reproducible protocol.

## Required reading order

1. [Thesis scope](thesis_scope.md)
2. [Reproduction gap](reproduction_gap.md)
3. [Experiment protocol](experiment_protocol.md)
4. [Repository map](repository_map.md)
5. [Method synthesis](method_synthesis.md)
6. Paper notes: [3DD-TTA](papers/3dd_tta.md), [GSDTTA](papers/gsdtta.md), [PixelAsParam](papers/pixelasparam.md)
7. [Development history](development_history.md)
8. [Findings log](findings_log.md) and [open questions](open_questions.md)
9. [Source index](source_index.md)

Before clean-restart implementation also read the [follow-up code audit](code_audit_20260912.md) and [small implementation batches](clean_restart_batches.md). These refine earlier informal next-test ordering.

**[Run/Inference] Reproduction context:** The source-only severity 1--5 probe is complete and shows a 22.1907 pp severity-1-to-5 drop, but no tested severity matches the paper's 57.6% source row. Internal artifact manifests and the canonical Zenodo archive now agree: the downloaded archive identity matches Zenodo, all 15 archive members match the audited manifest, and all 15 current Colab files match byte size and SHA-256. The remaining source-only provenance caveat is the author/canonical Point-MAE checkpoint identity. The preprocessing identity control is stable across seeds 0/1/2 at 55.0135% +/- 0.0602 pp sample SD (+1.3236 pp versus deterministic source-only). Pure VAE encode/decode is also stable across seeds 0/1/2 at 54.8469% +/- 0.0790 pp sample SD (+1.1570 pp versus source-only), but remains 0.1297--0.2296 pp below the matched preprocessing identity result at every seed. The SCD normalization all-15 control is complete at 61.2678% +/- 0.0979 pp and is 2.4806 pp below the matched original-style unnormalized control; preserve the original baseline and keep the separate lambda=.96 check open. The common-draw control is deferred because it is not expected to change accuracy and would only strengthen a causal diffusion/guidance claim; that claim remains explicitly open. EMA, GSD/PxP and other datasets remain parked.

**[Inference/Open] Current GSD next action:** The requested step scan is
complete. Do not promote 25 steps from this same-test-set sensitivity result;
the remaining Background gap is much larger than the observed step effect.
See the validated analysis and its source/native-build comparison limits above.

**[Run/Inference] 2026-09-22 update:** The three-seed Gaussian/Impulse
lambda=.96 pilot is complete and null: +0.0068 pp mean versus the matched
lambda=.95 original-style pilot, with mixed seed directions. Do not promote it
to all-15; preserve the original baseline and keep any scale-matched Eq. 11
test separate.

**[Run/Inference] 2026-09-23 update:** The user-requested all-15 lambda=.96
confirmation is complete and validated at
`result/modelnet40_c/scd_lambda96_control/`. Original-style macro mean is
63.9339% +/- 0.1878 pp versus 63.7484% +/- 0.1399 pp for the matched
lambda=.95 original-style rows; all three paired seed deltas are positive and
the mean delta is +0.1855 pp. This supersedes the pilot-only stopping note as
a paper-setting check. Treat `.96` as the paper-conformant reference for new
baseline/GSD runs; retain `.95` as the historical comparator. The existing
GSD `.95` pilot is not relabeled and a `.96` GSD pilot would require a fresh
matched weight-zero control.

After the accepted Batch 1 smoke, follow [Batch 2 source-only instructions](colab_source_only.md).

After the source-only protocol audit, use the [clean Point-MAE control](colab_clean_control.md) before interpreting the remaining corrupted-source gap.

Historical/parked task: [ShapeNet Audit Instructions](colab_shapenet_audit.md).

## Evidence labels

Use these labels in all future updates:

- **[Paper]** Directly reported in a cited paper.
- **[Code]** Verified in the named repository revision/file.
- **[Run]** Supported by an archived artifact under `result/`.
- **[User report]** Reported conversationally but not yet backed by an archived artifact.
- **[Inference]** A reasoned interpretation that still needs a controlled test.
- **[Open]** Unknown, ambiguous, or awaiting evidence.

Never silently promote an inference or user report into a run-backed finding. If sources disagree, retain both values and describe the disagreement.

## Headline state as of 2026-09-12

- **[Paper]** The WACV 2025 3DD-TTA paper reports **65.7%** ModelNet40-C mean accuracy for its Point-MAE setting.
- **[Code]** The repository README reports **66.1%**; several per-corruption cells differ from the published table. Both references must remain visible.
- **[User report]** Local original-code runs are approximately **63%**, while current GSD variants reach approximately **63.5%**. No complete run bundle is currently archived, so these numbers are provisional.
- **[Run]** Batch 1 Gaussian smoke is archived at `result/modelnet40_c/3dd_original/20260912-110541_baseline-smoke_seed0/`: 47/64 on a two-batch prefix, with validated files/config/counts. It is not a full baseline or accuracy comparison.
- **[Run]** Full source-only identity evaluation is archived at `result/modelnet40_c/source_only/20260912-111822_source-only_seed0/`: 53.69% macro over all 15 corruptions, 3.91 points below README's 57.6%. The reproduction gap therefore precedes LION/TTA under this recorded protocol.
- **[Run]** The locked pure VAE control is archived at `result/modelnet40_c/pure_vae_encode_decode/20260919-144513_pure-vae-s5-all15-seed0.zip`: 54.7947% (20,285/37,020), +1.1048 points over source-only but 0.2296 points below preprocessing identity. This places the positive one-seed delta primarily in preprocessing rather than VAE reconstruction; see the findings log.
- **[Run]** Pure VAE seed-stability is archived at `result/modelnet40_c/pure_vae_seed_stability/`: seed 0/1/2 are 54.7947%, 54.9379%, and 54.8082%, respectively; mean 54.8469% with 0.0790 pp sample SD and +1.1570 pp mean over source-only. The early/late timestamp archives are the seed-1/seed-2 runs despite both filenames saying seed1; configs and commands record the true seeds.
- **[Run]** Preprocessing identity seed-stability is archived at `result/modelnet40_c/preprocessing_identity_seed_stability/`: seeds 0/1/2 are 55.0243%, 55.0675%, and 54.9487%, respectively; mean 55.0135% with 0.0602 pp sample SD and +1.3236 pp mean over source-only. The early/late timestamp archives are the seed-1/seed-2 runs despite both filenames saying seed1; configs and commands record the true seeds.
- **[Run]** The paired clean input control at `result/modelnet40_c/source_only/20260912-115021_clean-control_seed0/` obtains **90.64%** (2237/2468) using the same frozen Point-MAE checkpoint, labels and FPS(1024) path. This rules down an obvious clean classifier/data failure, but author-published clean checkpoint parity remains unavailable.
- **[Code]** Active branch is `baseline-repro-clean`, created from main `107305f` in the same repository folder. Batch 0 docs commit is `b31fd23`. Batch 1 adds a smoke runner/artifact module and optional observers; observer-stripped ASTs of the three changed baseline modules match main. LION/dependency files remain unchanged. Legacy GSD/PxP code remains on `pxp-gradient-projection` at `53ba252`; historical method notes refer to that audited revision.
- **[Inference]** Reproducibility risks include unseeded stochastic interpolation/noise, environment drift, scheduler details, checkpoint/data identity, batch-size sensitivity, and incomplete result logging.
- **[Code]** Original LION trainer inference disables dropout; the inherited demo wrapper leaves LION in training mode. **[Run]** A same-commit all-15 seed-1/2 screen favors eval mode by **+.7577 +/- .1203 pp** and 13/15 corruption means. It is seed-controlled rather than common-draw paired, so eval is a provisional operational baseline rather than an isolated causal dropout claim; see [the full screen](dropout_eval_mode_20260913.md).
- **[Code]** Mean spectral loss plus summed SCD changes relative guidance with batch size. **[User report]** Mean settings previously outperformed sum; sum/smaller-step tuning is deferred until baseline and spectral-off parity.
- The user selected same-folder development and requested skill/knowledge preservation. No new stash was needed; existing dev stash is untouched. Research memory/skill/result protocol were committed in `b31fd23`; source PDFs remain local/untracked. Batch 1 local checks passed but Colab smoke acceptance is pending. No accuracy improvement or dropout effect is established.
- **[Code]** The fork's spectral method is not a reproduction of full GSDTTA: it regularizes a LION local latent and keeps the classifier frozen instead of learning a physical-coordinate spectral shift and alternating input/model adaptation.
- **[Code]** The fork's PxP variants are PixelAsParam-inspired gradient-conflict methods between spectral and Chamfer guidance; they do not implement PixelAsParam's denoising/diversity/classification decomposition.

## Update rule

After any material experiment, diagnosis, code change, or paper review:

1. archive the immutable output under `result/` using [the experiment protocol](experiment_protocol.md);
2. append the outcome—positive, negative, or inconclusive—to [findings_log.md](findings_log.md);
3. update affected method/reproduction notes and [open_questions.md](open_questions.md);
4. include date, Git commit, run path, evidence label, and what would falsify the conclusion;
5. do not erase superseded findings—mark them superseded and link the newer evidence.

## Terminology

- `z` / global latent: LION global shape/style representation.
- `h` / local latent: per-point LION latent, represented in this repo as `B × 2048 × 4` for spectral work.
- `U`: graph Laplacian eigenvector matrix (a basis), not a single vector. `U_current` is recomputed in dynamic variants.
- SCD: Selective Chamfer Distance.
- TTA: test-time adaptation.
- PxP-inspired projection: this fork's use of projection for conflicting loss gradients; not an exact implementation of PixelAsParam.

## First action for the next session

Read the [current session handoff](session_handoff_20260915.md). It supersedes historical smoke/ShapeNet-next-action statements above and records the selected eval/raw baseline, EMA decision, current blockers, and immediate Colab experiment. Numerical experiments remain Colab-only.


## 2026-10-07 - Accuracy-first follow-up

[User decision/Code/Run/Inference] The prospective goal is +1 to +2 absolute
pp in all15 macro accuracy. Read the [existing-branch audit and next action](gsd_accuracy_branch_audit_20261007.md).
The separate M800 CSV is64.5327%, but no matched gain or executed-source
identity is established. Further style/projection expansion is parked.
One proposed performance candidate changes current SCD normal5 to10 steps,
retaining Background35 and all other controls; it remains unimplemented.
The earlier Background step scan was SCD-off and does not cover this question.
Historical research branches and raw results are unchanged.


## 2026-10-08 - Legacy smooth command identified and ported

[User report/Code] The high CSV used eval_gsd_tta_v2 on smooth-integration
with B70/M800/beta2/spectral1.17/SCD1 and10/30 steps. The user requested this
structure on gsd-smooth-spectrum. Exact legacy core sources are restored as
an opt-in entry; auditable artifacts and a Colab source overlay are ready.
[Restoration report and runnable cells](gsd_legacy_smooth_restore_20261008.md).
51 CPU tests pass; real CUDA integration and reproduction accuracy remain
open. This supersedes the October7 step-only next-action proposal; no broad
parameter search or GPU run was performed, and existing results stay intact.


## 2026-10-10 - Legacy isolate correction control ready

[Code/CPU/Open] The mathematical audit demonstrates a legacy self-loop
isolation-mask defect; the GFT layout and weighted gradient are consistent.
Read [the audit](gsd_spectral_math_audit_20261008.md) and the
[new Colab cells](gsd_isolate_control_colab_20261010.md).
The immediate user-operated experiment is legacy versus offdiag isolate
detection, otherwise fixed B70/M800/beta2/spectral1.17/SCD1/steps10-30, seed0.
The original graph/trajectory are preserved; no local GPU run or improvement
evidence exists. This adds the controlled correction to the Oct8 reproduction
plan. Existing Phase6, M1800 and Background100/1000 failure records stand.


## 2026-10-10 - Git/conda handoff published

[Code] User-authorized commit12525b8 is on origin/gsd-smooth-spectrum.
Use [the Git/conda cells](gsd_isolate_git_colab_20261010.md) after the
existing preparation notebook first six code cells; source ZIP upload is
no longer needed. CPU checks pass; GPU accuracy remains pending.


**[Run/Open] 2026-10-10 isolate smoke:** Four two-batch seed0 arms completed and their ZIPs/predictions validate. Background prefix is +2 correct for offdiag; Gaussian is -3. This is not accuracy evidence for full corruptions. Next: inspect legacy all15 before running offdiag all15. [Smoke validation](../result/modelnet40_c/legacy_isolate_control/attempt-0001_smoke_seed0/validation.md).


### 2026-10-11 trajectory smoke update

- [Trajectory implementation, recovered smoke evidence, and Colab pilot failure handling](gsd_trajectory_implementation_20261011.md)
- [Selection, averaging, and conditional entropy-weighted follow-up](gsd_trajectory_selection_20261011.md)
- [Open questions and resilience limitations](open_questions.md)
- [Chronological evidence log](findings_log.md)


### 2026-10-11 - Seed0 trajectory pilot evidence

- [Recovered all15 seed0 pilot results, paired corruption analysis, cost and next-step limits](gsd_trajectory_implementation_20261011.md)
- [Selection and entropy-weighted probability-mean question](gsd_trajectory_selection_20261011.md)
- Local preserved handoff: `../result/modelnet40_c/legacy_trajectory/pilot_recovered_20261011T152044Z_handoff_20261011T153106Z.zip`.


### 2026-10-11 - Full-data trajectory screen prepared

- [Runnable Colab cells, full-data scope, runtime estimate and recovery path](gsd_trajectory_implementation_20261011.md)
- Approved seed0 all15 launch: 37,020 examples, same a351e66 Legacy protocol; no local GPU run and no result claimed yet.


- [2026-10-11 Colab preflight rerun behavior and current pending all15 launch](gsd_trajectory_implementation_20261011.md)

### 2026-10-11 - Full-data inference active by user report

[User report/Open] User explicitly confirms `Preflight passed` and full all15
seed0 inference is running. This supersedes launch-pending notes. Preserve the
session, wait for inference to end, then use the existing packaging/Drive-backup
and download cells. No full-data result or completion is verified yet.
[Current continuation and artifact-review requirements](gsd_trajectory_session_handoff_20261011.md).

### 2026-10-11 - Full-data trajectory screen ingested

[Run/CPU/Inference/Open] Complete all15 seed0 full-data evaluation independently
validated (37,020 examples, provenance/source hashes and frozen model state).
Equal probability mean is65.1567% versus same-trace terminal64.5921%
(+0.5646pp); minimum entropy65.0513% (+0.4592pp). Background falls2.6742pp
under the mean, with mixed per-corruption results. One seed; no1–2pp,
repeatability or speed claim. Full report, raw SHA and derived CPU outputs are
in the [trajectory implementation record](gsd_trajectory_implementation_20261011.md).


### 2026-10-11 - User selects common10-step macro14 development

[User decision/Run/Open] Accuracy development now prioritizes the14 corruptions
with a shared10-step horizon and a common prediction rule. Background's
corruption-name-dependent30-step protocol remains a preserved separate legacy
result; recovering its loss is not the next objective. Existing macro14 equal
mean65.7560% vs terminal64.9601% (+0.7959pp), seed0 only. This does not revise
the all15 result or establish unknown-corruption deployment. Read the
[scope correction](gsd_trajectory_selection_20261011.md).

### 2026-10-11 - Sampling-consistency implementation ready for Colab smoke

[User decision/Code/CPU/Open] New development step: two external FPS views per clean trajectory candidate, frozen classifier/BN/token algorithm, common10-step macro14; terminal8 voting is a control. The [plan and test protocol](gsd_sampling_consistency_20261011.md) names **Test-Time Adaptation in Point Clouds: Leveraging Sampling Variation with Weight Averaging**, **MEMO: Test Time Robustness via Adaptation and Augmentation**, and **AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty**, with precise attribution and no novelty claim.66 targeted CPU tests and source-snapshot preview pass. Next: new Gaussian140 smoke in the appended notebook section, complete ZIP review, then separate macro14x280 seed0 pilot. No CUDA result yet. [Delivery ZIP/SHA and continuation](gsd_trajectory_implementation_20261011.md).


### 2026-10-12 - Current sampling delivery: v2

[Code/CPU/Open] Use the v2 source ZIP and updated notebook section.67 targeted CPU tests and extracted-source checks pass, including strict checkpoint/data identity checks. v1 is superseded and retained. [Current ZIP/SHA and launch steps](gsd_trajectory_implementation_20261011.md#2026-10-12---sampling-source-delivery-v2-current); [plan, tests and full reference titles](gsd_sampling_consistency_20261011.md). Gaussian140 smoke on Colab remains the next experiment; no GPU result yet.
