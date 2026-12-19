# ScanObjectNN geliştirmesinde tür başına başarı ve temiz zarar

## Kısa karar

[19 Aralık ek analizi](scan_retention_20261219.md) temiz kayıpları, 15 türde kaynak doğrularının korunmasını ve gözlem ile difüzyon tahmininden PCA'nın ayrımını içerir.

**Sıfır başlangıç D'ye göre belirgin bir ilerleme sağlıyor. Kaynağın doğru bildiği nesneleri hâlâ bozuyor.** [Aynı 60 eğitim nesnesinin 15 türünde](#1825-utc--aynı-nesnelerde-on-beş-tür) CurveNet ortalaması D ile %67,30, sıfırla %76,89. Kaynak %70,67, yerel CF30 %77,00. Sıfır, kaynağı beş türde geçti, üçünde eşitledi ve yedisinde gerisinde kaldı. Dört gürültü türü net +73 doğru, diğer 11 tür −17. [Temiz 240 taramada](#özgün-taramalar) kaynak üç modelde de %100. Sıfır sonrasında sırasıyla 3, 3 ve 7 hata var.

[Ayrı 120 taramada Rotation](#1812-utc--rotationda-kaç-doğru-bozuldu) için CurveNet 108 doğrudan 18'ini kaybedip yalnız dört hatayı düzeltti. [Kaynakla yarı yarıya birleştirme](#1814-utc--kaynak-kontrolü-ve-örnekleme) kayıpların 12'sini kurtardı, gürültü kazancını azalttı. Tek bir sınıf veya koşula ayarlanmış seçim yok. Varsayılan korunuyor.

[Karşılaştırma grafiği](evidence/scan_development_20261219/corruptions.png) · [Bütün farklar ve eşli aralıklar](evidence/scan_development_20261219/matched_effects.csv) · [Temiz kararlar](evidence/scan_development_20261219/clean_stages.csv) · [Sonraki çalışma](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı).

[Inference] Geliştirme nesneleri ScanObjectNN OBJ_BG eğitim H5'inden. Dondurulmuş sınıflandırıcı bunları daha önce görmüş olabilir. Şiddet 5 bozulmaları eğitim satırlarından üretildi. [Önceden incelenmiş 581 nesnelik test](scan_publication_audit_20261219.md) bu turda tekrar puanlanmadı. Yeni sonuçlar makale için bağımsız genelleme kanıtı sayılmamalı. Tarihsel testte aynı üç modelin CurveNet satırı kaynak %53,07, D %51,03, yerel CF30 %57,97. Yeni sıfır başlangıcın o ölçekteki başarısı bilinmiyor.

## 19 Aralık 2026 · 17.27 UTC · Devam kararı

[User report/Plan] Kullanıcı tüm bozulmalarda doğruluk artışını ve bozulmamış taramalardaki kaybı sordu, önerilen sonraki deneylere devam etmemizi istedi. [Önceki üç deney](scan_development_20261219.md), [birleşim protokolü](scan_development_20261219.md#1520-utc--olası-etkileşim-kontrolü-yalnız-ilk-60-satır) ve [araştırma planı](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı). Çalışma dalı `research/scan-development-20261219@79229a7`, aynı adlı çalışma ağacı. Uzak tez tabanı `00e393e`. D, 5–30°, t50 ve geç PM sabit. Testte yeni yöntem denemek veya ayar seçmek yok. Ayrı eğitim H5 satırları, aynı ağırlıklar. 581 test nesnesi yalnız geçmiş arşivin tanısı için. P1 ve PointDA'nın dört yönü kapalı.

[Plan] Önce [pilot](evidence/scan_development_20261219/receipt.json), [tekrar](evidence/scan_development_20261219/repeat/receipt.json) ve [deformasyon](evidence/scan_development_20261219/deformation/receipt.json) arşivlerini SHA ve satır düzeyinde yeniden say. Her model ve tür için uyarlamasız kaynak, D, yarım ilk hareket, sıfır başlangıç, yerel CF30, varsa birleşim. Kaynağa göre değişim ile D'ye göre değişimi ayır. Ortalamayla gizlenen kaynak doğrularının kaybını say. Özgün taramalar ayrı. CurveNet birincil, DGCNN ve PointNeXt ikincil. 10.000 eşli nesne bootstrap aralığı, tohum 20261219, tanımlayıcı çoklu karşılaştırmalar. Tüm türlerde artış iddiası için hiçbir türde kayıp veya eşitlik olmamalı. Eş zamanlı güven iddiası yok.

[User report/Run/Plan] Kullanıcıya ait tek L4'te yeni görev kapsamı. Önceki etkin iş sınırı 17.25 UTC'de bitti. Yeni istek ile 17.27 UTC'den başlayarak ayrı devam fazı. Oturum `tta-scan-development-l4-20261219-r1`, `gpu-l4-s-ass1a1-2aw0ihv0m6zcw`, 0.8.1, VM `ad6eaa3e-73f6-4d8a-bc40-0d98ff8aac52`, ana çekirdek `b96694ab5bbe`, bu görev, aynı 10 hücre kurulumu, 493,73 CU, 2,73 CU/saat. Yeni makine açılmıyor. Tahmini toplam 30–65 dk, 1,37–2,96 CU. Etkin iş üst sınırı 18.42 UTC, ek 3,5 CU, 2,73 CU/saat. Önce birleşim 4–10 dk, sonra üç deformasyonda ilave iki tohum ve Cutout/Density farklı nokta alt kümesi kontrolü. Occlusion ve LiDAR için gerçek üretim yolunun uygunluğunu doğrula. İki eksik türü benzetimler veya test satırlarıyla tamamlama. Bir sonraki alt aşamanın veri, komut, süre ve kimlikleri ölçümden önce kaydedilecek.

[Code/Plan] İlk çalışma daha önce ayrılmış ama başlatılmamış `20261219T152000Z_scan_interaction`. Önceki aynı 60 nesne, 15 sınıf, özgün + 10 tür, şiddet 5, 660 girdi ve 22 blok. N8/K80, sıfır başlangıç ve ilk SCD hareketini yarılama, aynı t50 ve PM. Deterministik kol tohum 0, bir kez. Üç tohumlu kollar ilk arşivden. B1 geometri, 32/28 yazar okuması eşlik için sabit, başlangıçta GPU boş belleği ve Upsampling ısınması denetlenir. [Kaynak](evidence/scan_development_20261219/interaction.py) `d3d42e02996d0454e57ba26a9617d8443493d195`, önceki hazırlığın değişmeyen bilim paketi `32372dff8a3ea557ac74727d6399af1d60d79b8957f49b55dce5d9e8a1158b71`, aynı varlık ve doğrulama özetleri. Yalnız süre sınırı 18.00 UTC ve başlatıcının dosya adı yenilendi. Başlatıcı `6e3b8d77025f924a78246c6308355f12af229585017657f6d879f306faf58b50`, giriş `3ca2f69673025584ce49a9dbf31cfceadc0c93168a4915838d0aa0eb8f5e28d6`.

```bash
colab exec -s tta-scan-development-l4-20261219-r1 -f result/preparation/scan_development_20261219/interaction_followup/exec_pilot_l4.py --timeout 2400
```

[Plan] Çalışma günlüğü `result/preparation/scan_development_20261219/interaction_followup/run.log`. Drive kökü `MyDrive/thesis/result/scan_development_20261219/`, kimliğe özel bloklar, komut, ortam, kaynak ve her adımda geri okuma. Yedi zorunlu dosya, ham puanlar, kimlikler, üretim kodu, yapılandırma, makbuzlar ve çalışma kanıtlarının ZIP'i aynı kökün `archives/` altında. Yerel `result/scanobjectnn_c/scan_development_20261219/20261219T152000Z_scan_interaction.zip`. Herhangi bir süre, maliyet, Drive, GPU, kaynak, kimlik veya bütünlük sorunu durumunda dur. Kesilirse önce sunucu, süreç ve blokları denetle. Aynı sürüm ve kimlikle yalnız doğrulanan makbuzlardan devam et. Arşivi CLI üzerinden indir, SHA-256 ile karşılaştır, özetleri yeniden hesapla. GPU tahsisini kapatma yetkisi yok.

## 17.30 UTC · Bağlantı ve birleşik kol

[Run] İlk yerel istemci 65774, `interaction_followup/run.log` SHA-256 `579a7077455e294ccb3839c56380bb109461f897e7da2a5264dbf5f9f11243de`, başlatma öncesi bağlantı hatası. Sadece hatayla askıda kalan yerel istemci sonlandırıldı. Sunucu, boş çekirdekler ve Drive incelendi. Aynı VM üzerinde `inspect_joint_vm.py` (ilk adı `inspect.py`) sıfır süreç, 0 MiB kullanım, iki yeni dizin de yok, `JOINT_ABSENT_CONFIRMED`. Uzak iş başlamamıştı. 17.30.40'ta aynı komut, yerel 65987, uzak 88859, `result/preparation/scan_development_20261219/interaction_followup/run2.log`. Ortam, Drive, ağırlıklar, çalışma sürümü ve ilk bloklar doğrulandı.

## 17.32 UTC · Üç deformasyonda tohumlar

[Plan] `20261219T173200Z_scan_deformation_more`. [Mevcut 60 kimlik](evidence/scan_development_20261219/deformation/development.json), 0 tohumundaki dört girdi koşulu bayt düzeyinde aynı, yalnız 1 ve 2 eklenecek. Tohum 0 ve deterministik kollar geri okunacak. B1 geometri, B32/28 kaynak sınıflandırma, 16 yeni blok, 480 girdi. Aynı üç ağırlık ve XYZ, D, normal başlangıçla yarım hareket, PCA kapalı kontrol, CF30. Ana soru yarım hareket − D kazanımı CurveNet'te her iki tohumda da pozitif mi ve özgün doğruluk D'den düşük mü? İlave iki tohum ile üçünün ortalamasını ayrı raporla. Tekrarlı kaynak çıktısı ve gerçek etiketler eşleşmeden birleştirme. Tahmin 11–15 dk ve 0,50–0,69 CU. İş için 18.20 UTC üst sınırı ve ana fazın bütçesi. Önceki duruş, doğrulanmış devam ve arşiv kuralları aynı, yeni Drive kimliği, yerel `result/scanobjectnn_c/scan_development_20261219/20261219T173200Z_scan_deformation_more.zip`.

[Code/Plan] Kaynak `e8c25a6119bee9672850b82c2714efa2bb353da0`. Paket `6f0fc5bb1db8ea9a03cecdef6e519d173d735455553670afb4dbda6438325a47`, başlatıcı `28e0cb2f4275b5120d77140617c2d9ebe705c8f6308741738f933306bed5e04c`, komut dosyası `c73db674dfd218b11949cda6877dd06e9add2f7d83f5c505a6732832a6076106`. `colab exec -s tta-scan-development-l4-20261219-r1 -f result/preparation/scan_development_20261219/deformation_more/exec_pilot_l4.py --timeout 2400`. Yerel kayıt `result/preparation/scan_development_20261219/deformation_more/run.log`. Ayrı süreçte `SCAN_DEV_PANEL=deformation_more` ile yeniden say. Arşiv iki konumda doğrulanmadan sonraki faza geçme.

[Run] 17.33 UTC · 17 test geçti. Önceki üç panelin CSV'leri ve tahminleri yeniden hesaplandı. İki ek tohum için paket ve başlatıcı aktarımı tamamlandı. Henüz çalıştırılmadı. Birleşik deney ilk ısınmasında boş/toplam 23.248.109.568 / 23.659.151.360 bayt. B32 CurveNet 2.025 MiB / 0,834 sn, DGCNN 4.778 MiB / 0,587 sn, PointNeXt 1.823 MiB / 0,131 sn. Ölçümler B32 okuma ısınmasına özgü.

## 17.35 UTC · Birleşim sonucu ve ikinci iş

[Run] [Makbuz](evidence/scan_development_20261219/interaction/receipt.json) · [Özet](evidence/scan_development_20261219/interaction/summary.csv) · [Tür bazında](evidence/scan_development_20261219/interaction/per_corruption.csv). Son blok 17.34.35 UTC. 22 blok, 660 girdi, 7.920 skor vektörü, 212,79 sn, 4.780,40 MiB. Isınma ve yedekleme dahil yaklaşık 4 dk ve 0,18 CU. Çift yedek 8.510.208 bayt, 66 üye, SHA-256 `ba856cf49c711412cff3eb55368df86627d2582b245fa34fbc24123f60aed1aa`. İndirme sonrası denetimde yerel `inspect.py` adı standart kitaplığı gölgeledi. Yalnız yerel aracın adı `inspect_joint_vm.py` olarak değiştirildi. Doğrulama geçti. Önceki 60 kimlik ve ham noktalar, tüm ağırlıklar, koşullar ve kaynak sınıfları eşleşti. PCA 660 girdinin 40'ında kabul edildi.

| 10 tür | Sıfır (%) | Birleşik (%) | Birleşik − sıfır, puan ve %95 aralık | Etkileşim, puan ve %95 aralık |
|---|---:|---:|---:|---:|
| CurveNet | 84,83 | 82,33 | −2,50 [−5,33, +0,33] | −9,72 [−14,44, −5,06] |
| DGCNN | 83,50 | 82,17 | −1,33 [−3,33, +0,67] | −10,44 [−14,67, −6,61] |
| PointNeXt | 77,67 | 77,50 | −0,17 [−2,50, +2,33] | −15,56 [−20,39, −10,72] |

[Run/Decision] CurveNet'te etkileşim, sıfır çekime yarım hareket eklemenin etkisi eksi normal çekime yarım hareket eklemenin etkisi. Üç modelde de negatif. Dört gürültüde sıfırdan birleşime 2 düzeltme ve 25 kayıp, %90,00 → %80,42. Diğer altıda 13 düzeltme ve 5 kayıp, %81,39 → %83,61. Rotation 51 → 53, temiz CurveNet ve DGCNN 59 → 60. PointNeXt temizinde bir düzeltme ve bir kayıp, 59 doğru. Üç modelin de genel birleşik ortalaması sıfırdan düşük. İki müdahaleyi birlikte ana yöntem yapma. Ek kapsamı okurken bu 10 türdeki birincil karşılaştırmayı değiştirme.

[Run] İkinci iş 17.35.07 UTC'de başladı. Aynı VM, yerel 66555, uzak 90738. İlk iki Drive bloğu doğrulandı. [Önceki 32 test nesnesinin](evidence/scan_steps_20261219/zero/receipt.json) `7e1e0c4f` arşivini ayrıca SHA, CRC ve [yeniden sayım](evidence/scan_steps_20261219/probe.py) ile doğruladık. Bu arşiv yalnız CurveNet ve DGCNN içeriyor. PointNeXt yok. Yazar CurveNet'te sıfır çekim kaynağa karşı 5 türde artış, 4 eşit, 6 düşüş. D'ye karşı 7 artış, 3 eşit, 5 düşüş. DGCNN sıfır − kaynak 5/1/9 ve sıfır − D 10/0/5. [Türler](evidence/scan_steps_20261219/zero/per_corruption.csv). Bu panel gelişim sırasında zaten görüldü ve sonuçlar dış doğrulama olamaz.

## 17.37 UTC · Aynı 60 satırda 15 tür ve temiz eşleme

[Code/Plan] 60 pilot satırı için 10 tür ve özgün arşivleri koru. Önceki diğer 60 satırdaki deformasyonları bu satırların yerine kullanma. Aynı pilot satırlarına özgün 1.024 noktadan FFD ve iki RBF ekle. [Yazar kodu](../datasets_mate/create_corrupted_dataset.py#L803-L810) ile 2.048 noktadan Poisson yüzeyi, kapalı pencerede gerçek 1.080 × 720 derinlik, yazarın şiddet 5 kamera ve LiDAR kodu. Occlusion 1.024 ve LiDAR 768 nokta. BFTT3D nokta sayıları korundu, testin rastgele kamera veya yüzeyiyle birebir eşlik iddiası yok. İlk prova eksik re içe aktarması, ikincisi hesap sonrasındaki etkileşimli çizim bekleyişi nedeniyle durduruldu. Üçüncüde yalnız sonuç çizimi atlanıp ekran dışı kamera doğrulandı. Tohum 20261219 ve satır kimliği. Girdi özetlerini kilitle. Aynı ilk 60 nesnede ikinci bir 1.024 noktalık alt örneklem ile temiz, Cutout ve Density üret. Bu üç kontrolü 15 bozulmaya katma. Alt örneklem dışındaki çekimler sabit.

[Plan] `20261219T173600Z_scan_completion`. 8 koşul × 60 × 3, 1.440 girdi ve 48 blok. Aynı etiket ve örnek sırası, SHA doğrulamalı aynı kaynak ağırlıkları. D, yarım hareket ve CF30 için 0/1/2. Sıfır, PCA kapalı sıfır ve birleşim için yalnız 0. B1 ve B32/28. Önceki 10 türde birleşim olumsuz. Ek beş türde de kayıpsız raporla. Ana soru sabit tek kuralın bütün türlerde kaynağı artırıp artıramadığı ve temiz kayıp sayısı. Ayar taraması yok. Zaman tahmini 34–44 dk, ~1,55–2,0 CU. Aynı L4 ve 18.42 UTC sınırı, önceki kontroller, kesintide aynı kimlikli Drive makbuzları, arşiv ve iyileşme kuralları. Yerel `result/scanobjectnn_c/scan_development_20261219/20261219T173600Z_scan_completion.zip`, Drive'da aynı kökün yeni kimliği.

## 17.42 UTC · 15 tür için girdi ve yürütme denetimi

[Code/Run] [Üretici](../scripts/prepare_scan_completion.py) · [Önceden sabitlenen kimlikler ve içerik](evidence/scan_development_20261219/completion/development.json). H5 yalnız eğitim, pilotla aynı 60 satır ve aynı etiket baytları. Yüzey üretimi 2.048 noktada derinlik 9, tek iş parçacığı. Open3D 0.19.0 gerçek derinlik arabelleği, sonuç penceresi kapalı. Python 3.11, NumPy 1.26.4, SciPy 1.15.3, aynı PyGeM. Üç yerel üretim bayt düzeyinde aynı, sonuncusu çalıştırma denetimlerini güçlendiren nihai kodla. 4.400.568 bayt, SHA-256 `3ab0638eaa7d77c781f58c85f5405af3b4fbe0888560221d6e67cdafbf01bf9f`. Yüzeyler farklı platformlarda değişebilir. Çalıştırılan girdinin aslı sonuç ZIP'inde saklanacak.

[Run/Open] Poisson yüzeyi çıkarırken 1606 numaralı eğitim satırı için her üretimde `bad average roots: 2` uyarısı geldi. Üçünde de tüm sayılar sonlu, 1.024 farklı Occlusion noktası ve 768 arasında 382 farklı LiDAR noktası. Tüm satırlarda en az 173 ve 36 farklı nokta. LiDAR yazar kodunda yerine koyarak örnekleme var. Satırı değerlendirmeden silme. İki kamera türü için 1606 çıkarıldığında farkı ikincil duyarlılık olarak ayrıca yaz. Gerçek LiDAR sensörü veya bağımsız test iddiası yok.

[Run] Aynı 2.048 noktadan iki farklı alt kümenin nokta kesişimi temiz %49,82, Cutout %35,27 ve Density %31,71. Bu üçü sadece örnekleme kontrolü. Her birinin başlangıç gürültüsü ana pilotla aynı tohum ve H5 satırından. Ek beş türe ayrı çekim numaraları 33–47 ayrıldı. Pilot ilk 10 türde aynı çekimler ve arşivler korunuyor. 18 uyarlama testi ve 4 veri testi geçti. Yazar kodunun düzenli ifadesinden beş uyarı var. Sentetik 48 blokta birleşim, eşleşme ve tek seferlik sıfır sınıfı sayımı doğrulandı. Önceki üç çalışmanın ve birleşimin sayımları değişmedi. Dosyalar aktarıldı. İçerik toplamları hesaplamadan önce tekrar kontrol edilecek.

[Code/Plan] Kaynak `5adb05dd44dc5642d2ab36f8834067576231f993`. Paket `ac4baed589f4f2cbd6f89be212dc0c47d30d45a8c55af771ca828731032e14a4`, başlatıcı `6b48dbe03b278585feefd1130d93b4484ba1b1ace726bfbd9b849ca6cf8d0004`, komut dosyası `9f72dd16a14a82037a37de58714dff602db99c85e68ae90fb38ab89419bcc0cc`. `colab exec -s tta-scan-development-l4-20261219-r1 -f result/preparation/scan_development_20261219/completion/exec_pilot_l4.py --timeout 2400`. Yerel kayıt `result/preparation/scan_development_20261219/completion/run.log`. Ayrı süreçte `SCAN_DEV_PANEL=completion` ile yeniden say. Arşiv iki konumda doğrulanmadan sonraki faza geçme.

```bash
# Aynı PyGeM v2.0.5 kaynak dizini PYTHONPATH içinde olmalı.
d=result/preparation/scan_development_20261219
python scripts/prepare_scan_completion.py "$d/sources" "$d/completion/new.zip" | cmp - knowledge/evidence/scan_development_20261219/completion/development.json
```

[Plan] Tamamlayıcı GPU işi iki tohum denetiminin çift yedeğinden sonra çalışır. 15 türde birincil karşılaştırma sıfır başlangıç − kaynak. Ek olarak sıfır − D, yarım − D, birleşik − sıfır ve tüm kolların kendi kaynağına göre temiz farkı. Tür, nesne ve model bazında ayar seçilmeyecek.

## 17.46 UTC · Deformasyon tohumları ve 240 özgün tarama

[Run] [İki yeni tohumun makbuzu](evidence/scan_development_20261219/deformation_more/receipt.json) · [Özet](evidence/scan_development_20261219/deformation_more/summary.csv) · [Türler](evidence/scan_development_20261219/deformation_more/per_corruption.csv) · [Üç tohum birlikte](evidence/scan_development_20261219/deformation_effects.csv). Son blok 17.46.24. Kaynak `e8c25a6119bee9672850b82c2714efa2bb353da0`, 16/16 blok, 480 girdi, 20.160 skor vektörü, 654,01 sn, 2.537,29 MiB. Yaklaşık 11,4 dk ve 0,52 CU. Çift yedek SHA-256 `6433bd10f1c1312ed01da22fb255aaa950685c1aee8d9cd55234e2d7311ece43`, 4.483.990 bayt ve 54 üye. Üretim kodu çalışma anındaki kaynakla karşılaştırıldı. Ham tahminlerden yeniden sayım ve kimlik eşlemesi geçti. Tohum 0 aynı 60 satırdaki ilk deformasyon arşivinden, 1 ve 2 bu arşivden. Eğitim nesneleri ilk pilot ve tekrardan ayrı.

| Üç deformasyon (%) | Kaynak | D | Yarım | Sıfır | CF30 | Yarım − D, puan ve %95 aralık |
|---|---:|---:|---:|---:|---:|---:|
| CurveNet | 98,33 | 87,22 | 96,48 | 93,89 | 93,33 | +9,26 [+4,63, +14,63] |
| DGCNN | 98,33 | 83,52 | 91,85 | 93,89 | 92,41 | +8,33 [+4,44, +12,59] |
| PointNeXt | 96,11 | 70,19 | 86,67 | 90,56 | 87,04 | +16,48 [+10,93, +22,59] |

[Run/Inference] CurveNet'te yarım − D tohum 0/1/2 için +11,11 / +7,78 / +8,89 puan. Özgün panelde %93,89 → %100. İki yeni tohumda da artış ve özgün görüntüde kayıp yok ölçütü geçti. Üç bozulmada 540 kararda D'nin 66 kaynak kaybı 19'a düştü, 6 düzeltme 9'a çıktı. Yarım hareket CF30'a göre +3,15 [+0,56, +5,93] fakat kaynağa göre −1,85 [−5,19, +1,11]. Kaynağın hemen hiç yanılmadığı eğitim nesnelerinde başlıca etki zarar azaltma. Yarım hareket D'ye göre FFD +6,11, RBF +12,22, ters RBF +9,44. DGCNN ve PointNeXt'te de yarım − D üç tohumda pozitif. Buna rağmen bu iki modelde üç deformasyonda sıfır başlangıç yarımdan daha yüksek.

### Özgün taramalar

[Run] [Tüm özgün karşılaştırmalar](evidence/scan_development_20261219/clean_effects.csv) · [Kod](evidence/scan_development_20261219/compare.py). Eğitim H5 satırları 60 + 120 + 60, herhangi bir tekrar yok. Aynı özgün örneğin üç tohumunu birlikte tut. Sıfır başlangıcın tek sonucu toplam 240, diğer uyarlamalarda 720 karar. Farkın yüzdelik aralığı aynı nesneleri birlikte yeniden örnekleyerek hesaplandı. Birleşim yalnız ilk 60 satırda olduğundan bu tabloya taşınmadı. İkinci nokta örneklemesi aynı nesneleri tekrar içerdiğinden toplama katılmadı.

| 240 özgün taramada doğruluk (%) | Kaynak | D | Yarım | Sıfır | CF30 | Sıfır kaynak kaybı | Sıfır − kaynak, puan ve %95 aralık |
|---|---:|---:|---:|---:|---:|---:|---:|
| CurveNet | 100,00 | 95,28 | 99,44 | 98,75 | 98,89 | 3/240 | −1,25 [−2,92, 0,00] |
| DGCNN | 100,00 | 91,39 | 97,50 | 98,75 | 97,92 | 3/240 | −1,25 [−2,92, 0,00] |
| PointNeXt | 100,00 | 85,42 | 97,50 | 97,08 | 96,94 | 7/240 | −2,92 [−5,42, −0,83] |

[Inference] Üç kaynak bütün özgün örneklerde doğru olduğu için her hata bir kaynak kaybı. D'nin 34, 62 ve 105 kaybı yarım hareketle sırasıyla 4, 18 ve 18'e indi (720 karar). Sıfır başlangıçta kayıp azaldı fakat bitmedi. Aralığın sıfıra değmesi zararsızlık kanıtı değil. Eğitimde aşina olunabilecek nesnelerde bu oranları dış verideki temiz zarar olasılığı olarak yorumlama.

## 17.47 UTC · Kapsam tamamlama başladı

[Run] Aynı L4, bakiye 492,82, 2,73 CU/saat. 17.46.53 UTC'de yerel 67900 ve uzak 94397, `result/preparation/scan_development_20261219/completion/run.log`. Başlangıç belleği boş/toplam 23.248.109.568 / 23.659.151.360 bayt. En büyük nokta sayısı 1.024, B32 ısınması CurveNet 671 MiB / 0,430 sn, DGCNN 2.532 MiB / 0,401 sn ve PointNeXt 1.054 MiB / 0,071 sn. Önceki arşiv ve varlıkların tüm denetimleri geçti. Ara sonuçlara göre müdahale değişmeyecek.

## 17.50 UTC · Koşullu dönüş ve Background kontrolü

[User report/Plan] Kullanıcının önceki kaynak PCA ve dönüş aralığı önceliği ve bu aşamadaki devam isteği üzerine, [sıradaki üçüncü maddeyi](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı) yöntem seçmeden test et. `20261219T175100Z_scan_orientation`. Eldeki 15 tür ölçümü ve iki konumdaki yedekleri doğrulandıktan sonra en az 13 dk ve yeterli kredi payı kalırsa çalıştır. Aynı L4 üzerinde 4–11 dk ve yaklaşık 0,18–0,51 CU. Tahsis için 18.42 UTC ve 3,5 ek CU sınırı değişmiyor. Yetişmezse bir sonraki çalışmaya bırak.

[Plan] İlk 60 eğitim nesnesine ait özgün, Rotation ve Background, şiddet 5. Aynı önsel ve üç yazar sınıflandırıcısı, B1 geometri ve B32/28 okuma. 18 blok ve 540 girdi. Olağan başlangıç tohumları 0/1/2, deterministik sıfır bir kez. Aynı XYZ, SCD, geç PM ve t50 anı. Her iki başlangıç için aynı t50'den üç öneri. D için tahmin bulutu ve 5–30°, F için gözlem ve 5–30°, gate60 için tahmin ve 5–60°, hareket her durumda en çok 30°. [Önceden tanımlanan kurallar](../scripts/run_publication_tests.py#L158-L171). F ile açı aralığını birlikte değiştirme. İki öneri aynıysa aynı yörüngeyi yeniden kullan. Kaynak ve mevcut D ile sıfır kararları önceki 60 satırla eşleşmezse sonuçları yorumlama. Aynı anda ret halinde farklı tahmin varsa dur. Kabul, uygulanan açı, ilk aşamadan bağımsız sınıf kazancı ve kayıp sayısını kaydet. Süreler ortak hesaplı bloklara ait. Kollar için ayrı hız iddiası yok.

[Plan] Birincil iki karşılaştırma CurveNet Rotation üzerinde olağan F − D ve gate60 − D. İkincil sıfır başlangıçtaki iki eşleniği, temiz ve Background, DGCNN ve PointNeXt. Diğer adımlara göre daha iyi sonuç görülse de yöntem değişikliği yok. Gözlenen temiz gerileme varsa veya eşli farkın alt sınırı sıfırı aşmıyorsa iyileşme diye yorumlama. İzin verilen kayıp için dış dayanak olmadığından eşdeğerlik sınırı seçme. Her girişte ve tohumda geometri aynılığı için ilk 60 satırdaki rastgele anahtarı ve nokta dizisini kullan. Nesne bazında %95 aralıklar, 10.000 çekim, tohum 20261219. Tekil sonuçlar keşifsel.

[Plan] Aynı saklama koşulları ve doğrulanmış blok devamı, yeni kimliğe özel Drive dizini ve `result/scanobjectnn_c/scan_development_20261219/20261219T175100Z_scan_orientation.zip`. Uygun süreyle, çalışma sürümü, aktarım ve kontroller tamamlanınca yalnız bu iş başlatılacak. Son doğrulamadan sonra başka GPU fazı planlanmadı.

## 17.56 UTC · Dönüş kontrolü için hazırlık

[Code/Plan] Kaynak `acd4f1e5561f964b2713c5c03240f9eb16160e98`. Paket `336f37d7f14427f503e4564035a5b551297a0f3111e67abab9459473b38b4a4a`, başlatıcı `3e6d2dd615d032a5478c801765b86fdd8d34951bf9397de2bdff8f1075c02986`, komut dosyası `dacca5a5bc62e563faf93e793af730add3396c6b580a01fece727691e7a08e7e`. `colab exec -s tta-scan-development-l4-20261219-r1 -f result/preparation/scan_development_20261219/orientation/exec_pilot_l4.py --timeout 2400`. Yerel kayıt `result/preparation/scan_development_20261219/orientation/run.log`. Ayrı süreçte `SCAN_DEV_PANEL=orientation` ile yeniden say. Arşiv iki konumda doğrulanmadan sonraki faza geçme.

[Code] Komut ve kaynak paketi aynı L4'e aktarıldı. Bu aşamada yeni hücre çalışmadı. 21 mekanizma ve puanlama testi, dört hazırlama testi geçti. Geçici 18 blokta yeniden sayım, yalıtılmış pakette 180 girişte yapay t50 ile D'nin mevcut öneriyle bire bir eşleşmesi, geniş kabulün eski kabulü koruması ve yeni hareketlerin 30°'de kesilmesi doğrulandı. Bunlar bilimsel sonuç içermeyen yazılım kontrolleri. Pilot, tekrar ve bağımsız deformasyon tabloları da tekrar üretildi. [Ortak okuyucu](evidence/scan_development_20261219/compare.py) önceki ham satır özetlerini, gerçek sınıf tahminlerini, kabul durumlarını ve her iki taraf reddettiğindeki eşitlikleri denetler. Yeni kabul edilen geniş açılarda uygulanan açının 30° olmasını zorunlu tutar.

## 17.59 UTC · Dönüşsüz temiz zarar ve ayrı tekrar

[Run] [Aynı 240 satırda hasar sayımı](evidence/scan_development_20261219/clean_stages.csv). Eğitim örneklerinde kaynak doğruluğu %100. İlk iki sayı ilk SCD öncesi ve sonrasındaki hata adedi. D, yarım ve CF30 için 720 karar var. Parantezde üç tohumun en az birinde hata görülen **farklı nesne** sayısı var. Sıfır için tek geçişte 240 karar. Dönüşü devre dışı bırakınca PCA düzeltmesi atlanır, diğer ayarlar korunur. İlk adımın ara okumasını nihai PM doğruluğu sayma.

| Model | İlk t80, önce → sonra | D | Yarım | CF30 | PCA açık D, düzeltme / yeni hata | PCA kapalı → açık sıfır |
|---|---:|---:|---:|---:|---:|---:|
| CurveNet | 131 → 108 | 34 (22) | 4 (2) | 8 (4) | 1 / 2 | 2 → 3 |
| DGCNN | 180 → 151 | 62 (36) | 18 (9) | 15 (8) | 0 / 3 | 3 → 3 |
| PointNeXt | 270 → 233 | 105 (52) | 18 (13) | 22 (13) | 3 / 4 | 6 → 7 |

[Inference] Sıfır başlangıçta dönüş üç modelde sırasıyla 0/1, 0/0 ve 0/1 düzeltme/yeni hata üretti. Bu kayıpların çoğu dönüş kapalıyken de var. Yarım hareket temiz CurveNet'te daha az hata veriyor. Bu sonuç aynı müdahaleyi bütün bozulmalarda uygulama gerekçesi sağlamıyor.

[Run] [120 ayrı eğitim nesnesinde on türün yeniden sayımı](evidence/scan_development_20261219/repeat/per_corruption.csv). Sıfır ilk çekim, D ortalamasından **üç modelde de on türün onunda** yüksek. Kaynağa karşı CurveNet ve PointNeXt 5 artış / 0 eşit / 5 düşüş, DGCNN 6 / 0 / 4. CurveNet'te dört gürültü ve Background kazançlı. Rotation −11,67, Shear −2,50, Cutout −3,33, Density −6,67, Density Inc. −5,00 puan kayıp. D'ye göre Rotation +4,72 puan. Üç modelde de Rotation, Shear, Cutout ve Density Inc. kaynak altı. Bunlar ortalama farkların işaret sayımları. Aynı anda geçerli istatistiksel üstünlük iddiası yok.

## 18.12 UTC · Rotation'da kaç doğru bozuldu

[User report/Run] Kullanıcı %90 kaynak ve %78,33 sıfır başlangıç farkının kaynak doğrularını bozup bozmadığını sordu. [Yeniden sayım](evidence/scan_development_20261219/rotation_losses.py) · [120 satır](evidence/scan_development_20261219/rotation_losses_repeat.csv) · [ilk 60 satır](evidence/scan_development_20261219/rotation_losses_pilot.csv). Bunlar önceden görülen eğitim örnekleri üzerinde hata analizi. Kaybı, **bozulmuş girdide** kaynağın doğru tahmininin nihai PM'de yanlış olması olarak tanımla.

| 120 örnek | Kaynak → sıfır | Doğru → yanlış | Yanlış → doğru | Kayıplardan t20 / t10 / t0'da zaten yanlış | Aynı yanlış sınıf üçünde de | Kayıplardan sınıf 11'e giden |
|---|---:|---:|---:|---:|---:|---:|
| CurveNet | 108 → 94 | 18 | 4 | 17 / 16 / 15 | 13 | 11 |
| DGCNN | 101 → 97 | 10 | 6 | 8 / 8 / 7 | 2 | 6 |
| PointNeXt | 78 → 72 | 10 | 4 | 9 / 9 / 8 | 6 | 7 |

[Run] CurveNet kaynakta 108 doğrunun 90'ını korudu, 18'ini kaybetti (%16,67). Başta hatalı 12 nesnenin dördünü düzeltti ve sekizi yanlış kaldı. Net −14/120, −11,67 [−19,17, −5,00] puan. Üç geç tahminin hepsinde aynı yanlışa düşen 13 nesnede yalnız bu üçü arasında pozitif ağırlıkları değiştirmek doğru sınıfı birinci yapamaz. Tek t0 kararı 97 doğru. Son ortalama bu üç doğruyu kaybetti. Diğer 15 kayıp t0'da da sürüyor. Bu sıfır koşulunda kayıtlı ilk sınıflandırma t20. t80 veya t50'de ilk hatanın oluştuğu bu arşivden belirlenemez.

[Run] 120 dönüşün 22'sinde PCA uygulandı. CurveNet'in 18 kaybının yalnız birinde uygulandı, o da PCA olmadan zaten yanlıştı. PCA açıkken 90 → 94 doğru, dört düzeltme ve sıfır yeni hata. PCA kapatıldığında üç modelde de nihai kaynak kayıplarının tamamı sürüyor. CF30, D ve yarım hareket aynı 18 örneğin sırasıyla 11, 9 ve 7'sini üç tohumun tamamında doğru bildi. Bu seçilmiş alt küme yöntemlerin genel kıyaslaması için uygun değil.

[Run/Inference] [Sınıf sırasına](evidence/scan_origin_audit_20261202/audit.py#L20) göre 11 yastık, 10 yatak. Yerel `main_split.txt` ile `object_labels.txt` dosyalarında da eşleşen kayıtlar bu adları taşıyor. CurveNet sıfır başlangıçla 10 yerine 21 yastık tahmini yaptı. 11 yeni kayıp yastığa, bunların dördü yataktan yastığa gitti. İlk 60 satırda da aynı sınıfa giden kayıplar 3/5, 4/6 ve 3/11. Bu dağılım geometrinin nasıl değiştiğini tek başına açıklamıyor. Sınıfa özgü karar kuralı seçilmedi.

## 18.12 UTC · Kaynak kararını içeren tek kontrol

[Plan] Kullanıcının doğru nesnelerin zarar görmesi sorusu ve yeni hipotezleri inceleme izni kapsamında ek GPU kullanmadan, sıfır başlangıcın geç olasılık ortalaması ile uyarlamasız kaynak olasılığına eşit ağırlık ver. Her başlıkta her satır için aynı sabit `(p_source + (p20+p10+p0)/3)/2`. Sıcaklık, güven eşiği, kalibrasyon, katsayı araması veya etiketle seçim yok. Üç yerine dört sınıflandırıcı okuması. 120 tekrarda CurveNet Rotation'da 18 kayıptan kurtulanları, kaybedilen dört düzeltmeyi ve yeni zararları ölç. Temiz, dört gürültü, kalan altı, 10 tür ve üç model birlikte bildirilsin. İlk 60 satırda ve kapsam tamamlanınca aynı 60 satırdaki 15 türde de ölç. Eşli fark sıfır başlangıca karşı. Nesne düzeyinde 10.000 çekim, tohum 20261219. Deney sonradan tasarlandı ve yeni bağımsız doğrulama sayılmaz. Kaynak kararına dönüş nedeniyle kaybolan gürültü kazancı varsa açıkla. Ana yöntemi değiştirme.

## 18.14 UTC · Kaynak kontrolü ve örnekleme

[Run] [Okuyucu](evidence/scan_development_20261219/source_control.py) · [120 satır sonuçları](evidence/scan_development_20261219/source_control_repeat.csv). İlk sütunlar Rotation'daki doğru sayısı. Diğerleri olasılık ortalamasının tek başına sıfır başlangıca göre yüzde puan farkı. Ağlar ve girdi aynı, kaynak için bir ek sınıflandırıcı çağrısı gerekir.

| Model | Kaynak / sıfır / birleşik okuma | Rotation farkı [%95] | Dört gürültü | Kalan altı | On tür [%95] |
|---|---:|---:|---:|---:|---:|
| CurveNet | 108 / 94 / 107 | +10,83 [+5,83, +16,67] | −2,50 | +2,78 | +0,67 [−1,00, +2,50] |
| DGCNN | 101 / 97 / 105 | +6,67 [+1,67, +11,67] | −1,25 | +3,06 | +1,33 [−0,67, +3,58] |
| PointNeXt | 78 / 72 / 80 | +6,67 [+2,50, +11,67] | −12,71 | +4,72 | −2,25 [−4,17, −0,33] |

[Run/Decision] CurveNet Rotation'da 18 kaybın 12'si geri geldi. Dört düzeltme korundu. Her iki kararın da hatalı olduğu bir nesne daha düzeldi. Kalan altı kayıp ile toplam beş düzeltmenin farkı kaynağa göre −1. Sınıf olasılıkları ortalandığı için iki argmax kararı da yanlışken doğru bir üçüncü sınıf öne geçebilir. Sıfır başlangıç dört gürültüde 431 doğruyken kaynak eklenince 419 (yedi geri kazanım ve 19 düzeltme kaybı). 120 özgün girdide sonuç üç modelde 120/120. İlk 60 satırda da Rotation 51 → 54, 50 → 54, 39 → 46. CurveNet'in bu ilk paneldeki 10 tür ortalaması %84,83 → %83,83. Ortalama evrensel koruma sağlamıyor. Sabit ağırlık ana yönteme eklenmedi.

[Run] [Nokta örtüşmesi denetimi](scan_publication_audit_20261219.md#2-son-pilot-neyi-ölçebiliyor) bu kez birincil 60 özgün bulut referans alınarak yapıldı. Her iki ZIP'in SHA-256 değeri, kimlik ve etiketler eşleşti. Tam eşit XYZ ile `cKDTree` en yakın komşu uzaklığı sıfır olan noktaların sayısı. İkinci özgün örneklemede 1.024 noktadan medyan 511,5 [475, 535], yeni Cutout 724'ten 361 [334, 384], yeni Density 649'dan 322,5 [293, 348]. Köşeli parantezler en küçük ve en büyük değer. İlk örneklemede 724/724 ve 649/649. İkinci örneklemedeki iki tür de kendi ikinci özgün örneklemelerinin tam alt kümesi. Karşılaştırmada farklı alt kümelerden aynı nesne ölçülüyor.

## 18.25 UTC · Aynı nesnelerde on beş tür

[Run] 48/48 blok, 1.440 girdi, 73.440 skor vektörü ve 118 arşiv üyesi. [Makbuz](evidence/scan_development_20261219/completion/receipt.json) · [Ek beş tür ve üç örnekleme kontrolü](evidence/scan_development_20261219/completion/per_corruption.csv) · [Tam eşli veri](evidence/scan_development_20261219/matched_effects.csv). Son blok 18.25.09 UTC. Blok süresi toplamı 2.270,85 sn, tepe 2.541 MiB. Başlatma ve yedekle birlikte yaklaşık 38,4 dk ve 1,75 CU. Aynı 8.591.914 bayt Drive'da ve yerelde doğrulandı. SHA-256 `eea3288703f77248039aeab6dfe2405296f9fb665b49531ff3d60ca5036dde0b`. Yüklenen deney sürümüne göre kod, ham girdi, sınıflandırıcılar, ortam, adım sayısı ve bütün blokların özetleri denetlendi. GPU ve CPU sayımları eşleşti.

[Run] İlk 60 eğitim satırını eşleştirdik. Her sınıftan dört nesne, 15 tür, şiddet 5. Kaynak ve deterministik kollar için 900 karar, rastgele kollar için aynı 900 çiftte üç tohum. Sıfırda ilk durum `α₈₀ x`, rastgele çekim katsayısı sıfır. Ağın t80 kestirimi, SCD, t50 dönüş kuralı ve son üç olasılık okuması çalışıyor. D mevcut 5–30° kuralı ile olağan çekim. Yarım yalnız ilk SCD sonrası hareketi yarılar. Birlikte bu iki müdahaleyi aynı anda uygular. CF30 aynı önseli kullanan yerel CloudFixer. Hesap maliyetleri farklı. Ortalama 15 türe eşit ağırlık verir. Özgün satırlar ve ikinci örnekleme hariç. Aralıklar nesne eşli %95. Tüm taramalarda eşanlı kapsama garantisi yok.

| Model | Kaynak % | D % | Yarım % | Sıfır % | Birlikte % | CF30 % | Sıfır − kaynak | Sıfır − D | Sıfır − CF30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CurveNet | 70,67 | 67,30 | 74,11 | 76,89 | 75,78 | 77,00 | +6,22 [+3,22, +9,11] | +9,59 [+5,52, +14,04] | −0,11 [−1,67, +1,52] |
| DGCNN | 72,44 | 63,93 | 72,19 | 75,67 | 74,56 | 72,81 | +3,22 [+0,11, +6,33] | +11,74 [+7,96, +15,74] | +2,85 [+0,70, +5,04] |
| PointNeXt | 63,22 | 49,26 | 63,78 | 70,89 | 71,78 | 66,85 | +7,67 [+3,56, +11,56] | +21,63 [+15,89, +27,52] | +4,04 [+1,67, +6,37] |

[Run] Artış / eşit / düşüş sayıları tam değerler üzerinden. İlk beş sütunda referans her modelin kendi uyarlamasız kaynağı.

| Model | D | Yarım | Sıfır | Birlikte | CF30 | Sıfır − D | Sıfır − CF30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CurveNet | 6/0/9 | 6/0/9 | 5/3/7 | 6/3/6 | 6/0/9 | 14/0/1 | 8/0/7 |
| DGCNN | 3/0/12 | 5/0/10 | 7/1/7 | 5/2/8 | 7/0/8 | 15/0/0 | 11/1/3 |
| PointNeXt | 4/0/11 | 7/0/8 | 8/0/7 | 8/0/7 | 7/0/8 | 14/0/1 | 11/1/3 |

![Üç modelde her bozulma için kaynak doğruluğundan farklar](evidence/scan_development_20261219/corruptions.png)

### CurveNet ayrıntısı

[Run] Son sütun sıfır başlangıcın, aynı bozulmuş girişte kaynak modelin yaptığı hatalardan kaçını düzelttiğini ve kaç doğrusunu yanlış yaptığını gösterir. D ile fark üç tohum ortalamasına karşı. Tabloda farklar yuvarlama öncesinde hesaplandı.

| Tür | Kaynak % | D % | Yarım % | Sıfır % | Birlikte % | CF30 % | Sıfır − kaynak | Sıfır − D | Düzeltti / bozdu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 60,00 | 69,44 | 75,00 | 88,33 | 78,33 | 87,22 | +28,33 | +18,89 | 17/0 |
| Gaussian | 58,33 | 68,89 | 72,22 | 86,67 | 73,33 | 85,56 | +28,33 | +17,78 | 18/1 |
| Impulse | 48,33 | 67,78 | 72,78 | 88,33 | 81,67 | 93,89 | +40,00 | +20,56 | 24/0 |
| Upsampling | 71,67 | 77,22 | 85,56 | 96,67 | 88,33 | 97,22 | +25,00 | +19,44 | 16/1 |
| Background | 26,67 | 31,11 | 29,44 | 35,00 | 33,33 | 41,11 | +8,33 | +3,89 | 8/3 |
| Rotation | 93,33 | 72,22 | 92,22 | 85,00 | 88,33 | 88,89 | −8,33 | +12,78 | 0/5 |
| Shear | 95,00 | 82,78 | 93,33 | 95,00 | 95,00 | 90,56 | 0,00 | +12,22 | 1/1 |
| Cutout | 96,67 | 88,33 | 94,44 | 91,67 | 95,00 | 93,33 | −5,00 | +3,33 | 1/4 |
| Density | 91,67 | 76,11 | 84,44 | 83,33 | 91,67 | 81,11 | −8,33 | +7,22 | 1/6 |
| Density Inc. | 100,00 | 91,67 | 98,33 | 98,33 | 98,33 | 93,33 | −1,67 | +6,67 | 0/1 |
| FFD | 100,00 | 90,56 | 99,44 | 100,00 | 100,00 | 95,56 | 0,00 | +9,44 | 0/0 |
| RBF | 98,33 | 84,44 | 93,33 | 88,33 | 95,00 | 90,56 | −10,00 | +3,89 | 0/6 |
| Ters RBF | 100,00 | 87,78 | 98,89 | 98,33 | 98,33 | 95,56 | −1,67 | +10,56 | 0/1 |
| Occlusion | 15,00 | 11,67 | 10,56 | 15,00 | 13,33 | 11,67 | 0,00 | +3,33 | 3/3 |
| LiDAR | 5,00 | 9,44 | 11,67 | 3,33 | 6,67 | 9,44 | −1,67 | −6,11 | 1/2 |
| Ortalama | 70,67 | 67,30 | 74,11 | 76,89 | 75,78 | 77,00 | +6,22 | +9,59 | 90/34 |

[Inference] Yalnız Uniform, Gaussian, Impulse ve Upsampling için CurveNet sıfır − kaynak alt sınırı pozitif. Background nokta tahmini olumlu. Rotation ve RBF'de üst sınır negatif. LiDAR'da yalnız iki doğru var, kaynak üç doğru. Küçük mutlak sayılardan sıralama çıkarma. [Önceden ayrılan satır 1606](#1742-utc--15-tür-için-girdi-ve-yürütme-denetimi) çıkarılınca sıfır − kaynak, Occlusion ve LiDAR için CurveNet 0,00 / −1,69, DGCNN 0,00 / +5,08, PointNeXt +3,39 / +6,78 puan. Ana tablo aynı 60 satırı içeriyor.

### Ortalama kazancın kaynağı

| Model | Dört gürültü, sıfır − kaynak [%95] | Düzeltti / bozdu | Kalan 11, sıfır − kaynak [%95] | Düzeltti / bozdu |
|---|---:|---:|---:|---:|
| CurveNet | +30,42 [+22,08, +39,17] | 75/2 | −2,58 [−5,00, −0,30] | 15/32 |
| DGCNN | +15,00 [+7,50, +22,92] | 44/8 | −1,06 [−3,79, +1,52] | 24/31 |
| PointNeXt | +38,75 [+29,17, +47,92] | 95/2 | −3,64 [−7,27, −0,30] | 27/51 |

[Inference] Üç modelde de toplam artışı dört gürültü grubu sağlıyor. Diğer 11 türde net değişim −17, −7, −24. CurveNet'te beş türde artış var. Sıfır ile CF30 arasındaki −0,11 puan eşdeğerlik kanıtı sağlamıyor. DGCNN ve PointNeXt'teki olumlu farklar aynı eğitim paneliyle sınırlı. İlk aşamadaki iki müdahalenin birlikte uygulanması PointNeXt'te 15 türde biraz daha yüksek, diğer ikisinde daha düşük. Hiçbir kolda üç modelde birden tüm türlerde kaynak üstü doğruluk yok.

[Run] [Kaynak olasılığını ekleme](evidence/scan_development_20261219/source_control_matched.csv) sıfıra göre CurveNet 692 → 694, DGCNN 681 → 693, PointNeXt 638 → 641 doğru verdi. Farklar sırasıyla +0,22 [−1,89, +2,33], +1,33 [−0,22, +3,00], +0,33 [−2,00, +2,78]. Gürültü dışındaki 11 türde +3,03, +1,82 ve +4,55 puan, dört gürültüde −7,50, 0,00 ve −11,25 puan. Her tür için ayrı seçim yapmadan görülen ödünleşim bu.

### Nokta alt kümesine duyarlılık

[Run] Aynı 60 nesne ve aynı rastgele anahtarlar kullanıldı. Özgün buluttan seçilen noktalar değişti. Aşağıdaki sayılar her örneklemede sıfır − o örneklemenin kaynağı, yüzde puan.

| Model | Cutout ilk → ikinci | Density ilk → ikinci | Özgün ilk → ikinci |
|---|---:|---:|---:|
| CurveNet | −5,00 → −5,00 | −8,33 → −5,00 | −1,67 → −1,67 |
| DGCNN | +3,33 → 0,00 | 0,00 → −5,00 | −1,67 → −1,67 |
| PointNeXt | −3,33 → −6,67 | −10,00 → −6,67 | −1,67 → −3,33 |

[Inference] İki farklı örneklemede de CurveNet ve PointNeXt Cutout ve Density'de kaynak altı. DGCNN yönü nokta seçimine duyarlı. Tek ek örnekleme noktaların rolünü nicel olarak genellemeye yetmez. İki örneklemeyi bağımsız nesne olarak sayma.

## 18.27 UTC · Dönüş deneyi çalışıyor

[Run] 18.25 UTC bakiyesi 491,00 CU. İlk istemci 70237 `orientation/run.log` SHA-256 `579a7077455e294ccb3839c56380bb109461f897e7da2a5264dbf5f9f11243de` ile başlatma öncesi bağlantı hatası verdi. Yalnız hatalı yerel istemci durduruldu. Aynı VM ve boş çekirdekler doğrulandı. `inspect_orientation_vm.py` sıfır süreç, 0 MiB kullanım, iki dizin de yok ve `ORIENTATION_ABSENT_CONFIRMED` verdi. Değişmeyen paketle 18.26.38 UTC'de yeniden bağlanıldı, yerel 70363, uzak 104850. `result/preparation/scan_development_20261219/orientation/run2.log`. Ortam, kaynak ve varlıklar doğrulandı. Boş / toplam bellek 23.248.109.568 / 23.659.151.360 bayt. İlk ısınma CurveNet 1.169 MiB / 0,767 sn, DGCNN 2.614 MiB / 0,411 sn, PointNeXt 1.062 MiB / 0,075 sn.

## 18.33 UTC · PCA girdisi ve dönüş aralığı

[Run] [Arşiv makbuzu](evidence/scan_development_20261219/orientation/receipt.json) · [Kararlar ve güven aralıkları](evidence/scan_development_20261219/orientation/per_corruption.csv) · [Kabul sayıları ve açı toplamları](evidence/scan_development_20261219/orientation_effects.csv). 18/18 blok, 540 girdi, 21.060 skor vektörü, 327,19 sn, 2.621,40 MiB. Son blok 18.32.29 UTC. İkinci bağlantının yedeklemeye kadar duvar süresi yaklaşık 5,9 dk ve 0,27 CU. 58 üye, 8.619.114 bayt, SHA-256 `6e84805f70e03e74191cc8cde8b0bcf6f47d92960e478f518b68a1e9430bdae1`. İki kopya doğrulandı. Ham girdiler ve tüm kaynak, D ve mevcut sıfır sınıf kararları ilk 60 satırdaki arşivle bire bir aynı. İki öneri de reddedilince karar değişmedi. Tüm yeni geniş aralık kabulleri 30°'de sınırlandı.

[Run] Her satır doğruluk yüzdesi. D ve F'de 5–30° geçerli. D t50'deki kestirim, F gözlenen girdi üzerinden PCA yönü üretir. Geniş kabul t50'de 5–60° önerir, 30°'den büyük hareket yapmaz. Geometri güncellemesi bütün koşullarda t50'de. Olağan çekimde üç tohumun 180 kararı, sıfırda 60 karar var.

| Model | Girdi | Kaynak | D | F | Geniş | Sıfır D | Sıfır F | Sıfır geniş |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CurveNet | Rotation | 93,33 | 72,22 | 73,33 | 76,11 | 85,00 | 85,00 | 85,00 |
| CurveNet | Background | 26,67 | 31,11 | 31,11 | 31,11 | 35,00 | 35,00 | 35,00 |
| CurveNet | Özgün | 100,00 | 95,56 | 95,56 | 95,00 | 98,33 | 98,33 | 95,00 |
| DGCNN | Rotation | 88,33 | 61,67 | 62,22 | 67,22 | 83,33 | 83,33 | 86,67 |
| DGCNN | Background | 30,00 | 28,33 | 28,33 | 27,78 | 35,00 | 35,00 | 35,00 |
| DGCNN | Özgün | 100,00 | 91,67 | 93,33 | 90,56 | 98,33 | 98,33 | 96,67 |
| PointNeXt | Rotation | 81,67 | 48,33 | 49,44 | 50,56 | 65,00 | 66,67 | 68,33 |
| PointNeXt | Background | 36,67 | 25,56 | 25,00 | 25,00 | 43,33 | 43,33 | 43,33 |
| PointNeXt | Özgün | 100,00 | 77,22 | 77,22 | 76,11 | 98,33 | 98,33 | 95,00 |

[Run] Birincil karşılaştırma CurveNet Rotation. Olağan çekimde F − D +1,11 [0,00, +2,78] puan, iki düzeltme ve sıfır kayıp. Geniş − D +3,89 [−0,56, +8,89], dokuz düzeltme ve iki kayıp. Özgün girdilerde geniş kabul bir yeni hata ekledi. Background'da iki düzeltme ve iki kayıp. Sıfır başlangıçta Rotation'da iki müdahale de hiçbir doğru veya yanlış durumunu değiştirmedi. Background'da F 0/0 ve geniş kabul 1/1. Özgünde F 0/0 ve geniş 0/2. Sıfır geniş kabul Rotation'da DGCNN için 2/0, PointNeXt için 3/1, özgünde 0/1 ve 0/2.

[Run] Rotation için olağan D 18/180 kabul ve ortalama 21,48° hareket, F 18/180 ve 20,90° (bir ek kabul, bir ret), geniş 71/180 ve 27,84°. Sıfır başlangıçta 6/60 ve 20,71°, 6/60 ve 20,90°, 24/60 ve 27,68°. Kabul edilenlerin ortalamaları. Sıfır başlangıçta özgün bulutta 5 → 12 ve Background'da 2 → 7 kabul. Kabul artışı tek başına başarı sağlamıyor.

[Decision] 60 nesnelik bu tanıda, CurveNet'in birincil farklarının alt sınırı sıfırı aşmadı. Sıfır başlangıçta geniş aralık üç modelde de ek temiz kayıp üretti. 5–30° t50 referansını koru. F'ye geçiş ve 60° kabul için yeterli dayanak yok. 120 nesnenin 18 kaybını inceleyen analiz farklı bir gruptadır. 60 nesnelik açı kontrolünü o 18 nesnede uygulanmış gibi yorumlama.

[Run] Dört ek Colab çalışması 104 blok, 3.120 girdi, 122.580 skor vektörü. 17.27–18.33 UTC arası yaklaşık 66 dk. Bakiye 493,73 → 490,77 CU, gözlenen fark 2,96 CU. Saatlik tarifeden yaklaşık 3,00 CU. Çalışma sınırları içinde. Tüm süreçler bitti, arşivler saklandı, dört aktif bağlantılı çekirdek boş ve bir bağlantısız çekirdek başlangıç durumunda. Oturum için ayrı kapatma kararı istendi.

## Yeniden sayma

[Code] [Yeni sohbetin tek komutlu doğrulaması](scan_handoff_20261219.md#kod-ve-ham-veriye-erişim) yedi arşivi ayrı bir çalışma ağacından okuyabilir. Aşağıdaki adımlar tek tek inceleme ve grafik üretimi için tutuldu.

[Code] Depo kökünde pilot, tekrar, deformasyon, birleşik kontrol, ek iki tohum, 15 türe tamamlama ve dönüş makbuzlarındaki `local` yollarına doğrulanmış ZIP'leri yerleştir. Yerel kod, yalnız arşivlenmiş çıktıları okur. `SCAN_DEV_PANEL` varsayılan olarak pilot olmalı. Bu komutlar raporları geçici dizine üretir. Renk tablosu `plot_corruptions.py` ile yayımlanan iki CSV'den çizilir. Betikler yeni dosya ister.

```bash
unset SCAN_DEV_PANEL
p=knowledge.evidence.scan_development_20261219
d=knowledge/evidence/scan_development_20261219
t=$(mktemp -d)
for k in matched clean deformation orientation
do
  python -m "$p.compare" "$k" "$t/$k.csv" --root .
  cmp "$t/$k.csv" "$d/${k}_effects.csv"
done
python -m "$p.compare" clean_stages "$t/clean_stages.csv" --root .
cmp "$t/clean_stages.csv" "$d/clean_stages.csv"
for k in pilot repeat
do
  SCAN_DEV_PANEL="$k" python -m "$p.rotation_losses" . "$t/loss_$k.csv"
  cmp "$t/loss_$k.csv" "$d/rotation_losses_$k.csv"
done
for k in matched repeat
do
  python -m "$p.source_control" . "$k" "$t/control_$k.csv"
  cmp "$t/control_$k.csv" "$d/source_control_$k.csv"
done
python "$d/plot_corruptions.py" "$t/corruptions.png"
```
