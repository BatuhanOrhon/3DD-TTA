# Sıfır başlangıçta ilk hareketi yerel nokta aralığıyla sınırlama

## 19 Aralık 2026 21.37 UTC · Deney öncesi kayıt

[User report/Run] Kullanıcı açık A100'den testlere devam etmemizi istedi. İstanbul'da 20 Aralık. [Önceki çalışma](scan_pca_20261219.md), [plan](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı). research/scan-pca-20261219@a205543, ortak dal 945d4e2 ile tek fark yerel bütünleştirme makbuzu. Aynı tta-scan-pca-a100-20261219-r1, gpu-a100-s-usc1f0-c4d0wi8sx26v, boot b375d319-5842-4944-97bb-1e3ee7f79a35, Colab CLI 0.8.1. Kullanıcının onayladığı Drive bağlı. Kurulum makbuzu, beş yerel derleme işareti, önceki bilim paketi c4ad9ba3, boş süreç listesi, 40.442/40.960 MiB, 198 GiB boş disk ve Torch 2.1.2+cu121 doğrulandı. Yeni VM yok. 21.34 UTC 467,90 CU, 9,59 CU/saat.

[Plan] Hipotez, ilk hareketi yerel örnekleme aralığıyla sınırlamanın gürültü temizliğini korurken gerçek tarama yapısına verdiği zararı azaltması. Tek yeni kural, sıfır başlangıçta t80 ilk SCD sonrasında, yalnız bir kez. Her noktadan gözlemdeki en yakın farklı geçerli noktaya uzaklık r. Referanslar mevcut maske ve kaynak indeksi ile tekilleştirilir. Kendi kaynak indeksi ve sıfır uzaklık dışlanır. Kopyalar komşu havuzuna ikinci kez girmez, her çıktı kendi gözlem noktasından sınırlanır. Komşu yoksa dur. Hareket r'yi aşarsa yönü koruyup uzunluğu r yap. Daha kısa hareketlere ve tahmin edilen gürültüye dokunma. Sınıf, ağ, etiket, bozulma ve eşik ayarı yok. Aynı XYZ, N8/K80, τ=0,1, %95 tutma, yüzey onaylı 5–30° PCA t50 ve t20/t10/t0 olasılık ortalaması.

[Plan] 20261219T213700Z_scan_guard. A100'de aynı işte kaynak, sıfır ve sınırlı sıfır. OBJ_BG eğitim H5 d334dd3e. Şiddet 5, birincil 60 satırda özgün + 15 tür (önceki pilot ve tamamlamanın beş yeni türü), ikinci 120'de önceki PCA panelinin altı koşulu. Sıfır çekim bir kez, eski tohum 0 anahtarları, B1, sınıflandırma 32/28 ve 32/32/32/24. 32 + 24 = 56 blok, toplam 1.680 nesne–koşul. CurveNet birincil, DGCNN ve PointNeXt kontrol. İki paneli ayrı tut. 120 satırda eski A100'ün kaynak ve sıfır geç skorlarıyla eşlik, önce ilk ve son Rotation blokları. En ağır girdide ısınma ve tepe tahsisi. Önceki 1/2/3 süreç kıyasında tek süreç en hızlıydı. Aynı kurulumda bu seçimi koru, %20 bellek payı. Etiketler yalnız kimlik ve ölçüm için. Resmî test, ModelNet40-C ve saklı aktarım yönleri kapalı.

[Plan] Eşli birim H5 satırı. 10.000 çekim, tohum 20261220. İlk soru sıfıra göre gürültü dışı 11 türde ortalama, Rotation kayıp ve düzeltme sayıları ile temiz kayıp. Dört gürültü ve 15 tür ortalaması ayrıca. İkinci 120'de eski 18 kaybın geri kazanılması, yeni kayıplar ve kaçan düzeltmeler. Yalnız görülen kayıp altkümesiyle seçim yok. D, yarım hareket ve CF30 için aynı 60 satır ve türlerde eski L4 0/1/2 kayıtlarını eşleştir, L4 sıfır referansını da sakla. GPU'lar arası küçük farkı yöntem etkisi sayma. Sınırlı kol CurveNet'te 11 tür ortalamasını artırır, temiz kaybı artırmaz, Rotation'da kaybı azaltır ve dört gürültü faydasını düşürmezse önce A100'de üç tohumlu referansları yenile. Kazanç kayıp değiş tokuşu varsa kuralı olduğu gibi raporla ve otomatik olarak varsayılan yapma. Bu ölçüm için yeni eşik veya ikinci varyant seçme.

[Plan] İlk aşama hazırlık, deney, denetim ve arşiv dahil 20–45 dk, yaklaşık 3,2–7,2 CU. Gerekirse aynı cihazda üç tohumlu denetim için ayrıca 55–75 dk. Tam üst tahmin 120 dk, 19,2 CU. Sınır 23.45 UTC veya 21 CU veya tarife 10 CU/saat üstü. Beklenen VM, boot, veri, dört durum özeti, tekrarlanabilirlik, maske, sonluluk veya bellek kontrolü başarısızsa dur. Kopmada önce aktif süreç ve günlükleri denetle, eşzamanlı başlatma yapma. Mühürlü blokları özet ve kimlikle doğrula, yalnız eksikleri aynı makinede tamamla. MyDrive/thesis/result/scan_guard_20261220/ ve result/scanobjectnn_c/scan_guard_20261220/ için yeni arşiv, ham skorlar, yedi standart çıktı, kod, veri ve ortam kanıtları, Drive ve yerel SHA-256 denetimi. Tahsisi kapatma yetkisi yok.

[Code/Run] 21.41 UTC. [Kural](evidence/scan_guard_20261220/guard.py), [çalıştırma ve sayım](evidence/scan_guard_20261220/evaluate.py). tests/test_scan_guard.py ve test_scan_pca_panel.py, 12 test geçti. İlk yerel CPU çağrısında geçici inspect.py, Python inspect modülünü gölgeledi. Dosya yeniden adlandırıldı. CPU'da aynı XYZ önseli, 2 iş parçacığı, veri arşivleri doğrulandı. Pilotta özgün ve 15 türün ilk satırları, 120'de ilk Rotation nesnesi. Eski örnekleyicinin sıfır koluyla kabul ve t20/10/0 konumları o nesnede birebir eşit. CPU_GUARD_VERIFIED. Sınıf sonucu ölçülmedi.

## 21.43 UTC · A100 başlangıcı

[Plan] Kaynak fdd8e1f86a4632a1565bca04ff3b287134c8e536, paket 7dd988c489ce879e3129146a9c9dc6808c56b17f922a6266abd8d72420eb05a7, uzak başlatıcı b7ccccd22cc0653bb289d1715864a57b44a627326322b6780a06641e77225386, yerel giriş 297cc7749cf7c23fb11996a1628abd5e83cd84792841c3d226286eba201467e4. Önceki A100 [48cf7bfc](evidence/scan_pca_20261219/panel/receipt.json) içindeki aynı önsel ve üç başlık durumu. Önceki pilot 8e333271, tamamlayıcı eea32887, tekrar 2336861d arşivlerinin Drive ve yerel eğitim ZIP'leri. Aynı oturum, boş çekirdek, 467,10 CU. İlk koşturmada ortamın aynı olduğu tekrar kontrol edilecek.

```bash
cd result/preparation/scan_guard_20261220
colab exec -s tta-scan-pca-a100-20261219-r1 -f exec_guard.py --timeout 2700 > guard.log 2>&1
```

[Run/Plan, 21.44 UTC] İlk deneme 84670/55557/55942 durdu. Girdi ve önceki makbuzlar doğrulandı. Isınma 4.784,91 MiB. İlk 32 Rotation nesnesinde kaynak vektörleri aynı, erken ve geç uyarlanmış ham skorlarda azami 0,039104 sapma. Bu blokta hiç sınıf veya kabul farkı yok. Oturum boş. Deneyi tamamlanmış sayma. Farkı ayırmak için yalnız önceki arşivdeki aynı 32 t80 bulutunu 2/6/9/10/12/19/40 görünümle normalize et. 9 ve 40'ta dondurulmuş üç başlığın çıktısını iki kayda karşılaştır. shape.py, aynı A100, 1–3 dk, en çok 0,48 CU, üst bütçe değişmiyor. Yeni uyarlama veya etiketle seçim yok.

[Run/Code] [Başarısız deneme](evidence/scan_guard_20261220/failed.json) yerelde ve Drive'da 26.798.950 bayt ve febe9bf6 doğrulandı. [Aynı 32 t80 bulutunda boyut denetimi](evidence/scan_guard_20261220/frame_probe.txt). shape.py özeti 4b2d22fc9a0bee7e4d73914a6e163ca993271e24d703416518f71b117a250a0a. Eski A100 arşivinin ilk iki t80 geometrisini kullan. Her nesnenin iki görünümünü aynı ilk görünümün kopyalarıyla belirtilen sayıya tamamla. Özgün scale_to_unit_cube_torch ve rotate_shape_tensor ile dönüştür. Yalnız ilk iki bulutu 32 nesne ve üç sabit başlıkla oku. 9 ve 40 görünümde azami konum farkı 1,19e−7. 9 ile başarısız deneme, 40 ile eski PCA skoru tam üretildi. En büyük sınıf skoru farkı 0,039104. Bu deney iki cihaz arasındaki farkın nedenini tek başına açıklamaz.

[Plan] İkinci deneme aynı bütçe, makine ve sınırlama kuralıyla 20261219T213700Z_scan_guard_r2. Önceki tohum 0 koşulunun 40 görünümünü eşlemek için 9 bulutu ilk bulutun 31 kopyasıyla tamamla. Her bulut ayrı normalize edilir. Ek kopyalar sınıflandırılmaz, 32/28 ve 32/24 nesne grupları sabit. İki çalışma ayrı dizinlerde. Sıfır ve kaynak skorlarında tam eşitlik koşulu değişmiyor. 13 test geçti.

[Code/Plan, 21.46 UTC] Aynı komut r2/ dizininden, aynı süre ve maliyet sınırları. Kaynak 9d23be34011578e0ae598cb34b51f2f427241444. Paket 84e2e16be010328324c1ba424276fa1e2dee375373e36660acbe83851d482364, uzak başlatıcı 011b5ce094e1cc34194d352450ce2d44c26331a435c578bf7e2b53839208d8d1, giriş 9febe1009f8b21b3cf2c5e63aa671696cf1f556c9280edf8d8c8c623caa3fd16. Ayrı uzak çalışma klasörü. Aynı adı taşıyan A100 boş, 466,29 CU.

[Run] 21.46.43 UTC dolayında 84961/57586/57971. Önceki üç eğitim arşivinin ve A100 ana panelinin Drive özetleri geçti. Isınmada 4.784,91 MiB tepe, 32.505.266.176 / 42.405.855.232 bayt boş/toplam. Önceki A100 ile 56 Rotation nesnesinin tamamında kaynak, ilk SCD öncesi/sonrası ve sıfır kolunun t20/t10/t0 sınıf skorları birebir aynı. Sonraki 2.048 nokta bloğunda aynı bellek tepesi ölçüldü. Altı yeni kural ve sayım testi, başarısız girdi ve eksik eski blok durumlarıyla birlikte geçti. [Önceki üç tohum](evidence/scan_guard_20261220/historical_l4.csv) ham pilot ve tamamlayıcı arşivlerden yeniden sayıldı. L4'te 60 nesne ve 15 türde CurveNet sıfır %76,89, CF30 %77,00.

## 22.02 UTC · Tamamlanan A100 koşusu ve denetim

[Run] 21.46.43–22.01.51 UTC, yaklaşık 15,1 dk ve 2,42 CU. Hazırlık ve ilk başarısız deneme dahil 21.34–22.02 penceresinin tarife karşılığı yaklaşık 4,48 CU. Görünen bakiye 467,90 → 463,89 CU, sayaç gecikmeli olabilir. Bu işte tek A100 ve tek çalışan. 56/56 blok 874,35 sn, azami PyTorch tahsisi 4.784,91 MiB. Süre ve bellek CSV'de paylaşılan blok maliyeti olarak yazıldı. Kol veya başlık bazında toplama. 60 × 16 + 120 × 6 = 1.680 nesne ve koşul çifti, 3 başlık ve 10 görünümle 50.400 sınıf skor vektörü. CSV'deki `partial` bütün veri kümesine göre alt panel demek. Bu panelin planlanan ölçümleri eksiksiz.

[Code/Run] Uzak kurulum kökü a458cd46bba1288a3f41302548bc777700cbc7d4. Kurulum ve derleme farklarının özeti 90079d2a50f10af5b81a8af87662f37976066840d19c106e321ba34657dde2c3. İzlenmeyen hazırlık dosyaları scripts/build_cuda_extensions_colab.sh ve scripts/verify_colab_environment.py. Çalışan bilim paketi 9d23be3 tabanlı 84e2e16b, `/content/scan_guard_20261220_r2/source` önce geliyor. Torch 2.1.2+cu121, CUDA 12.1, CUBLAS_WORKSPACE_CONFIG=:4096:8. Eğitim H5 d334dd3e44556606b0c38560a6a2ed6b191c2e2fe6588f22e3f154d5cbdf3cb1. Eğitim ZIP'leri, kurulum makbuzu, bilim paketi ve başlatıcı proof/ içinde. Durum, komut, ortam, ağ dosyaları ve üç panelin kimlikleri arşivde.

[Run] [İkinci denemenin makbuzu](evidence/scan_guard_20261220/receipt.json). Yerel `result/scanobjectnn_c/scan_guard_20261220/20261219T213700Z_scan_guard_r2.zip`, Drive `MyDrive/thesis/result/scan_guard_20261220/archives/20261219T213700Z_scan_guard_r2_c5a3fe82c2c67017a69a929acb52f5dd58045c7de18f3f666d95940e274d53ef.zip`. Her iki kopya 29.643.806 bayt. SHA-256 `c5a3fe82c2c67017a69a929acb52f5dd58045c7de18f3f666d95940e274d53ef`. Başarısız ilk deneme `result/scanobjectnn_c/scan_guard_20261220/20261219T213700Z_scan_guard_failed.zip`. İlk denemenin sonucu sayımlara katılmadı.

[Run] 135 ZIP girdisi, dosya yolları, CRC, yedi temel çıktı, komut ve günlük, kod baytları, çalışma kimliği, yapılandırma, girdi özetleri, blok kimlikleri ve model durumları doğrulandı. 120 satır × 6 koşul × 3 başlık × 6 ortak okuma = **12.960/12.960** skor vektörü ve 720/720 kabul kararı önceki A100 ile tam eşit. Beş ham arşiv üzerinden altı CSV tekrar üretildi. Ek olarak SciPy softmax ile ham skorlardan ayrı sayım 81/81 karşılaştırmada üç kolun doğru sayılarını verdi. 39 yerel test geçti. Önceki üreteçteki kaçış dizisi için beş uyarı sürdü. Saat 22.02 UTC'de tta-scan-pca-a100-20261219-r1 açık, üç çekirdek boş. Yeni iş başlatılmadı, tarife 9,59 CU/saat.

## Ne değişti?

[Run] Aşağıdaki oranlar **OBJ_BG eğitim satırlarına** ait. Şiddet 5'te 15 türe eşit ağırlık verdik. Her türün içinde her sınıftan eşit sayıda satır var. Temiz tarama ortalamaya girmiyor. Kaynak dondurulmuş sınıflandırıcı, sıfır temel uyarlama, sınırlı ise aynı yolun yalnız ilk SCD sonrasında yerel mesafe sınırı alan hali. PM, t20, t10 ve t0 olasılıklarının ortalaması. [Eşli sayımlar](evidence/scan_guard_20261220/paired.csv) · [Koşul ve adım](evidence/scan_guard_20261220/per_corruption.csv) · [Özet](evidence/scan_guard_20261220/summary.csv). Fark sütununda sınırlı eksi sıfır yüzde puan, köşeli parantezde nesneye göre eşli %95 bootstrap aralığı var. 10.000 çekimde her nesnenin tüm türleri birlikte tutuldu. Bunlar tek tek karşılaştırmaların aralıkları, çoklu sınama düzeltmesi yok.

### 60 nesne ve 15 bozulma

| Sınıflandırıcı ve grup | Kaynak % | Sıfır % | Sınırlı % | Fark ve aralık |
|---|---:|---:|---:|---:|
| CurveNet · 15 tür | 70,67 | 76,89 | 77,67 | +0,78 [−0,89, +2,44] |
| CurveNet · diğer 11 | 74,70 | 72,12 | 74,39 | +2,27 [+0,61, +4,24] |
| CurveNet · 4 gürültü | 59,58 | 90,00 | 86,67 | −3,33 [−7,08, 0,00] |
| DGCNN · 15 tür | 72,44 | 75,44 | 74,56 | −0,89 [−2,11, +0,33] |
| DGCNN · diğer 11 | 73,33 | 72,12 | 71,67 | −0,45 [−1,97, +1,21] |
| DGCNN · 4 gürültü | 70,00 | 84,58 | 82,50 | −2,08 [−5,00, +0,83] |
| PointNeXt · 15 tür | 63,22 | 70,89 | 71,56 | +0,67 [−1,44, +2,78] |
| PointNeXt · diğer 11 | 70,61 | 66,97 | 70,30 | +3,33 [+0,91, +5,91] |
| PointNeXt · 4 gürültü | 42,92 | 81,67 | 75,00 | −6,67 [−11,25, −2,92] |

[Run] CurveNet dört gürültü dışında 476 → 491 doğruya çıktı, kaynak 493. Kazancın dağılımı Background +4, Cutout ve Density +3'er, Rotation, Distortion RBF ve LiDAR +2'şer, Occlusion +1, Shear ve Distortion −1'er. İki türde değişim yok. Dört gürültüde 216 → 208. Upsampling −5, Gaussian −3, Uniform −1, Impulse +1. Toplam fark 900 tahminde +7. Gürültü dışındaki 11 türde kaynak açığının 17'den 2'ye inmesi, tüm türlerde veya aynı nesnelerde kaynak doğrularının korunduğu anlamına gelmiyor.

[Run] CurveNet için aşağıda kaynakta doğru olup kaybolan / kaynakta yanlış olup düzeltilen sayıları var. Background'da kaynak yalnız 16/60. İlk ağ tahmininde yine 16 doğru var ama beş kayıp ve beş düzeltme birbirini götürüyor. Sınırlı sürümün son 25 doğrusu sıfıra göre iki geri kazanım ve iki yeni düzeltme içeriyor. Daha büyük 120 nesnelik panelde Background yok. Dolayısıyla bu bulgunun ikinci ölçümü açık.

| Koşul | Kaynak doğru | İlk tahmin | İlk SCD | Sınırlı ilk SCD | Sıfır PM | Sınırlı PM |
|---|---:|---:|---:|---:|---:|---:|
| Temiz | 60 | 5 / 0 | 3 / 0 | 0 / 0 | 1 / 0 | 0 / 0 |
| Background | 16 | 5 / 5 | 4 / 6 | 2 / 9 | 3 / 8 | 1 / 10 |
| Rotation | 56 | 13 / 1 | 11 / 0 | 2 / 2 | 5 / 0 | 3 / 0 |

[Run] Temizde DGCNN 60 → 59 → 59, PointNeXt 60 → 59 → 60. Rotation'da DGCNN 53 → 50 → 50, PointNeXt 49 → 39 → 46. Sıra kaynak, sıfır ve sınırlı. Temiz başarının tavana yakın oluşu zarar ölçümünün başka dağılımlara aktarımını sınırlıyor.

### Ayrı 120 nesnede Rotation

[Run] [Nesne ve zaman bazında kararlar](evidence/scan_guard_20261220/rotation.csv). Ana soru eski 18 kaybın akıbeti. Her oran için 120 satırın tamamı kullanıldı. İki panelin H5 satır numaraları ayrık. İkinci panel önceki PCA deneyinde incelendiği için bağımsız bir doğrulama sayılmadı.

| Ağ | Kaynak | Sıfır | Sınırlı | Geri gelen | Yeni kayıp | Ek düzeltme | Kaçan düzeltme |
|---|---:|---:|---:|---:|---:|---:|---:|
| CurveNet | 108 | 94 | 103 | 10 | 1 | 0 | 0 |
| DGCNN | 101 | 97 | 104 | 9 | 3 | 1 | 0 |
| PointNeXt | 78 | 72 | 82 | 7 | 1 | 4 | 0 |

[Run] CurveNet'te kaynak doğrularından kayıp 18'den 9'a indi. Aynı dört kaynak yanlışı düzeldi. İlk tahmin 82, ilk SCD 87, sınırlı ilk SCD 101 doğru. Sınırla geri gelen on doğru kararın dokuzu ilk tahminde, onu ilk SCD'de ve altısı sınırlı ilk SCD'de yanlıştı. Sınırlı son karardaki dokuz kaybın yalnız ikisi sınırlı ilk SCD'de de yanlıştı. Önceki 18 kayıptan kalan sekizinin yedisi yastık sınıfına (11) gitti. Bunların altısında sıfır başlangıç kararı da yastıktı. Bu kesitler hatanın aradaki tüm zamanlarda sürdüğünü göstermiyor.

[Run] Rotation farkı CurveNet +7,50 [+2,50, +13,33], DGCNN +5,83 [0,00, +11,67] ve PointNeXt +8,33 [+3,33, +14,17] puan. CurveNet'in kaynak açığı toplam 14'ten 5'e indi. Diğer iki başlık bu örneklerde kaynağı geçti.

| 120 satırda grup | Kaynak | Sıfır | Sınırlı | Sınırlı − sıfır, puan |
|---|---:|---:|---:|---:|
| CurveNet · temiz | 120 | 120 | 119 | −0,83 [−2,50, 0,00] |
| CurveNet · gürültü / 480 | 286 | 431 | 426 | −1,04 [−3,33, +1,25] |
| DGCNN · temiz | 120 | 119 | 119 | 0,00 [0,00, 0,00] |
| DGCNN · gürültü / 480 | 346 | 428 | 430 | +0,42 [−2,50, +3,54] |
| PointNeXt · temiz | 120 | 119 | 118 | −0,83 [−2,50, 0,00] |
| PointNeXt · gürültü / 480 | 221 | 395 | 364 | −6,46 [−9,38, −3,54] |

[Run/Inference] Bu panelde Rotation ve dört gürültünün beş tür ortalamasında değişim sırasıyla +0,67, +1,50 ve −3,50 puan. PointNeXt'in dört gürültüdeki 31 net kaybı, 36 kaçan düzeltme, yedi yeni düzeltme, üç geri kazanım ve beş yeni kayıptan oluşuyor. CurveNet'in ilk panelde dört gürültüdeki sekiz net kaybının da ana nedeni daha az düzeltme. 75 düzeltme ve iki kayıp, 68 düzeltme ve üç kayba dönüştü. Bu ayrım, kaynağı korumanın tek başına yeterli olmadığını gösteriyor.

[Run] [Hareket ve kabul kayıtları](evidence/scan_guard_20261220/geometry.csv). 120 Rotation satırında ilk hareket noktaların ortalama %67,28'inde kısaldı. Örnek başına RMS hareket ortalaması önsel koordinatlarında 0,1654 → 0,0789. PCA kabulü 22 → 23, yalnız üç satırda kabul durumu değişti. Aynı panelde Upsampling'de noktaların %70,36'sı sınırlandı. Tüm gürültülerde PCA kabulü her nesnede aynı kaldı. Kabulün aynı kalması uygulanan dönüş açısının da aynı kaldığı anlamına gelmiyor.

### Önceki L4 ile kesişim

[Run] 60 satır × 16 koşul × 3 ağ × 2 ortak kol için önceki pilot ve tamamlayıcının doğru/yanlış dizileri aynı sıradaki A100 sonuçlarıyla karşılaştırıldı. Kaynakta 2.880 durum aynı. Sıfırda 2.878 aynı, DGCNN Upsampling ve Cutout'ta birer doğru eksik. 15 türde A100 eksi L4 doğruluk etkisi DGCNN'de −2/900 = −0,22 puan, diğer iki başlıkta sıfır. İki farklı yanlış sınıf aynı yanlış sonucunu verebildiğinden bu sayı bütün sınıf farklarını ölçmüyor. Çalışma düzeni ve cihazın katkıları birbirinden ayrılmadı. [Önceki 120 satırdaki cihaz kontrolü](scan_pca_20261219.md#a100-ile-l4-arasındaki-fark) ayrı.

[Run] [Aynı 60 satırın tarihsel L4 bağlamı](evidence/scan_guard_20261220/historical_l4.csv). CurveNet 15 türde kaynak %70,67, olağan D %67,30, yarım hareket %74,11, sıfır %76,89 ve yerel CF30 %77,00. Diğer 11 türde aynı sırayla %74,70, %66,01, %73,28, %72,12 ve %71,92. D, yarım ve CF30 üç tohumun ortalaması, diğerleri tek değerlendirme. A100 sınırlı kolu ile L4 CF30 arasındaki küçük sayısal farkı yöntem üstünlüğü olarak yorumlama.

## Karar ve sonraki deney

[Decision] Önceden belirlenen dört koşulun üçü 60 nesnelik birincil CurveNet panelinde karşılandı. Gürültü dışı 11 türün ortalaması arttı, temiz kaynak kaybı artmadı ve Rotation'da daha az doğru bozuldu. Dört gürültüdeki 73 net doğru kazancı 65'e düştüğü için son koşul karşılanmadı. Aralığın üst ucunun sıfıra değmesi, önceden tanımlı bir eşdeğerlik marjı olmadan faydanın korunduğunu kanıtlamaz. Kuralı varsayılan yapmadık. A100'de koşula bağlı 0/1/2 referans tekrarını açmadık ve ikinci bir sınır denemedik.

[Inference] Nokta hareketinin miktarı ölçülebilir bir etken. Aynı sınır bazı taramalarda bilgi kaybını azaltırken başka taramalarda düzeltme kapasitesini düşürüyor. Bu ölçüm ilk SCD sonrası müdahalenin **bütün yola** etkisini gösteriyor. Sonraki ağ tahminleri ve t50 kabulü değişebildiği için kazancın tamamını ilk sınıf kararına veya PCA'ya atfetme. Kaynak üstü bir eğitim ortalaması yayın için yeni aktarım kanıtı sağlamıyor. Bu deneyde resmî 581 tarama, ModelNet40-C ve dört saklı PointDA-10 yönü hiç kullanılmadı. Bu durum geçmişte yöntem seçimi için görülen testleri bağımsız hale getirmez.

[Plan/Open] [Planın 3. adımı](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı). Önce nesne, sahne ve eğitim çakışmasını denetle. Ardından aynı fiziksel taramayı XYZ ve LION'a veren eşli bir kontrol kaydet. Aynı üç sabit başlıkta giriş, maske, çıkış koordinat sistemi, ölçek ve örnekleme dönüşünü denetle. LION'un kodlama ve çözme işlemini tek başına ölç, sonra uyarlamayı ekle. İki önselde aynı tam sayı zamanını aynı gürültü düzeyi sayma. Sıfır başlangıcı referans olarak koru. 11 türde geri kazanım, temiz ve Rotation kaybı ile dört gürültü kazancı birlikte başka nesnelerde tekrarlanırsa koruma yorumunu güçlendir. Başlık veya bozulma bazında seçim gerektiren bir sonuç genel bir kuralı desteklemez. Tarihsel 581 karşılaştırması ve saklı aktarımlar sürüm kilidinden sonra, ModelNet40-C P1 en son.

## Arşivlerden doğrulama

[Code] Yerel çözümleme 23bb1ed. [Yeniden sayım](evidence/scan_guard_20261220/replay.py) beş ham ZIP'i okur. A100 ağacında başarısız ve başarılı denemeler ile [PCA ana arşivi](evidence/scan_pca_20261219/panel/receipt.json), eski geliştirme ağacında [pilot](evidence/scan_development_20261219/receipt.json) ve [tamamlama](evidence/scan_development_20261219/completion/receipt.json) bulunmalı. Tek kökteyse iki bağımsız değişkeni de aynı köke yönlendir. Makbuzlarda Drive ve yerel dosya yolları var. Python 3.11, PyTorch, NumPy, SciPy ve h5py ile yerelde çalışır.

```bash
pca_root="$(git worktree list --porcelain | awk '/^worktree /{p=substr($0,10)} $0=="branch refs/heads/research/scan-pca-20261219"{print p}')"
old_root="$(git worktree list --porcelain | awk '/^worktree /{p=substr($0,10)} $0=="branch refs/heads/research/scan-development-20261219"{print p}')"
SCAN_DEV_PANEL=repeat python -m knowledge.evidence.scan_guard_20261220.replay --root "${pca_root:-.}" --legacy "${old_root:-.}"
```

[Code] Son işaret `SCAN_GUARD_REPLAY_VERIFIED`. Yeniden sayım yalnız arşiv materyalini doğrular. Bu görev için kullanılan süre sınırını veya oturum kimliğini sonraki deneylere taşıma. Kullanıcının araştırmaya devam talebi kapsamında yeni fazın maliyetini, sınırlarını, çalışma kimliğini ve kurtarma adımını ayrıca kaydet. Oturumu kapatma izni yok.

[Run, 19 Aralık 2026 22.45 UTC] tta-scan-pca-a100-20261219-r1 artık Colab sunucu listesinde yok. Önceki açık tahsis kaydı 22.04 UTC'ye aitti. Ajan kapatma komutu vermedi. Nedeni bilinmiyor. Yerel r2 arşivi c5a3fe82 tekrar doğrulandı. Yeni GPU işi için tahsis ve ortam hazırlığını baştan kontrol et.

[Run, 20 Aralık 2026] Devamında [eşit toplam hareket kontrolü](scan_adapt_20261220.md) ile yerel dağıtımın katkısı ayrıştırıldı. [Önsel karşılaştırmasında](scan_priors_20261220.md) eski XYZ vektörleri birebir eşleşti. [120 satırın eksik beş türü ve L4](scan_shared_20261220.md) ile [LION işlem tekrarı](scan_scd_20261220.md) sonraki kayıtlardır. İlk hareket sınırı varsayılan yapılmadı.
