# XYZ önselinden yön ve ilk temiz tahmine müdahale

27 Aralık 2026 · [Sıra ve yetki](plans/xyz_noise_handoff_20261227.md) · [Denklem](xyz_initialization_literature_20261227.md#ikinci-aday--kaynağın-gürültü-gidericisinden-yön-almak) · [Kod](evidence/xyz_direction_20261227/direction.py) · [Çalıştırıcı](evidence/xyz_direction_20261227/worker.py)

[User report/Plan, 14.49 UTC] [Aşama 1](xyz_pairs_20261227.md) bddf977. Çiftlere özgü kazanım gösterilemedi. Kullanıcının onayladığı sırayla aşama 2 ve aynı yönü kullanan 3. kontrol. Önce yön kolları, ardından ilk düzeltme. Aynı bulut ve aynı tohumda sabit karşılaştırmaları tek süreçte hesapla. Başarıya bağlı örnek veya kol seçimi yok. Level 1 keşif pilotu. Bu aşamanın kapsamını, çizelgelerini ve katsayısını önceden seçtik.

- [Kilitli satırlar](evidence/xyz_direction_20261227/ids.json). Aynı eğitim geliştirme panelinde sınıf başına tek nesne, ModelNet40’ta 40, ScanObjectNN’de 15. Sınıf yalnız örnekleme ve doğruluk hesabında. NumPy 20261227 ve kaynak boyutu ile seçim. Doğrulama ve yeni test yok. Bütün 15 tür şiddet 5 ve temiz ayrı. CPU çekimi satır + sıra × 9840 veya 2309, süreç 20261226. Girişler, okuyucu, önsel, DGCNN'ler ve CUDA ayarları [önceki T4 ile aynı](evidence/xyz_pairs_20261227/t4/receipt.json). Kaynak ve CF9/30 tekrar çalıştırılmayacak.
- Önseli t80'de sıfır gürültüyle sorgula. İlk tahmin q, girdi y, yön d=q−y. Yarı katsayıyla q yönüne hareket, tahmin edilen gürültünün −0,5 katını ekler. On çağrıda ters işaret, aynı normda Gauss yönü, y+0,5d ön düzeltmesi, 0→40→80 iki ileri DDIM adımı ve sabit sıfır/yarım kontrolleri var. Ön düzeltme aynı SCD referansına döner. Cebirsel olarak eşdeğer iki başlangıçtaki float32 sıralama farklarını kontrol et. Inversion girişi α₀y, ileri SCD yok. Toplam maliyeti eşitlemek için inversion 2+8, yön 1+9, sabitler 10 çağrı.
- Dokuz çağrıda 1+8 ile q yönü, standart sıfır ve yarım. Her iki bütçede ayrıca sıfırdan başla, ilk q'yu SCD öncesi q+0,5d ile değiştir. Bu kol ilk ağ tahminini yeniden kullanır. Tüm kollarda SCD hedefi y, %95, gradyan 0,1/1,2 ve t0, poz/filtre/güven/PM yok. Toplam çağrı sabitlenince ters adım sayısı farklılaşır. 8/9/10 ağ çağrısı içeren ters çizelgeler sırasıyla 80,68,56,44,32,20,10,0 / 80'den sıfıra onar / 80,71,62,53,44,36,28,20,10,0. T0 çağrısı dahil. Çağrı eşitliğini güncelleme eşitliği sayma.
- 55 × 16 × 12 = 10.560 karar, 102.080 denoiser çağrısı. Gerçek gecikme için tüm zincir ve DGCNN B1. Kalibrasyon ayrı. Ölçüm hazırlanmış girdi ve ortak çekimden t0 sınıflandırma sonucuna kadar ön sorgular dahil, veri okuma hariç. Gerçek çağrı ve her yöntem için tepe ayrılan bellek tutuluyor. [Eş bütçeli karşılaştırmalar](evidence/xyz_direction_20261227/report.py). Aynı nesnenin 15 türü birlikte, 10.000 bootstrap, 20261227, nominal %95. Düzelen/bozulan, Rotation, diğer 14 ve temiz ayrı. Tek nesne/sınıf ile sınıf içi değişim ölçülemez.
- Yön iddiası için iki alanda eş norm ve ters işaret ile önceden iyi sabite (ModelNet yarım, Scan sıfır) karşı artı fark ara. Ön düzeltmeyle eşdeğer sonuç bağımsız katkı sayılmaz. İlk guidance aynı maliyette yön ve iyi sabitten iki alanda da üstünse daha geniş deney için ayır. İki bütçeyi ayrı değerlendir, bu küçük pilotla yöntem kilitleme.

[Code/Run] Üç yerel test geçti. Gerçek önsel ve iki ilk temiz eğitim girdisinde 24 zincir sonlu. Sıfır dokuz çağrıda önceki uygulamayla bütün çıktılar aynı. Yerel `result/preparation/xyz_direction_20261227/check_cpu.log`. 52 dosyalı ZIP `ffce8083858bd3102442b2e5a54e6803baa01447dee37d4c4059658d10d0a830`. 18 giriş parçası 60c5f4bd aynı boot üzerinde, sunucuda tekrar SHA denetimi. Tekrar yüklendiği düşünülen bir girdi yok.

[Plan] Yalnız aynı `tta-xyz-pairs-t4-20261227-r1`, boot 878ac13e, CLI 0.8.1. 14.49 UTC 599,07 CU, 2,17 CU/saat. Önceki blok başına maliyete göre 80–93 dk, 2,9–3,4 CU. Mevcut etkin sınır 16.26.44 UTC. Drive bağlantısı, süre, sürüm, kimlik, sonluluk, çağrı veya çıktı uyuşmazlığında dur. Çevrim içi CLI ve her blokta ayrı SHA, `MyDrive/thesis/result/xyz_direction_20261227/<UTC_kimliği>/` ve yerel hazırlık dizininde yeni ham arşiv. Kopmada aynı süreç ve dosya durumunu kontrol et. Aynı kimlikte tekrar veya üzerine yazma yok. Tamamlananları koru, kısmi ZIP'i indir. Kullanıcı ayrıca bitirme ve kapatma talimatı verene kadar VM korunacak.

[Plan, 14.50 UTC] Yerel kod 707600d. `REQUEST_TIMEOUT=120 colab exec -s tta-xyz-pairs-t4-20261227-r1 -f result/preparation/xyz_direction_20261227/20261227T145035Z_xyz_direction.py --timeout 1200`. Gönderim öncesi hücre kendi arşiv içeriğini yeniden üretti. SHA-256 `92c99958bffd7f0f040e6dce52a62dedd211d0e9f8b2c39fa7028619583bc8f1`.

[Run/Open, 14.56 UTC] Yerel PID 20850, uzak başlangıç 14.50.49 sonrasında. Programda 12 yöntem her nesnede sabit sırada. İki temiz blok indirildi, `result/preparation/xyz_direction_20261227/first_t4/20261227T145035Z_xyz_direction/`. 480 ve 180 karar, 4.640 ve 1.740 denoiser çağrısı doğrulandı. T4’te 219,29 ve 84,09 sn, tepe ayrılan 374,60 ve 375,22 MiB. Normalleştirilmiş girdi ve çekimden karara dokuz çağrı 425–436 ms ve on çağrı 470–483 ms aralığında. Süre karşılaştırmaları sabit sıradan etkilenebilir. Birincil karar tam arşiv sonrasında.

[User report/Run, 15.18 UTC, ara inceleme] Kullanıcı sonuçları sorduğunda yalnız iki alanda da biten ilk üç bozulmayı (Uniform, Gaussian, Impulse) birlikte saydık. Temiz dahil 8 blok, `result/preparation/xyz_direction_20261227/interim8/20261227T145035Z_xyz_direction/`. Özet `interim8.log`. SHA ve diziler doğrulandı. Temiz hariç 120 ve 45 girdide dokuz çağrıda sıfır 112/39, yön 105/38, ilk düzeltme 106/38. On çağrıda sıfır 112/41, yön 105/39, ilk düzeltme 104/38, inversion 110/41 doğru. Yön ve ön düzeltmenin 165 kararı aynı. Bu kısmi inceleme ile yöntem, eşik, kapsam veya süre değiştirilmedi. Üç bozulma gürültü ağırlıklı.

## Karar · aynı maliyette yön ve guidance

[Run, 16.17 UTC] [Makbuz](evidence/xyz_direction_20261227/t4/receipt.json) · [ModelNet40](evidence/xyz_direction_20261227/t4/modelnet_paired.csv) · [ScanObjectNN](evidence/xyz_direction_20261227/t4/scan_paired.csv). 707600d, 14.51.00–16.17.10 UTC. 86 dk 10 sn, bu hızla yaklaşık 3,12 CU, bakiye 596,00. 32 blok, 10.560 karar, 102.080 çağrı. T4 ve Drive ile aynı 52.975.338 bayt, SHA-256 `3306bc51d1de9f668fd94a2ad0461db2e34d9abc81b18abf38f0f0f79486f098`. Yerel `result/preparation/xyz_direction_20261227/20261227T145035Z_xyz_direction_complete.zip`. Çıkış 0, birincil CLI bitişi ve tüm girdiler, durumlar, çağrı sayıları, tekil skorlar ve tablolardan eşli farklar denetlendi. CSV'deki `partial` ortak şemada keşif kapsamı, 32 blok eksiksiz. İlk temiz çıktılar aynı. Dokuz çağrıda sıfır ve yarım, önceki T4 toplu başlığıyla 1.760/1.760 kararda aynı.

[Run] Level 1, birer eğitim nesnesi/sınıf, 40 × 15 ve 15 × 15 bozuk girdi. Aynı nesnenin bozulmaları bootstrap'ta birlikte. % doğruluk, temiz dahil değil. B1 ters zincir ve DGCNN, hazırlanan girdi ve ortak çekimden itibaren dokuz çağrı 452–454 ms, on çağrı 499–503 ms, en yüksek tahsis 499,2 MiB. Tek karar, tek tohum.

| Başlangıç veya ilk müdahale | 9 çağrı ModelNet | 9 çağrı Scan | 10 çağrı ModelNet | 10 çağrı Scan |
|---|---:|---:|---:|---:|
| Sıfır | 66,67 | 70,67 | 66,17 | 75,11 |
| Yarım | 67,33 | 69,78 | 65,83 | 69,33 |
| İlk tahmine doğru | 62,83 | 65,78 | 62,00 | 66,67 |
| İlk temiz tahmini aynı yönde düzelt | 63,17 | 66,22 | 62,00 | 67,11 |
| Ters yön | — | — | 67,67 | 76,89 |
| Eş norm rastgele | — | — | 65,83 | 72,89 |
| Ön düzeltme | — | — | 61,83 | 67,11 |
| İki ileri adımlı inversion | — | — | 66,00 | 74,67 |

[Run/Decision] Ön kayıtlı yön eksi ModelNet yarım ve Scan sıfır. Dokuz çağrıda −4,50 [−8,50, −1,00] ve −4,89 [−8,89, −1,33] puan, on çağrıda −3,83 [−7,50, −0,67] ve −8,44 [−15,11, −3,11]. Eş normlu rastgeleye karşı on çağrıda −3,83 ve −6,22. İlk guidance dokuz çağrıda önceden seçilen sabitten −4,17 ve −4,44, on çağrıda −3,83 ve −8,00 puan geride. İki hipotez de ön kayıtlı kapıyı geçmedi. Aynı matematiksel durumdaki yön ve ön düzeltme float32 sırasıyla toplam 3/600 ve 5/225 bozuk kararda ayrıştı, temizlerin tamamında aynı. Ayrı kazanım iddiası yok.

### Beklenmedik ters işaret

[Inference/Run, 16.19 UTC] **Sonradan seçilen karşılaştırma**. Ters işaret önceden eklenen kontrol. Sabitlere karşı aday sayılması ve aşağıdaki eşli farklar sonuçlar görüldükten sonra belirlendi. [ModelNet40](evidence/xyz_direction_20261227/t4/modelnet_reverse.csv) · [Scan](evidence/xyz_direction_20261227/t4/scan_reverse.csv). Sabit değerler aynı 10 çağrıda. Ters yönde ilk sorgunun öngördüğü ε'nin +0,5 katı eklenir. Bu, gözlemi ilk temiz tahminden uzaklaştırmaya karşılık gelir. Ters çizelgesi 9, sıfır ve yarım kollarınınki 10 çağrıdır.

| Ters yön eksi kontrol | ModelNet puan [nominal %95] | Düzelen / bozulan | Scan puan [nominal %95] | Düzelen / bozulan |
|---|---:|---:|---:|---:|
| Önceden iyi sabit | +1,83 [−0,17, +4,00] | 29 / 18 | +1,78 [−3,11, +8,00] | 12 / 8 |
| Eş norm rastgele | +1,83 [−0,50, +4,17] | 31 / 20 | +4,00 [−1,78, +12,00] | 16 / 7 |
| İlk tahmine doğru | +5,67 [+1,50, +10,83] | 59 / 25 | +10,22 [+1,33, +21,33] | 30 / 7 |

[Run/Inference] Önceden iyi sabite karşı Rotation +7,50 ve 0, diğer 14 +1,43 ve +1,90. Temiz %90,00 ve %100,00, fark −2,50 ve +6,67, iki alanda da tek karar. Aynı ters çizelgeli dokuz çağrılık iyi sabite karşı +0,33 ve +6,22, ek sorgu maliyeti var. Sonuçta 55 nesneden yön üstünlüğü çıkarma. Önceki seçimde görülmüş 120'şer eğitim nesnesinden **bu yön pilotuna girmeyen** 80 ModelNet ve 105 Scan ile aynı işareti yeniden ölç. Bu da geliştirme verisi. Ayırt edici ve poz deneylerinin protokolleri korunuyor.
