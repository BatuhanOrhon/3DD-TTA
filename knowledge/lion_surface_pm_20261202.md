# ModelNet40-C üzerinde LION, yüzey onaylı PCA ve geç Probability Mean

## Tam test sonucu

**[Run, 2 Aralık 2026] Point-MAE top-1 doğruluğu eski LION ile %63,71, yeni LION ile %64,44.** Testte aynı 2.468 nesnenin 15 bozulması kullanıldı. Şiddet 5, seed 0 ve her iki kolda aynı 37.020 başlangıç girdisiyle eski yöntem 23.584, yeni yöntem 23.854 doğru tahmin verdi. Yeni yöntem eski yöntemin 1.297 hatasını düzeltti ve 1.027 doğru tahminini kaybetti. Eşli net fark **+270 doğru, +0,73 yüzde puan**. Özgün nesneleri 15 bozulmalarıyla birlikte yeniden örnekleyen 10.000 bootstrap tekrarında %95 aralık **+0,47 ile +1,00 puan**. Bu aralık farklı seed'ler arasındaki değişkenliği ölçmez.

Rotasyonda doğruluk %34,20'den %57,46'ya yükseldi (844 → 1.418 doğru, **+574**). Diğer 14 bozulmada net **−304 doğru**, ortalama %65,81'den %64,93'e (**−0,88 puan**). Yeni LION toplam dört bozulmada önde. Rotasyonda 979 PCA onayı verildi. Onay verilen nesnelerde eski kola göre net +597, diğer rotasyon nesnelerinde −23 doğru görüldü. Bu alt gruplar mekanizmayı incelemeye yarar. Gürültü çizelgesi, PCA ve PM birlikte değiştiği için yalnız PCA'nın nedensel katkısı bu deneyle ayrıştırılamaz.

Yeni LION'un gerçek terminal t0 doğruluğu %63,73 (23.593 doğru). Aynı yörüngenin üç eşit softmax okuması, terminalin üzerine **261 doğru, +0,71 puan** ekledi (%95 eşli aralık +0,53 ile +0,88). Eski kolda terminal %62,31, dört okumalı PM %63,71. Daha önce yayımladığımız eski LION PM %63,72'ydi (23.590 doğru, B128). Yeni koşudaki eşli kontrol B64 ile altı daha az doğru verdi. [Tarihsel LION sayımları](evidence/lion_guidance_speed_20261107/uniform_all15_final_20261108.json)

Güncel tez baseline'ı, CloudFixer XYZ difüzyonuyla aynı Point-MAE üzerinde %71,76 PM ve %70,87 terminal vermişti. Yeni LION ile fark **−7,33 puan** (23.854'e karşı 26.567 doğru). İki arşivdeki 15 bozulma dosyası, etiket dosyası ve Point-MAE checkpoint'i aynı SHA-256 değerlerine sahip. XYZ satırı ayrı koşudan gelir. LION içi karşılaştırmada başlangıç latentleri ve gürültü de ortaktır. [XYZ referans sayımı](evidence/cloudfixer_surface_four_20261128/recount.json)

### Bozulma bazında top-1

Her satır 2.468 nesne içerir. Son satır yüzdeler için 15 bozulmanın aritmetik ortalamasını, son sütunda toplam PCA onayını gösterir.

| Bozulma | Eski LION PM (%) | Yeni LION PM (%) | Fark (puan) | Yeni LION t0 (%) | Tarihsel XYZ PM (%) | PCA uygulanan nesne |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 80,27 | 76,94 | -3,32 | 75,61 | 89,30 | 10 |
| gaussian | 79,86 | 76,50 | -3,36 | 74,96 | 89,87 | 7 |
| background | 30,31 | 29,74 | -0,57 | 29,05 | 36,35 | 16 |
| impulse | 79,78 | 77,92 | -1,86 | 76,82 | 90,11 | 19 |
| upsampling | 84,20 | 83,63 | -0,57 | 83,10 | 89,14 | 8 |
| distortion_rbf | 64,34 | 62,76 | -1,58 | 61,79 | 74,47 | 38 |
| distortion_rbf_inv | 66,61 | 65,32 | -1,30 | 64,10 | 76,70 | 36 |
| density | 72,69 | 73,10 | +0,41 | 72,24 | 78,28 | 23 |
| density_inc | 85,62 | 85,58 | -0,04 | 85,37 | 86,14 | 25 |
| shear | 65,44 | 67,22 | +1,78 | 66,73 | 69,57 | 162 |
| rotation | 34,20 | 57,46 | +23,26 | 57,09 | 58,87 | 979 |
| cutout | 73,18 | 72,65 | -0,53 | 72,61 | 81,69 | 21 |
| distortion | 65,40 | 66,53 | +1,13 | 65,60 | 71,92 | 100 |
| occlusion | 40,84 | 39,79 | -1,05 | 40,32 | 41,57 | 57 |
| lidar | 32,86 | 31,40 | -1,46 | 30,55 | 42,46 | 64 |
| **15 bozulma ortalaması** | 63,71 | 64,44 | +0,73 | 63,73 | 71,76 | 1565 |

### Süre ve arşiv

Tek NVIDIA A100-SXM4-40GB üzerinde ortak hazırlık, yörünge ve Point-MAE okumaları dahil eski LION **111,62 ms/nesne**, yeni LION **123,25 ms/nesne** sürdü. Bunlar B64 ve her bozulmadaki son B36 için toplam sürenin örnek sayısına bölümüdür. Yeni yöntemin süre farkı +11,63 ms (+%10,42). Ortak hazırlık 370,23 saniye, hazırlık hariç eski ve yeni kollar sırasıyla 3.761,83 ve 4.192,48 saniye sürdü. Terminal sayımı aynı yörüngeden gelir. Ayrı terminal çıkarım süresi ölçülmedi.

Drive'daki ham arşiv `MyDrive/thesis/result/lion_surface_pm_20261202/lion-surface-20261202T085225Z.zip` (40.297.418 bayt). SHA-256 `ad5be5e05b6b3651551a74caac291fa5ce8de732b9104add3c5347604b7a2160`. Arşiv yerel makineye indirildi. ZIP CRC, 585 blok makbuzu, 37.020 bozulma/nesne kimliği ve etiketi doğrulandı. İki yöntemin kaydedilmiş logit ve tarihsel GPU kararlarıyla doğruluk CSV'leri yeniden üretildi. Eşli sayım hem deneyin kaynak sürümüyle hem de entegrasyon dalındaki 15/40 sınıf destekli doğrulayıcıyla aynı çıktı. [Sayım ve süre CSV'si](evidence/lion_surface_pm_20261202/comparison.csv) · [Doğrulama kaydı](evidence/lion_surface_pm_20261202/verification.json) · [Eşli analizi tekrarlayan kod](evidence/lion_surface_pm_20261202/paired_recount.py)

## Deney tasarımı ve tarihli çalıştırma kayıtları

[User report/Decision, 2 Aralık 2026] Amaç güncel t50 PCA, adım gürültüsü ve geç PM'yi eski LION proximal N8 koşusuna taşımak. Tarihsel Point-MAE/ModelNet40-C ortak paydasında seed 0, şiddet 5, 15 × 2.468 ID. Aynı başlangıç latentleri ve gürültü ile eski N8 ve yeni yörünge eşli ölçülür. Eski tam referans %63,7223. Yeni kol sekiz geçiş, τ=0,1, tutulan oran 0,95 ve üç eşit softmax okuması içerir. CF'nin 80/70/.../0 gürültü oranları LION'un en yakın yerel sigma/alpha değerlerine eşlenir. T50 karşılığında decode edilen temiz geometride PCA, gözlemde yüzey onayı uygulanır. Kabul edilen dönüş yerel XYZ, epsilon XYZ ve SCD referansına aktarılır. Dördüncü latent bileşeni ve global style korunur. Terminal LION çizelgesinin sıfır indeksinden nihai temiz okumadır.

[Operator] Dal `experiment/lion-surface-pm-20261202`, temel `d56293c`, yeni oturum ailesi `tta-lion-surface-pm-a100-20261202-rN`. `colab new -s … --gpu A100`, kanonik 1, aynı VM'ye yeniden bağlanma, 2, Drive, 3–10. Sonra gerçek checkpoint ve rota smoke'u, kalibrasyon ve tam çiftli çalıştırma. Geçmiş tek kol 3.971 s B128, kurulum ve iki kol dahil tahmini 4–8 aktif A100 saati, önceki standard tarife ile yaklaşık 33–65 CU, ilk aktif süre sınırı 10 saat. Belleğe göre kalibre edilmiş aynı batch ve RNG her iki kolda. Hata, süre sınırı veya hash uyuşmazlığında sonuçlar korunur. Tamamlanan blokların ID ve veri SHA denetimi ile devam edilir. Drive hedefi `MyDrive/thesis/result/lion_surface_pm_20261202`. Ham kararlardan iki PM, gerçek terminal, bozulma bazında doğruluk ve süreler yeniden sayılır. Kapatma ayrıca kullanıcıya aittir.

[Code] Her iki kolda LION ağırlığı `807f6732…` (raw, EMA kapalı) ve Point-MAE `507e0bbf…`; XYZ arşivindeki Point-MAE dosyasıyla aynı SHA-256. Normalizasyon, 2.048 noktaya tarihsel yeniden örnekleme, 3,3885 ölçek ve eksen dönüşü, encoder ve gürültü ortaktır. PCA onayı için özgün bozuk noktalar aynı LION koordinat sistemine taşınır; enterpolasyonla eklenen noktalar normal kestirimine girmez. Başlangıç, kodlama ve gürültü hash'leri bloklarda saklanır. Tarihsel kontrolde gerçek GPU float32 dört-okuma PM; adayda GPU ve CPU float64 üç-okuma PM denetlenir. Sınıflandırma girdisi ters eksen dönüşü, bounding-box normalizasyonu ve FPS1024 sonrası oluşur.

| XYZ indisi | LION indisi | Hedef σ/α | Gerçek σ/α |
|---:|---:|---:|---:|
| 80 | 67 | 0,230750 | 0,231494 |
| 70 | 58 | 0,200981 | 0,202017 |
| 60 | 49 | 0,171593 | 0,172770 |
| 50 | 40 | 0,142537 | 0,143705 |
| 40 | 31 | 0,113727 | 0,114759 |
| 30 | 22 | 0,085141 | 0,085838 |
| 20 | 13 | 0,056725 | 0,056730 |
| 10 | 5 | 0,028469 | 0,029988 |
| 0 | 0 | 0,003162 | 0,010001 |

[Open] Her iki öncülün en düşük desteklenen pozitif gürültüsü farklıdır. Terminal her birinin kendi sıfır indeksindeki temiz kestirimdir. Tek eşli kol karşılaştırması, gürültü çizelgesi, PCA ve PM değişikliklerinin birlikte etkisini ölçer. Tarihsel XYZ Point-MAE sonucu 26.567/37.020 (%71,76); iki yöntem arasındaki bağımsız rastgele çekimler ve geometri ön işlemleri korunmuştur. Kaynaklar: [güncel baseline](current_baseline.md), [checkpoint denetimi](evidence/cloudfixer_surface_four_20261128/setup_and_drive_audit.json).

[Code] Çalıştırıcı `scripts/run_lion_surface_pm.py`, tam sayım ve arşiv `scripts/archive_lion_surface_pm.py`. Blok başlangıç çekimi seed 0 + 1.000 × bozulma sırası + 10 × blok sırası; boyut A100 ısınması ve hız/bellek kalibrasyonuyla kilitlenir. Eski ve yeni kollar aynı blokları kullanır. Bozulma, 0–2.467 ID, etiket, PM girdisi olan tüm logitler, PCA açısı, blok süreleri ve bellek ölçülür. Ayrı arşiv doğrulayıcı SHA-256, CRC, blok makbuzları, ID/etiket ve ham sayımlardan CSV'leri denetler.

[Run, yerel CPU] İki yeni örnekleyici doğrulaması ve sentetik tam arşiv sayımıyla birlikte ilgili pytest seçkisinde 44 test geçti. Sahte denoiser ile dokuz gerçek indeks, t20/t10/terminal okumaları, dördüncü bileşenin korunması ve tek tek olasılıkların ortalaması doğrulandı. Sentetik 37.020 kararın arşivi yeniden sayıldı; değiştirilmiş ID makbuzu reddedildi. Bunlar GPU doğruluğu ölçümü değildir.

[Operator, 08:06 UTC] Sekiz hizmet reddinden sonra `tta-lion-surface-pm-a100-20261202-r9` tahsis edildi. Standart NVIDIA A100-SXM4-40GB, ilk hücre ve Conda yeniden bağlantısında aynı Linux boot kimliği `0084a60a-f1c1-4209-a6d9-f66dc9bdc90c`. Dokuzuncu istekteki A100 atamasının gözlenen ek tüketim hızı saatte 8,16 CU. 10 kurulum hücresinin her birinin kaynak metni notebook ile bire bir karşılaştırıldı. 129 ilgili CPU testi geçti. Çalıştırılacak kaynak `b1e6d263acc2af37434c1b5c0ca2bf66024b7921`, paket SHA-256 `10dae0a1562b5c8fef621e4840fc9a93c214db7797a6b6a4021e5fc488a18544`, çıktı kimliği `lion-surface-20261202T075446Z`.

[Operator, 08:10 UTC] Hücre 2, izin verilen fastrlock istisnasıyla tamamlandı. Kaynak paket Colab VM'ine yüklendi. CLI, kullanıcı onayı için tarayıcıyı açtı (`drive_auth_needed`). Fiziksel Drive bağlama, hücre 3–10 ve gerçek CUDA ölçümleri bu kayıtta beklemededir. İzin sonrası yerel operatör `result/preparation/lion_surface_pm_20261202/consent_then_run.py` kurulumu sürdürecek. Tam ölçüm için geçerli kaynak paketi ve tamamlanmış blok SHA/ID doğrulaması gerekir.

[Operator, 08:20 UTC] İkinci Drive yetkilendirmesi 08:19:49 UTC'de kabul edildi. CLI `Mounted at /content/drive` bildirip 0 koduyla kapandı. Aynı VM'de `Path('/content/drive').is_mount()` denetimi geçti; Contents API, `MyDrive/thesis/dataset/modelnet40_c.zip` dosyasını listeledi. Kalan kanonik adımlar üçüncü hücreden sürdürüldü.

[Run/Operator, 08:52 UTC] On hücre ve CUDA/native doğrulaması geçti; ModelNet40-C arşivi, LION ve Point-MAE ağırlıkları Drive'dan kopyalandı. İlk başlatıcıda `dev` dalının `models/lion.py` yükleyicisi `use_ema=False` parametresini kabul etmedi. 20 kilitli varlığın SHA-256 denetimi geçti; puanlanmış blok sayısı sıfırdı. İlk Drive klasöründe başarısız çıkış ve stdout korundu. Aynı kaynak commit'indeki `models/` Python dosyaları (LION ve iki PVCNN sarmalayıcısı dahil) kaynak arşivine alındı. Yeniden başlatmada bu üç modülün gerçek yükleme yolları ve SHA-256 değerleri denetlenir. Yeni arşiv `161c5c43032c9487637dbb1cda1dc35729e9a8fb0551893c012594c87493aa52`, ayrı çıktı klasörü `lion-surface-20261202T085225Z`. Aynı A100, seed, test manifesti ve ilk aktif süre sınırı kullanılıyor.

[Run/Operator, 08:55 UTC] Gerçek ağırlıklarla eşli CUDA smoke geçti. Drive'dan okunan config'de Point-MAE, 20 kilitli varlık, N8, native indeksler 67/58/49/40/31/22/13/5/0 ve A100 40 GB doğrulandı. Seçilen B64'te ölçülen kalibrasyon hızı iki kol toplamında 4,50 örnek/s; 26.413.629.440 bayt ayrılmış CUDA bellek. İlk bloklar özgün ID'ler, logitler ve SHA makbuzlarıyla kaydedildi.
