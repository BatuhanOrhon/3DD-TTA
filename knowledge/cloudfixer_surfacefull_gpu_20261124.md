# Point2Vec ile tam ModelNet40-C, yüzey onaylı t50 PCA

[User report/Decision, 29 Kasım 2026] Aşağıdaki kararlar 24 Kasım Point2Vec çalışmasına aittir. Dört ek sınıflandırıcıdaki tam sonuçların ardından kullanıcı yüzey onaylı adayı yeni tez baseline’ı seçti. [Güncel karar](current_baseline.md) · [Dört sınıflandırıcının bulguları](cloudfixer_surface_four_models_20261128.md#tam-test-sonucu)

[User report/Decision, 24 Kasım 2026] Kullanıcı, 512 nesnelik kararın ardından yöntemi tüm test nesnelerinde ayrıca ölçmeyi istedi. Önceki pilotta her bozulmayı koruma ölçütü geçilmedi. Bu yeni tanımlayıcı tam değerlendirme eski kararı değiştirmez ve baseline seçimi yapmaz.

[Code/Open] ModelNet40-C severity 5, yazarın tüm 2.468 test ID’si × 15 bozulma = 37.020 karar, clean hariç, seed 2, B1. Point2Vec SHA 6c1d4884…, XYZ prior b64841d0…, donmuş N8/K80 SCD + geç üçlü PM, t50 yüzey onaylı PCA. Adayın bilimsel kaynağı f44dc30, doğrulanan kaynak paketi a05b3f378f17… ve doğrulama arşivi a273d78157fa… . Aynı ID/bozulma/seed/RNG, etiket, SHA ve ayarlar doğrulandıktan sonra 512×15=7.680 önceki sonuç kullanılır. Kalan 29.340 aday GPU’da hesaplanır. Önceki iki farklı seed ve seed 0 keşif çalışmaları kapsam dışında. Tarihsel tam baseline ve CloudFixer tablolarıyla her bozulmada PM ve terminal karşılaştırılır. Eski referanslarla rastgele çekim sırası farklıdır. İlk 512 ve kalan 1.956 nesne ayrı da raporlanır.

[Run plan] Bir A100, bu çalışma adına tta-surfacefull-a100-20261124-rN. 06:33 UTC başlangıç envanterinde aktif oturum yok, bakiye 378,00 CU. 10 kanonik kurulum hücresi, aynı VM restart kontrolü, Drive mount, Point2Vec/XYZ CUDA smoke ve kaynak kontrolü, ardından feedback_surface_full. Kurulum ve tam tarama birlikte yaklaşık 3,5–5 saat, tahmini 24–45 CU (6,73–8,88 CU/saat), 10 tahsis saati / yaklaşık 89 CU üst sınır. Her dört örnekte değişmez Drive bloku, yerel grup kopyası, son ZIP geri indirme ve CRC/SHA, tam ID ve tahmin sayımı. Uyuşmayan kaynak, örnek, etiket, smoke veya bütçede dur ve kontrol et. Kesintide kaynak ve oturum sahipliğini doğrula, aynı bilimsel kapsamın eksik bloklarını tamamla. Drive MyDrive/thesis/surfacefull_20261124, yerel result/modelnet40_c/surfacefull_20261124, operatör ve günlükler result/preparation/surfacefull_20261124. Dal experiment/surfacefull-20261124 (başlangıç 80b6df5). Kullanıcının GPU işi bitince kapatma talimatı bu deneyin devamı için de uygulanır.

[Code/Artifact] Uzak GPU bütçe sınırı da dahil çalıştırılacak kaynak d81c748 ve research.zip SHA-256 e1c144aeb994467bd50eb4f22a3b89670ef42932ce37c64a71e08d451dc5541c. Tam taramanın yeni giriş yolu kaynak SHA’sı sabit pilot ZIP’ini doğrular, önceki olumsuz kararı aynen saklar. Model, veri, yüzey seçici, SCD ve PM kaynakları pilotla birebir karşılaştırıldı. Orijinal veri etiketleri, RNG, her bloğun SHA’sı ve her satırda 512 ayrı ID üzerinden toplam 7.680 seed 2 tahmini yerelde doğrulandı. Tam rapor indirildiğinde yeniden kullanılan her kaydın pilotla içerik eşitliği de kontrol edilecek. 258 CPU testi geçti. [Doğrulama kaydı](evidence/surfacefull_20261124/pilot_reuse.json)

[Run/Open, 06:58 UTC] İlk 13 tahsis denemesinde aktif A100 oluşmadı. Yüksek bellek isteklerine Colab kapasite hatası verdi. Standart A100 için 120 saniyelik ve ardından yalnız tahsis isteğine uygulanan 360 saniyelik HTTP okuma süresi doldu. Zaman aşımlarında ayrı sunucu envanterleri kontrol edildi. Hesap 378,00 CU ve 0,00 CU/saat. Tahsis operatörü A100 bekliyor. Kurulum, Drive onayının ardından devam ve son arşiv doğrulaması için denetleyiciler hazır.

## Şu ana kadarki çıkarımlar

[Run] Aynı donmuş Point2Vec sınıflandırıcısıyla 512 ayrı nesne × üç seed panelinde Rotation PM %46,09 → %64,58 (+18,49 puan, 284 düzelme, sıfır kayıp); all-15 %73,90 → %75,14 (+1,24 puan); clean %91,34. Karşılaştırmadaki tek yöntem farkı, t50 denoiser çıktısına önerilen PCA dönüşünü ham nokta bulutunun yerel yüzey normalleri desteklediğinde kabul etmekti. B1 gecikmesi all-15 medyanında %2,16, p95’te %1,10 arttı. Rotation’ın kendi p95 artışı %6,68. [Eşli sonuçlar, belirsizlik ve 15 bozulma](cloudfixer_surface512_gpu_20261123.md#512-nesnede-doğrulama-sonucu)

[Inference] Diğer 14 türün ortalamasındaki +0,01 puan, dokuz türde gözlenen −0,07 ile −0,33 puan arasındaki düşüşü gizliyor. En büyük net kayıplar Background’da beş, Cutout’ta dört tahmin. Rotation dışındaki 35 doğru→yanlış geçişinin 15’i tek bir nesnede, tamamı dokuz ayrı nesnede görüldü. Hatalı yüzey onayının nedeni henüz belirlenmedi. Donmuş SCD + PM tez baseline’ı olarak kaldı. [Nesne düzeyi sayım](evidence/surface512_20261123/affected_objects.json)

[Decision/Open] Tam kümenin %20,75’i önceki seed 2 ölçümlerinden karşılanıyor. Yeni 1.956 nesnedeki sonuçlar ve tüm 2.468 nesnenin doğrulukları ayrı raporlanacak. Tarihsel CloudFixer ve baseline aynı nesneleri kullanıyor ancak rastgele çekim sıraları farklı. Tam küme ve pilot kısmen örtüştüğü için bunlar bağımsız doğrulamalar sayılamaz. [Arşiv eşlemesinin kanıtı](evidence/surfacefull_20261124/pilot_reuse.json)

[Run, 07:12 UTC] On dokuzuncu A100 tahsis isteği de sonuçsuz kaldı. Sunucu envanteri 0 aktif oturum, 0,00 CU/saat ve güncel bakiye 978,00 CU bildirdi. Tam küme için yeni GPU tahmini bu anda sıfırdı.

[User report/Run, 07:26 UTC] Kullanıcının talebiyle otomatik tahsis, kurulum zinciri, deney yürütücüsü, izleyici ve sonuç sonrası kapatma süreci sonlandırıldı. 28. isteğin yerel istemcisi de kapandı. Sunucuda 0 aktif oturum ve 0,00 CU/saat doğrulandı. Tam taramada yeni GPU kaydı oluşmadı. Kullanıcının sonraki talebi, yüksek sistem RAM’li A100, standart A100 ve gerekirse L4 sırasıyla tek seferlik manuel tahsistir.

[Run, 07:30 UTC] Manuel yüksek sistem RAM’li A100 (r29), standart A100 (r30) ve L4 (r1) isteklerinin üçüne de Colab `Service Unavailable` yanıtı verdi. Her başvurudan önce ve son istekten sonra sunucu envanteri boştu. Son kontrolde 0 aktif oturum, 0,00 CU/saat ve 978,00 CU bakiye vardı. Otomatik süreçler kapalıdır.

[Run, 15:42 UTC] 0.7.4 ile yapılan ek manuel standart/yüksek RAM A100 ve L4 denemeleri `Service Unavailable` döndürdü. Kullanıcının isteğiyle yerel araç kendi uv ortamında `uv tool upgrade google-colab-cli` ile güncellendi. `colab version` 0.8.0 bildirdi. Boş sunucu envanterini takiben 0.8.0 ile gönderilen aynı tip L4 isteği başarılı oldu. Bu görev adına ayrılan oturum `tta-surfacefull-l4-20261124-r3`, sunucu `gpu-l4-s-ass1a1-1bkbi503rc5q2`, Standard L4, 1,94 CU/saat. Güncellemenin başarının nedeni olup olmadığı bu iki denemeyle ayrıştırılamıyor. Otomatik tahsis kapalı. Kullanıcının Drive onayı ve L4 ortam/model doğrulaması tam taramadan önce gelir. Bu aşamada tam testte yeni ölçüm yoktur.

## 24 Kasım, High-RAM A100 ve Drive geçişi

[User report/Run] Kullanıcı tam deneyi High-RAM A100’e atadı ve diğer iki oturumun kapatılmasını istedi. L4 r3 ve standart A100 r33 bilimsel kayıt üretmeden kapatıldı. Sunucu envanterinde yalnızca `tta-surfacefull-a100-20261124-r34` kaldı. Uç nokta `gpu-a100-hm-ass1c0-3esttahj5vu4e`, GPU NVIDIA A100-SXM4-80GB, VRAM 80 GiB, sistem RAM 167,05 GiB, hesap kullanım hızı 8,88 CU/saat. Devir anında Jupyter 0 kernel ve 0 bağlantı bildirdi. Colab CLI 0.8.0 üzerinden bu makineye bağlanıldı. Deney dalı `experiment/surfacefull-20261124`. Cihaz ve kapatma kayıtları yerelde `result/preparation/surfacefull_20261124/manual/` altında r33 ve r34 dizinlerinde tutuluyor.

[Run] r34 Drive onayından sonra `/content/drive` mount ve KNN wheel doğrulandı. Önceki pilot arşivi 51.753.848 bayt ve SHA-256 a273d78157fa9e45a2aa841c541ae8cfc4929b9d3c345aea3283ee3379bab807. İlk kurulum hücresi aynı VM’de Conda restartına ulaştı. Bu kayıt anında yeni bilimsel tahmin yok.

[Decision/Open] Kullanıcı donanımda batch_size kalibrasyonu istedi. Her bozulma için sınıflandırıcı yüklenmişken boş/toplam VRAM, en yüksek tahsis ve senkronize örnek/saniye ölçülecek. Eşleşen nesne ve seed ile denoiser giriş gürültüsü ve üç FPS çekimi korunacak. PM, her probun sınıfı, t50 kararı, poz ve üç logit dizisi B1 referansına göre kontrol edilecek. Sonuçlar dört nesnelik Drive bloklarında saklanacak. Kurulum, kalibrasyon ve çalışma için toplam üst sınır 10 saat. Kullanıcı 37.020 satır ve arşivler doğrulandıktan sonra r34’ün kapatılmasını istedi.

[Code/Run] Donanım profilleme ve B1 ile eşdeğerlik kontrolü deney dalının `2a682d9` sürümünde. r34 için research.zip SHA-256 `9aaec4cf7554473aec4e91453ef33abec158631bbc91bdbfe2de297d43bfb6ab`. Bu paketin manifestiyle doğrulanan yeniden kullanım sayısı 15×512’dir. Yerelde proje test klasöründe 1.152 test geçti ve iki test atlandı. Tüm depo kökünden test toplamada üçüncü taraf Hydra ve derlenmiş CUDA modülleri yerel macOS ortamında eksikti. GPU/native kabulü gerçek VM’deki 10. hücreye bağlı. r34 operatörü sırasıyla kurulum, dağıtım, kayıtların geri yüklenmesi, smoke ve tam testi yürütür. Arşivleri ve satırları doğrulayınca Drive’ı flush ederek yalnız r34’ü kapatacak süreç bağlandı.

[Run, 16:35 UTC] r34’te 10 kanonik hücre tamamlandı. Conda yeniden başladıktan sonra Drive yeniden doğrulandı. Hücre 2’de yalnız bilinen fastrlock wheel hatası ertelendi. CUDA 12.1, Torch 2.1.2+cu121 ve 15 bozulma dizisi denetlendi. CUDA tensörü, FPS, KNN, Chamfer ve EMD testleri geçti. PyTorch GPU’ya 85.094.825.984 bayt toplam bellek bildiriyor. Point2Vec ve denoiser kaynak/ağırlık dağıtımı başladı. Yerel yürütücü ff4060a bağlantı düşerse aynı işin sunucu kaydını kontrol ediyor. [Kurulum ve kaynak kaydı](evidence/surfacefull_20261124/r34_setup.json)

[Run, 16:58 UTC] Altı örneklik smoke arşivi Drive’dan indirilip tekrar sayıldı. Önceki pilotla model ve sayısal ortam kimliği eşleşti. İlk tam deneme, B1 geri dönüşünde Python kapsam hatasıyla ilk bloktan önce durdu. Başarısız arşiv Drive ve yerelde korunuyor. Düzeltme f45ae24, çalışan GPU ortamı ve smoke kullanılarak ayrı kaynak dizinine yüklendi. Yeni research.zip SHA-256 6cabef864122f5737f3f18780f49df4d948d6e83da27e14058fed6a595ce76ee. Yalnız yürütücü dosyasının içeriği değişti. Donmuş çıkarım bileşenleri ve 7.680 arşiv kaydı yeniden doğrulandı. Çalışan tam taramada Background için sekiz gerçek örnekte B1/B2/B4/B8 sırasıyla 3.91, 5.27, 5.85, 6.46 örnek/saniye. B2/B4/B8 logit eşdeğerlik toleransını aşınca B1 seçildi. Drive’da dört nesnelik blokların yazımı doğrulandı. Bu aşama tam accuracy sonucu vermez. [Ölçümler ve arşiv SHA değerleri](evidence/surfacefull_20261124/r34_first_blocks.json)

## Tam test sonucu

[Run] Rotation PM %48,06 → %64,95 (+16,90 puan). All-15 PM %74,95 → %76,34 (+1,39 puan). CloudFixer all-15 %77,24. Diğer 14 bozulmanın 3 tanesinde adayın PM doğru sayısı tarihsel baseline’ın altında kaldı.

| Bozulma | CloudFixer | Baseline terminal | Baseline PM | Aday terminal | Aday PM | Aday PM − baseline PM (puan) |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 90,96 | 90,11 | 90,44 | 90,44 | 90,52 | +0,08 |
| gaussian | 91,57 | 90,24 | 90,84 | 90,64 | 91,37 | +0,53 |
| background | 76,09 | 64,75 | 65,32 | 64,42 | 64,26 | -1,05 |
| impulse | 91,57 | 91,65 | 91,94 | 91,49 | 91,53 | -0,41 |
| upsampling | 89,06 | 90,19 | 90,11 | 89,83 | 90,19 | +0,08 |
| distortion_rbf | 80,75 | 78,89 | 79,38 | 78,28 | 80,02 | +0,65 |
| distortion_rbf_inv | 83,43 | 81,28 | 81,97 | 81,65 | 82,13 | +0,16 |
| density | 79,34 | 79,74 | 79,66 | 80,67 | 80,47 | +0,81 |
| density_inc | 87,76 | 86,99 | 86,91 | 87,24 | 87,12 | +0,20 |
| shear | 78,97 | 75,53 | 75,89 | 76,30 | 76,94 | +1,05 |
| rotation | 69,49 | 47,33 | 48,06 | 64,38 | 64,95 | +16,90 |
| cutout | 81,44 | 85,98 | 85,25 | 85,29 | 85,17 | -0,08 |
| distortion | 78,69 | 75,97 | 76,34 | 76,99 | 77,39 | +1,05 |
| occlusion | 41,17 | 40,96 | 41,37 | 41,45 | 41,82 | +0,45 |
| lidar | 38,37 | 40,44 | 40,84 | 40,92 | 41,21 | +0,36 |
| all15 | 77,24 | 74,67 | 74,95 | 76,00 | 76,34 | +1,39 |

[Run] 7.680 pilot kaydı ve 29.340 yeni kayıt tam sayıldı. Drive ve yerel ZIP aynı SHA-256 değerine sahip. UTC 2026-11-24T19:38:35.053613+00:00 itibarıyla r34 kapalı. [Ham arşiv kimlikleri, batch seçimleri ve kapanış](evidence/surfacefull_20261124/r34_closed.json) · [Bozulma, terminal/PM ve iki nesne grubunun ham sayımları](evidence/surfacefull_20261124/full_comparison.json)

[Decision] Tarihsel CloudFixer ve baseline aynı nesneleri kapsıyor. Rastgele çekim sırası adaydan farklı. Tam test tanımlayıcı karşılaştırmadır.

[Run/Decision] Aday PM toplamda 513 ek doğru tahmin getirdi. Bunların 417’si Rotation’da, 96’sı diğer 14 türde toplam net kazançtır (+0,28 puan). 12 türde artış görüldü. Background’da 26, Impulse’da 10, Cutout’ta 2 doğru tahmin kaybedildi. Her bozulmanın doğruluğunu koruma ölçütü geçilmedi. Tez baseline’ı mevcut SCD + Probability Mean olarak korundu. Adayın Rotation PM doğruluğu, ilk kez ölçülen 1.956 nesnede 1.275/1.956 (%65,18), önceki 512 nesnede 328/512 (%64,06). Aday PM, kendi terminaline göre all-15’te net 126 ek doğru tahmin getirdi (+0,34 puan).

[Run] A100-SXM4-80GB üzerinde 15 bozulmanın her birinde B1, B2, B4 ve B8 denendi. B2–B8 referansla sayısal eşdeğerlik denetimini geçemedi ve 15 türde B1 seçildi. Yeni 29.340 nesne-bozulmada senkronize çıkarım medyanı 247,99 ms, p95 352,44 ms, hız 3,88 örnek/saniye ve en yüksek PyTorch tahsisi 554,46 MiB oldu. Bu süreye Drive yazımı ve veri hazırlığı dahil değildir. Tam test karşılaştırmasında baseline zamanlaması tekrar ölçülmedi. [Bozulma bazında hız, VRAM, eşdeğerlik ve batch ölçümleri](evidence/surfacefull_20261124/r34_batch_profiles.json)

[Run] Kapanış 24 Kasım 22.38 Türkiye saati. Kapatma sonrası Colab sunucusu 0 aktif oturum, 0,00 CU/saat ve 937,77 CU bakiye bildirdi. Oturumun çalışması sırasında gözlenen hesap tüketim hızı 8,88–10,99 CU/saat aralığındaydı.
