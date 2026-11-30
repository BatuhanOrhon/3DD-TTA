# Yüzey onaylı XYZ pilot parametre taraması — 29 Kasım 2026

**54 geometri ve geometri başına 204 PM kuralı tarandı.** Ayrı 96 nesne, 15 bozulma ve iki seed'de mevcut N8/K80/t50 baseline %69,24, geliştirmede seçilen N6/K100/t50 %68,86 aldı. Eşli fark −0,38 puan (%95 GA −1,17 ile +0,39). [Ayrık doğrulamanın model ve bozulma tabloları](#ayrık-doğrulama-ve-baseline-kararı) · [11.016 ayarın sıralaması ve 27 kontrollü SCD/PCA hücresi](#tam-geliştirme-taraması).

[User decision] Amaç, ModelNet40-C'de DGCNN, CurveNet, PointNeXt ve Point-MAE top-1 doğruluklarının eşit ağırlıklı ortalamasını yükselten ortak ayarı bulmak. Kullanıcı pilot taramayı, gerekirse ikinci A100'ü ve Drive'a artımlı yazmayı istedi. Başlangıç ortak dalı 8b6fbc126c5fb2fead86134cd881a045f9fa5f92. Model ve veri kimlikleri önceki [dört model koşusundaki](cloudfixer_surface_four_models_20261128.md) ile aynı. XYZ prior b64841d0, dört sınıflandırıcı e9eb118c / 1288beba / 4c9c6dea / 507e0bbf.

[Design] Şiddet 5. Geliştirmede Rotation, Background, Gaussian, Density, Cutout ve LiDAR kullanılır. Nesne ID'leri etiketlerden, tahminlerden ve başarı durumundan bağımsız olarak belirlenir. 64 geliştirme ve bunlardan ayrık 96 doğrulama nesnesi, önceki özel PCA/surface pilot ID'leri hariç. Dört modelin her biri aynı nesne ve aynı geometriyi görür. Geliştirme seed 0, doğrulama seed 0 ve 1. B1. Eşit nesne sayılarıyla önce her model ve bozulmanın doğruluğu, sonra bunların eşit ortalaması. Tek bir global ayar seçilir. Geliştirme pilotunun optimumu ve tüm veri kümesinin optimumu farklı iddialardır. ModelNet40 test ailesi önceki çalışmalarda kullanıldı.

Önceden belirlenen arama, merkezde mevcut baseline, tek etken kontrolleri ve dengeli iki seviyeli kesirli faktöriyel taramayı içerir. N, K, proksimal SCD gücü ve kırpma oranı, PCA zamanı, açı sınırları, özdeğer aralığı, iki yarının toleransı, yüzey merkez/komşu sayısı ve onay eşiği denenir. Her adayın beş son okuması (dört ara + terminal) arşivlenir. İkili/üçlü/dörtlü geç olasılık ortalaması ve terminale iki ağırlık veren geç üçlü ortalama aynı logitlerden hesaplanır. Baseline için birincil okuma son üç eşit ağırlıktır. En yüksek geliştirme doğru sayısı kazanır. Eşitlikte baseline geometrisi, ardından daha az ters adım, sonra manifest sırası; okuma sırası geç üçlü, ikili, dörtlü, ağırlıklı üçlü. Kazanan ve baseline, ayrık 96 nesnede tüm 15 bozulmada iki seed ile eşli karşılaştırılır. Aynı geometri kazanırsa tek arşivden iki okuma hesaplanır. Sonuçlar model, bozulma ve seed başına verilir. Fark için özgün nesne üzerinden eşli bootstrap. Varsayılan baseline bilimsel karar sonrasına kadar korunur.

| Ayarlanabilir parametre | Mevcut değer | Pilot değerleri |
|---|---:|---|
| Ters difüzyon adımları N | 8 | 6, 8, 12 |
| Başlangıç zaman indeksi K | 80 | 60, 80, 100 |
| SCD proksimal gücü τ | 0,10 | 0,05, 0,10, 0,20 |
| SCD'de tutulan oran | 0,95 | 0,90, 0,95, 0,98 |
| PCA adımının K içindeki konumu | 0,625 → t50 | 0,50, 0,625, 0,75. En yakın yerel zaman adımı kullanılır. |
| En küçük PCA açısı | 5° | 3°, 5°, 8° |
| En büyük PCA açısı | 30° | 22°, 30° |
| En küçük özdeğer aralığı | 0,05 | 0,025, 0,05, 0,08 |
| İki yarının açı toleransı | 10° | 6°, 10°, 14° |
| Yüzey yama merkezi sayısı | 256 | 128, 256, 384 |
| Merkez başına komşu sayısı | 16 | 12, 16, 24 |
| Yüzey onayı için en düşük skor farkı | 0,015 | 0,008, 0,015, 0,025 |

Toplam 32 geometri, bir merkez, 12 tek etken kontrolü, ikili kombinasyonları dengeli kapsayan 16 koşul ve üç hedefli etkileşimden oluşur. Aynı olasılık ortalaması dört kaynak modele uygulanır. [Tüm parametre kombinasyonları ve nesne ID'leri](../cfgs/surface_grid_20261129.json)

[Planned] Görev dalı experiment/surface-grid-pilot-20261129. Sahip olunan ilk oturum ailesi tta-surface-grid-a100-20261129-rN. Önceki B1 dört-model süresi yaklaşık 1,01 nesne/s, burada beş okuma vardır. En çok 32 × 64 × 6 = 12.288 geliştirme yörüngesi, ardından en çok 2 × 96 × 15 × 2 = 5.760 doğrulama yörüngesi. Kurulum ve yazmalarla tahmini toplam 6–11 A100 saat, tarihsel 6,73–10,99 CU/saat ile yaklaşık 40–121 CU. Toplam 12 aktif A100-saat operasyonel sınırı (yaklaşık 81–132 CU); gerçek hız smoke ile güncellenecek. İlk GPU'nun ölçülen kalan geliştirme süresi 6 saati aşarsa, ikinci A100'ün kurulum maliyeti dahil zaman kazancı pozitifse ve toplam bütçeye sığıyorsa ayrı aday shard'ları kullanılabilir. Her çalıştırma öncesinde tam manifest ve çalışacak kaynakların hashleri kaydedilir.

[Recovery] Yeni VM başına on hücreli kanonik kurulum, cell1 sonrası aynı VM doğrulaması, Drive izni, native CUDA/veri/checkpoint doğrulaması ve eski sampler ile B1 eşlik testi uygulanır. Her sekiz özgün ID'de Drive'a ham logit, ID, etiket, seed, konfigürasyon ve SHA-256 kayıt edilir. Ayrık shard'lar aynı birimi yazmaz. Yeni VM yalnızca doğrulanmış kayıtları atlar. Farklı kaynak/veri kimliği, kalıcı SHA uyuşmazlığı, sayısal sorun veya baseline eşlik kaybında bilimsel çalışma durur. Oturum kapanırsa aynı manifest ve kalıcı sonuç klasörüyle yeni A100'de sürdürülür. Kapatma kullanıcının ayrı iznine bağlıdır.

Yerel hazırlık result/preparation/surface_grid_20261129/. Drive MyDrive/thesis/result/surface_grid_20261129/. İşçi python -m scripts.run_surface_grid, tarama manifesti cfgs/surface_grid_20261129.json. Başlangıçta Colab CLI 0.8.0, sıfır aktif tahsis, bakiye 795,32 CU. İlk A100 bilimsel sonuçları ve gerçek süre bekleniyor.

## Arşivden ölçülen başlangıç

[Run, 29 Kasım] Tarihsel dört-model ham arşiv SHA-256 `bf77bc366e00e3aa0b6ec03cfaa9f3f49b0d577653507368e5bf57276e822968`. Blok SHA değerleri ve geç üçlü PM'nin arşivlenmiş kararları bire bir doğrulandı. Aşağıdaki kapsam 64 geliştirme nesnesi × 6 bozulma × 4 model, şiddet 5, seed 0. Arşiv üç logit içerdiği için geç dörtlü PM yeni koşuda ölçülür.

| Geç olasılık ortalaması | Doğru / 1.536 | Dört modelin ortalaması |
|---|---:|---:|
| Son üç, eşit | 978 | %63,67 |
| Son iki, eşit | 973 | %63,35 |
| Son üç, terminalin ağırlığı iki | 974 | %63,41 |

Aynı 64 nesnede t50 PCA Rotation'da 31, LiDAR'da 4, Cutout'ta 2, Density'de 1 kez kabul edildi. Gaussian ve Background'da hiç kabul edilmedi. Altı bozulma eşit ağırlıklı. [Model ve bozulma bazında tam sayımlar](evidence/surface_grid_20261129/archived_development.json).

## Tekrar çalıştırma ve doğrulama

[Code] Bilimsel kod `15a569905ee663da0c4fa166808f87a98cd3629a`. 28 dosyalık dağıtım ZIP SHA-256 `83421af8b4c215c00e3b1f7baa6f3b8959a1b5f882118d9e2392454ba8c72d3c`. Manifest SHA-256 `8e20cf691eccc21f0189ae1c183cab27575d564ad6aedcf32940a89a25c8a230`. Model yükleyicisi, XYZ sampler, yüzey normali ve PCA referans kodu tarihsel dört-model kaynağıyla aynı. 229 hedefli CPU testi geçti. İki shard'ın toplam 1.536 geliştirme bloğu üzerinde çakışmadığı, blok yazımında kesintiden sonra devam, kaynak/nesne/seed değişikliğinin reddi ve sentetik logitlerden seçim ile doğrulamaya kadar tüm yol test edildi.

İki geliştirme işçisi kullanıldığında `--shards 2 --shard 0` ve `--shards 2 --shard 1` ayrı oturumlara atanır. Tek A100'de de aynı iki iş ardışık yürür. Her sekiz nesne fiziksel Drive bağlama yolunda `MyDrive/thesis/result/surface_grid_20261129/campaign/blocks/` altına ve denetim kayıtlarına yazılır. Aynı kaynak ve manifestle yeniden başlatılan işçi, bozuk veya farklı blokları kabul etmez. Tüm adaylar bitince `analysis/selection.json` sabitlenir. Doğrulama `analysis/summary.csv`, `analysis/per_corruption.csv` ve `analysis/validation_results.json` üretir. A100 çalışma sınırı bilimsel süreçleri kapsar. Sonrasında açık tutulan VM'nin Colab tüketimi ayrı izlenir.

[Operator/Open] İlk A100 tahsis isteği 16:13 UTC'de gönderildi. İlk sekiz deneme `Service Unavailable` döndürdü. Bu sekiz denemede VM tahsisi veya yeni geometri sonucu oluşmadı. Başarısız tahsis kayıtları `result/preparation/surface_grid_20261129/allocations.jsonl` içinde.
## Sabit geometride ek PM ağırlık taraması

[Design, arşivden yeni ağırlıklar ölçülmeden önce] Aynı t50 geometri için t20/t10/t0 sınıf olasılıkları üzerinde 0,1 aralıklı, negatif olmayan ve toplamı bir olan 66 ağırlık üçlüsü ile eşit üçlü (1/3, 1/3, 1/3) taranır. Geliştirme nesneleri, altı bozulma ve dört modelin eşit ağırlıklı hedefi ana deneyle aynıdır. Eşit doğru sayısında eşit üçlüye Öklid mesafesi en küçük olan, mesafe de eşitse t20 ve ardından t10 ağırlığı en küçük olan kazanır. Kazanan dosyaya mühürlendikten sonra doğrulama için ana deneyin seçim ve doğrulama nesneleri ile önceki PCA pilot nesneleri çıkarılır. Kalan ID'ler `SHA256(surface-grid-weights-holdout-20261129:<ID>)` ile sıralanır ve ilk 128 alınır. Bu nesnelerin 15 bozulmasında arşivde bulunan seed 0 ile kazanan ve mevcut eşit üçlü eşli ölçülür. Bu bölüm ana geometri taramasının dört PM seçeneğini veya ayrık 96 nesnesini değiştirmez.

[Run/Decision] 67 üçlü arasında tek geliştirme kazananı **t20/t10/t0 = 0,50 / 0,40 / 0,10** oldu. Eşit PM 978/1.536 (%63,67), kazanan 986/1.536 (%64,19), fark +0,52 yüzde puan. Ağırlıklar sabitlendikten sonra 128 ayrık nesnede tüm 15 bozulma ve dört modelde 7.680 karar değerlendirildi. Eşit PM 5.752/7.680 (%74,90), aday 5.732/7.680 (%74,64), fark −0,26 puan. Nesne bazında eşli bootstrap %95 aralığı [−0,48, −0,05] puan. Aday 23 yanlışı düzeltti, 43 doğruyu bozdu. Bu sabit geometri ve seed 0 pilotuna göre baseline'da eşit geç üçlü PM korunuyor. Bu bulgu yeni geometrilerin sıralamasını belirlemez.

| Model | Eşit geç üçlü PM | 0,50 / 0,40 / 0,10 | Fark (puan) |
|---|---:|---:|---:|
| DGCNN | %72,66 | %72,66 | 0,00 |
| CurveNet | %75,57 | %75,26 | −0,31 |
| PointNeXt | %76,77 | %76,51 | −0,26 |
| Point-MAE | %74,58 | %74,11 | −0,47 |
| Dördünün ortalaması | %74,90 | %74,64 | −0,26 |

Her model için payda 128 × 15 = 1.920. [Geliştirme sıralaması](evidence/surface_grid_20261129/weight_ranking.csv) · [Sabitlenen ayar ve ayrı ID listesi](evidence/surface_grid_20261129/weight_selection.json) · [Doğrulamanın tüm model ve bozulma sayımları](evidence/surface_grid_20261129/weight_validation.json).

[Run/Operator, 17:03 UTC] İlk 30 A100 isteği yüksek ve standart RAM seçeneklerinde `Service Unavailable` döndürdü. Colab sunucu envanterinde aktif oturum yoktu, kullanım 0,00 CU/saat, bakiye 795,32 CU idi. Yeni 32 geometri için kabul edilmiş blok sayısı sıfırdı. Yerel tahsis işlemi ayrık `screen` içinde izlemeye devam ediyor. VM alındığında Terminal üzerinden Drive onayı açılır. Hazırlık doğrulanınca yerel izleyici geliştirme shard'larını, seçim kilidini ve doğrulamayı sırayla yürütür. `result/preparation/surface_grid_20261129/allocations.jsonl`, `operator_screen.log` ve `supervisor_state/` canlı durum kayıtlarıdır.

[Integration] Bilimsel kod, kayıtlı konfigürasyon, CPU sonuçları, testler ve araştırma notları `origin/thesis-integration` üzerinde `fe7a599906c8ef0825679a594d520d83c177b3f3` sürümünde. Ek PM testi dahil 230 hedefli test geçti. Geçici Colab kurulum araçları, ham veri ve ağırlıklar çalışma dizininde tutuldu.

## Ortak SCD, PCA ve PM taraması

[User decision/Code] Kullanıcı 29 Kasım'da PM ile birlikte gradient-free SCD ve yüzey onaylı PCA parametrelerinin ortak puanlanmasını ve uzun taramanın oturumlara bölünebilmesini belirtti. İlk GPU bilimsel bloğundan önce ortak manifest kaydedildi. İlk planın 32 geometrisinin her biri dört PM kuralıyla eşleşiyordu. Arşivdeki 67 ağırlık deneyi tek geometriye aitti.

| Parametre grubu | Ortak taramanın kapsamı |
|---|---|
| Gradient-free SCD | τ = 0,05 / 0,10 / 0,20; iki yönde tutulan eşleşme oranı = 0,90 / 0,95 / 0,98. N = 6 / 8 / 12 ve başlangıç K = 60 / 80 / 100 önceki tasarımda kapsanır. |
| PCA | N8/K80'de t40, t50, t60 × üç τ × üç tutma oranı tam 27 hücre. Diğer koşullarda yerel zamanlar t30, t38, t45, t53, t75 ve t83'ü de kapsar. Açı alt/üst sınırları, özdeğer aralığı, iki yarının uyumu, yüzey merkezi ve komşu sayıları ile onay marjı ilk tasarımdaki değerlerle değişir. |
| PM | Her geometride son 1–5 yerel okuma, son üç için 0,1 aralıklı üçlü ağırlıklar, eşit ve terminali iki ağırlıklı okumalar. Softmax sıcaklığı 0,75 / 1 / 1,5. Tek okumanın argmax kararı sıcaklıkla değişmediği için eşdeğer kurallar bir kez sayılır. |

İlk 32 geometriyle 27 kontrollü hücrenin beşi ortaktır. Böylece 54 ayrı geometri × 204 ayrı PM = 11.016 geometri–okuma çifti değerlendirilir. 204 PM, her bozulmuş nesne ve geometri için hesaplanan tek yörüngenin beş okumasını paylaşır. Adaylar arasından geliştirme verisinde en yüksek dört-model ortalamasını seçmek, 11.016 denemenin getirdiği seçim yanlılığına açıktır. Ayrık 96 nesnenin 15 bozulması ve seed 0/1 üzerinde yalnızca kilitlenmiş aday ve baseline puanlanır. Asıl karşılaştırma bu paneldeki eşli fark ve nesne bazlı güven aralığıdır.

[Code/Recovery] Bir geometri altı bozulmanın tümünde bitirildikten sonra işçi sıradaki geometriye geçer. Ham blok sekiz nesnede bir Drive'daki kampanyaya yazılır. Adayın tamamlanan her bozulması için `campaign/progress/<aday>/<bozulma>.json` ve SHA-256 kaydı yazılır. Bu dosya kapsanan bozulmaları, model başına paydayı, 204 PM'nin dört modelde birikimli doğru sayılarını ve adayın tamamlanma durumunu bildirir. Kısmi sayımlar, aynı bozulma kapsamına göre karşılaştırılır. Kesinti sonrası doğrulanmış bloklar tekrar kullanılarak aynı ara sonuçlar üretilir. Tam geliştirme bitince tek aday ve okuma kilitlenir.

[Operator] r48, 17:38:52 UTC'de standart A100-SXM4-40GB olarak tahsis edildi. Hızı 8,16 CU/saat, Drive bağlama ve aynı VM'de Conda yeniden bağlantısı doğrulandı. Kurulum sırasında bilimsel kaynak yenilendi. Tahmini iş yükü 20.736 geliştirme yörüngesi ve en çok 5.760 doğrulama yörüngesidir. Önceki ölçümlere göre kurulum ve puanlama dahil yaklaşık 9–16 A100 saati, r48 tarifesiyle yaklaşık 73–131 CU. İlk çalışma dilimi için 12 saat sınırı korunur. Daha uzun bir işte kalan bloklar sonraki çalışma diliminde aynı bilimsel kimlikle devam edebilir. Durdurma süresi bilimsel işçiyi sınırlar; açık bırakılan VM ayrıca tüketim yapabilir.

[Code/Verification] Manifest SHA-256 `21920cc6aee304cd4a28f47978fc6218d3d18559c4483897d2041157c7df177c`; bilimsel sürüm `5553304b49547f532fe2d4cf5ceb87f6476f6346`; dağıtım ZIP SHA-256 `75bc8882ffe1a3bd2ca6832e37b841d8b5d9b319c72250bb2b8b3052f7f67e4c`. Hedefli 235 CPU testi geçti. Arşivdeki geç üçlü PM'nin geliştirme sayımı öncekiyle aynı 978/1.536 sonucu verdi. [54 geometri, 204 ağırlık ve sıcaklık kuralı, nesne ID'leri](../cfgs/surface_grid_joint_20261129.json)

[Run, 18:27 UTC] On kurulum hücresi, dört kaynak modelin varlık kontrolleri ve gerçek A100'de tarihsel Rotation kabul/veto kontrolü geçti. İlk geliştirme işçisi 18:26 UTC'de başladı. Sekiz özgün nesne × dört kaynak model × beş okuma × 40 sınıf içeren ilk ham blok fiziksel Drive'dan bağımsız olarak tekrar indirildi ve SHA-256 doğrulandı. Blok süresi 12,24 saniye. Tam tur süre hesabında diğer geometri ve bozulmaların ölçümleri hâlâ gerekli. [İlk doğrulanmış GPU blok kaydı](evidence/surface_grid_20261129/first_joint_gpu_block.json)

[Run, 18:28 UTC] İlk tamamlanan bozulmada 64 Rotation nesnesi, dört model ve 204 PM kuralı için birikimli doğru sayıları fiziksel Drive'dan geri alındı. Eşit geç üçlü PM, sırasıyla DGCNN 47, CurveNet 51, PointNeXt 44 ve Point-MAE 43 doğru verdi. Tarihsel üç okumanın her biri dört modelde eski sayımlarla bire bir eşleşti. Bu, altı bozulmalı geliştirme pilotunun yalnız Rotation bölümüdür. [204 okumanın ara sayımı](evidence/surface_grid_20261129/first_joint_corruption_progress.json)

## r48 kesintisi ve kaldığı yerden devam

[Run, 29 Kasım 18:47 UTC] r48, ilk geliştirme shard'ı çalışırken Colab sunucu envanterinden kayboldu. Kullanım 0,00 CU/saat ve bakiye 786,47 CU olarak gözlendi. Önceki bakiye 795,32 CU idi. Sağlayıcı kesintinin nedenini bildirmedi. Yerel kopyada **95 doğrulanmış blok** var. Baseline'ın altı bozulmadaki 48 bloğu tam, K60 adayının 47 bloğu mevcut. 760 nesne–bozulma–geometri yörüngesinin (4 model × 5 okuma) ham logitleri korundu. Tüm bu blokların SHA, seed, nesne ve sınıf kimlikleri, kampanya ve işçi kaynağı yeniden doğrulandı.

[Run/Partial] Seed 0, geç üçlü eşit PM. Ortak 376 nesne–bozulma çiftinde K80/t50 baseline 965/1.504 (%64,16), K60/t38 adayı 958/1.504 (%63,70). Eşli fark −0,47 puan, 46 onarım ve 53 kayıp. Diğer beş bozulmada 64, LiDAR'da 56 ortak nesne var. N8 sabitken başlangıcın değişmesi, yerel PCA ve geç okuma zamanlarını da değiştiriyor. Background'da 91→71, Rotation'da 185→191 doğru. Tam baseline altı bozulmada 978/1.536 ile önceki arşive bire bir uyuyor. Arama devam ediyor. [Eşli ara sayım, parametreler ve blok kimliği](evidence/surface_grid_20261129/r48_interruption_recount.json).

[Operator/Plan] Ölçülen 1,540 saniye/yörünge ile kalan 2.497 geliştirme bloğu yaklaşık 8,54 A100-saat, doğrulama ise kazananın geometrisine göre yaklaşık 1,23–2,46 A100-saat. Kurulum ve Drive aktarımı bu hesapların üstüne gelir. Kullanıcının devam talebiyle tekil kimlikli iki yeni A100 isteniyor. Biri dev0'ı doğrulanmış bloklardan sürdürür, diğeri dev1'in ayrık adaylarını çalıştırır. r48'e ihtiyatlı 70 dakika kaydedildi. İlk 12 A100-saatlik dilimde iki VM'ye kurulum dahil en çok 5 saat 20'şer dakika ayrıldı. Tamamlama için gerekirse ikinci dilim, kalan iş üzerinden yeniden hesaplanır. Mevcut ölçüm ve iki yeni kurulumla birlikte bütün çalışma için 13–16 A100-saat tahmini geçerlidir. Karma A100 tarifesinde kaba toplam tüketim 106–176 CU. Her yeni VM'de Drive erişimi hesap sahibinin onayını gerektirir. Canlı atama, onay ve tamamlanma kanıtları yerel `result/preparation/surface_grid_20261129/joint_recovery/` altındadır.

[Operator, 19:10 UTC] İkinci shard için r74 standart 40 GB A100 tahsis edildi. 8,16 CU/saat. Hücre 1 sonrası aynı VM doğrulaması ile hücre 2 tamamlandı ve Drive onayı açıldı. Birinci shard için tahsis isteği sürüyor. `result/preparation/surface_grid_20261129_recovery_primary/` ve `..._recovery_secondary/` tahsis/kurulum kayıtlarını, ana hazırlık dizinindeki `joint_recovery/` ise bütçe ve bilimsel devam kayıtlarını taşır. Aynı bilimsel kaynak ile en çok 16 toplam A100-saat (12 + kalan kayıtlı iş için en çok 4) ayrıldı. Süre, iki VM aktifken ikisine de ve tekrar kurulumlara yazılır. Tek VM bulunursa öteki tahsis döngüsü duraklatılıp aktif atama olmadığı sunucudan doğrulandıktan sonra kullanılmayan süre aynı çalışmaya aktarılabilir. Yeni yürütücü, işçinin ürettiği gerçek blok çıktısını aktif Colab hücresine iletir. r48'in kapanma nedeni bilinmiyor.

## Altı bozulmada tamamlanan ilk dört geometri

[Run, 29 Kasım] ModelNet40-C şiddet 5, seed 0. Her sütunda aynı 64 nesne × 6 bozulma var. İlk dört model sütunu eşit ağırlıklı geç üçlü PM ile model başına 384 karardaki doğru sayısıdır. Son sütun aynı geometride 204 PM arasındaki en yüksek geliştirme puanıdır. Eşitlikler manifest sırasına göre çözülür.

| N / K / gerçekleşen PCA zamanı / SCD gücü | DGCNN | CurveNet | PointNeXt | Point-MAE | Geç üçlü PM, dört model | Geometri içinde en iyi PM |
|---|---:|---:|---:|---:|---:|---|
| 8 / 80 / t50 / 0,10 (mevcut baseline) | 234 | 239 | 265 | 240 | 978/1.536 (%63,67) | Son dört eşit, 987/1.536 (%64,26) |
| 8 / 60 / t38 / 0,10 | 231 | 237 | 266 | 235 | 969/1.536 (%63,09) | Son üç %50/%40/%10, 977/1.536 (%63,61) |
| 6 / 80 / t53 / 0,10 | 235 | 245 | 263 | 249 | 992/1.536 (%64,58) | Son üç %40/%10/%50, 993/1.536 (%64,65) |
| 8 / 80 / t50 / 0,05 | 232 | 238 | 258 | 245 | 973/1.536 (%63,35) | Yalnız terminal, 986/1.536 (%64,19) |

Dört satırda tutulan oran 0,95. Son sütundaki PM'lerde sıcaklık 1. Aynı geç üçlü PM ile N6/K80, baseline'a göre +14 doğru (+0,91 puan), N8/K60 ise −9 doğru (−0,59 puan) verdi. N6/K80'in +14 doğrusunun model katkıları sırasıyla +1, +6, −2 ve +9. Ters adım sayısı veya başlangıç zamanı değiştiğinde PCA ve geç PM okumalarının gerçekleştiği zamanlar da değişti. Ayrık doğrulama 54 geometrinin taranması ve geometri ile PM seçiminin kayda alınması sonrasında başlar. [Tam K60 eşli ham sayımı](evidence/surface_grid_20261129/r48_first_two_full_geometries.json) · [N6 için 204 PM kuralının birikimli sayımı](evidence/surface_grid_20261129/n6_development_progress.json)

[Run/Recovery] r74 üstünde ilk 95 blok için 224 dosya Drive'dan doğrulandı. Yerel kopyaya göre eksik sekiz LiDAR nesnesi de Drive'da bulundu. Böylece yukarıdaki K60 karşılaştırması altı bozulmada 384 eşli örneğin tümünü kapsıyor. 46 karar düzeldi, 55 karar bozuldu. Rotation +6, Background −20, Gaussian +1, Density +1, Cutout +4 ve LiDAR −1 doğru. N6 ve K60 sonuçları geliştirme paneline aittir.

[Run, 20:20 UTC] İki A100 farklı adayları çalıştırıyor. r89 (80 GB, saatte 10,99 CU), r74 (40 GB, saatte 8,16 CU) ile aynı baseline eşlik testini geçti. r89, iki işçiden alınan 159 blok ve 17 ara sayımın 368 dosyasını doğruladı. Önceki r48 koşusundan kendi işine ait 102 bloğu (816 nesne–geometri–bozulma) geçerli bulup atladı. Tutulan oran deneyindeki ilk eksik Rotation bloğunu 48. konumdan yazdı. N8/K80/t50'de yalnız SCD gücünü 0,10'dan 0,05'e indirince eşit üçlü PM 5 doğru kaybetti (−0,33 puan). Yerel canlı CSV, her geometrinin altıncı bozulması doğrulandıkça 12 geometri parametresini, dört model sonucunu ve 204 kural içindeki en yüksek geliştirme puanını içerir. Dosya yolu `result/modelnet40_c/surface_grid_joint_20261129/gelistirme_ara_sonuclari.csv`. [r89 devam kaydı ve ham SHA](evidence/surface_grid_20261129/r89_first_resumed_block.json) · [SCD gücü 0,05 için 204 PM sonucu](evidence/surface_grid_20261129/tau005_development_progress.json)

## On iki parametre için tek değişkenli kontroller

[Run, 29 Kasım 21:12 UTC] Baseline ve on iki tek değişkenli kontrolün 624 ham bloğu yeniden okundu. Her geometri için 384 nesne–bozulma çifti, dört model ve 1.536 karar var. 204 PM × dört model × 13 geometri için 10.608 doğru sayısı Drive'ın tam geometri kaydıyla eşleşti. Tablodaki farklar, onarımlar ve kayıplar mevcut baseline ve aynı eşit geç üçlü PM ile kıyaslanır. Son sütun her satırda 204 PM'nin en yüksek doğru sayısıdır.

| Kontrol | Sabit PM doğru / 1.536 | Fark (puan) | Onarım | Kayıp | Rotation doğru farkı / 256 | En iyi PM doğru / 1.536 |
|---|---:|---:|---:|---:|---:|---:|
| Mevcut XYZ N8/K80/t50 | 978 | 0,00 | 0 | 0 | 0 | 987 |
| Ters adım sayısı 8 → 6 (PCA t53) | 992 | +0,91 | 32 | 18 | +3 | 993 |
| Başlangıç K80 → K60 (PCA t38) | 969 | −0,59 | 46 | 55 | +6 | 977 |
| SCD gücü 0,10 → 0,05 | 973 | −0,33 | 27 | 32 | −3 | 986 |
| SCD tutulan oran 0,95 → 0,90 | 975 | −0,20 | 25 | 28 | −1 | 984 |
| N8/K80 üzerinde PCA t50 → t40 | 977 | −0,07 | 1 | 2 | −2 | 986 |
| En küçük açı 5° → 3° | 978 | 0,00 | 0 | 0 | 0 | 987 |
| En büyük açı 30° → 22° | 943 | −2,28 | 1 | 36 | −36 | 951 |
| En küçük özdeğer aralığı 0,05 → 0,025 | 981 | +0,20 | 3 | 0 | +3 | 989 |
| İki yarı arasındaki açı toleransı 10° → 6° | 968 | −0,65 | 0 | 10 | −10 | 977 |
| Yüzey merkezi sayısı 256 → 128 | 978 | 0,00 | 0 | 0 | 0 | 987 |
| Merkez başına komşu sayısı 16 → 12 | 978 | 0,00 | 0 | 0 | 0 | 987 |
| Yüzey onay marjı 0,015 → 0,008 | 977 | −0,07 | 0 | 1 | 0 | 988 |

N8/K80'de maksimum açı sınırını daraltınca Rotation'daki 36 kayıp, LiDAR'da bir onarım görüldü. Özdeğer eşiğini gevşetmek Rotation'da üç kararı düzeltti. Merkez ve komşu sayısını ayrı ayrı azaltmak ve alt açı sınırını gevşetmek, bu panelde sabit PM'nin hiçbir doğru/yanlış kararını değiştirmedi. N6/K80'in altı bozulmadaki net doğru farkları Rotation +3, Background +3, Gaussian +2, Density −3, Cutout +3 ve LiDAR +6. Her etki, burada sabit tutulan diğer parametrelerin değerlerine bağlıdır. [Bozulma farkları, model sayımları ve ham blok dizininin SHA-256 değeri](evidence/surface_grid_20261129/development_single_factor_recount.json)

[Run/Operator, 22:28 UTC] Geliştirme sırasında Drive'da sekiz nesnede bir ham blok, her bozulma sonunda 204 kuralın doğru sayısı ve tamamlanan geometri sayısı arttıkça Türkçe CSV saklanır. CSV dosyaları `MyDrive/thesis/result/surface_grid_20261129/gelistirme_ara_sonuclari/` içindedir. İsimler tamamlanan geometri sayısını, 54 hedefini ve içeriğin SHA-256 değerini taşır. 28 tam geometrili ilk CSV Drive'dan okunup yerel 7.372 baytla bire bir eşleştirildi. 39 sütunda adayın tüm ayarları, dört modelin eşit üçlü PM sonuçları ve geometri içindeki en iyi PM bulunur. [İlk okunabilir Drive tablosunun teslim kaydı](evidence/surface_grid_20261129/first_readable_drive_snapshot.json)

[Estimate, 21:15–22:10 UTC] İki A100 aynı anda faturalandırılıyor. Ölçülen süre yaklaşık 12 saniye/sekiz nesne. 22:10 UTC'de 1.303/2.592 geliştirme bloğu bitmişti. Geliştirmenin 30 Kasım yaklaşık 00:26 UTC'de sona ermesi bekleniyor. Geometri değişirse kayıtlı tek-GPU eşli doğrulama yaklaşık 2,4–2,5 saat sürer. Bu sırada iki VM açık kalırsa kurulum, geliştirme, doğrulama, aktarım ve CPU kontrolü dahil toplam 16,8–17,6 A100-saat tahmin ediliyor. Geometri aynı kalırsa yaklaşık 14,4–15,1 A100-saat. Gerçek süre ve son ücret tahsis/kapanışa göre değişir.

## Tam geliştirme taraması

[Run, 30 Kasım] İki A100 2.592 bloğu bitirdi. 20.736 nesne–bozulma–geometri yörüngesinden yeniden hesaplanan 54 × 204 = 11.016 ayarın sıralamasında en yüksek doğruluk 997/1.536 (%64,91). İki geometride toplam beş PM kuralı bu puana ulaştı. Altı adımlı N6/K100/t50 ve kayıtlı ilk PM kuralı olan eşit geç üçlü, önceden belirlenen eşitlik sırasının ilk adayı. Güncel baseline 978/1.536 (%63,67). +19 doğru (+1,24 puan), 77 onarım ve 58 kayıp. Model başına doğru sayıları DGCNN 234→235, CurveNet 239→250, PointNeXt 265→265 ve Point-MAE 240→247. Rotation −5, Background +24, Gaussian 0, Density −4, Cutout +3 ve LiDAR +1. Her bozulmada 256, her modelde 384 karar var.

Adayın SCD gücü 0,20, tutulan oranı 0,90 ve yerel PCA zamanı t50. Açı aralığı 8°–30°, en küçük özdeğer aralığı 0,025, iki yarının toleransı 6°, yüzeyde 384 merkez, merkez başına 24 komşu ve onay marjı 0,008. PM son üç okumanın eşit ağırlıklı olasılık ortalaması, sıcaklık 1. İkinci geometri N12/K100/t50 ve geç ikili PM ile aynı doğru sayısına ulaştı. Ardışık adım sayısı ve manifest sırası tek bir doğrulama adayı belirler. [Dört modelin eşli sonuçları](evidence/surface_grid_20261129/development_winner_matched.json) · [54 geometrinin tüm ayarları ve PM sonuçları](evidence/surface_grid_20261129/development_by_geometry.csv)

### N8/K80 sabitken SCD gücü, tutulan oran ve PCA zamanı

Her hücre, 1.536 kararda sırasıyla **eşit geç üçlü PM / aynı geometride en iyi PM** doğru sayısını verir. Bu 27 hücrede diğer PCA, SCD ve yüzey ayarları mevcut baseline ile aynıdır.

| SCD gücü | Tutulan oran | PCA t40 | PCA t50 | PCA t60 |
|---:|---:|---:|---:|---:|
| 0,05 | 0,90 | 966 / 977 | 968 / 980 | 970 / 981 |
| 0,05 | 0,95 | 971 / 982 | 973 / 986 | 973 / 985 |
| 0,05 | 0,98 | 974 / 977 | 979 / 981 | 979 / 981 |
| 0,10 | 0,90 | 973 / 982 | 975 / 984 | 975 / 985 |
| 0,10 | 0,95 | 977 / 986 | 978 / 987 | 980 / 989 |
| 0,10 | 0,98 | 974 / 986 | 973 / 981 | 976 / 983 |
| 0,20 | 0,90 | 978 / 989 | 978 / 986 | 979 / 987 |
| 0,20 | 0,95 | 980 / 993 | 980 / 992 | 980 / 993 |
| 0,20 | 0,98 | 967 / 977 | 967 / 978 | 966 / 976 |

N8/K80 ile eşit geç üçlü PM en çok 980/1.536, geometriye göre seçilen PM en çok 993/1.536 doğru verdi. En iyi PM ile 993, SCD gücü 0,20 ve tutulan oran 0,95 olduğunda hem t40 hem t60'ta görüldü. Tüm ayarların en yüksek geliştirme puanı 997. Aynı dört modelin ham logitlerinden bağımsız sayım ile altı bozulmaya ait birikimli 264.384 model/kural sayısı ve 11.016 çiftin tam sıralaması doğrulandı. [Bağımsız yeniden sayım ve sıralamanın SHA-256 değeri](evidence/surface_grid_20261129/independent_development_recount.json)

## Ayrık doğrulama ve baseline kararı

[Run, 30 Kasım 03:05 UTC] Önceden kayıtlı hedef DGCNN, CurveNet, PointNeXt ve Point-MAE'nin eşit ağırlıklı ModelNet40-C doğruluğu. 64 geliştirme nesnesinden ayrık 96 nesnenin 15 bozulması (şiddet 5) ve seed 0/1 üzerinde, kayıtlı aday ve mevcut baseline aynı r89 A100'de karşılaştırıldı. Her model için 2.880, her bozulma için 768 ve toplam 11.520 eşli karar var. Resmî seçim kaydının SHA-256 değeri `7be7210f1c3fee1e442a110bfd221106232ffb1a9c89ecb3b72bf9419b96e580`. İki yöntem için 5.760 yörünge ve 720 ham blok tamamlandı.

| Kaynak model | Baseline doğru | Aday doğru | Baseline (%) | Aday (%) | Fark (puan) | Onarım | Kayıp |
|---|---:|---:|---:|---:|---:|---:|---:|
| DGCNN | 1937 | 1928 | 67,26 | 66,94 | −0,31 | 114 | 123 |
| CurveNet | 2077 | 2055 | 72,12 | 71,35 | −0,76 | 94 | 116 |
| PointNeXt | 2060 | 2028 | 71,53 | 70,42 | −1,11 | 80 | 112 |
| Point-MAE | 1903 | 1922 | 66,08 | 66,74 | +0,66 | 121 | 102 |
| Dört modelin ortalaması | 7977 | 7933 | 69,24 | 68,86 | −0,38 | 409 | 453 |

Adayın eşli farkı −0,38 puan, %95 güven aralığı −1,17 ile +0,39 puan. 10.000 bootstrap tekrarı özgün nesneler üzerinden yapıldı; bir nesnenin iki seed'i, 15 bozulması ve dört modeli birlikte örneklendi. Seed 0'da 4.003→3.964 doğru (−0,68 puan), seed 1'de 3.974→3.969 (−0,09 puan). 409 yanlış karar düzeldi, 453 doğru karar kaybedildi. N6 adayının dört başlık için blokta ölçülen, nesne başına ortalama senkron hesap süresi 1,500 s, N8 baseline'ınki 1,540 s idi. Süreye Drive'a kayıt dahil değildir.

| Bozulma | Baseline doğru | Aday doğru | Baseline (%) | Aday (%) | Fark (puan) | Onarım | Kayıp |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | 662 | 658 | 86,20 | 85,68 | −0,52 | 12 | 16 |
| gaussian | 667 | 676 | 86,85 | 88,02 | +1,17 | 18 | 9 |
| background | 297 | 391 | 38,67 | 50,91 | +12,24 | 118 | 24 |
| impulse | 678 | 671 | 88,28 | 87,37 | −0,91 | 9 | 16 |
| upsampling | 675 | 670 | 87,89 | 87,24 | −0,65 | 6 | 11 |
| distortion_rbf | 576 | 579 | 75,00 | 75,39 | +0,39 | 29 | 26 |
| distortion_rbf_inv | 605 | 596 | 78,78 | 77,60 | −1,17 | 19 | 28 |
| density | 526 | 519 | 68,49 | 67,58 | −0,91 | 38 | 45 |
| density_inc | 625 | 606 | 81,38 | 78,91 | −2,47 | 16 | 35 |
| shear | 535 | 533 | 69,66 | 69,40 | −0,26 | 29 | 31 |
| rotation | 492 | 411 | 64,06 | 53,52 | −10,55 | 19 | 100 |
| cutout | 570 | 570 | 74,22 | 74,22 | 0,00 | 38 | 38 |
| distortion | 563 | 551 | 73,31 | 71,74 | −1,56 | 19 | 31 |
| occlusion | 245 | 244 | 31,90 | 31,77 | −0,13 | 19 | 20 |
| lidar | 261 | 258 | 33,98 | 33,59 | −0,39 | 20 | 23 |

[Inference] Geliştirmede seçilen N6/K100/t50 ayarının +1,24 puanlık avantajı ayrık doğrulamada tekrarlanmadı. Background 297→391 doğru (+12,24 puan), Rotation 492→411 (−10,55 puan). Point-MAE'de +0,66 puan, diğer üç modelde düşüş görüldü. Dört-model hedefi ve bu güven aralığı, N8/K80/t50 + eşit geç üçlü PM baseline'ının değiştirilmesini desteklemiyor. Bu pilotun doğrulama kapsamı ModelNet40-C, şiddet 5 ve belirtilen dört modeldir. [Model, bozulma, seed, süre ve güven aralığının eşli sayımı](evidence/surface_grid_20261129/validation_comparison.json)

### Arşiv, kurtarma ve ölçülen kullanım

[Run/Delivery, 30 Kasım 03:21 UTC] Geliştirme ve doğrulama için toplam 3.312 ham blok teslim edildi. Yerel ZIP'te 7.409 üyenin CRC'si ve benzersiz, göreli adları denetlendi. Tek dosyalı Colab yüklemesi hata verdiği için arşiv parçalara bölünerek gönderildi. Drive'daki son ZIP yeniden açılarak 22 parçada 89.944.845 bayt geri indirildi. Tam SHA-256 değeri `8ae52c801f5974fd49b4f22ad236dcad17029ab0bc11c931eea5f9b45acac4f2`. ZIP; 11.016 çiftin model bazlı geliştirme tablosunu, kilitli seçimi, 120 model/seed/bozulma karşılaştırmasını, ham logitleri ve işlem kayıtlarını içerir. Geliştirme sıralamasının ve ayrık doğrulama JSON'unun ZIP içindeki baytları bağımsız ham sayımla eşleşti. [Drive teslim yolu ve SHA-256](evidence/surface_grid_20261129/joint_archive_drive_delivery.json) · [Doğrulamanın bağımsız ham sayımı](evidence/surface_grid_20261129/independent_validation_recount.json) · [Doğrulamadan önce kayda alınan seçim](evidence/surface_grid_20261129/joint_selection.json)

[Operator] r74, kendi 1.296 bloğunu tamamladıktan sonra 01:19 UTC'de Colab envanterinden çıktı. r89'un doğrulama işlemi ilk süre dilimi sonunda tamamlanmış 10 bloğu tekrar kullanarak devam etti. r74'ün yokluğu teyit edilince kayıtlı çalışma tek GPU ile 16 saatlik toplam bütçe içine sığdı. Teslim anındaki işlemsel hesaplama kurulum, doğrulama ve aktarım dahil yaklaşık 15,44 toplam A100-saat. Başlangıçtaki 795,32 CU bakiye 03:21 UTC'de 648,32 CU idi (gözlenen fark 147,00 CU). Bu ölçümde r89 (`tta-surface-grid-a100-20261129-r89`, 80 GB) açık ve saatte 10,99 CU idi.
