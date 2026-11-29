# Dört donmuş modelde yüzey onaylı t50 PCA

[User report/Code/Open] 28 Kasım 2026. Kullanıcının istediği tanımlayıcı tam test, DGCNN, CurveNet, PointNeXt ve Point-MAE için Rotation kazancını, diğer 14 bozulmayı ve süreyi ölçer. Kaynak dalı experiment/surface-four-models-20261128, ortak başlangıç b9261c483193f7578e268cad60938861512cf1a8. Protokol ve karşılaştırma kaynakları [handoff](cloudfixer_surface_four_models_handoff_20261128.md) dosyasında.

[Code] Seed 0, severity 5, IDs 0–2467 × 15 × 4. Dondurulmuş XYZ prior b64841d0, N8/K80, tau 0.1, çift taraflı %95, tek t50 yüzey onaylı dönüş. PM üç ayrı softmaxın eşit ortalaması (t20/t10/gerçek t0). Model checkpoint SHA-256 önekleri DGCNN e9eb118c, CurveNet 1288beba, PointNeXt 4c9c6dea, Point-MAE 507e0bbf. Üç head kaynak/ağırlık ZIP'i fc35385d, sabit yazar kaynağı c7817cc2. Veri kimlikleri ve tam hash'ler yerel result/preparation/surface_four_models_20261128/local_inventory.json altında. Calibration sırasında B1 ile karar, poz, üç logit ve sınıflar denetlenir. Uygun en hızlı batch kullanılır. Tarihsel CF B64 ve SCD B96 farklı RNG akışları kullanır. Point-MAE CF için yalnız doğrulanan ortak ID'ler sayılır.

[Code/Open] Oturum tta-surface-four-models-a100-20261128-r1, Colab CLI 0.8.0, sahip bu dört-model işi, worktree ~/.codex/worktrees/1ed0/3DD-TTA. Tahsis öncesi 0 aktif atama, 937,77 CU. A100 High-RAM istenir. Geçmiş A100 B1 ölçümü 3,88 geometri/s; 37.020 ortak geometri yaklaşık 2,65 saat. Dört head, veri aktarımı, derleme, kalibrasyon ve doğrulamayla bütün faz için ön tahmin 4–8 saat, geçmiş 8,88–10,99 CU/saat üzerinden yaklaşık 36–88 CU. Gerçek ücret ve batch performansı tahsisten sonra ölçülür. VM ömrü için 12 saatte kontrol noktası, hız tahmini değişirse kapsamı koruyarak doğrulanmış bloktan devam. Ayrı tam plain CF koşusu kapsam dışında.

[Code/Open] Önce scripts/colab_environment_setup.ipynb hücre 1, aynı VM doğrulaması, sonra 2–10, ardından kaynak/varlık dağıtımı, gerçek GPU smoke, bağımsız B1 karşılaştırması, batch profili, scripts/run_cloudfixer_surface_four.py ile tam koşu ve scripts/analyze_cloudfixer_surface_four.py ile bağımsız sayım. Kurulum, kimlik, GPU eşdeğerliği veya Drive bütünlüğü hatasında ilgili faz durur. Bağlantı koparsa aynı oturum/proses/çıktı incelenir. Kapanmış her blok Drive'dan okunur ve SHA doğrulanır. Son ZIP'in Drive ve indirilen kopyası üzerinden kapsama ve logitlerden PM sayımı tekrarlanır. Hedef MyDrive/thesis/result/surface_four_models_20261128 ve yerel result/modelnet40_c/surface_four_models_20261128. Kullanıcı sonuçlar doğrulanıp teslim edildikten sonra bu oturumun kapatılmasını istedi.

[Run/Open] r1 High-RAM ve r2 standart A100 isteklerine Service Unavailable yanıtı geldi. Sunucuda atama olmadığını doğruladıktan sonra r3 High-RAM 12.39 UTC’de alındı. tta-surface-four-models-a100-20261128-r3, uç nokta gpu-a100-hm-ass1c0-3lytjne93jnr, A100-SXM4-80GB, 10,99 CU/saat. İlk bağlantı koptuğunda Jupyter belge envanteri denetlendi. Aynı oturumda donanım kaydı ve hücre 1 tamamlanma çıktısı alındı. Hazırlık ve Drive kanıtları result/preparation/surface_four_models_20261128 altında.

[Code/Run] Üç sınıflandırıcının ham referansları 26.387, 28.110 ve 27.772 plain CF doğrusunu yeniden üretti. Point-MAE 1.920 eşli kararda üç çalıştırmada 1.220, 1.217 ve 1.226 doğru verdi. Tam Background 1.270/2.468. Önceki yerel Cutout bloklarında 960 özgün ID var. [Yerel yeniden sayım ve kimlikler](evidence/cloudfixer_surface_four_20261128/historical_reference_recount.json). Dört modelin koşucusu, arşivlemesi ve tarihsel karşılaştırmalar için 135 hedefli CPU testi geçti. Tam GPU ölçümünde her bozulma için 32 özgün ID içeren SHA doğrulamalı bloklar kaydedilecek.

[Code/Run] Bilimsel kaynak f3d2b3dd89cdde23a0dde1bde52e85fec9be4d01, 22 dosyalık science.zip SHA-256 952dcd07414f3d80ee6908aedfc1c1984b88aeb10c8aa73b4c7f9f24509a699f. Hücre 1 sonrası aynı Linux boot ID ve Conda kurulumu doğrulandı. Üç önceki head ile uyumlu Python 3.8, deterministik cuDNN ve kapalı TF32 kullanılacak. Point2Vec’in eski ölçümünde Python 3.10.14, cuDNN deterministik modu kapalı ve cuDNN TF32 açıktı. Tam yerel test taramasındaki 12 başarısız test ve 1 hata temiz b9261c4 checkout üzerinde aynı test adlarıyla tekrarlandı. Dört modele ilişkin hedefli taramanın 135 testi geçti. Bilimsel kabul için gerçek A100 ölçümü gerekir.

[User report/Run] Kullanıcı Drive iznini verdi. CLI mount sıfır çıkışla kapandı, hücre 3 fiziksel mount ve 5.717 baytlık KNN wheel kopyasını doğruladı. Hücre 2’de yalnız kayıtlı fastrlock derleme hatası ertelendi. Kurulum denetleyicisi kalan hücreleri sırayla yürütüyor.

[Run] 13.22 UTC’de on hücrenin tümü tamamlandı. A100’de PyTorch 2.1.2+cu121, CUDA 12.1, 2.468 ID ve 15 bozulma, beş CUDA/native kontrolü ve 507e0bbf Point-MAE checkpoint’i doğrulandı. Eski r1/r2 Drive klasörlerinde tekrarlı aramada sıfır ZIP bulundu, r3 yolu mevcut değildi. Yerel ham arşivler yeniden sayıldı. Point-MAE yerel tam all-15 CF referansı eksik, 14 tam bozulma karşılaştırması açık. Bu ayrı CF koşusu yeniden yapılsaydı eski B32 pilotundaki 533,15 s/1.920 karar ile 34.552 karar yaklaşık 2,67 saat ve bu oturumun hızıyla 29 CU salt çıkarım gerektirirdi. Yeni plain CF koşusu başlatılmadı. [Kurulum ve Drive envanteri](evidence/cloudfixer_surface_four_20261128/setup_and_drive_audit.json)

[Run/Code] 13.30 UTC, ilk kalibrasyon Background’da orijinal CurveGrouping.forward içindeki squeeze() B1 eksenini kaldırınca durdu. campaign/attempts ve operator/full_01 başarısız denemeyi içerir. Drive envanterinde sıfır tahmin bloğu ve sıfır profil vardı. Düzeltme ayrı bir bilimsel kaynak ve kampanyada aynı A100 üzerinde başlatılır.

[Run] Bilimsel kaynak 096d274, science.zip 8a84ec2e99afac24b2801e78f82f8be89add70b64df27d5e5f02abcc53fa8bb3. Değişiklik CurveGrouping ve Walk içindeki iki boyut kaldırma işlemini ilgili eksenle sınırlar. Orijinal head kaynakları diskte korunur. Background, Upsampling ve Rotation’da gerçek B2/B4 CurveNet logitleri ile Python/NumPy/CPU/CUDA RNG son durumları tarihsel uygulamayla birebir eşleşti. Dört model aynı B1 geometri ve üç logit kontrolünü geçti. B2/B4/B8 toplu yörüngeleri toleransı aşınca B1 seçildi. Üç koşulda ölçülen yaklaşık 1 nesne/s, dört head ve 37.020 geometri için 10 saat civarı salt çıkarıma işaret ediyor. Kurulum, profil, blok yazımı ve okuma eklenecek. Ham bloklar campaign_fix1 altında. [GPU kalibrasyonu](evidence/cloudfixer_surface_four_20261128/gpu_calibration.json)

[Run/Open, 14.16 UTC] r3 A100 sunucu envanterinden koşu sırasında kayboldu. Kesinti nedeni ve son uzak proses çıkışı bilinmiyor. Son korunan Uniform ID’leri 0–927, toplam 29 blok ve 3.712 model kararı. Drive’dan daha önce indirilen blokların tümü yeniden SHA ve logit denetiminden geçti. Kurtarma ZIP’i bddcd5166849fcf310608a02424e5ef2293031285fd644cc8840df109e45b09a. Yeni A100'de on hücre ve fiziksel mount tamamlanınca Drive’ın daha ilerideki geçerli blokları da kullanılacak. Dört bozulmanın B1 geometri ve logit kimlikleri önceki GPU profilleriyle karşılaştırılacak. [Kesinti ve yerel son blok](evidence/cloudfixer_surface_four_20261128/r3_interruption.json)

[Run/Open, 15.20 UTC] r4–r23 tahsis istekleri hizmet hatası verdi. r24 standart A100, tek aktif atama olarak 15.12 UTC’de açıldı. A100-SXM4-40GB, 40.960 MiB ve 8,16 CU/saat. Aynı VM’de Conda restartı ve ilk iki hazırlık hücresi doğrulandı. Yeni VM için Drive onayı istendi. r3 ve r24 bellek kapasitesi farklı olduğu için ortak kimlikteki veri, model, nümerik ayarlar ve örnek girişleri ayrıca denetlenecek. Her blok hangi fiziksel A100’de hesaplandıysa o kampanya kimliği ve süreleriyle arşivlenecek. [Oturum kaydı](evidence/cloudfixer_surface_four_20261128/r24_assignment.json)

[Run, 2026-11-28 17.24 UTC] r24 üzerinde fiziksel Drive mount ve 5.717 baytlık KNN wheel doğrulandı. Önceki kampanyanın Uniform klasöründe SHA dosyasıyla birlikte 32 blok bulundu. İlk 29 blok yerel ayna üzerinden, ID 928–1023 arasındaki üç ek blok r24 üzerinden doğrudan Drive’dan indirilerek doğrulandı. Aynı kampanya ve profil SHA değerleriyle PM ve t0 yeniden sayıldı. Kurtarma sınırı Uniform ID 0–1023, toplam 4.096 model kaydı. Yeni 40 GB GPU ile çıkarımdan önce dört bozulmanın eşdeğerliği denetlenecek. İzin beklemesi iki saati aştığı için ilk 12 saatlik kontrol korundu, son durma sınırı r24 tahsisinden 15 saat sonrasına alındı. 8,16 CU/saat üzerinden r24 için bu üst sınır 122,4 CU. [Drive ve kurtarma kanıtı](evidence/cloudfixer_surface_four_20261128/r24_drive_recovery.json)

## Tam test sonucu

[Run, 2026-11-29 04:44 UTC] Dört modelde 148.080 PM/t0 kaydı ve 1.170 kapalı blok doğrulandı. All-15 aday PM doğrulukları DGCNN %71,92, CurveNet %74,68, PointNeXt %75,56, Point-MAE %71,76.

| Model | PM doğru/37.020 | PM (%) | PM−CF (yp) | PM−SCD PM (yp) | Rotation PM (%) | Rotation PM−CF (yp) |
|---|---:|---:|---:|---:|---:|---:|
| DGCNN | 26625 | 71,92 | +0,64 | +0,78 | 70,10 | -5,88 |
| CurveNet | 27648 | 74,68 | -1,25 | +0,44 | 77,15 | -6,16 |
| PointNeXt | 27974 | 75,56 | +0,55 | +1,29 | 62,07 | -0,93 |
| Point-MAE | 26567 | 71,76 | Eksik referans | Eksik referans | 58,87 | Eksik referans |

37.020 ortak geometrinin dört sınıflandırıcıyla toplam senkronize çıkarım süresi 36630,56 s, ortak geometri süresi 7016,45 s. Hız 1,01 nesne/s, p50/p95 980,81/1091,98 ms, en yüksek PyTorch bellek tahsisi 615,12 MiB. [Cihaz ve model bazında ölçüm](evidence/cloudfixer_surface_four_20261128/hardware_segments.csv).

Point-MAE için tam tarihsel Background 1.270/2.468, aday PM 897/2.468. Aynı 128 ID × 15 bozulmada aday 1309/1.920, üç tarihsel CF tekrarının ortalaması %63,59 ve eşli fark +4,58 yüzde puanı. Tam all-15 CF farkı eksik referans olarak kalır. [128 ID karşılaştırması](evidence/cloudfixer_surface_four_20261128/pointmae_paired128.csv).

[60 hücrede doğru/toplam, gerçek t0, kabul ve kaybeden bozulmalar](evidence/cloudfixer_surface_four_20261128/report.md) · [Makinece okunur bozulma tablosu](evidence/cloudfixer_surface_four_20261128/per_corruption.csv) · [Diğer 14 ve overall](evidence/cloudfixer_surface_four_20261128/summary.csv).

Ham arşiv `MyDrive/thesis/result/surface_four_models_20261128/campaign_resume24/raw-bf77bc366e00e3aa0b6ec03cfaa9f3f49b0d577653507368e5bf57276e822968.zip`, SHA-256 `bf77bc366e00e3aa0b6ec03cfaa9f3f49b0d577653507368e5bf57276e822968`. Teslim paketi `MyDrive/thesis/result/surface_four_models_20261128/delivery/20261128-123912_pose_pca_surface_t50_seed0_delivery.zip`, SHA-256 `056472f3940855315f693781551eb2c4f5d7a5ee8379e49eaa1bb536159e18a7`. [Drive geri okuma kaydı](evidence/cloudfixer_surface_four_20261128/drive_delivery.json).

Her yeni model seed 0 ile ölçüldü. Karşılaştırmalar aynı özgün ID ve etiketleri kullanır. Tarihsel CF ve SCD sonuçlarında batch ve RNG akışı farklıdır. Bu deneydeki “baseline PM” sütunu, ölçüm sırasında kullanılan önceki SCD + PM yöntemidir.

Point-MAE Cutout için tarihsel koşunun tamamlanmış bloklarındaki 0–959 numaralı özgün nesneler ayrıca eşlendi. Bu 960 nesnede aday PM 783, gerçek t0 775, plain CF 700 doğru verdi. Eşli PM−CF farkı +8,65 yüzde puanı. [Eşleşen blokların doğrulama kaydı](evidence/cloudfixer_surface_four_20261128/pointmae_cutout_partial.json).

[Ham ZIP](https://drive.google.com/open?id=1Mv1FWIT7QHz6sJVE9b6AUbnPhUElVE-C) · [Teslim ZIP](https://drive.google.com/open?id=1ubNxQtVZfAgAw2mMmzo7mdF6rowZKTDS)

[Run] 2026-11-29T04:46:41.321401+00:00 tarihinde r24 Drive yazmaları tamamlandı ve bu işe ait tta-surface-four-models-a100-20261128-r24 sunucu envanterinden kaldırıldı. Dört modelin doğrulanmış sonuçları daha önce 8bc5b395c7ba ile yayımlandı. [Kapanış kaydı](evidence/cloudfixer_surface_four_20261128/closure.json).

## Rotation kazancı ve yeni baseline kararı — 29 Kasım 2026

[User report/Decision] Kullanıcı tam testlerin ardından `pose_pca_surface_t50` + geç PM’yi yeni tez baseline’ı seçti. Arşiv ve CSV’lerdeki `pm` alanı bugünkü baseline sonucunu, `baseline_pm` alanı önceki SCD + PM karşılaştırmasını gösterir. [Güncel yöntem ve komutlar](current_baseline.md)

[Run] Rotation’da her model için 2.468, kalan 14 bozulmada 34.552 karar vardır. Aşağıdaki farkların birimi yüzde puandır.

| Model | Rotation PM doğru / 2.468 | Rotation PM − SCD PM | Rotation PM − plain CF | Diğer 14 PM − SCD PM | Diğer 14 PM − plain CF |
|---|---:|---:|---:|---:|---:|
| DGCNN | 1.730 | +11,95 | −5,88 | −0,02 | +1,11 |
| CurveNet | 1.904 | +5,15 | −6,16 | +0,10 | −0,90 |
| PointNeXt | 1.532 | +17,87 | −0,93 | +0,10 | +0,65 |
| Point-MAE | 1.453 | Tam referans eksik | Tam referans eksik | Tam referans eksik | Tam referans eksik |

[Inference] Point2Vec’te önceki SCD + PM’ye karşı ölçülen Rotation kazanımı (+16,90 puan), tam SCD referansı olan üç ek sınıflandırıcıda da görüldü. Bu üç modelin diğer 14 bozulma üzerindeki net değişimi −6, +36 ve +35 doğrudur. Plain CloudFixer aynı üç modelin Rotation sonuçlarında öndedir. Background’da dört modelin tamamı plain CF’ye göre geriledi. DGCNN −11,39, CurveNet −18,92, PointNeXt −10,82 ve Point-MAE −15,11 puan. Point-MAE’nin eşli 128 Rotation nesnesinde yeni baseline 76, CF tekrarları 66, 66 ve 67 doğru verdi. [Bozulma sayımları](evidence/cloudfixer_surface_four_20261128/per_corruption.csv) · [Toplamlar](evidence/cloudfixer_surface_four_20261128/summary.csv) · [Eşli panel](evidence/cloudfixer_surface_four_20261128/pointmae_paired128.csv)

[Run] Dönüş 37.020 ortak geometrinin 1.443’ünde (%3,90) kabul edildi. Bunların 916’sı Rotation’da (916/2.468, %37,12), 527’si diğer 14 bozulmadaydı (527/34.552, %1,53). İlk A100’den kaydedilmiş 32 blokta 1.024 özgün Uniform örneği korundu. İkinci A100, dört bozulmada girdi, yörünge ve sınıflandırıcı kontrolleri eşleştikten sonra kalan 1.138 bloğu üretti. Bütün bloklar ve son arşiv Drive’dan tekrar okundu. [Cihazlar arası eşdeğerlik](evidence/cloudfixer_surface_four_20261128/resume_parity.json) · [Cihaz bazında süre ve sayımlar](evidence/cloudfixer_surface_four_20261128/hardware_segments.csv)
