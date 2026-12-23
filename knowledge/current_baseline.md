# Güncel tez baseline’ı — 23 Aralık 2026

[Run] [Beş ağın tam sonuçları](xyz_five_20261223.md) · [Temiz veri ve 15 tür](xyz_five_20261223.md#temiz-veri) · [Arşiv ve karar denetimi](xyz_five_20261223.md#arşiv-denetimi). 23 Aralık'taki yeniden sayım referans seçimini değiştirmedi.

[Run/Decision] Referans Sıfır XYZ PM. [Beş modelde 15 bozulma](xyz_three_20261222.md#son-doğrulama-ve-karar) tamamlandı. ScanObjectNN-C'de %55,29 ve ModelNet40-C'de %73,09. Yerel CF30'a göre +1,67 ve −0,44 puan. Koşullu XYZ t0 + LION G %55,64 ve %71,41. Üç ek modelde D ve CF30 tarihsel, iki yöntem doğrudan eşli. [Ayrıntılı sonuçlar](evidence/xyz_three_20261222/comparison.csv).

[User report/Decision] **Sıfır başlangıçlı XYZ PM** yeni çalışma referansıdır. [Üç ek kaynak modeldeki çalışma](xyz_three_20261222.md) bu kararı izler. Önceden tamamlanan [iki ağlı testin](paired_final_20261220.md#iki-veri-kümesinde-nihai-karşılaştırma) birincil adayı koşullu yöntemdi. Ön kayıt ve eski sonuçlar korunur.

[Code] [XYZ yürütümü](evidence/scan_priors_20261220/priors.py) t80'de gözlenen bulutun ölçekli halini kullanır. Ek Gauss gürültüsü sıfırdır. Sekiz ters adım, %95 seçici Chamfer, τ=0,1 ve t50 yüzey denetimli PCA korunur. [PM](evidence/paired_final_20261220/protocol.py) t20, t10 ve t0 sınıf olasılıklarını eşit ağırlıkla ortalar. İkinci yöntem koşullu XYZ t0 + LION G'dir. Hizalı kaynak ve t0 ayrışırsa LION G kaynağı doğruladığında kaynak, diğer durumlarda t0 kullanılır.

[Inference] D'nin ek gürültülü başlangıcı tarihsel kontrol olarak tutuldu. Önceki test erişimi bütün ilgili yöntemlerin yorumunu sınırlar. D'nin ModelNet40-C'deki avantajının ne kadarının bundan kaynaklandığı ölçülmedi. Tarihsel komutlar özgün davranışlarıyla saklandı.

## Önceki referans kararları

[Decision, 20 Aralık 2026] **D ana referans olarak kalıyor.** [Yeni eğitim paneli ve süre ölçümü](scan_preserve_20261220.md) sıfır başlangıçlı XYZ, LION ve koşullu kararın geliştirme denetimidir. D başlangıçta gürültü çekiyor. XYZ sıfırda bu çekim sıfırlanıyor. Son kararı t0'dan vermek ayrı bir değişiklik. Resmî teyit ve [tez bitirme planı](plans/finish_20261220.md) tamamlanmadan eski tablolardaki D sonuçlarını bu adayların hanesine yazma.

[User report/Decision, 19 Aralık 2026] D ana referans olarak korunuyor. F, PCA’yı uyarlama öncesindeki bozuk gözlemde hesaplar. [8.715 girdide D ile F’nin kabul karşılaştırması](transfer_validity_20261219.md) ve [kayıp analizi](scan_mechanisms_20261219.md) tek başına bu değişikliğin Scan açığını kapatamayacağını gösteriyor. F ile nihai seçim bağımsız geliştirme verisine kaldı. [Güncel planda](plans/submission_20261218.md) önce aktarım geçerliliği, sonra sabit sürümle tam ModelNet40-C tekrarları var.

[User report/Decision] Yeni tez karşılaştırmalarında **`pose_pca_surface_t50` + geç Probability Mean (PM)** kullanılacak. Önceki `cloudfixer_xyz_proximal_pm_n8_k80_late_v1` yüzey dönüşünün katkısını ölçen tarihsel SCD + PM kontrolüdür. Yazarın plain CloudFixer (vote1) sonucu ayrıca raporlanır. Seçim, aynı dondurulmuş sınıflandırıcı üzerinde, aynı bozulma ve özgün örnek kimlikleriyle karşılaştırma yapılmasını gerektirir.

[Code] Dondurulmuş CloudFixer XYZ prior ile K80’den sekiz ters güncelleme yapılır. Proximal SCD gücü τ=0,1 ve iki yönde tutulan oran %95’tir. t50 temiz tahmininden tek bir PCA dönüşü önerilir. Özdeğer aralığı, 5°–30° açı ve iki yarının yön tutarlılığı kontrollerinden geçen öneriyi ham girdinin yerel yüzey normalleri de desteklerse dönüş yörüngeye uygulanır. Onay çıkmazsa örnek SCD yörüngesinde devam eder. Her dondurulmuş model için t20 ve t10’daki SCD öncesi temiz tahminler ile gerçek terminal t0 ayrı ayrı sınıflandırılır. Üç softmax olasılığının float64 eşit ortalamasında en yüksek olasılıklı sınıf birincil karardır. Gerçek t0 sınıfı ikincil ölçümdür. [Sayısal örnek ve yüzey eşikleri](cloudfixer_surface_walkthrough_20261128.md) · [Uygulama](../cloudfixer_rotation.py)

[User report/Decision, 1 Aralık 2026] Kullanıcı t50 + eşit geç PM baseline’ını korudu. N8/K80/t60 + eşit PM aday statüsünde kaldı. Sıradaki transfer hedefi CloudFixer’ın PointDA-10 ScanNet test bölümüdür. [Aday sonuçları](point2vec_full_candidates_20261130.md#tam-test-sonucu) · [ScanNet protokolü](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md#6-pointda-10-scannet-hedefi-için-t50-protokolü)

[Run/Inference, 17 Aralık 2026] [Dört geliştirme pilotu ve açı grafiği](publication_pilots_20261217.md) sonrasında 5–30° ve geç PM referansı korundu. 60° kabul / 30° hareket yalnızca doğrulanacak aday. Pilotlar aşağıdaki tam test tablolarını değiştirmez.

[Run/Inference, 18 Aralık 2026] [Aynı B96 ve tohum 0’da dört kol](submit_controls_20261217.md#tam-modelnet40-c-sonuçları). Point-MAE D 26.566/37.020 (%71,76), CF30 25.260 (%68,23). Önceki tablodaki eksik Point-MAE CF karşılaştırması bu yeni protokolde ölçüldü. Point2Vec %76,20 / %77,11, DGCNN %71,93 / %71,29. CF30 süresi D’nin 2,71–2,96 katı. D − F üç modelde 0 ile +0,03 puan. F aynı t50 adımında gözlemden öneri üretir. D 5–30° referansı korunuyor. Aşağıdaki farklı tohum, toplu işlem ve sınıflandırma çekimleri içeren tarihsel sayılarla birleştirilmemeli.

### Önceki tam testte ölçülen doğruluk

[Run] ModelNet40-C şiddet 5, 15 bozulma × 2.468 nesne. Her satırın paydası 37.020’dir. Clean örnekler dışarıda tutuldu. Son iki sütun aynı modelin tarihsel referansına göre yüzde puan farkıdır.

| Model | Seed | PM doğru | PM (%) | Gerçek t0 (%) | PM − önceki SCD + PM | PM − plain CloudFixer |
|---|---:|---:|---:|---:|---:|---:|
| DGCNN | 0 | 26.625 | 71,92 | 71,49 | +0,78 | +0,64 |
| CurveNet | 0 | 27.648 | 74,68 | 74,36 | +0,44 | −1,25 |
| PointNeXt | 0 | 27.974 | 75,56 | 75,21 | +1,29 | +0,55 |
| Point-MAE | 0 | 26.567 | 71,76 | 70,87 | Tam referans eksik | Tam referans eksik |
| Point2Vec | 2 | 28.261 | 76,34 | 76,00 | +1,39 | −0,90 |

Dört model 37.020 ortak geometriyi kullandı. Point2Vec ayrı çalıştırıldı. Tarihsel CF ve SCD ile batch ve rastgele çekim sırası farklıdır. Tam testler model başına bir seed içerir. [Dört modelin 15’er satırı, çalışma süreleri ve eşli Point-MAE karşılaştırmaları](evidence/cloudfixer_surface_four_20261128/report.md) · [Point2Vec sayımları](evidence/surfacefull_20261124/full_comparison.json)

[Run, 2 Aralık 2026] İki alanda ortak üç mimaride t50 / plain CloudFixer ortalaması ModelNet40-C'de %74,06 / %74,08, ScanObjectNN-C'de %45,54 / %51,14. Tam Scan arşivinde beş modelin net kaybının %93,69'u PCA dönüşü uygulanmayan girdilerde. [Arşiv ve kontrollü tanı deneyleri](scan_gap_20261202.md)

[Run, 2 Aralık 2026 TRT] ScanObjectNN-C şiddet 5, seed 0 tam panelinde kilitli t50 + geç PM ortalaması %42,86, plain CloudFixer %50,10. T50 ile en yüksek doğruluk CurveNet'te %53,22. Beş modelin tamamında CloudFixer daha yüksek sonuç verdi. [Scan model sonuçları, t0 ve veri kapsamı](scan_t50_five_20261201.md#tam-test-sonucu)

[Run, 2 Aralık 2026] Aynı Point-MAE ile LION prior'a taşınan t50 + geç PM %64,44, eşli eski LION %63,71 verdi. Yukarıdaki XYZ t50 Point-MAE satırı %71,76. [LION karşılaştırması ve 15 bozulma](lion_surface_pm_20261202.md)

### PointDA-10 ScanNet ve ScanObjectNN-C için ön işleme

[Code/Run, 4 Aralık 2026] Merkezleme ve birim standart sapma, CloudFixer ek G'de tarif edilen difüzyon giriş hazırlığıdır. ModelNet40-C ve tezdeki BFTT3D ScanObjectNN-C çalışmalarında her iki yöntem zaten bu dönüşümü alır. PointDA-10 ScanNet için yayımlanan PointDA10 okuyucusunda işlem testte kapalı random_remove dalında kalır. 2 Aralık eşli deneyinde bu noktaya nesne başına merkezleme ve ortak XYZ standart sapmasına bölme eklendi, sınıflandırmadan önce dönüşüm geri alındı. Bu, PointDA değerlendirme düzeltmesidir. Tezin yöntem katkısı sekiz adımlı yörünge, SCD, yüzey onaylı t50 dönüşü ve geç olasılık ortalamasında değerlendirilir. [Yazar okuyucusu](https://github.com/shimazing/CloudFixer/blob/f043e24414fcf4165fdc892abff21215c9989141/datasets/dataloader.py#L511-L557) · [Ek G](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04603-supp.pdf#page=5)

[Run/User report/Inference] Aynı 1.769 ScanNet nesnesinde, standartlaştırılmış girdiyle t50 / plain CF ModelNet kaynağında %50,14 / %52,23, ShapeNet kaynağında %44,43 / %42,85. Uyarlamasız DGCNN %52,97 ve %44,88. Özgün ölçekte plain CF %12,66 ve %22,95, t50 %7,46 ve %6,11. Kullanıcı, ModelNet40-C'deki üç ortak mimarinin yakın ortalaması (%74,06 / %74,08) ışığında, iki PointDA kaynak yönündeki küçük ve ters işaretli farkı beklenen bir sonuç olarak değerlendiriyor. Bu yorum istatistiksel eşdeğerlik iddiası içermez. ShapeNet'teki +28 net doğrunun 23'ü sandalye sınıfında. Araştırmanın açık problemi BFTT3D ScanObjectNN-C'de beş modeldeki 7,24 puanlık açık. Sınıflandırmadan hemen önce özgün merkez ve yarıçap geri verildiğinde açık 6,81 puan. [PointDA eşli sonuçları](pointda_plain_cf_20261202.md) · [ScanObjectNN-C çerçeve deneyi](scan_native_frame_replay_20261202.md) · [Aynı gün tamamlanan LION–Scan testi](lion_scan_surface_pm_20261202.md)

[Run, 4 Aralık 2026] BFTT3D ve CloudFixer'ın Scan test okuyucuları 9.296 girdide aynı XYZ ve etiketi verdi. Tam arşivde tanı amacıyla sabit 1:1 kaynak/düzeltme olasılık ortalaması t50 ile %46,65, CF ile %50,27 verdi. Başvuru sonuçları, özgün geç PM ile %42,86 ve plain CF ile %50,10'dur. [Girdi, çıktı ve yörünge denetimi](scan_axis_20261204.md)

### Çalıştırma ve doğrulama

Ana giriş `python run_baseline.py`. `run` dört modelin kalibrasyonunu ve taramasını yürütür. Ölçülen A100 koşularında B1 seçildi. Aşağıdaki komut hazırlanmış Colab ortamında doğrulanmış manifest, ağırlıklar ve bağlı Drive kullanır. `DEADLINE_EPOCH` koşunun mutlak Unix bitiş sınırıdır. Aynı koşuyu sürdürmek için aynı `STORE` kullanılır. Koşucu kapanmış 32 nesnelik blokları (her bozulmada son blok 4 nesne) kimlik, SHA ve içerik bakımından doğrular.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
SETUP=/content/surface_four_setup
STORE=/content/drive/MyDrive/thesis/result/surface_baseline_seed0
python run_baseline.py run --store "$STORE" --deadline-epoch "${DEADLINE_EPOCH:?}" \
  --manifest "$SETUP/package/manifest.json" --asset-root "$SETUP/assets" \
  --official-root "$SETUP/official" --dataset-root /content/3DD-TTA/data/modelnet40_c \
  --diffusion "$SETUP/official/checkpoints/diffusion_model_transformer_modelnet40.npy" \
  --classifier "$SETUP/pointMAE_modelnet40.pth"
python run_baseline.py finalize --store "$STORE"
python run_baseline.py verify --archive "${RAW_ZIP:?}"
```

`RAW_ZIP`, `finalize` çıktısındaki ham ZIP’in yoludur. CPU’da yeniden saymak için aynı adlı `.zip.sha256` dosyasını yanında tutun. Farklı A100’e aktarılan bloklar için kaynak kampanya ve eşdeğerlik kaydı `run --resume-from … --parity-receipt …` ile verilir. [Dört modelin Drive teslim paketi](https://drive.google.com/open?id=1ubNxQtVZfAgAw2mMmzo7mdF6rowZKTDS) · [Ham ZIP](https://drive.google.com/open?id=1Mv1FWIT7QHz6sJVE9b6AUbnPhUElVE-C) · [SHA-256 ve Drive yolları](evidence/cloudfixer_surface_four_20261128/drive_delivery.json)

Point2Vec ile yeni bir baseline koşusu için, Point2Vec ortamında `scripts/run_cloudfixer_rotation.py` kullanılır. Önce `--phase feedback_surface_smoke`, sonra aynı manifest ve Drive klasöründe ayrı bir çıktı diziniyle `--phase pose_pca_surface_t50` çalıştırılır. İki komutun da gerekli yolları `--manifest`, `--output` ve `--drive-folder` seçenekleridir. Bu giriş aynı tek yüzey kolunu, seed 2 ve B1 ile 37.020 kararın tamamına uygular. Kesintide kendi kapanmış bloklarından devam eder.

Yukarıdaki tarihsel Point2Vec ölçümü, `--phase feedback_surface_full --surface-pilot PILOT.zip` yoluyla alınmıştı. Birebir tekrar için o koşunun sabitlenmiş ModelNet ortamı, kaynak paketi/manifesti ve doğrulanmış 512 nesnelik pilot ZIP’i kullanılır. Pilotun 7.680 kayıtlı kararı geri alındı, 29.340 yeni karar ölçüldü. [Çalıştırma sürümü, kaynak paketi ve tam sonuç](cloudfixer_surfacefull_gpu_20261124.md) · [Pilot ZIP kimliği](evidence/surfacefull_20261124/pilot_reuse.json)

[Code/Run] Baseline seçim kodu `56897d2`. Dört modelin kaynak dosyaları ölçülen kampanyanın SHA değerleriyle eşleşti. Yeni komutların yönlendirmesi, Point2Vec’in pilotsuz tam koşu yolu ve tarihsel komutlar CPU’da test edildi. [Yazılım testleri ve iki ham arşivin doğrulaması](evidence/cloudfixer_surface_four_20261128/baseline_promotion_checks.json)

## Tarihsel CloudFixer XYZ baseline’ı — 21 Kasım 2026

[User report/Decision/Run/Code] Yeni yöntem geliştirmesinin ana referansı
**CloudFixer XYZ diffusion + proximal N8/K80/τ=.1/retained=.95 + eşit geç PM
[20,10,0]**, araştırma adı `cloudfixer_xyz_proximal_pm_n8_k80_late_v1`.
LION bu yolda kullanılmaz. Classifier/prior donmuş; native20/10 pre-clean
ve gerçek t0 terminali, float64 probability mean:9 denoiser/3 classifier.
Kod: `scripts/run_cloudfixer_point2vec.py`, mevcut `POLICIES['proximal_pm']`
ve `proximal_policy()`; sampler `cloudfixer_diffusion.py`, quadratic
`pointcloud_proximal.py`. Yeni bir manifest/cache şeması veya runtime dispatch
eklenmedi; eski deneyi üretmiş kaynaklar korunur.

[Run/Decision] A tam Point2Vec2468/all15/s5/seed2/B1: **N8 PM74.954079%**;
aşılması gereken **plain CF77.244733%**; N32 gerçek terminal73.233387%,
source61.985413%. Başlangıç politikası seçimi üstünlük ilanı değildir.
B Point-MAE256/all15/üç-seed, kilitli geç PM'nin aynı yörüngenin terminaline
N8'de+.902778pp kazancını doğrular; backbone/protokol farkı korunur.
Rotation/background net açığın795/848=%93.75'ini açıklar. İkisinde CF'a
yalnız eşitlenmek53 olay geride bırakır; diğer13 sabitken geçmek için≥849
net doğru eklenmelidir. Geometri nedeni henüz izole edilmedi.

[Exact decision, evidence, code use and next-stage falsifiers](cloudfixer_baseline_rotation_background_20261121.md) ·
[Complete A/B results](cloudfixer_ab_detailed_tests_results_20261121.md) ·
[Machine-checkable decision](evidence/cloudfixer_baseline_20261121/decision.json).

**Historical LION path:** `scripts/eval_chamfer_baseline.py` and
`lion_proximal_pm_n8_v1` retain their behavior; they are not the new XYZ
entrypoint. LION full-benchmark/multibackbone and citation results accepted
on the shared branch remain valid under their own protocols. No new GPU
phase follows from this baseline decision. The dated policies below describe
their original periods, superseded as the main development reference.

# Historical LION operational baseline — 2026-11-08

[User report/Decision/Code] The user explicitly promotes **proximal N8 +
Probability Mean** for future thesis work. This supersedes the earlier
documentation-only/no-default-promotion decision below. GSD stays outside
the baseline. Historical results/profiles and the original terminal comparator
are preserved; this promotion launches no new inference.

| Setting | Current locked value |
|---|---|
| Profile / artifact method | `lion_proximal_pm_n8_v1` / `3dd_proximal_pm_baseline` |
| Reverse updates / DDIM total | 8 for **every** corruption / 100, final-alpha1 |
| Guidance | Existing `cheap` kernel: frozen bidirectional95%-trimmed latentXYZ Chamfer solve + DDIM clean-delta bridge |
| Actual correction strength | tau=.1; no denoiser backward or direct style update |
| Reference rates | gamma=.03 / eta=.003 retained for compatibility; cheap does not apply these gradient rates |
| PM / candidates | Equal probabilities, temperature1; clean2/4/6 and terminal8 |
| Decoder / weights | Original encoded shape latent; raw eval LION, EMAoff, separately frozen source heads |
| Backend | Controlled: cuDNN benchmarkFalse/deterministicTrue, TF32off, deterministic_algorithmsFalse; native determinism unproven |
| Default batch | B128 for ModelNet40-C/Point-MAE alone; B32 for other supported datasets/head selections |

[Code] `scripts/eval_chamfer_baseline.py` now defaults to this profile. It
reuses `lion_guidance_pilot.sample` and shared trajectory/artifact machinery;
validation rejects changing the frozen algorithm/readout/horizon. An explicit
`--batch-size` in1/2/4/8/16/32/64/128 is allowed, with actual GPU capacity and
numerical validation required before using an unmeasured batch. Supported
ScanObjectNN-C and other frozen heads retain technical interfaces; the speed
and accuracy evidence below is **Point-MAE/ModelNet40-C only**.

```bash
python scripts/eval_chamfer_baseline.py \
  --dataset modelnet40_c --backbones pointmae \
  --dataset-root /content/data/modelnet40_c \
  --label-path /content/data/modelnet40_c/label.npy \
  --asset-root /content/baseline_assets \
  --asset-manifest-sha256 VERIFIED_ASSET_MANIFEST_SHA256 \
  --pointmae-config source_snapshot/cfgs/tta_modelnet.yaml \
  --pointmae-checkpoint checkpoints/modelnet_jt.pth \
  --index-manifest EXPLICIT_ORIGINAL_IDS.json \
  --paired-state-root /content/proximal_n8_states_seed0 \
  --result-root result --seed 0 --preview
```

Use verified source/assets for the current commit, real paths and an explicit
manifest; preview starts no GPU work. Use fresh cache/output roots tied to the
profile/source/assets/seed. CSV/NPZ `prediction` means PM; `logits` and
`terminal_prediction` remain terminal diagnostics. Saved historical workers
and `--baseline-profile chamfer_pm_n8_v1` still select the old N8/35+B32 path.

[Run] The [accepted common-horizon all15 speed study](lion_guidance_uniform_horizon_results_20261108.md)
uses all2468 objects/corruption, severity5, seed0, B128/final36. Cheap N8+PM
is63.722312% versus full-backward N8+PM63.735818%: −.013506pp,
conditional95%CI[−.180983,+.153971], **27.673026% less measured pipeline time**
(1.382610× throughput). Cheap is **33.437234% slower than N5 terminal** while
gaining2.277147pp. Tuned N8 terminal62.571583% has no separately measured latency.

[Open] These measurements belong to the **accepted speed runner**, not a new
GPU benchmark of this integrated CLI. Its shared observer hashes/D2H, paired
cache I/O, continuous RNG scheduling and multi-head time allocation differ;
its PM reduction uses NumPy float64 versus the runner's GPU float32, with
near-tie prediction parity unverified. CPU contracts establish integration,
not exact measured accuracy/latency transfer. A future matched GPU smoke and
benchmark are still required before assigning those numbers to the CLI host.
One seed, exposed development data, native/runtime variability and the
post-N35 user policy revision limit generalization. Background accuracy falls
sharply versus special N35; keep both reports. Promotion is an operational
decision, not proof of novelty, global optimality or benefit against unguided.

[Open] Registered follow-ups, **not run**:
[terminal acceleration without PM](plans/proximal_terminal_without_pm_20261108.md)
and [Logit Mean versus Probability Mean](plans/logit_mean_readout_20261108.md).
PM remains active until a separate readout comparison supports a new decision.
All Colab sessions remain closed under the verified shutdown receipt.

## Historical baseline and promotion record — 2026-10-31

The following dated policy is retained for reproducibility. References to
"current/default" and "no promotion" below describe their original dates,
before the explicit Nov8 promotion above.

[User report/Decision] After accepting the depth transfer results, the user
explicitly promotes this complete policy to the baseline for future thesis
work. It supersedes the earlier decision to leave the operational default
unchanged. Original 3DD-TTA remains the historical reproduction comparator.

| Setting | Locked value |
|---|---|
| Profile / artifact method | `chamfer_pm_n8_v1` / `3dd_chamfer_pm_baseline` |
| Normal / Background reverse steps | 8 / 35 |
| eta / gamma | .003 conditioning style / .03 local latent |
| lambda (`p`) | .95 retained Chamfer fraction; not a spectral coefficient |
| Guidance | Original summed robust Chamfer, no normalization, spectral or semantic term |
| Batch / DDIM total steps | 32 / 100 |
| Decoder / final alpha | Original encoded shape latent / set-alpha-to-one=True |
| LION / classifiers | Raw eval, EMA off / separately frozen, no ensemble |
| Probability Mean | Equal softmax probabilities, temperature1; no logit averaging |
| Normal candidates | `clean_02`, `clean_04`, `clean_06`, `terminal` at step8 |
| Background candidates | `clean_09`, `clean_18`, `clean_27`, `terminal` at step35 |

## Running the baseline

[Code] Use `scripts/eval_chamfer_baseline.py`. It reuses the accepted depth
worker, rejects changed policy parameters and records the baseline profile.
The same entrypoint supports `modelnet40_c` and `scanobjectnn_c`, with
`pointmae`, `dgcnn`, `curvenet`, `pointnext` independently (default: all four).
Point-MAE requires its matching config and checkpoint; omit those flags when
selecting other heads only. There is no default hidden object subset: an
explicit original-ID manifest is required, as in the accepted study.

Example configuration preview from the repository root, after preparing a
source/asset receipt for the **current commit** and matching dataset/head:

```bash
python scripts/eval_chamfer_baseline.py \
  --baseline-profile chamfer_pm_n8_v1 \
  --dataset modelnet40_c \
  --dataset-root /content/data/modelnet40_c \
  --label-path /content/data/modelnet40_c/label.npy \
  --asset-root /content/baseline_assets \
  --asset-manifest-sha256 'VERIFIED_ASSET_MANIFEST_SHA256' \
  --pointmae-config source_snapshot/cfgs/tta_modelnet.yaml \
  --pointmae-checkpoint checkpoints/modelnet_jt.pth \
  --index-manifest result/preparation/chamfer_depth_transfer_20261031/cohort140/modelnet40_c_heldout_ids.json \
  --paired-state-root /content/baseline_states_seed0 \
  --result-root result --seed 0 --preview
```

Replace the SHA placeholder with the verified manifest hash.
Remove `--preview` only for an authorized, prepared Colab execution; this
promotion itself launches no new inference. Scan uses its accepted581-object
asset package and matching15-class heads, label path and
`cohort140/scanobjectnn_c_heldout_ids.json`. Use distinct cache roots per seed
and asset/source identity. All15/severity5 remains the research scope.
The `ids/*_full_ids.json` manifests describe a possible full-data scope; their
existence is not evidence that the full benchmark was run or approved.

[Code] Standard `summary.csv`, `per_corruption.csv` and NPZ `prediction`
now report **probability mean** for this entrypoint. Batch shards retain
all trajectory logits, candidate probabilities and terminal/entropy readouts.
Both batch and corruption prediction NPZs retain `terminal_prediction`;
their `logits` field is terminal logits, not logits of the probability mean.
Do not infer the primary prediction with `logits.argmax`.
Old depth and original/variant entrypoints keep their existing terminal CSV
semantics; archived results and pinned calibration/source records are intact.

## Evidence and boundaries

[Run/Inference] [Accepted transfer results](chamfer_depth_transfer_results_20261031.md)
at integration commit `d96617f0ef1619fc90da9b9c5ad6a527bf90ee7d` cover
140 previously exposed objects per dataset, all15/severity5, seeds0/1/2,
four fixed heads. All eight all15 differences versus historical main C are
positive (+1.000–3.762pp), with conditional95% intervals above zero.
The earlier [256-object Point-MAE confirmation](chamfer_depth_tuning_results_20261030.md)
uses a different cohort; its68.741319% is not the new140-cohort66.000000%.

[Open] Operational promotion is a user decision based on this evidence,
not a new accuracy experiment, global optimum, external replication or full
benchmark result. The whole policy changes multiple factors versus old C/H;
N8's isolated contribution is not identified by that transfer comparison.
Scan PointNeXt PM−terminal interval includes zero and originalseed0 ties51%.
Background35 still assumes corruption identity, so this is not a uniform
unknown-corruption deployment protocol. GSD remains an experimental arm,
not part of the promoted baseline; previous positive/null findings remain.

[Code] Promotion verification: native-free CLI preview and policy guards;
CPU worker fixtures exercise both datasets/four heads, with deliberately
wrong terminal and correct PM predictions; archive fields, CSV aggregation,
source/state guards and unchanged old reporting are checked. These checks
are software evidence, not new GPU accuracy evidence.

[Run/Decision] Published normally to `origin/thesis-integration` at
`f89944285cf4a18878185689538fc51822c32252`, with495CPU tests/412subtests
and78separate pinned NumPy1 checks passing. After the user's explicit
follow-up instruction, owned `tta-depth-transfer-a100-20261031-r1` was
closed and the server inventory verified empty at12:04UTC. Both full archive
SHA identities were rechecked locally and on Drive before closure.
[Closure receipt](../result/preparation/chamfer_depth_transfer_20261031/runtime_closure_20261031/runtime_closure.json).


## 2026-11-08 — matched High-RAM speed-study batch override

[Run/User decision] The [full speed study](lion_guidance_macro14_results_20261108.md)
uses common B128/final36 after a measured B32/B64/B128 throughput-and-memory
selection on A10080 and verified transfer to the continuation runtimes. This
is the comparison baseline for this Point-MAE/ModelNet40-C study. The separate
multi-head/multi-dataset entrypoint above retains its B32 locked profile;
B128 capacity and numerical behavior have not been established for every
other head or dataset. No global policy/default or existing artifact is rewritten.


## 2026-11-08 — current comparison record with corruption-independent horizons

[User decision/Run] For the completed Point-MAE/ModelNet40-C speed comparison,
use the [common-horizon all15 record](lion_guidance_uniform_horizon_results_20261108.md):
N5 terminal at gamma/eta=.01/.01; tuned N8 terminal and N8+PM at .03/.003;
p=.95; cheap N8+PM with tau=.1; all15 use the same horizon within a method,
PM[2,4,6,terminal], B128/final36, seed0, all2468objects/corruption. TerminalN8
accuracy is the last saved N8+PM readout; its separate latency is unmeasured.

[Run] N5terminal61.445165%, tunedN8terminal62.571583%, N8PM63.735818%,
cheap63.722312%; cheap saves27.673026% time with−.013506pp accuracy difference,
conditional95%CI[−.180983,.153971]. The report contains all15 individual
accuracies/counts, paired diagnostics and timings. Original8/35 and B32
multi-head entrypoint settings above are historical executable profiles,
not the new corruption-independent comparison. Their code defaults are not
silently changed by this documentation update. Background short-horizon
accuracy is substantially belowN35; retain both policies/results.

[Open] One seed/development-exposed policy revision, native/runtime effects,
no fresh terminal-onlyN8 latency, repeated-seed/unseen-generalization or
isolated unguided-attribution claim. No automatic cheap/default promotion.

## 2026-11-14 — accepted full-data accuracy comparison

[Run/Code] The frozen current proximalN8+PM policy has now been compared with
uniform originalTerminalN5 across all15/s5/fullModelNet2468 and Scanmain_split581,
all4source heads, B32/tailsretained/freshseed0 per corruption. All60groups and
240raw head archives independently recounted; final host/Drive persistence
confirmed. [Observed8cell table/source identities/limits](fulltest_n5_proximal_n8_results_20261114.md).
This adds accuracy evidence under this exact common-host/frozen-head protocol;
it does not change the operational baseline, establish multi-seed reliability
or a speed gain relative to N5, or isolate horizon/reconstruction/readout effects.
