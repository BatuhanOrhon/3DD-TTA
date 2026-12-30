# Reproduction Gap: Current Diagnosis

## 29 Aralık 2026 · İki CF30 sırası

[Run/Inference] [Dört filtre paketi](xyz_next_20261228.md). Temiz ve 15 bozulma dahil 240 × 16 × 3 = 11.520 CF30 eşlemesinde hazırlanmış girdi, geçerlilik, indis, t ve ε özetleri eşit. 748 argmax değişti. Bunlar 748 bağımsız nesne değildir. Aynı karşılaştırmalarda 11.470 satırda en büyük mutlak logit farkı 1e−4'ü aştı. İlk ayrışma yalnız 26 sabit örneğin ayrıntılı izlerinde sınandı. Tekrarlarda aynı kaynak, sıra, girdi ve çekim kaydı korunmalı. İki sonuç ayrı raporlandı.

## 28 Aralık 2026 · r2 üzerinde ilk ayrışma

[Run/Inference] [Aynı sıra ve iki farklı sıranın 26 satırı](xyz_next_20261228.md) ilk Chamfer geri yayılımına işaret ediyor. Çekim ve eşleşmeler aynı. 78 izli karşılaştırmada 77 ilk adım, 1 ikinci adım. [Ters katkıların toplam sırası](evidence/xyz_next_20261228/20261228T215946Z_xyz_trace5_collisions.csv) ilk adım farklarındaki 2.804 bileşenin tümünü yeniden üretebiliyor. Donanımın gerçek ekleme sırası doğrudan gözlenmedi. İzli ve izsiz çıktılar da farklı. Önceki 236 kararın her biri üzerinde iz kaydı yok. CF30 kontrolü değiştirilmeden yeni kollarla birlikte iki sıra halinde raporlanacak.

## 28 Aralık 2026 · Sabit CF30 satırları

[Run/Open] [Denetim](xyz_next_20261228.md) seçilen 12 + 14 anahtarı ve giriş maskelerini eşledi. [İki eski sıra](evidence/xyz_l4_20261228/20261228T065208Z_xyz_full5_20261228T105251Z_xyz_cross5.csv) arasında yalnız bir argmax farklı olmasına karşın 26/26 CF30 logit vektörünün azami mutlak farkı 1e−4 üstünde. Eski kontroller yeniden kullanılamaz. İlk sapmanın yeri bilinmiyor.

## 28 Aralık 2026 · Aynı L4'te CF30 karar sapması

[Code/Run] [İlk eşleme ve tekrar](xyz_l4_20261228.md) · [3.840 ortak girdinin satırları](evidence/xyz_l4_20261228/20261228T065208Z_xyz_full5_20261228T105251Z_xyz_cross5.csv). Aynı açılış, ağırlıklar, başlıklar, B1, maske, satır anahtarı ve tekrar atanan tohumlarla t52 skorları birebir. Filtreli CF30’da 104/1.920 ModelNet ve 132/1.920 Scan kararı farklı. 103 ve 131'i bozuk girdilerde. Çağrı sırası ve işçi kolları farklıydı. ModelNet'te CF30'un 14 net bozuk doğru kaybı ilk B farkı olan 10'dan büyük. Doğru sayıları değişen bir temel yönteme karşı tek tohumla küçük farkın kanıt gücü sınırlı. T4/L4 değişimi tek açıklama olamaz.

[Open] İlk sayısal ayrışmayı tekrarlı adım kaydıyla saptamadan rastgele çekim, gradyan, normalizasyon, uygulama sırası ya da tek bir CUDA işlemine atıf yapma. Varyansı küçültmek için farklı bir CF30 türevi kullanılırsa kayıtlı yazar uygulamasının sonuçları da korunmalı.

## 28 Aralık 2026 · [Yalnız yerel eşli LION kıyası](lion_validation_20261228.md)

[Run/Open] Yeni 128'lik panellerde P8 PM, yerel N5 son kararını üç kümede geçti. G8'e karşı Scan %95 aralığı [−0,399, +0,365] puan. ShapeNet'in 128 satırında yeni koşunun kaynak logitleriyle tam kaynak koşusu birebir eşleşti. ModelNet ve Scan'de eğitimden üretilen girişler kullanıldı. Bu sayıları 3DD-TTA tam test sonuçlarıyla veya eski pilotlarla doğrudan karşılaştırma.

## 28 Aralık 2026 · [Dondurulmuş Point-MAE ve veri üretimi](lion_source_20261228.md)

[Run/Inference] BFTT3D `main_split` Scan %34,08 ve SMART-PC ShapeNet-C %56,55. 3DD-TTA yayın farkları −27,42 ve −2,75 puan. Tek bir sınıf eşlemesi her iki 15 tür toplamını da iyileştiremiyor. Son beş kararın etkisi sırasıyla −0,017 ve −0,001 puan. Scan'de iç içe seçilmiş daha fazla nokta ve şiddet 8 açığı kapatmıyor. MATE eğitim YAML'ı arka plansız Scan'i işaret ediyor. Önceki arka plansız Gaussian kontrolü %42,69. ShapeNet'te SMART-PC MATE-SO* ile 15/15 tür bir ondalıkta eşleşti. 3DD-TTA'nın tam dizi, bölüm, ağırlık ve hesap kayıtları eksik. Yerel N5 kıyasıyla yayın üstünlüğü çıkarılamaz.

## 28 Aralık 2026 · [Scan ve ShapeNet için fork öncesi değerlendirme](lion_fork_audit_20261228.md)

[Code/Run/Open] `107305f` ile `6d94b40` karşılaştırıldı. 581 Scan etiketinin sırası ham H5 ile aynı. Eski okuyucuda etiket biçimi düzeltildikten sonra 8.715 Scan ve 153.915 ShapeNet girdisinde koordinat farkı çıkmadı. Ters dönüşümde aynı temsili çıktı kullanıldı. Scan'in yerel Gaussian girdisi 1.024 nokta, yazar kodunun üretim ayarı 2.048. Üreticinin şiddet 8 ve okuyucunun şiddet 5 kullanması da açık. Yazarların gerçek verisi ve ağırlıkları doğrulanmadan bu farkları doğruluk kaybının nedeni sayma. Sayısal denetim FPS öncesinde bitti.

## 26 Aralık 2026 · LION kontrolü bütün türlerde sabit

[User report/Run/Open] [B128, 8 Kasım](lion_uniform_20261226.md) karşılaştırmasında diğer 14 tür aynı kaldı. Özel Background kaldırılınca yerel gradyanlı son karar 892, proksimal PM 743 doğru kaybetti. İki taraftan kaldırmanın farkı +0,402 puan. Yalnız kontrolden kaldırmanın farkı +2,410 puan. Bu iki soru ayrıdır. B32 için aynı 14 türün kayıtları koşular arasında da değişti. Sabit N5 ile karşılaştırma, yayımlanmış sonuçları yeniden üretme ve eşit N’de hız aktarımı hâlâ ayrı sorular.

## 26 Aralık 2026 · Alt panel ve tam test aynı iddiayı desteklemiyor

[Run/Open] [31 Ekim 140 nesne analizi](lion_next_tests_20261226.md) ortak tohum 0’da 8/35 PM eksi 5/35 için dört olumlu DGCNN ve CurveNet farkını doğruluyor. Tam B32’de tek proksimal N8, ModelNet40-C DGCNN’de −609 ve CurveNet’te −516 net doğru. Eski özel çizelge, 10/30 C kontrolü ve tek N5 ayrı tutuldu. [Yeni tablo](evidence/lion_paper_20261226/coverage.csv) eksik tam B32 Point-MAE özgün karşılaştırmalarını boş bırakıyor.

## 26 Aralık 2026 · 3DD-TTA’yı hangi kontrol temsil ediyor?

[Code/Run/Open] [LION yeniden sayımı](lion_paper_20261226.md) tek N5 ile yalnız Background türünde 35 adım kullanan yerel 5/35’i ayırdı. ModelNet40-C, Point-MAE ve B128’de proksimal N8 + PM için tek N5’e göre +2,277 puan, 5/35’e göre −0,132 [−0,454, 0,186] puan. Hız karşılaştırmasında iki N8 kolunda gürültü 300/300 blokta aynı, yerel ve şekil latentleri ayrı ayrı 0/300. Aynı nesneler karşılaştırıldı. Latent başlangıçları birebir eşleşmedi. [Altı tam B32 karşılaştırmasında](evidence/lion_paper_20261226/history.csv) proksimal sonuç dördünde daha yüksek. Yayımlanmış iki kümenin protokolüyle tam eşlik kurulmadı.

## 19 Aralık 2026 · Test verisi ve kaynak kaybının ayrımı

[Run/Code/Inference] [Yeni arşiv denetimi](scan_publication_audit_20261219.md) ModelNet40-C çıkarımında etiketle ağırlık güncellemesi, araştırmacının önceki etiketli sonuçları kullanması ve dış önselin temiz test NLL’sine göre seçim reçetesini ayırıyor. Mevcut Scan testinde CurveNet kaynağına göre pilotun kapsadığı 10 türde +29, dışındaki beş türde −207 doğru var. Cutout ve Density’de bozuk test görünümü temiz 1.024 noktanın alt kümesi değil. Aynı bozuk girdi üzerindeki eşli karşılaştırmalar geçerli kalıyor.

## 2026-12-19 · ScanObjectNN-C ve PointDA-10

[Run/Inference] [Üç farklı referansı](transfer_validity_20261219.md) ayır. CloudFixer makalesinde PointDA-10 için altı yön, yerelde yalnız ScanNet hedefli iki yön var. GSDTTA Tablo 2 ayrı ağırlık ve güncelleme protokolüyle ScanObjectNN-C ölçüyor. [Yeni kaynak denetimi](gsd_scan_20261219.md) ve [düzeltme ile zarar verme ayrımı](scan_mechanisms_20261219.md) başlangıç doğruluğu ile aynı modelin uyarlama faydasını ayrı hesaplıyor.

## 2026-11-04 — decoded physical pilot does not close an accuracy or stability gap

[Run/Inference/Open] [Frozen32-ID/all15/seed0 pilot](decoded_physical_accuracy_20261104.md)
finds PM65.2083%operationalbaseline,65.625%live0,65.2083%fullphysical,
65.0%H8. These subset figures are not full-benchmark paper parity. Paired
physical-versus-control intervals include0; zero-weight compatibilityfails
45/240B2cases despite identical source/native/state/RNG and matchedphysicalF.
The oldGaussian2-ID controlledrepeat success therefore cannot establish
all-corruption reproducibility. H8 reducesfull-derivativecost but stillcosts
morethanoperationalSCD+PM. Keepbaseline; numericalboundarydiagnosis precedes
further accuracyattribution. No verifiedroot-causekernel or speculativefix.


## Current amendment — 2026-10-19

[Run/Inference/Open] The dated September diagnosis below is retained as
history. The multibackbone study now has complete source/original3DD/GSD
coverage for six dataset/backbone cases (18 accuracy rows, seed0/severity5),
plus four-head GSD-only Scan readouts. Exact GSDTTA reproduction is still
unresolved: published alternative weights, training splits/preprocessing and
corruption identities are not the authors' verified experimental assets.
ModelNet CurveNet is7.3687pp below its paper source target, despite the small
Scan CurveNet gap; numerical closeness for selected rows is not parity.
Scan DGCNN clean68.6747% and corrupted32.7826% already indicate weakness before
adaptation. Strict loads, labels and split membership pass; no single cause
has been identified for the paper deficits.

[Run/Inference] The earlier Point-MAE Scan severity diagnostic found severity1
Gaussian60.59% close to reported59.0%, but its complete13-corruption mean49.28%
remained below the corresponding reported69.0%. No-background only partly
closed that Gaussian gap. Thus a global severity swap is not an established
explanation; those Point-MAE tests are also not a three-backbone severity sweep.
Continue to report main_split581/severity5 and exact checkpoint provenance.

[Inference/Open] GSD terminal is below original3DD in all six current cases;
Scan probability mean exceeds original for CurveNet/DGCNN, not PointNeXt.
The flows differ in batch, horizons, decoder and scheduler, so none of these
differences isolates spectral guidance. Same-flow spectral0 controls and seed
replication remain unexecuted. ModelNet DGCNN GSD has full coverage via13+2
attempts but lacks the old13 final LION state/RNG continuation proof.
[Final tables, provenance, limitations and falsifiers](gsd_multibackbone_final_findings_20261019.md);
[source discrepancy audit](gsd_multibackbone_source_results_20261018.md);
[severity evidence](colab_scanobjectnn_severity5_20261017.md).

[Code] 2026-09-23: GSD-only implementation is now authorized on a separate
branch; see [the current audit/design](gsd_integration_20260922.md).
Baseline `tta.py`, model, dataset, preprocessing, FPS and control equations
are preserved. [Open] This development does not close the paper reproduction
gap or Point-MAE checkpoint provenance question and supplies no GPU accuracy
evidence. Compare only matched eval/raw original-style controls.

## The three numbers that must remain separate

| Value | Status | Meaning |
|---:|---|---|
| 65.7% | **[Paper]** | Published WACV 2025 ModelNet40-C mean for 3DD-TTA with Point-MAE |
| 66.1% | **[Code]** | Mean shown in the repository README's 3DD-TTA table |
| ~63% | **[User report]** | Local Colab run of the original code; no archived run bundle yet |
| ~63.5% | **[User report]** | Local best GSD-script observation; no archived run bundle yet |

The local gap is therefore approximately 2.7 points from the published paper or 3.1 points from the README, pending exact artifacts. The approximately 0.5-point GSD improvement is not yet statistically or procedurally verified.

## What has already been ruled down

- **[Run]** Complete source-only evaluation at `result/modelnet40_c/source_only/20260912-111822_source-only_seed0/` completed all 15 severity-5 corruptions with frozen Point-MAE and FPS(1024), but obtained 53.69% macro accuracy versus the README 57.6% reference. Thus the gap begins before LION/TTA under the recorded Colab protocol.

- **[Code]** The archived source-only evaluation matches upstream's own source path exactly: direct `data_<corruption>_5.npy` loading, FPS to 1024 points, and frozen Point-MAE `classification_only`. **[Run]** all arrays have 2,468 examples and labels span 0--39, consistent with the expected ModelNet40-C test layout. The README explicitly designates the Zenodo pre-corrupted download for ModelNet40-C; its local corruption-generation instruction concerns ShapeNetCore/ScanObjectNN. This makes a locally introduced source-only preprocessing change unlikely, but cannot establish byte-identical data/checkpoint assets because authors publish no hashes.

- **[Run]** The matching `data_original.npy` clean control achieves 90.64% (2237/2468) with the same label file, Point-MAE checkpoint SHA-256 `507e0bbf...aec75`, batch size, FPS(1024), frozen classifier path and Colab environment. Thus the 53.69% corrupted-source macro is not explained by an obvious failure of this classifier on the paired clean input. This internal control has no author-published checkpoint-appropriate clean reference, so it does not establish external reproduction parity.

- **[Code]** Current `tta.py` is almost the upstream baseline; method additions are primarily in separate scripts. The low baseline is unlikely to be caused simply by GSD logic contaminating the original path.
- **[Code]** ModelNet40-C loader selects severity 5. **[Paper]** Table 2/Section 4 do not themselves state a severity number, so equivalence between the paper table and this released-code protocol is plausible but not yet proven.
- **[Code]** The main path performs the LION scale/rotation and Point-MAE resampling operations expected by the repository.

These observations narrow the search but do not prove parity.

## High-priority explanations

### P0 — Data and checkpoint identity

Different downloads, corruption-generation versions, incomplete files, or checkpoints can shift all methods. Record file paths, sizes, and SHA-256 hashes for:

- Point-MAE checkpoint;
- LION checkpoint(s);
- ModelNet40-C archive or every evaluated corruption file;
- any normalization/config assets.

### P0 — Environment drift

`requirements.txt`, `env.yaml`, and the Colab notebook do not define one identical environment. PyTorch, CUDA, `diffusers`, kNN/FPS extensions, NumPy, and compiled point-cloud ops may differ. The original requirements pin an old `diffusers`, while the Colab path may resolve a newer scheduler implementation.

### P0 — Stochasticity and aggregation

Random interpolation and diffusion noise are unseeded; CUDA settings may also be nondeterministic. Batch size changes the order/association of random draws. A single run can therefore differ from another even with identical arguments. Existing logs do not report variance.

Confirm that the reported mean is the macro-average of all 15 per-corruption accuracies and that resumed CSVs do not duplicate or omit corruptions.

### P1 — LION inference mode: confirmed discrepancy

**[Code]** Original LION trainer evaluation calls VAE/prior eval, while the fork inherits its byte-identical demo wrapper with no eval calls. Baseline/GSD model setup puts only Point-MAE in eval. The supplied config activates 0.1 dropout in the local prior and local encoder/decoder. Frozen weights/no_grad do not disable dropout. Original LION revision: `7711b3d185752eeb632d095494876e4de15f3195`; exact sources and wrapper hash are in [the follow-up audit](code_audit_20260912.md).

**[Inference]** Accuracy/variance impact is not measured and published 3DD-TTA runtime modes are unknown. Prioritize isolated legacy/eval A/B after artifact/source-only identity controls, without changing scheduler/rates/style/lambda. Preserve guidance input gradients and explicitly pair interpolation/VAE/noise draws.

### P1 — Scheduler semantics

The baseline and GSD paths do not currently instantiate DDIMScheduler identically. `set_alpha_to_one`, timestep spacing, prediction type, clipping, and library version can alter reconstruction. Compare scheduler configs serialized at runtime, not source defaults alone.

### P1 — Hyperparameter/protocol mismatch

The paper describes `lambda=0.96`, while repository defaults use 0.95. Background versus normal reverse steps, batch size, guidance rates, sampling points, and classifier voting/augmentation must be matched exactly. Even small differences can interact with loss sums.

### P1 — Output/resume contamination

Baseline output is append-oriented and GSD CSV resume logic can combine incompatible configurations if filenames are reused. Existing CSVs omit important configuration fields. Every new run must use a fresh immutable directory.

## Lower-priority but important code questions

- Which global/style representation should be used for final decoding?
- Are gamma and eta semantically mapped as intended when they are unequal?
- Does the classifier checkpoint load strictly and completely in both baseline and GSD paths?
- Do `knn_cuda`, FPS, and custom extensions behave identically across Colab GPU/runtime versions?
- Is the data order/class label map identical to the reported setup?

## Controlled diagnosis sequence

1. Preserve/archive the existing failing run if available; establish a reviewed clean main-based branch without losing knowledge/user work.
2. Add artifact/seeding/count controls while preserving original adaptation mathematics; inspect data/checkpoint hashes and environment.
3. Verify the complete source-only corruption row before interpreting LION effects.
4. Test original TTA legacy versus LION eval mode on Gaussian/background, seeds 0,1,2 and explicitly controlled common draws.
5. Archive direct LION encode/decode reconstruction (distinct from unguided perturbed DDIM), then full original 3DD-TTA under the selected mode.
6. Serialize schedulers; investigate dependency, lambda, steps or batch one factor at a time if the gap persists.
7. Require spectral-off GSD tensor/prediction parity with the selected baseline, then turn on one spectral band.
8. Defer sum/small-step, dynamic and PxP trials until these gates pass. See [execution batches](clean_restart_batches.md).

## Decision rule

A cause is accepted only if changing that single factor produces a repeatable, directionally consistent change and restoring it restores the old behavior. Correlation with a branch or environment label is not sufficient.

## Current conclusion

**[Inference]** The verified LION mode discrepancy is now a high-priority one-factor test alongside data/checkpoint/environment controls; no accuracy root cause is confirmed. This refines the earlier environment/stochasticity-first hypothesis rather than disproving it. Required evidence is a complete baseline bundle and controlled dropout A/B, not another unmatched method sweep.

## Operational update - 2026-09-15

The historical next-action text above is superseded by
`session_handoff_20260915.md`: eval/raw is provisionally selected from complete
matched seed-1/2 runs, EMA remains an ablation, and source-only severity 1--5 is
the active diagnostic. No source-data root cause has been established.

**[Code/Run/Inference]** The new `code_audit_20260915.md` identifies a concrete
source-path candidate: FPS requests 1024 outputs from 649/724/768-point
Density/Cutout/LiDAR files, and its bundled kernel contains an origin filter.
Index repetition is unavoidable for those lengths; the actual binary's filtering
and classifier effect await Colab evidence. These corruptions already have
source deficits of about 9.87/8.12/9.16 pp against rounded paper cells.
Investigate this alongside data/checkpoint identity if severity does not resolve
the descriptive gap. A preprocessing-only identity control would separate that
effect from LION reconstruction. Updated final style and SCD scaling are queued
TTA candidates, with no newly measured accuracy gain.


## 2026-10-25 — later literature does not establish exact baseline reproduction

[Paper/Code/Run/Inference/Open] The [citation audit](3dd_tta_citation_reproduction_audit_20261025.md)
starts from study base`4c5be0e` on isolated`gsd-3dd-citation-audit`. It verifies15
primary/reference citations within a documented bounded search. GSDTTA reports
rerunning3DD on DGCNN (ModelNet71.69/source66.51; Scan57.08/source55.72).
Uni-Adapter reports implementing3DD on Uni3D-Large (ModelNet56.06/source59.15,
Scan30.78/source38.07, Shape55.30/source57.92), B1/s5 and a timestep search;
three authors overlap original3DD. Neither is an exact Point-MAE reproduction,
and their raw data/checkpoint/log identities are unavailable. No later accessible
study here establishes the original65.7/64.3/69.8 as an independently verified
exact rerun. Citation-only studies and identical printed cells cannot supply it.

[Paper/Code] Original main tables do not explicitly name a severity level;
AppendixA Gaussianσ.03 supports5, as does the released evaluator. Pinned
upstream`107305fd7baf40b359f31c07d235599198be7324` still has unseeded generator
severity8 versus evaluator5. The already-repaired local generator and existing
Scan s1full13/profile controls remain valid: randomness/severity is plausible
but not a demonstrated complete cause. Canonical ModelNet byte parity was
already established, so local random regeneration is not a sufficient explanation
there. Original README printed66.1 also conflicts with its own displayed-cell
mean65.44; preserve it separately from paper65.7 rather than choosing a target.

[Run/Limit] SVWA's Gaussian32.5 and mean33.1 are confirmed in its primary paper;
the existing checkpoint receipt shows different weights from our3DD asset.
This is protocol-family evidence, not exact reproduction. No fresh checkpoint
inference or stochasticity experiment was run. Exact authors' arrays, weights,
preprocessing/aggregation and logs or clarification remain the falsifier.
Raw literature and SHA/CRC receipt are linked from the audit; immutable historical
results in the original root were not modified.

## 2026-10-25 — source-family agreement and downstream reporting variation

[Paper/Run/Inference/Open] The [expanded reporting audit](pointcloud_tta_reporting_audit_20261025.md)
adds source references previously missing from the comparison: SVWA CurveNet
ModelNet64.0 (suppTable3p3) versus our64.0113, and CloudFixer full15Point-MAE
53.70 versus our53.6899. Our ModelNetDGC58.7979 also matches SVWA58.8;
PointNeXt65.8320 remains1.1580pp belowGSD66.99 and1.1980 belowCF67.03.
Thus all localbackbones must not be declared broken merely because selected
GSD/3DD target rows differ. SVWA-linked ModelNet checkpoint-family consistency
is supported; full paper/data/checkpoint identity is not established.

Source training matters before adaptation: originalMATE53.9/45.7/57.6 differs
from its joint-trained57.6/45.6/59.3. Original3DD Scan61.5 is not universally
repeated in laterPoint-MAE papers. ScanDGC32.7826 remains belowSVWA37.9;
its cause staysopen. Existing severity/split controls and canonicalModelNet
byte-parity evidence are unchanged, and no random-draw variability was measured.

The audit distinguishes explicit copied numbers, changed-protocol author
reruns and unknown provenance. The MATE64.3→SMART58.9→PG58.90 chain shows why
identical later methodnames need an immediate numerical donor, not just the
originalcitation. CloudFixer six/all15, CF/CF-O, and PointCache/BayesMM7/8term
means demonstrate non-random explanations for selected differences. These
findings do not isolate the cause of our residual gap or prove other papers'
results incorrect. Exact author assets/protocol/logs remain the falsifier.

## 2026-10-25 — final interpretation, without closing unresolved gaps

[Inference/Decision/Open] [Reliability conclusion](tta_accuracy_reliability_conclusion_20261025.md):
ModelNet Point-MAE/DGCNN/CurveNet source-family agreement and existing internal
checks weaken the claim that a generic local evaluation defect explains all
paper gaps. Reviewed papers demonstrably differ in source training, adaptation
protocol, corruption subset and averaging; some baseline numbers are inherited.
This supports a protocol/provenance comparability issue, not a proof that our
implementation is correct under every condition. ScanDGC and exact paper-asset
parity remain open. Some Scan/Shape generation is documented, but universal
regeneration and random draws as the quantitative cause are not established.
Our canonical ModelNet data already match bytes. Preserve matched local results
with their limits and do not relabel them exact paper reproductions. No new run.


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
