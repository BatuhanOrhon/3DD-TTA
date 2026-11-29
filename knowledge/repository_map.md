# Repository Map

## Current baseline entrypoint — 2026-11-29

[Code] `run_baseline.py` dispatches `calibrate`, `run`, `finalize` and `verify` to `scripts/run_cloudfixer_surface_four.py`. The frozen heads use `scripts/cloudfixer_surface_four_runtime.py`, the surface gate in `cloudfixer_rotation.py` and the updates in `cloudfixer_diffusion.py`. Point2Vec uses `scripts/run_cloudfixer_rotation.py --phase pose_pca_surface_t50` for a fresh baseline and `feedback_surface_full` for the archived pilot-reuse protocol. Historical 3DD-TTA flag-based commands and the LION profiles retain their dedicated implementations. [Current settings and evidence](current_baseline.md)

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


## Historical LION entrypoint — 2026-11-08

[Code/Decision] `scripts/eval_chamfer_baseline.py` defaults to
`lion_proximal_pm_n8_v1` / `3dd_proximal_pm_baseline`: all-corruptionN8,
existing `lion_guidance_pilot.sample` cheap tau=.1, controlled backend and
PM2/4/6/terminal through the shared trajectory/artifact worker. Single
ModelNet40-C/Point-MAE defaultsB128; other supported selectionsB32.
Historical profile/worker remains explicit via
`--baseline-profile chamfer_pm_n8_v1`. Shared worker backend override and
sampler scheduler observer are optional; their prior callers keep defaults.
CLI integration is CPU checked, not yet GPU rebenchmarked.
[Exact policy and limits](current_baseline.md).

## Historical baseline entrypoint — 2026-10-31

[Code/Decision] `scripts/eval_chamfer_baseline.py` selects the operational
`chamfer_pm_n8_v1` policy and method `3dd_chamfer_pm_baseline`, using the
frozen transfer validator/worker in `scripts/eval_chamfer_depth.py`.
The shared multibackbone worker reports PM in standard CSV/NPZ predictions
only when this policy is selected; terminal logits/predictions remain
diagnostics. Historical entrypoints retain their defaults.
[Settings, usage and evidence](current_baseline.md).

## GSD v1 branch additions - 2026-09-23

[Code] On `gsd-development` from `79cc027`, the new files below supersede
the historical descriptions of identically named legacy GSD files later in
this map. Existing baseline/model/preprocessing files retain their behavior.

| File | Current responsibility |
|---|---|
| `graph_spectral.py` | Static detached latent XYZ graph, spectral target, numeric checks and graph diagnostics |
| `tta_gsd.py` | SCD plus spectral fidelity trajectory; weight zero delegates original TTA |
| `gsd_protocol.py` | GSD-only argument guards, batching adapter, contract and diagnostic aggregation |
| `run_baseline.py` | Additive `gsd_latent_spectral_v1` dispatch; existing methods preserved |
| `eval_gsd_tta.py` | Print/execute fixed original/off/on Colab command matrices |
| `scripts/colab_gsd_pilot.sh`, `scripts/colab_gsd_all15.sh` | Existing-environment Colab launchers |
| `tests/test_graph_spectral.py`, `tests/test_gsd_*.py` | CPU numerical, trajectory and protocol checks |

[Code] Safe method ID: `gsd_latent_spectral_v1`. Scientific name:
GSD-inspired latent spectral guidance. See [design](gsd_integration_20260922.md)
and [Colab commands](colab_gsd.md); no PxP implementation was migrated.

**Branch context, 2026-09-12:** active `baseline-repro-clean` contains main's baseline code. Variant paths and current-default comparisons in this historical map refer to audited legacy revision `53ba252` on `pxp-gradient-projection`; those variants were not migrated. See `clean_restart_batches.md` before implementation.

## GSD smooth-spectrum v2 branch additions - 2026-09-26

[Code] Branch `gsd-smooth-spectrum` adds opt-in method
`gsd_latent_spectral_smooth_v2`; v1 dispatch and defaults are retained.
`graph_spectral.py` builds fixed dense heat-kernel or hard-M filters with
`3*N` reduction; `tta_gsd.py` uses them in the existing guidance host;
`gsd_protocol.py` records v2 profile/beta/normalization; `eval_gsd_smooth.py`
constructs v1/hard-v2/smooth-v2 smoke and pilot command matrices. See
[the test plan](gsd_smooth_spectrum_test_plan_20260926.md). The 111-test CPU
suite passes; Colab validation and the full-spectrum operator's memory/runtime cost need
measurement before any promotion.

## Baseline execution path

```text
main_3dd_tta.py
  ├─ utilities_3dd_tta.py: ModelNet40-C loading and preprocessing
  ├─ models/lion.py: LION encode/decode and diffusion priors
  ├─ tta.py: latent perturbation, DDIM reverse process, SCD guidance
  └─ Point-MAE model: frozen downstream classification
```

### `main_3dd_tta.py`

Responsibilities:

- parse dataset/model/adaptation arguments;
- load ModelNet40-C and the source classifier;
- load LION;
- normalize each point cloud;
- interpolate to 2048 points when necessary;
- scale by `3.3885` and rotate axes for the LION convention;
- call `tta()`;
- undo rotation, normalize, farthest-point-sample 1024 points;
- classify and append an aggregate result.

Background corruption uses more denoising steps than other corruptions. The script does not establish NumPy/PyTorch/CUDA seeds and does not persist a complete run manifest.

### `tta.py`

The near-upstream baseline. It encodes the input, perturbs the local latent at a selected DDIM timestep, predicts a clean local latent, computes SCD on the first three local-latent channels against the original latent, and differentiates with respect to sampling state/conditioning. Decoding occurs only after the loop (`tta.py:68-90`); previous decoder-space SCD wording is superseded. The classifier remains frozen.

Current branch differences from upstream are operational rather than method-level: integer step handling and output-directory creation. This is important because the approximately 63% local baseline cannot be blamed on GSD code being injected into `tta.py`.

### `utilities_3dd_tta.py`

Contains ModelNet40-C loading, normalization, point interpolation, rotation, and sampling utilities. Severity is fixed to `_5` in the ModelNet-C path. Interpolation uses NumPy randomness when expanding point clouds, making runs stochastic unless seeded.

### `models/lion.py`

Defines hierarchical global/local latent encoding, diffusion priors, and decoder pathways. Different internal methods do not obviously use the same raw-versus-processed style representation at decode time. Any global-latent adaptation must first specify and test this contract.

The wrapper is byte-identical to original LION at revision `7711b3d`; neither wrapper calls eval. Original LION's trainer sampling does set VAE/prior eval, unlike current fork setup. This leaves active dropout in the current TTA path; accuracy impact is unmeasured. Current `style_mlp: ''` makes global2style identity, so original versus updated final style is the relevant difference for this supplied configuration. See the [audit](code_audit_20260912.md).

## Graph-spectral paths

### `graph_spectral.py`

Builds a dense outlier-aware RBF kNN graph and returns Laplacian eigenvalues/eigenvectors. Key implementation facts:

- main input is shaped as `B × N × 4` LION local latent;
- dense `B × N × N` matrices and `torch.linalg.eigh` imply high time/memory cost;
- the graph is symmetrized and thresholded;
- isolated nodes receive a large diagonal term intended to move them toward high frequencies;
- self-neighbor behavior and `knn_cuda` distance units still require direct tests.

### `tta_gsd.py`

Adds low/mid/high spectral coefficient losses and optional spectral-power loss to SCD. The static mode computes a basis once from the original corrupted local latent. The dynamic mode recomputes a current basis periodically and projects both the denoised estimate and the original latent into that basis.

This is a spectral fidelity regularizer, not an explicit inverse-GFT point-shift optimizer. It does not implement GSDTTA's classifier/model adaptation.

### `eval_gsd_tta.py`

Runs full evaluation and supports static/dynamic settings. Defaults differ materially from the original baseline and from the GSDTTA paper: spectral bands, steps, loss weights, and scheduler details must be included in every comparison. Resume logic and CSV metadata are not currently strong enough for cross-run aggregation without manual inspection.

### `tta_gsd.py` / `eval_gsd_tta.py`

The current branch integrates dynamic graph updates into these main GSD files. Use the term **dynamic eigenbasis** rather than “continuously updated `U_0` vector”: `U` is an eigenvector matrix, and it is recomputed only at the configured interval.

### `tta_gsd_physical.py` / `eval_gsd_tta_physical.py`

Build a graph basis from physical XYZ coordinates and apply it to corresponding local latent points. This assumes LION preserves point ordering/correspondence sufficiently for the physical basis to act on latent channels. That assumption is experimental and must be checked.

## Global/local diffusion variants

### `tta_gsd_dual_seq.py`

Sequentially denoises the global latent and then guides local latent denoising.

### `tta_gsd_dual_sync.py`

Denoises global and local states together. Later history changed it to update the global state continuously using gradients. The default evaluation path may use static style at final decode, so interpretation depends on the decoder contract.

These variants are research extensions, not components of the cited 3DD-TTA algorithm.

## PixelAsParam-inspired variants

### `tta_pxp.py`

Computes separate spectral and SCD gradients. On negative alignment, it projects the Chamfer gradient away from the spectral gradient, giving spectral guidance priority.

### `tta_pxp_sym.py`

Projects both gradients symmetrically when they conflict. Projection strength is controlled by two delta parameters.

### PxP evaluation/grid scripts

Provide pilot sweeps but do not yet archive mechanism diagnostics or a complete reproducibility manifest. The symmetric evaluation output schema appears to need correction because row fields and header fields can diverge.

## Analysis and test utilities

- `test_latent_knn.py`: documents the intended reshape of flat LION local latents to `B × 2048 × 4`; commit history reverted an incorrect transpose.
- `spectral_analyzer.py`: appears stale relative to the current `GraphSpectralDNA` return shape and must be validated before its outputs are trusted.
- `grid_search_tta.py`: evaluates a small leading subset of samples and is suitable only for pilot screening, not final claims.

## Configuration and environment

- `requirements.txt`: highly pinned legacy environment, including an older `diffusers` version.
- `env.yaml`: less constrained and uses a newer PyTorch/CUDA combination.
- The exact Colab setup is not committed: it must be archived with each run.

The difference between these environment definitions is a primary reproduction variable. Every archived run must state which path was used and include installed package versions.

## Safe method identifiers

Use these identifiers in output directories and tables:

| ID | Meaning |
|---|---|
| `source_only` | Classifier on corrupted input, no LION/TTA |
| `preprocessing_identity` | TTA preprocessing/output contract with LION bypassed, then frozen classifier |
| `preprocessing_identity_seed_stability` | Seed 1/2 repeat of preprocessing identity for stochastic interpolation stability; LION bypassed |
| `pure_vae_encode_decode` | TTA preprocessing followed by raw LION VAE encode/decode; priors, scheduler and guidance bypassed |
| `pure_vae_seed_stability` | Seed 1/2 repeat of the pure VAE control for stochastic stability; not a new TTA method |
| `shared_trajectory_decoder_control` | One raw/eval LION trajectory decoded with original and updated final styles; reproduction control, not a new TTA method |
| `scd_normalization_control` | Original-style eval/raw LION control with opt-in Eq. 11 point-count normalization of SCD |
| `scd_lambda96_control` | Original-style eval/raw LION control with legacy summed SCD and lambdaa=.96 retention |
| `lion_recon` | LION reconstruction without guidance |
| `3dd_original` | Matched original `tta.py` path |
| `gsd_latent_spectral_smooth_v2` | Smooth eigenvalue-weighted or hard-M spectral filter with fixed `3*N` reduction; experimental, no accuracy evidence |
| `gsd_static` | Static latent spectral guidance |
| `gsd_dynamic` | Periodically recomputed latent eigenbasis |
| `gsd_physical` | Physical-coordinate basis applied to latent features |
| `dual_seq` | Sequential global/local diffusion |
| `dual_sync` | Synchronized global/local diffusion |
| `pxp_priority` | One-way spectral-priority projection |
| `pxp_symmetric` | Symmetric projection |

Never reuse a method ID when the semantic algorithm changes; add a suffix or version in `config.json`.

## 2026-10-31 — completed Chamfer variants and executable-history references

[Code] Current entry scripts, sampler/observer/loss, report validators,
calibrators, asset preparation and analysis are indexed in
[chamfer_guidance_methods_results_20261031.md](chamfer_guidance_methods_results_20261031.md).
`run_chamfer_variants_campaign.py` prepares CPU plans; actual historical GPU
controllers/outer launchers and local acceptance scripts are now retained as
byte-identical audit copies in
[the executed-code index](evidence/chamfer_guidance_executed_code_20261031/README.md).
These copies are not a portable/new-runtime execution package. Frozen0fd/95
payloads must be distinguished from the later CPU-verified integration tree.
