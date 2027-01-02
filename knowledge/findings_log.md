# Findings Log

## 2026-11-13 — CloudFixer-O classifier update and paper/code distinction

[Paper/Code/Inference/Open] [Follow-up audit](cloudfixer_denoiser_transfer_audit_20261112.md#2026-11-13-follow-up-cloudfixer-o-changes-the-classifier-after-input-adaptation)
on basec17ed59 pins authorf043e244. Paper4.3 original-versus-adapted KL differs
from released adapted-view cyclic KL; both classifier branches remain live,
geometry is detached, denoiser fixed. The classifier step is after input
adaptation and before probability voting. Head exclusion plus effective
`params_to_adapt` controls optimizer scope; episodic reset controls carry-over.
Default/example episodic mode is not evidence of continual online accumulation.
Effective Point2Vec/PointMAE YAML paths were404, so per-run settings are not
inferred from placeholder script values. Four primary source hashes and static
checks retained; no inference, GPU, experiment, baseline or peer-runtime action.

## 2026-11-12 — CloudFixer denoiser provenance and LION replacement boundary

[Paper/Code/Inference/Open] Static audit on
`research/cloudfixer-denoiser-audit-20261112`, based on shared `3789bcce8f0f9d4e42e50f48cc2ff14def16750b`.
[Full note](cloudfixer_denoiser_transfer_audit_20261112.md) and
[10 primary-source hashes](evidence/cloudfixer_denoiser_20261112/sources.json).
CloudFixer authors train Point-E-derived `base40M-uncond` with XYZ3/3 channels,
12-layer/512-width/8-head Transformer on each source; published non-resume code
initializes weights without an OpenAI checkpoint. ModelNet40 source-training
recipe5000epochs/500-step polynomial schedule is not a verified checkpoint log.
README releases a Drive link; current weight bytes/EMA/epoch are unverified.
Clean test loader is used for checkpoint evaluation, not corrupted-test gradient
training; no separate validation split is claimed. No ScanObjectNN-specific
prior is established by PointDA ScanNet scripts.

[Inference/Open] Source-trained ModelNet prior versus ShapeNet LION, representation,
sampler, transforms and classifier/readout confound architecture attribution.
Raw XYZ denoiser cannot replace our conditioned four-channel local prior
unchanged. Proximal+PM could be ported to physical sampling; accuracy/speed are
unknown until matched controls. No implementation, inference, GPU phase,
training, asset substitution, production/default or peer-runtime action.
Selected integration: note/source receipt/navigation/method/open links only;
verification uses source assertions, local-link and whitespace checks, not model
tests. No `result/` artifact is produced because no experiment ran.

## 2026-11-08 — separate-agent terminal/logit pilot handoff prepared, not executed

[User report/Decision/Open] User requests **only a handoff Markdown file**;
the other agent will implement and run a small pilot in a new Colab session.
[Self-contained handoff](terminal_logit_pilot_agent_handoff_20261108.md) requires
a fresh worktree/new experiment branch derived from latest remote integration.
Documentation source branch `docs/terminal-logit-pilot-handoff-20261108`, base
`87525568f6775da5f906f0ea66b8d5b159756d46`. Proposed scope32objects/all15/s5/
seed0/B32, matched N5/N8 terminal classic/cheap plus cheapN8PM; LM reuses the
same four logits. Includes missing implementation, CPU/technical gates,
canonical setup/Drive/account/source receipts, repeated timing, native limits,
per-corruption archival and no automatic full-run/recovery/teardown boundary.
Selected publication scope is this handoff plus navigation/log updates;
code, existing results, runtime state and both registered NOT_RUN statuses
remain unchanged. Validation: new relative links and staged whitespace/diff
checks; no inference/test suite rerun for documentation-only changes.

## 2026-11-08 — accelerated baseline promoted; terminal and logit tests remain future work

[User report/Decision/Code/Run/Open] On
`feature/proximal-pm-baseline-20261108`, integrated from shared target
`6c40897b77b78bab5c163210ba064af92a7e6715`, the user promotes
`lion_proximal_pm_n8_v1` / `3dd_proximal_pm_baseline` in code and
[knowledge](current_baseline.md). All15 useN8, cheap tau=.1/retained.95,
original encoded style, controlled backend and equal PM2/4/6/terminal.
Single ModelNet40-C/Point-MAE defaultsB128; other supported selectionsB32.
Historical explicit profile and old entrypoints remain. The accepted
[common-horizon report](lion_guidance_uniform_horizon_results_20261108.md)
has63.722312% versus63.735818%, −.013506pp/CI[−.180983,+.153971] and
27.673026% less pipeline time. Its immutable raw/source/derived inputs are
unchanged; this is operational promotion, not an additional accuracy result.

[Code/CPU/Open] Reuses the measured cheap sampler plus existing shared host.
Native-free previews, fixed-policy guards, legacy compatibility, observer/
scheduler/state/RNG/decoder fixtures and both-dataset/four-head composition
are tested. Independent review found a lazy policy import after source freeze;
a fresh-process regression failed before the eager-import repair and passes
afterward. Host audit/cache/RNG/time allocation and float64PM differ from the
speed runner's float32PM; no new GPU smoke, timing or near-tie identity claim.
Gamma/eta metadata is reference-only; cheap applies no style gradient step.

[User report/Paper/Inference/Open] Registered, **NOT_RUN**:
[terminal acceleration without PM](plans/proximal_terminal_without_pm_20261108.md)
and [LM versus PM](plans/logit_mean_readout_20261108.md). LM refines the existing
25October question using pre-softmax **class logits**, not hidden embeddings.
Li et al. [arXivv3 appendixB.4 and D](https://arxiv.org/html/2502.05743v3#A2.SS4)
provides the explicit timestep-probe logit-ensemble precedent. First reuse
immutable common-N8 cheap logits; compare only the reduction on identical
IDs/candidates, matched precision, per-corruption paired counts/CIs and scale
diagnostics. Positive CI-crossing-zero is inconclusive; gain is unknown.
No LM computation, baseline LM replacement or runtime allocation occurred.
All prior negative results, incomplete peer617 screen and verified runtime
closures are preserved. Normal fast-forward publication to `origin/thesis-integration`:
`64e447f7ff85091bef51be75ba5b7dd1dc47684d`. Full CPU verification:875passed,2skipped,
564subtests,7warnings/50.36s; staged diff and new local plan links pass.
[Promotion/source/test receipt](evidence/lion_guidance_speed_20261107/baseline_promotion_20261108.json).

## 2026-10-30 — Scan DGCNN published checkpoint verified; gap remains open

[User report/Code/Run/Inference/Open] Static/CPU audit at source basef57b170
redownloads the actual public SVWA ScanDGCNN file:21694533bytes,
SHA7816a3cc…1343bfe, identical to accepted source.15-class head,70state entries,
strict loading, finite tensors and inverse head-key rename pass. Zero stored
metrics follow upstream disabled validation, not actual zero accuracy. Archived
source32.7825588%; first576=33.0092593%; anyfive fixed-prediction omissions
bounded0.8605852pp cannot close the5.1174412pp SVWA gap. Published training
uses OBJ_ONLY/main_split_nobg and requires an initializer; exact file-linked
training provenance remains unknown. Two alternative15-class 3DeformRS PyG
weights downloaded/inspected, not substituted. No new model inference, GPU,
Colab/runtime intervention, author contact or result Drive backup.
[Full evidence, primary links and discriminating next steps](scan_dgcnn_checkpoint_audit_20261030.md).

[Code/Run] Colab ownership skill change817128a adds task-specific session names,
owner/endpoint/worktree/output records and preservation of peer/unknown sessions
under quota/cleanup pressure. Existing root8skill tests and read-only pressure
review pass. Existing user monitor edits/files remain excluded. User changed
publication target to origin/thesis-integration; main/upstream must stay intact.

## 2026-09-28 — Colab GSD rerun blocked before calibration

[User report] Three failures interrupted the fresh Colab attempt: a Diffusers
import accessed missing `torch.xpu`; a later environment create could not
resolve `torch==2.0.1+cu121`; then pip could not find `argparse` while only the
PyTorch wheel index was configured. The latest attempt loaded LION checkpoints
successfully but failed on the first FPS call with `no kernel image is
available` in `furthest_point_sampling`. Its failed archive is
`20260928-092752_gsd-cal-diagnose-reference-seed0-n64.zip`. No calibration or
accuracy result was produced.

[Code] As requested, `env.yaml` and `requirements.txt` on
`gsd-smooth-spectrum` have been restored to match branch `dev` exactly. The
Colab handoff's interim environment recreation advice has been removed.
Separately, the vendored PointNet2 `setup.py` hard-codes
`TORCH_CUDA_ARCH_LIST="8.6"` (present in the repository's initial commit);
this is a plausible cause of the FPS kernel error when the active GPU has a
different compute capability, but the run ZIP/GPU identity is needed to
confirm it. No environment or CUDA source adjustment is recorded as validated.

[Open] Inspect the failed ZIP's `environment.txt` for GPU and installed
package identities, confirm the PointNet2 extension selected by Python, then
rebuild/test only that native extension for the reported GPU before rerunning
the calibration launcher. Keep the failed artifact as incomplete evidence.

## 2026-09-27 — Colab Python 3.8 import fix

[User report/Code] The first Colab smoke failed while importing
`graph_spectral.py`: `str | None` annotations were evaluated at module load,
but Colab's recorded environment uses Python 3.8.20 (findings log, entry
2026-09-15, Colab smoke). Add postponed annotation evaluation so the union
type hints load under Python 3.8 without changing runtime tensor behavior.

[Run] A regression test first failed on the eager annotation, then passed with
`from __future__ import annotations`. Full local CPU suite:
`python -m unittest discover -s tests -q` — **112 tests passed**. This host
uses Python 3.13; the test verifies the annotation is deferred. Colab must pull
the fix and rerun smoke on its recorded Python 3.8.20 environment.

[Open] The failed v1 smoke ZIP is correctly marked failed and provides no
accuracy evidence. The complete smoke matrix must be rerun after the fix;
check that each bundle completes before exporting it to Drive.

## 2026-09-26 — second GSD smooth review before push

[Code/Run] Independent review confirmed the earlier fixes. Additional regression
tests exposed and fixed empty-graph operator-byte underreporting, six-digit
launcher rounding of calibration inputs, and finite large-beta overflow in
float32 zero modes. The return tensor now determines storage, CLI floats
round-trip, and spectral exponential weights are computed in float64 before
casting back. V1 graph/loss semantics are preserved.

[Run] Actual-source full suite: `python -m unittest discover -s tests -q`,
**111 tests passed** (3.489 seconds), branch `gsd-smooth-spectrum`, base
`9650770`, changes prepared for commit/push. Added independent heat-kernel and
hard-v1 equivalence checks, invariance/isolate/empty/gradient checks, v2 baseline
bypass and synthetic artifact checks. An independent follow-up review ran
21 tests and found no further actionable code issue.

[Decision/Open] CPU review complete; calibration, runtime common-draw evidence
and Colab smoke/pilot remain pending. A-vs-B interpretation must include an
alpha change unless alpha is held fixed. No new accuracy result or raw-result
modification. See [the review record](gsd_smooth_review_20260926.md).

## 2026-09-26 — smooth-spectrum implementation review

[Code/Run] `gsd-smooth-spectrum`, HEAD `9650770f75cf0c37e1e16b873bd6b8ddd0a4276e`,
uncommitted v2 working tree: actual CPU suite has 92 tests, 1 failure and 22
errors. Shared basis allocation remains N x 0 after rank selection, breaking
v1 and v2. An allocation-only in-memory diagnostic makes all 92 existing
tests pass; no implementation source was repaired during review. A separate
matrix-exponential check validates the intended quadratic loss and gradient
on a small graph after that diagnostic substitution.

[Code/Run] The launcher omits the planned v1 arm. The normalized-eigenvalue
PSD check also uses a raw-unit tolerance; a controlled roundoff probe
demonstrates false rejection. Dedicated v2 tests and calibration/pairing
evidence remain incomplete. See [full evidence and next steps](gsd_smooth_review_20260926.md).

[Decision/Open] Supersede the v1-preservation claim and block pilot launch
until repaired actual-source tests and smoke artifacts pass. No Colab/model
run or new accuracy result was produced; historical ZIPs remain untouched.

## 2026-09-26 — review blockers repaired

[Code] The allocation now uses the final eigenspace rank; the negative
eigenvalue check compares raw Laplacian eigenvalues against the raw-unit
roundoff tolerance before scaling. The command builder now produces unchanged
v1, v2 hard-M, and v2 smooth arms for seeds 0/1/2. Smooth v2 CLI use requires
an explicit spectral coefficient rather than silently defaulting to 1.

[Run] Added persistent checks for active v1/smooth bases, rank-one smooth
filters, tolerated raw zero-mode roundoff, literal two-node heat-kernel loss
and gradient, v2 invalid/missing protocol values, matched launcher arms, and
smooth guidance reaching both local and conditioning states. The focused CPU
suite passed 60 tests, then the complete suite passed **101 tests** via
`python -m unittest discover -s tests -v`. Python compilation passed for the
changed runtime and test modules. The launcher preview generated 9 valid
commands: 3 v1, 3 hard-v2 and 3 smooth-v2. These checks do not establish CUDA
behavior or accuracy.

[Open] Calibration source/statistic and beta selection rule remain to be
declared before the pilot; then run Colab smoke and ingest its complete bundle.
No model evaluation or accuracy result was produced in this correction.

## 2026-09-26 - Paper reread and spectral-guidance mathematical decision

[Paper] Re-read the repository Wei PDF, visually including pp.3-5/Eqs.7-18.
GSDPS learns low-frequency displacement `X_s=X+U_M DeltaC`, retaining high
input frequencies; its driving losses are classification/information/Chamfer,
not spectral equality. Low-band fidelity is a different method hypothesis.
[Code] Host audited at `gsd-development@9650770`; predicted-clean and reference
latent XYZ use tracked slots and the existing SCD domain. No source edit.
[Inference] Select a fixed reference graph/common basis and smooth weights
`exp(-beta*lambda)` on coefficient differences, fixed original N normalization
and sample sum. Detached graph, chain rule through denoiser, existing host
controls retained. This is a proposal, not implemented or accuracy-confirmed.
[Code: CPU mathematical checks] Analytic/autograd and finite-difference
derivatives, basis invariance and permutation checks passed on small synthetic
graphs. Full derivation, paper ambiguities, alternatives and falsifiers are in
[the decision record](gsd_guidance_math_20260926.md). No new model/Colab run or
result path. Existing pilot evidence is not evidence for this new formula.

## 2026-09-26 - Smooth-spectrum v2 implementation and test plan

[Code] Created branch `gsd-smooth-spectrum` from
`gsd-development@9650770f75cf0c37e1e16b873bd6b8ddd0a4276e`. Added opt-in
`gsd_latent_spectral_smooth_v2` with the existing reference graph rules,
mean-active-degree-scaled Laplacian, dense fixed hard-M/smooth spectral filter,
and sample-summed `3*N` objective. V1 dispatch and method ID remain separate.
The new `eval_gsd_smooth.py` builds paired baseline/hard/smooth smoke and pilot
matrices; beta and both spectral coefficients are explicit required inputs.
[Open] No automated test command or model/Colab evaluation has been run in this
turn; there is no result path or accuracy evidence. The dense filter stores
N-by-N values per sample, so GPU peak memory/runtime are unresolved.
[Open/plan] CPU formula/protocol verification and the severity-5 Gaussian/Impulse
pilot (9 run bundles: three arms x seeds 0/1/2, each covering both corruptions) are described in the
[test plan](gsd_smooth_spectrum_test_plan_20260926.md). Calibration data,
gradient-scale statistic, beta candidate set and acceptance rule must be fixed
before evaluation; all-15 is not a parameter-selection set.

[Code] Comparison with `graph_spectral.py` and `tta_gsd.py` confirms that the
fixed reference graph, shared-basis coordinate difference, predicted-clean
XYZ, frozen-denoiser chain rule and SCD+spectral host already exist in v1. The
new part is smooth eigenvalue weighting over all active modes, scalar mean
degree normalization of L, full-spectrum state/configuration, and the `3*N`
reduction. The denominator changes guidance scale, so weight/alpha cannot be
carried over numerically from v1.
[Open / next test] Registered `gsd_smooth_spectrum_profile_pilot`: compare the
unchanged v1 method, a hard-M arm in the new `3*N` host and the smooth profile
in that host; calibrate the latter two to a predeclared equal aggregate
spectral-gradient scale before paired Gaussian/Impulse severity-5 seeds
0/1/2. This is a planned experiment, not implemented or run. Beta candidates,
calibration data/rule and acceptance criteria remain to be declared; no
accuracy gain is claimed. Full case specification is in
[the mathematical decision record](gsd_guidance_math_20260926.md#9-difference-from-the-current-gsd-code-and-next-test-case).

## 2026-09-23 - Spectral projector and band-boundary follow-up

[User report] Old small spectral gradients accompanied almost +1 pp accuracy;
PxP was introduced to address imbalance/conflicts. Small norm alone cannot
explain the old/current discrepancy.
[Code] At `761f47f`, a CPU-only synthetic N2048 graph check demonstrates that
the boundary-expansion heuristic can select distinguishable eigenmodes:
M100 becomes104, tolerance .007169 versus float32/float64 eigenvalue error
about 1e-5; the first added gap is .0002177. Current analytic loss gradients
agree with autograd (max error1.09e-10). This is numerical evidence only.
[Run] Existing seed0 pilots select M100 mean ranks138.43/120.64 but M400
mean ranks404.53/403.71. Expansion changes both direction and sample weighting;
its role in accuracy is open and it cannot alone explain the M400 null result.
[Inference] Current degree cutoff is 6% of mean directed degree; weak graph
regions can enter low modes and anchor corruption. A scalar weight cannot
recover a different projector or legacy low/mid weighting. PxP projection
can alter SCD substantially even with small spectral norms, above its epsilon
floor. Full derivations, CPU reproduction, artifact scope and falsifiers:
[spectral mathematics follow-up](gsd_branch_comparison_20260923.md#follow-up-spectral-mathematics-rather-than-gradient-magnitude).
No source edit or new model/GPU evaluation; actual latent graph diagnostics
and controlled Colab comparisons remain needed.

## 2026-09-23 - Legacy/current GSD comparison and gradient-scale diagnosis

[Code] Compared `gsd-development@761f47f`, `dev@a458cd4` and
`pxp-gradient-projection@53ba252`; see the
[branch comparison](gsd_branch_comparison_20260923.md) for exact defaults,
source anchors, raw artifact scope, causal controls and falsifiers.
[User report] Legacy defaults including M400/mean weight16 improved accuracy.
[Run] Re-reading the 18 current Gaussian/Impulse pilot ZIPs confirms mean
on-minus-off deltas of -.0135/-.1688/-.0540 pp for M100/240/400.
At M100 weight1, the local spectral/SCD ratio of mean gradient norms is only
.084%/.097% (Gaussian/Impulse); at M400 it falls to .042%/.045%.
[Inference] Weak added guidance plausibly explains the current null increment,
but does not establish the cause of legacy gains. Legacy eval also changes
steps (10/30), graph filtering, mid-band guidance, batch size and LION mode;
pxp eval additionally changes final style and scheduler endpoint. Old
weight16 is batch-mean: at identical B32/U/M its current-scale equivalent is
.5, not 16. Test the successful legacy host with all spectral weights zero
before attributing its gain to GSD. No new GPU run or implementation change.
[Code] Current GSD remains lambda=.95 after `509b901`; the earlier .96 lock
entry below is historical and superseded. Complete legacy run ZIPs are pending.

## 2026-09-23 - GSD spectral-band pilots M=240 and M=400

[Run] Twelve complete pilot ZIPs were supplied under
`result/modelnet40_c/gsd_latent_spectral_v1/`: GSD weight 0/1, seeds 0/1/2,
and requested modes M=240/400. All archives pass CRC validation, contain the
seven-file schema, cover complete Gaussian/Impulse files (4,936 examples),
record lambda=.95, and have no error signatures.

[Run] Paired GSD-on minus GSD-off macro deltas for M=240 are -0.4660,
+0.1013, and -0.1418 pp at seeds 0/1/2 (mean -0.1688 pp, sample SD
0.2846 pp). For M=400 they are +0.0608, -0.0810, and -0.1418 pp (mean
-0.0540 pp, sample SD 0.1040 pp). Gaussian/Impulse rows and all diagnostics
are finite; active mean ranks are approximately 250 for M=240 and 404 for
M=400 because the requested boundary expands across numerically degenerate
eigenvalues.

[Inference] Neither M=240 nor M=400 improves the paired pilot mean relative
to its weight-zero control. M=400 is more negative than the earlier M=100
mean (-0.0540 pp versus -0.0135 pp), while M=240 is also
more negative. These are exploratory Gaussian/Impulse pilot results, not an
all-15 claim.

## 2026-09-23 - Current-commit original pilot parity check

[Run] Three current `3dd_original` pilot ZIPs were supplied under
`result/modelnet40_c/3dd_original/`: seeds 0, 1, and 2, each complete for
Gaussian and Impulse (4,936 examples), with seven-file/CRC-valid archives and
no error signatures. Configs record raw LION eval, EMA off, batch 32, severity
5, lambda=.95, gamma=eta=.01, and the same checkpoint/label/config hashes as
the GSD pilot.

[Run] Current baseline two-corruption macro values are 72.2447%, 72.1637%,
and 72.3460% for seeds 0, 1, and 2 (mean 72.2515%). The previously supplied
GSD-off values are 72.3258%, 72.2650%, and 72.4473% (mean 72.3460%), giving
GSD-off minus current-baseline deltas of +0.0810, +0.1013, and +0.1013 pp
(mean +0.0945 pp).

[Inference] This is practical protocol parity, not bitwise equality: the runs
are separate CUDA processes and the runner retains cuDNN benchmark behavior.
The small baseline/off spread is now suitable for interpreting the spectral
ablation, while exact same-process common-draw equality remains open.

## 2026-09-23 - SCD lambda=.96 all-15 confirmation result

**[Run]** The three complete all-15 archives are
`result/modelnet40_c/scd_lambda96_control/20260922-193839_scd-lambda96-s5-all15-seed0.zip`,
`20260922-200845_scd-lambda96-s5-all15-seed1.zip`, and
`20260922-203850_scd-lambda96-s5-all15-seed2.zip`. Each ZIP contains exactly
the seven required files, passes `testzip()`/CRC validation, records 15
complete corruption rows and 37,020 examples, has `execution_status=complete`,
and contains no traceback or failed-run note. Their SHA-256 values are,
respectively, `6ab0fea56221eddb449b9beb99276f5148eb37bedcd4a9c56e63c8dba9a03e81`,
`4cf00f0b0ac728254956764c3814236b289717520770167b7f63495bc5495164`, and
`78dd3a1e2a9d9f8ce4e831ade3a5007d67ec2551d56439022872840f38210d2a`.

**[Code/Run]** All three runs record commit
`79cc02774e5fa85a7c2f84a08506617670416642`, method
`scd_lambda96_control`, ModelNet40-C severity 5, batch 32, raw LION eval,
EMA disabled, original-style decoding, `lambda=.96`, retained count 1966,
and legacy unnormalized SCD. The Point-MAE hash is
`507e0bbfc91b9293ef021b9078e86c0f333c04f408fa21e9c3320a83f53aec75`, the
LION hash is `807f6732ad087a1ffdaeeaa456e32b4130c9a8a1708446cabc0059654a0a86c2`,
and all 15 dataset manifest hashes match across the three seeds and the
matched shared-decoder comparator. Config metadata records 106 dropout
modules with `training=false` before and after each run. `git_dirty=true`
records Colab-generated build/cache changes; the source commit and manifests
remain explicit in the artifacts.

**[Run]** Lambda=.96 original-style macro accuracies are 63.7304%, 63.9708%,
and 64.1005% for seeds 0/1/2: mean **63.9339%**, sample SD **0.1878 pp**.
The matched lambda=.95 original-style rows from
`result/modelnet40_c/shared_trajectory_decoder_control/` are 63.5900%,
63.8006%, and 63.8547%: mean **63.7484%**, sample SD **0.1399 pp**.
The paired seed deltas are **+0.1405, +0.1702, and +0.2458 pp**, with mean
**+0.1855 pp** and sample SD **0.0543 pp**.

**[Run]** The mean per-corruption deltas in percentage points (lambda=.96
minus matched original-style lambda=.95) are:

| Corruption | Mean delta (pp) |
|---|---:|
| background | +1.3236 |
| cutout | +0.2566 |
| density | +0.1351 |
| density_inc | +0.0810 |
| distortion | -0.2026 |
| distortion_rbf | +0.4322 |
| distortion_rbf_inv | +0.0540 |
| gaussian | +0.3377 |
| impulse | -0.3106 |
| lidar | 0.0000 |
| occlusion | +0.3106 |
| rotation | +0.2431 |
| shear | -0.2026 |
| uniform | +0.0675 |
| upsampling | +0.2566 |

**[Inference]** Under the predeclared paper-setting confirmation, lambda=.96
raises the matched all-15 macro mean in all three seeds and by +0.1855 pp on
average. This supports retaining `.96` as the paper-conformant reference
setting for subsequent baseline/GSD comparisons; it is a small three-seed
effect, not a significance test or proof of generalization beyond this
protocol. Lambda=.95 remains the historical operational comparator.

**[Open]** The existing GSD pilot was locked to lambda=.95. Reusing its result
as a lambda=.96 GSD result would be invalid; any future GSD pilot using `.96`
must be a newly declared, matched run with its own weight-zero control.

## 2026-09-23 - GSD lambda baseline lock

**[Code]** On `gsd-development`, `gsd_latent_spectral_v1` now defaults to and
requires the paper-conformant lambda=.96. An explicit `.95` GSD invocation is
rejected. The legacy `3dd_original`, source-only and existing control routes
retain their historical contracts; no raw result was changed.

**[Code]** Targeted GSD protocol tests and the full 88-test CPU suite pass;
`run_baseline.py`, `gsd_protocol.py`, `tta_gsd.py`, `graph_spectral.py` and
`eval_gsd_tta.py` compile successfully.

**[Open]** The previous `.95` GSD pilot remains evidence for `.95` only. A
paper-conformant `.96` GSD pilot must rerun matched weight-zero and weight-one
arms before any all-15 promotion decision.

## 2026-09-23 - GSD Gaussian/Impulse pilot artifacts

[Run] The repository also contains three historical complete
`3dd_original` all-15 eval/raw ZIPs:
`result/modelnet40_c/3dd_original/20260913-163817_3dd-original-all15-eval-raw-seed0.zip`,
`20260913-173819_3dd-original-all15-eval-raw-seed1.zip`, and
`20260913-183818_3dd-original-all15-eval-raw-seed2.zip`. Their configs record
ModelNet40-C severity 5, batch 32, raw LION eval mode, EMA disabled, lambda
0.95, gamma/eta 0.01, 100 DDIM steps, complete 15-corruption coverage, and
the same classifier/LION/label asset hashes as the supplied GSD pilot.

[Open] Those baseline ZIPs were produced at commit `b999a1e`, whereas the GSD
pilot was produced at `ad07257`. They are therefore valid historical
eval/raw references, but strict current-commit parity would require a fresh
`3dd_original` pilot run with the same launcher and seed/corruption scope.

[Run] Six complete pilot ZIPs were supplied under
`result/modelnet40_c/gsd_latent_spectral_v1/`: GSD weight 0 and 1 at seeds
0, 1, and 2, covering complete Gaussian and Impulse severity-5 files. Every
archive passed CRC validation, contains the required seven files, has 4,936
examples across two complete corruption rows, and has no traceback, runtime
error, nonfinite, or CUDA OOM signature.

[Run] Paired GSD-on minus GSD-off macro deltas are -0.0608 pp (seed 0),
+0.1418 pp (seed 1), and -0.1216 pp (seed 2). The three-seed mean is
-0.0135 pp with sample SD 0.1379 pp. Gaussian deltas are -0.1216, 0.0000,
and -0.0405 pp; Impulse deltas are 0.0000, +0.2836, and -0.2026 pp for
seeds 0, 1, and 2 respectively.

[Run] GSD-on diagnostics are finite for all 2,468 examples in each corruption
and each seed, with no missing aggregate values. Mean spectral gradient norms
are approximately 0.0950 (Gaussian) and 0.1009 (Impulse). GSD-on runtime is
approximately 515 seconds per seed versus 186 seconds for GSD-off, about
2.77x in this pilot.

[Open] The six supplied artifacts do not include a newly matched
`3dd_original` baseline ZIP. The GSD-off control is therefore the current
paired comparison, while exact original-arm parity remains open. The pilot
promotion screen is not met because GSD-on does not improve all three seeds
and its mean delta is negative. Do not start all-15 with this locked weight
without an explicitly documented decision to record a negative confirmation.

## 2026-09-23 - GSD Colab smoke artifacts

[Run] Four Colab smoke ZIPs were supplied under
`result/modelnet40_c/gsd_latent_spectral_v1/`: Gaussian and Background, each
with GSD weight 0 and 1, seed 0, severity 5, and 64 examples (two batches).
All four archives passed `ZipFile.testzip()`, contain the required seven files,
have `execution_status=complete`, and show no traceback, runtime error,
nonfinite, or CUDA OOM signature. The CSV status is `partial` because smoke is
intentionally a two-batch prefix.

[Run] Gaussian accuracy is 0.734375 (47/64) at weight 0 and 0.750000 (48/64)
at weight 1, a +1.5625 percentage-point prefix difference. Background is
0.656250 (42/64) at weight 0 and 0.625000 (40/64) at weight 1, a -3.1250
percentage-point prefix difference. These are smoke diagnostics, not accuracy
evidence or a promotion decision.

[Run] Active GSD diagnostics are finite for all 64 examples in both on-runs.
Gaussian records 10 guidance steps and Background records 70, reflecting the
5 and 35 reverse-step protocols. Mean spectral gradient norms are nonzero;
the active graph mean rank is 145.125 for Gaussian and 109.578125 for
Background. Peak GPU memory is approximately 20.5 GB for the on-runs versus
14.6 GB for the corresponding off-runs. These resource values are smoke-only
and must be checked again on complete pilot runs.

[Open] The supplied set has GSD off/on arms but no newly matched
`3dd_original` baseline ZIP with the same timestamp/configuration. Weight-zero
trajectory parity therefore remains a pilot gate; do not interpret the smoke
differences as a GSD improvement claim.

## 2026-09-23 - GSD-only latent spectral integration

[User report] Implement GSD alone on `gsd-development`, beginning at the
latest `baseline-repro-clean`. Preserve PxP/projection/combined work and all
raw local artifacts. This supersedes earlier GSD deferral only for this scope.

[Code] Branch base is `79cc02774e5fa85a7c2f84a08506617670416642`.
The new opt-in ID is `gsd_latent_spectral_v1`. `graph_spectral.py`, `tta_gsd.py`
and `eval_gsd_tta.py` were implemented anew after inspecting legacy revisions
`53ba252`, `06561f3`, `f63587b`, `09580b2` and `4079f49`.
The new GSD-only protocol module connects it additively to the artifact runner.
Baseline `tta.py`, `main_3dd_tta.py`, LION, dataset, preprocessing and FPS
implementations were not edited.

[Paper] Rechecked the local 3DD-TTA Sec. 3.3/Eqs. 9--12/Algorithm 1,
LION Sec. 3/Eqs. 5--7 and GSDTTA Sec. 3/Eqs. 7--13. GSDTTA p. 4 visibly
uses gamma/(N*k), and its printed distance notation/prose is ambiguous.
[Code] Legacy GSD changed the scheduler endpoint convention, final style,
rate bindings and relative batch scaling; its graph used gamma/N and an
arbitrary isolated-node diagonal penalty. These were not inherited.

[Inference] Selected objective: detached static graph on encoded local XYZ,
low-band fidelity of predicted clean XYZ, sum over samples normalized by
3*actual_rank, added to unchanged SCD. The ordinary chain rule guides both
noisy local state and conditioning. Final decoder retains encoded original
style. This is a GSD-inspired regularizer, not full GSDTTA reproduction.
See [short design](gsd_design.md) and [full audit](gsd_integration_20260922.md).

[Code] Review exposed a float32 repeated-eigenvalue boundary failure on a
two-component graph: fixed absolute tolerance split its zero eigenspace and
made loss depend on vertex order. A dtype/size/Laplacian-scale roundoff
allowance and explicit diagnostic tolerances address the reproduced case;
numerically unresolved neighboring modes may also be included.

[Code] CPU tests cover spectral derivatives/invariance, zero-weight original
tensor/RNG parity, active-path rate/scheduler/style contracts, frozen model
state, no_grad callers, invalid protocols, immutable artifacts, actual worker
dispatch and failure counters. GPU dependencies are doubles in trajectory
and worker tests. The [final verification record](gsd_verification_20260923.md)
reports 84 passing CPU tests, syntax checks and preserved baseline sources.

[Open] No GSD GPU run exists. Expected paths:
`result/modelnet40_c/gsd_latent_spectral_v1/<UTC-timestamp>_gsd-v1-<stage>-<arm>-seed<seed>/`.
Colab scripts prepare smoke, full Gaussian/Impulse pilot and all-15 original/
off/on comparisons at seeds 0/1/2, raw/eval, EMA off, batch32, severity5,
gamma=eta=.01, lambda=.95 and original decode. The configuration is fixed
before all-15; test-set pilot selection must be disclosed.

[Inference] Falsifiers: failed off-parity, zero/nonfinite guidance, inconsistent
three-seed pilot gains, retained-corruption bias or unacceptable graph cost.
No accuracy improvement, full CUDA correctness or publication parity is claimed.

## 2026-09-22 - SCD lambda=.96 all-15 confirmation decision

**[User report/Decision]** Although the Gaussian/Impulse lambda=.96 pilot was
null, the user requested all-15 confirmation because the paper reports
lambda=.96. This supersedes the pilot-only stopping suggestion as an explicit
paper-conformance check; lambda=.96 is fixed before observing the all-15
outcomes and is not being selected from the all-15 test results.

**[Code]** The existing `scd_lambda96_control` method accepts the canonical
all-15 corruption list, retains legacy summed SCD, keeps the original-style
decoder and raw LION eval/EMA-off contract, and changes no other factor.

**[Open]** Run seeds 0/1/2 on all 15 severity-5 corruptions. Compare the
macro mean and per-corruption rows against the matched lambda=.95
original-style baseline; preserve the lambda=.96 result as a paper-setting
confirmation even if the mean is null or negative.

## 2026-09-22 - SCD lambda=.96 Gaussian/Impulse pilot

**[Run]** The three complete pilot archives are
`result/modelnet40_c/scd_lambda96_control/20260922-191121_scd-lambda96-s5-gaussian-impulse-seed0.zip`,
`result/modelnet40_c/scd_lambda96_control/20260922-191512_scd-lambda96-s5-gaussian-impulse-seed1.zip`,
and
`result/modelnet40_c/scd_lambda96_control/20260922-191840_scd-lambda96-s5-gaussian-impulse-seed2.zip`.
Each ZIP contains the seven required files, passes CRC validation, has two
complete 2,468-example corruption rows, and has no traceback. All record
commit `4a1403d38c3342200789d5dd15652a4132790239`.

**[Run]** The lambda=.96 macro accuracies are 72.9133%, 72.0827% and
72.7917% for seeds 0/1/2, with mean 72.5959% and sample SD 0.4486 pp.
The artifacts record raw LION eval mode, EMA disabled, the original summed
SCD reduction, retained count 1966/2048 and matching checkpoint/data hashes.
All inventoried LION VAE/prior dropout modules are `training=false` before
and after each run.

**[Run]** The matched lambda=.95 original-style pilot arms have seed mean
72.5891%. Lambda=.96 minus lambda=.95 deltas are +0.4862, -0.3241 and
-0.1418 pp by seed, for mean +0.0068 pp and sample SD 0.4251 pp. The
corruption means are +0.1351 pp for Gaussian and -0.1216 pp for Impulse.

**[Inference]** The lambda=.96 pilot is null and seed-directionally unstable;
it provides no evidence that changing the retained fraction from .95 to .96
improves the operational baseline. Do not promote it to all-15 confirmation.
Preserve the original unnormalized lambda=.95 baseline.

**[Open]** A scale-matched Eq. 11 experiment would answer a different question
because SCD reduction and gamma/eta jointly determine update scale. It must be
predeclared separately if pursued; it is not justified by this lambda pilot.

## 2026-09-22 - SCD lambda=.96 control implementation

**[Code]** Added the opt-in `scd_lambda96_control` method. It preserves the
original unnormalized directed SCD sums, original `shape_latent` decoder,
raw LION eval mode, EMA-off policy, scheduler, gamma=.01 and eta=.01; only
`lambdaa` is locked to `.96` instead of `.95`.

**[Code]** The method is restricted to ModelNet40-C severity 5, batch 32,
seeds 0/1/2, complete evaluation and either the Gaussian/Impulse pilot or
canonical all-15 scope. Its artifact config records that SCD normalization is
disabled, the retained count `int(2048 * .96) = 1966`, and the Colab
integration contract. Existing `3dd_original`, shared-decoder and SCD
normalization routes remain unchanged.

**[Code]** Local verification passes with 33 unit tests, `py_compile` for the
touched runtime modules and `git diff --check`. No GPU evaluation has been
performed for this method.

**[Open]** Run the three-seed Gaussian/Impulse pilot first. Promote to all-15
only after the pilot is complete and reviewed; do not combine lambda=.96 with
normalization, gamma/eta changes, scheduler changes or decoder-style changes.

## 2026-09-22 - SCD normalization all-15 confirmation

**[Run]** The three complete all-15 archives are
`result/modelnet40_c/scd_normalization_control/20260920-162839_scd-normalized-s5-all15-seed0.zip`,
`result/modelnet40_c/scd_normalization_control/20260920-165839_scd-normalized-s5-all15-seed1.zip`,
and
`result/modelnet40_c/scd_normalization_control/20260920-172842_scd-normalized-s5-all15-seed2.zip`.
Each ZIP contains exactly the seven required files, passes `testzip()`/CRC
validation, has 15 complete corruption rows and 37,020 examples, and has no
traceback. All record commit
`2d06f79feb25452cdcdde730d06fd341bc4c7714`.

**[Run]** Macro accuracy is 61.2804%, 61.3587% and 61.1642% for seeds 0, 1
and 2; the mean is 61.2678% with 0.0979 pp sample SD. The artifacts retain
the same Point-MAE hash `507e0bbf...aec75`, LION hash
`807f6732...a0a86c2` and all 15 dataset hashes across seeds.

**[Run]** Against the matched all-15 shared-trajectory original-style arms
(`result/modelnet40_c/shared_trajectory_decoder_control/`), whose seed mean is
63.7484%, the normalized control changes the macro result by -2.4806 pp on
average (seed deltas -2.3096, -2.4419 and -2.6904 pp). Nine of 15 corruption
means are lower and six are higher. The dominant decline is Background
(-37.0881 pp mean); the largest mean gains are LiDAR (+0.7969 pp), Uniform
(+0.3917 pp) and Distortion-RBF (+0.3782 pp).

**[Code]** The run configuration confirms raw LION eval mode, EMA disabled,
2048-point normalization and retained count 1945. VAE/prior dropout records
are `training=false` before and after every seed. The ZIP validation therefore
found no implementation/runtime or eval-mode failure that would invalidate the
negative result.

**[Inference]** Under the locked `.01/.01/.95` settings, Eq. 11-style point
normalization is rejected as an operational replacement for the original
summed-SCD baseline. This is a result for normalization with unchanged update
rates: because the normalized gradient is 1/2048 of the legacy sum at fixed
input cardinality, it is not evidence that a separately scale-matched
normalization experiment would also be negative.

**[Decision]** Preserve the original-style, unnormalized SCD decoder baseline.
Do not promote the normalized control or run an all-15 normalized retuning
search. The next isolated candidate is the paper/code lambda discrepancy
(`.96` versus the locked `.95`) with the original unnormalized SCD path; it
must remain a separate three-seed test.

## 2026-09-20 - SCD review follow-up: CPU/GPU verification boundary

**[Code]** The SCD normalization helper and CLI/config contracts can be
validated locally, but the real `tta_reconstruct` path depends on the CUDA
DDIM and Chamfer implementation. A synthetic CPU trajectory is therefore not
treated as evidence for the GPU execution path.

**[Code]** The SCD artifact contract now records the actual LION pipeline,
the fixed denominator value 2048, the retained count `int(2048 * .95) = 1945`,
and the explicit Colab integration check. This corrects the previous metadata
that described the SCD run with the LION-free identity-preprocessing string.

**[Open]** A complete Colab run of
`scd_normalization_control` at the locked scope is required to validate the
real CUDA/Chamfer integration. The run must be checked for complete status,
zero traceback, the new `scd_normalization` config fields, and the expected
raw LION eval/dropout mode records. No GPU run was performed locally.

## 2026-09-20 - SCD normalization control implemented

**[Code]** Added the opt-in `scd_normalization_control` method on top of the
original-style decoder path. It passes `scd_normalize=True` through the
existing batch runner and divides the two retained directed SCD sums by the
original point-set cardinality before the batch sum, matching the recorded
Eq. 11 normalization contract. The default `3dd_original` path keeps
`scd_normalize=False`.

**[Code]** The control is locked to ModelNet40-C severity 5, batch 32, seeds
0/1/2, raw LION weights, LION eval mode, EMA off, gamma=.01, eta=.01,
lambda=.95, and the existing scheduler. It accepts the Gaussian/Impulse
pilot or the complete canonical all-15 scope, rejects arbitrary partial
scopes, and retains the original `shape_latent` decoder style.

**[Code]** Local verification passes: 30 unit tests, `py_compile`, CLI parsing,
`git diff --check`, the SCD sum-to-point-count normalization test, and the
source-only runner branch AST comparison. No GPU evaluation has been run for
this method yet.

**[Open]** The first Colab run should be the complete Gaussian/Impulse pilot
at seeds 0/1/2. Promote to all-15 only if the pilot is directionally useful;
keep lambda, scheduler, decoder style, RNG policy and LION eval mode fixed.

## 2026-09-20 - Shared-trajectory decoder control all-15 confirmation

**[Run]** The user-requested all-15 coverage is complete and validated. The
three raw archives are:

- seed 0: `20260920-131504_shared-decoder-s5-all15-seed0.zip`, SHA-256
  `d2cefdb57a91b1d1beefc444a8475e19f55bd2e27f890033fd3d6f5644f5080f`;
- seed 1: `20260920-134840_shared-decoder-s5-all15-seed1.zip`, SHA-256
  `bfafbe4c581da659bf46db34582ca8fa2ac4c733e1202286e490676cc4194fce`;
- seed 2: `20260920-142217_shared-decoder-s5-all15-seed2.zip`, SHA-256
  `a826c867595598b2dadf2031dd964c6e265ecce9f23a7dc6f9a33f7b8917e8b0`.

Each archive passes CRC validation, contains exactly the seven required files,
and records `status=complete`, `execution_status=complete`, with no traceback
or failure marker. Each has 15 complete corruption rows with 2,468 examples;
the total is 37,020 examples per seed and 111,060 paired examples across the
three seeds. All configs record branch `baseline-repro-clean` and commit
`5fc05e71cc7245828f0b64c0d6ab54a66926cdc2`.

**[Code]** All three artifacts record raw LION weights, EMA disabled and
`lion_eval_mode=true`. The VAE inventory reports `training=false` and all 33
inventoried dropout modules report `training=false` both before and after the
run. The LION checkpoint SHA-256 is
`807f6732ad087a1ffdaeeaa456e32b4130c9a8a1708446cabc0059654a0a86c2`; the
15 corruption dataset hashes are identical across seeds.

**[Run]** Updated-style minus original-style paired deltas, in percentage
points, are:

| Corruption | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---:|---:|---:|---:|
| Uniform | -0.0810 | +0.1621 | 0.0000 | +0.0270 |
| Gaussian | +0.2431 | -0.1216 | -0.2026 | -0.0270 |
| Background | -0.8509 | -0.8914 | +0.7293 | -0.3377 |
| Impulse | +0.2431 | +0.2836 | -0.1216 | +0.1351 |
| Upsampling | +0.1621 | -0.0405 | -0.2026 | -0.0270 |
| RBF distortion | -0.1216 | -0.1216 | +0.3647 | +0.0405 |
| Inverse-RBF distortion | -0.0810 | -0.2836 | -0.1621 | -0.1756 |
| Density | +0.0810 | -0.0810 | -0.0810 | -0.0270 |
| Density increase | +0.2026 | -0.0405 | -0.0405 | +0.0405 |
| Shear | -0.2026 | +0.0810 | -0.0810 | -0.0675 |
| Rotation | +0.0405 | +0.1621 | +0.0810 | +0.0945 |
| Cutout | +0.1216 | -0.2836 | +0.1216 | -0.0135 |
| Distortion | +0.0405 | -0.4457 | 0.0000 | -0.1351 |
| Occlusion | +0.4457 | -0.0810 | +0.2026 | +0.1891 |
| LiDAR | -0.1621 | -0.2026 | -0.2026 | -0.1891 |

The updated-style arm is better in 18/45 rows, worse in 25/45 and tied in
2/45. Seed-level all-15 macro deltas are +0.0054, -0.1270 and +0.0270 pp.
Pooled over 111,060 examples, original-style accuracy is 63.7484%,
updated-style accuracy is 63.7169%, and the paired delta is -0.0315 pp.

**[Inference]** The all-15 coverage confirms that style effects are
corruption-dependent and seed-sensitive, not a consistent updated-style
improvement. It does not support replacing the original-style decoder or
claiming a general decoder-style gain. The previously selected original-style
baseline remains appropriate.

**[Open]** The next isolated factor remains Eq. 11 SCD normalization. Keep
lambda, RNG policy, scheduler, LION eval/dropout mode, preprocessing and
decoder-style contract unchanged.

## 2026-09-20 - User-requested all-15 decoder-control coverage

**[User report]** Although the Gaussian/Impulse pilot did not satisfy the
predeclared consistency rule for promoting updated style, the user requested
an all-15 confirmation to measure the decoder-style behavior across every
canonical ModelNet40-C corruption.

**[Code]** Commit
`5ead0556b87ceae47e86587e16d1279d31f92b90` extends the opt-in
`shared_trajectory_decoder_control` scope guard to accept either the original
Gaussian/Impulse pilot or the complete canonical all-15 list. It rejects
arbitrary partial lists, preserves raw LION/eval mode, EMA-off, batch 32,
severity 5, seed 0/1/2, and all trajectory/decoder math.

**[Open]** The all-15 Colab artifacts are not yet available. The previous
pilot result remains the decision-rule evidence; the requested all-15 run is
an expanded descriptive confirmation, not a retroactive claim that updated
style was already supported.

## 2026-09-20 - Shared-trajectory decoder control pilot

**[Run]** The three raw Colab archives under
`result/modelnet40_c/shared_trajectory_decoder_control/` are complete and
valid. The archives are:

- seed 0: `20260920-124502_shared-decoder-s5-gaussian-impulse-seed0.zip`,
  SHA-256 `eaf2e676cdddc974f6a62ceea372e168498ccffc64f253cd2f2185d979c87608`;
- seed 1: `20260920-124921_shared-decoder-s5-gaussian-impulse-seed1.zip`,
  SHA-256 `cc670612cace441fea444172f1416c6fb3cf2a1bd923ca01de97c244f33d6019`;
- seed 2: `20260920-125318_shared-decoder-s5-gaussian-impulse-seed2.zip`,
  SHA-256 `3e14c1fb0ecdfc58a5b9f159d07502a8e279d2c99ece1d5fefbe9de14d3e038d`.

Each ZIP passes CRC validation and contains exactly the seven required files.
All six corruption rows are complete with 2,468 examples each, all summaries
have `status=complete` and `execution_status=complete`, and no traceback or
failed marker is present. The archives record branch
`baseline-repro-clean` and commit
`141ad6de8566543fd6558fe664db455bb1e286ec`.

**[Code]** The three configs record raw LION weights, EMA disabled,
`lion_eval_mode=true`, the same LION checkpoint SHA-256
`807f6732ad087a1ffdaeeaa456e32b4130c9a8a1708446cabc0059654a0a86c2`, and
the same Gaussian/Impulse dataset hashes. Each VAE inventory reports
`training=false` and 33 dropout modules with `training=false` both before and
after evaluation.

**[Run]** Paired original-style versus updated-style deltas are:

| Seed | Corruption | Original | Updated | Updated - original |
|---:|---|---:|---:|---:|
| 0 | Gaussian | 74.7164% | 74.7974% | +0.0810 pp |
| 0 | Impulse | 70.1378% | 70.4214% | +0.2836 pp |
| 1 | Gaussian | 75.0000% | 75.2026% | +0.2026 pp |
| 1 | Impulse | 69.8136% | 69.4895% | -0.3241 pp |
| 2 | Gaussian | 75.3241% | 75.0000% | -0.3241 pp |
| 2 | Impulse | 70.5429% | 70.5024% | -0.0405 pp |

The updated-style arm is better in 3/6 paired rows and worse in 3/6. Seed-level
macro deltas are +0.1823, -0.0608 and -0.1823 pp for seeds 0, 1 and 2. The
pooled result over 14,808 examples is 72.5891% original-style versus 72.5689%
updated-style, a -0.0203 pp delta. Prediction disagreement is nonzero in every
row; decoder-output difference and style displacement are recorded in the raw
per-corruption CSVs.

**[Inference]** The predeclared consistency rule is not met: updated style is
not better across all three seeds and both pilot corruptions. The pilot does
not justify all-15 confirmation and does not replace the original-style
decoder baseline.

**[Open]** The next single-factor test is Eq. 11 SCD normalization, with
lambda, RNG policy, scheduler, dropout mode, and other factors unchanged.
Diffusion/guidance causality remains separate from this decoder-style result.

## 2026-09-20 - Shared decoder control execution repair

**[Code]** Review of implementation `381d74a` at HEAD `cf7d92d`
found three defects: the worker disabled guidance autograd, the
`decoder_control` string collided with per-corruption metric storage, and
failed rows omitted paired fields. CPU reproductions confirmed the first two
exceptions and failure-summary rejection. This supersedes the earlier
"code-ready" assessment; the old 21 passing tests did not cover these paths.

**[Code]** The control helper now explicitly enables gradients around the
existing trajectory and disables them for decoding. Contract text uses
`decoder_control_contract`; metrics use the `decoder_control` dictionary.
Failure handling retains paired counters and distances for completed batches,
including empty failed rows; summaries leave unobserved accuracies blank.

**[Code]** Added regression tests for gradient context, metadata storage and
empty/partially completed failed summaries. A CPU fake-dependency test executes
the actual TTA loop, checks one encode/five prior calls, unchanged original
style, changed updated style, no extra trajectory during decoding, and exact
original-arm parity with the default decoder under the same seed.
All 25 local unit tests pass. These are software checks, not model accuracy
evidence. No local GPU evaluation or raw artifact modification occurred.

**[Open]** Colab pilot and complete seven-file ZIP validation remain required.
Keep Gaussian/Impulse, severity 5, batch 32, seeds 0/1/2, eval/raw and existing
guidance/scheduler settings. No all-15 promotion or style benefit is established.

## 2026-09-13 - LION prior EMA inventory and opt-in loader

**Evidence:** [Run] `result/modelnet40_c/diagnostics/checkpoint_ema_inventory.json` and `checkpoint_sha256.txt`; [Code] `models/lion.py`, `main_3dd_tta.py`, `run_baseline.py`.

The checkpoint contains 462/462 prior EMA tensors matching the 462 prior model entries by count and shape. The VAE has no EMA entries. Config metadata reports EMA enabled with decay `.9999`. An opt-in, shape-validated `--lion-ema-mode` loader was added; default raw loading remains unchanged. VAE weights are never replaced. `py_compile` and `git diff --check` passed; no GPU inference was run.

**Decision:** Run eval+raw versus eval+EMA on complete Gaussian and Impulse severity 5 with identical seed, batch, scheduler, gamma, eta and lambda. Do not combine with legacy dropout mode. Repeat any positive effect at seeds 1/2 before changing the selected baseline.

## 2026-09-13 - First prior-EMA pilot: Gaussian and Impulse

**Evidence:** [Run] `result/modelnet40_c/3dd_original/20260913-154218_3dd-original-gaussian-impulse-eval-raw-seed0.zip` and `20260913-154546_3dd-original-gaussian-impulse-eval-ema-seed0.zip`.

**Protocol:** Commit `c91c1c3`; ModelNet40-C severity 5; Gaussian and Impulse; 2,468 examples/corruption; seed 0; batch 32; 100 DDIM / 5 reverse steps; gamma=eta=.01; lambda=.95; LION eval mode. Artifact manifests confirm identical Point-MAE and LION checkpoint hashes. The only intended CLI difference is `lion_ema_mode` false/true. EMA stdout confirms 462 prior EMA parameters loaded; both bundles are complete and traceback-free.

**Result:** Raw/EMA Gaussian: 74.3112/74.7974% (+.4862 pp, +12 correct). Raw/EMA Impulse: 70.2188/70.6240% (+.4052 pp, +10 correct). Two-corruption macro: 72.2650/72.7107% (+.4457 pp, +22/4936 correct).

**Interpretation/decision:** A modest, same-direction seed-0 pilot supports testing EMA further, but does not establish a baseline change: runs are seed-controlled, not common-draw paired, and cuDNN benchmark remains enabled. Repeat the exact pair at seeds 1 and 2. Do not merge EMA with legacy/train-mode LION in this confirmation.

## 2026-09-13 - Prior-EMA three-seed confirmation: inconclusive

**Evidence:** [Run] six complete raw/EMA Gaussian+Impulse bundles at seeds 0/1/2, listed in `ema_inventory_20260913.md`; all use commit `c91c1c3`, eval mode and identical model/data hashes.

**Result:** Macro raw/EMA by seed: 72.2650/72.7107 (+.4457), 72.3663/72.8525 (+.4862), and 72.6904/72.4878 (-.2026) percent. Three-seed means are 72.4406% raw and 72.6837% EMA: +.2431 pp with .3865 pp sample SD. Gaussian mean is -.0540 pp; Impulse mean is +.5402 pp.

**Decision (superseded):** The two-corruption result is small, seed/corruption dependent, and not common-draw paired, but is insufficient to rule out an effect across the remaining corruptions.

**Active decision:** Run all 15 corruptions for seeds 0 and 1 under matched `eval+raw` and `eval+EMA` conditions before accepting or rejecting EMA as a candidate. This is an exploratory two-seed screen, not a final benchmark claim.

## 2026-09-13 - All-15 three-seed EMA screen: small, non-robust aggregate effect

**Evidence:** [Run] six complete all-15 raw/EMA ZIPs listed in `ema_inventory_20260913.md`, commit `b999a1e`, seeds 0/1/2, severity 5, batch 32, eval mode, matching assets and settings except EMA flag.

**Result:** Raw/EMA macro by seed: 63.7061/63.8466 (+.1405), 63.8088/64.0546 (+.2458), and 63.9006/63.8250 (-.0756) percent. Means are 63.8052/63.9087: **+.1035 ± .1639 pp** sample SD; 70,862/70,977 correct over 111,060 examples. Largest mean gains: Background +.5808 and Distortion +.3647 pp. Largest mean declines: Impulse -.3241 and LiDAR -.2431 pp.

**Decision:** Keep EMA as a documented ablation, not the selected baseline. The small aggregate gain is seed/corruption dependent and non-common-draw paired. Next run legacy+raw for all 15 corruptions at seeds 1/2 to isolate the dropout/eval effect against current eval+raw results.

## 2026-09-15 - EMA provenance audit: code-backed, not paper-reported

**Evidence:** [Paper] local `lion.pdf` exact-term scan; [Code] original local LION repository `../LION/trainers/common_fun_prior_train.py`, `trainers/train_prior.py`, `utils/ema.py`, plus this fork's supplied `lion_ckpts/unconditional_all55_cfg.yml`; [Run] checkpoint inventory under `result/modelnet40_c/diagnostics/`.

**Result:** The LION paper text contains no exact `EMA`, `exponential moving average`, or `moving average` mention. The original training code does wrap the prior/DAE optimizer in an EMA optimizer, serializes its state as `dae_optimizer`, and swaps those weights into the prior around sampling when `cfg.ddpm.ema` is enabled. The supplied all55 configuration enables it with decay .9999. The checkpoint has 462 matching prior EMA tensors and no VAE EMA tensors.

**Decision:** Retain the EMA experiment as a code-derived fork ablation, not a paper reproduction claim. Its existing three-seed all-15 result remains +.1035 +/- .1639 pp and is not selected. Full audit: `ema_inventory_20260913.md`.

Append entries chronologically. Never delete negative or superseded results. Use exact run paths for **[Run]** claims.

## 2026-09-19 - Preprocessing identity control implemented

**Evidence:** [Code] run_baseline.py, tests/test_preprocessing_identity.py,
and result/README.md; no [Run] artifact yet. The implementation was committed
on top of `4096d4ec1426a8b2682f6fd2d45c9d094ad4c199` after local checks.

**Question:** How much of the source-only to TTA accuracy difference is
attributable to the TTA preprocessing/output chain rather than LION?

**Implementation:** Added the opt-in --method preprocessing_identity path.
It is locked to ModelNet40-C severity 5, all 15 canonical corruptions, batch
32, seed 0, complete evaluation, direct corruption-file loading and the
existing gamma/eta/lambda values. The path performs per-shape normalize,
the existing interpolation/upsampling to 2048, scale 3.3885,
rotate_pointcloud, rotateback_pointcloud, existing ModelNet output
normalization, FPS(1024), and frozen Point-MAE classification_only under
torch.no_grad(). It does not load or call LION, mutate data, alter FPS,
use EMA, scheduler, guidance, GSD, or PxP.

The runner reuses the existing immutable seven-file directory/ZIP contract.
Identity config records method, stage, preprocessing contract,
lion_loaded=false, lion_mode_policy=bypassed, final_decode_style,
point counts, scale, scheduler/spectral/projection fields, asset manifests and
the exact CLI. The canonical source_only branch AST is unchanged relative
to HEAD.

**Local verification:** [Code] py_compile passed for changed/affected
modules; the four-test unittest control suite passed; CLI scope guards,
identity transform order, and identity config serialization are covered.
No CUDA/model evaluation was run locally.

**Decision/Open:** The code is ready for the predeclared Colab run, but no
accuracy or causal conclusion is made until the complete ZIP is supplied and
validated. The result must be stored under
result/modelnet40_c/preprocessing_identity/ and contain exactly the seven
required files. A positive identity delta permits planning pure VAE
encode/decode next; a null/negative result sends the next one-factor checks to
updated final-style decoder, Eq. 11 SCD normalization, lambda .95/.96, and
RNG controls in that order.

## 2026-09-19 - Pure VAE encode/decode control implemented

**Evidence:** [Code] `run_baseline.py`, `tests/test_preprocessing_identity.py`,
and `result/README.md`; no [Run] artifact yet.

**Question:** After the positive preprocessing identity delta, how much of the
remaining source-only to 3DD-TTA difference is explained by VAE reconstruction
itself, without LION priors, diffusion scheduling, or guidance?

**Implementation:** Added the opt-in `--method pure_vae_encode_decode` path.
It is locked to ModelNet40-C severity 5, all 15 canonical corruptions, batch 32,
seed 0, complete evaluation, direct corruption-file loading and the existing
gamma/eta/lambda values. The path uses the same preprocessing/output contract as
the identity control, then calls LION VAE `encode` -> `decompose_eps` -> `sample`
with the encoded latents. It loads raw LION weights, forces VAE/prior modules to
eval mode for provenance, but never calls the priors; no EMA, scheduler,
guidance, GSD, PxP, alternate FPS policy, or dataset mutation is introduced.

The seven-file immutable artifact contract is reused. Pure VAE config records
`lion_loaded=true`, `lion_mode_policy="raw VAE eval; priors bypassed"`,
`vae_contract="encode -> decompose_eps -> sample"`, and `prior_used=false`.
The canonical source-only branch remains structurally unchanged relative to the
pre-implementation HEAD.

**Local verification:** [Code] the focused unittest suite passes 7/7, including
locked CLI scope, config serialization, exact preprocessing order, and the
absence of prior/guidance calls in the fake-VAE control. No CUDA/model
evaluation was run locally.

**Decision/Open:** The implementation is ready for the predeclared Colab run.
Do not infer an accuracy result until the complete ZIP is supplied and checked
for the seven required files, status/traceback, commit, checkpoint/data hashes,
total accuracy, and all 15 per-corruption rows. If pure VAE is near source-only,
the positive identity delta is primarily preprocessing-local; if it is much
higher, VAE reconstruction explains a larger share of the TTA delta. These are
[Inference] decision rules, not [Run] conclusions.

## 2026-09-19 - Preprocessing identity result: modest positive delta

Evidence: [Run] result/modelnet40_c/preprocessing_identity/20260919-140904_identity-s5-all15-seed0.zip; archive SHA-256 9348bcbf613b8e77ee1c758c7542b1e90cde74e59d1c8896a188669a3e969629.
Git commit: 4096d4ec1426a8b2682f6fd2d45c9d094ad4c199; branch baseline-repro-clean.

Protocol: Complete ModelNet40-C severity 5, all 15 corruptions, 2,468 examples/corruption, batch 32, seed 0, direct corruption-file loading, identity preprocessing chain, LION bypassed, frozen Point-MAE, FPS(1024), gamma=.01, eta=.01, lambda=.95. The ZIP passes testzip(), contains exactly the seven required files, has 15 complete rows, and stdout has no traceback/error signature. Classifier, label and all 15 data hashes match the archived source-only comparator; Colab records torch 2.1.2+cu121, CUDA 12.1, Diffusers 0.11.1, PointNet2 3.0.0 and an A100-SXM4-80GB.

### Result

Identity macro/micro accuracy is 55.0243% (20,370/37,020). The source-only severity-5 comparator is 53.6899% (19,876/37,020), so identity improves by +1.3344 pp (+494 correct). The seed-0 eval/raw 3DD-TTA context run is 63.7061%; identity remains 8.6818 pp below it and closes 13.32% of the 10.0162 pp source-to-TTA gap.

Identity is higher than source-only on 9/15 corruptions, equal on Upsampling, and lower on 5/15. Largest gains are Density Increase +8.1848 pp, Cutout +6.0373 pp, Density +3.6467 pp and Occlusion +2.8363 pp. Largest declines are LiDAR -4.6596 pp and Background -4.2950 pp.

## 2026-09-19 - Pure VAE encode/decode result: preprocessing-localized positive delta

**Evidence:** [Run] `result/modelnet40_c/pure_vae_encode_decode/20260919-144513_pure-vae-s5-all15-seed0.zip`; archive SHA-256 `ade0a5c0199be5cbbf6cd95b3deb5324a0572b16dd57dc9fc64d3c753dc0eb0d`.

**Provenance/validation:** The archive passes `testzip()` and contains exactly
the seven required files under one run directory. Config and CSV status are
`complete`; all 15 canonical corruption rows contain 2,468 examples; stdout
contains 15 corruption results and no traceback, error, exception, or OOM
marker. The run is branch `baseline-repro-clean`, commit
`3630e7903f1a888e0f015ef5bb4346bcdc99221e`, ModelNet40-C severity 5, batch 32,
seed 0, direct file loading, frozen Point-MAE, and raw VAE eval with
`encode -> decompose_eps -> sample`. `scheduler_config` is `{}` and no
`scheduler_class` or timestep list is recorded. Classifier, label, and all 15
data hashes match the source-only and preprocessing-identity artifacts; the
LION checkpoint hash is `807f6732ad087a1ffdaeeaa456e32b4130c9a8a1708446cabc0059654a0a86c2`.

### Result

Pure VAE macro/micro accuracy is **54.7947%** (20,285/37,020). Relative to the
source-only severity-5 comparator at 53.6899% (19,876/37,020), this is
**+1.1048 pp**. Relative to preprocessing identity at 55.0243%, it is
**-0.2296 pp**. Relative to the seed-0 eval/raw 3DD-TTA context at 63.7061%,
it is **-8.9114 pp** and closes 11.03% of the source-to-TTA gap. This last
comparison is contextual, not a causal estimate, because the TTA artifact is
from a different commit and random draw.

Pure VAE is higher than source-only on 12/15 corruptions and lower on
Background (-5.1864 pp), Shear (-0.9319 pp), and LiDAR (-3.2010 pp). Largest
gains are Density Increase (+6.6451 pp), Cutout (+4.7407 pp), Gaussian
(+2.6742 pp), and Uniform (+2.2285 pp). It is equal to identity on Upsampling
and below identity by 0.2296 pp overall.

**Decision:** [Inference] The positive but identity-near result localizes most
of the modest source-only delta to the preprocessing/interpolation/rotation/
output-normalization chain. Pure VAE reconstruction does not explain the
large remaining TTA gap and slightly reduces the identity result in aggregate.
This does not by itself prove that diffusion guidance is ineffective: pure VAE
and full TTA differ in more than one operation, and the available TTA context
run is not a common-random-number, same-commit comparison.

**Open/falsifier:** A matched common-draw comparison or a separately isolated
decoder/protocol control could revise the localization. Do not add GSD/PxP,
EMA, or another dataset on the strength of this single seed; preserve the raw
ZIP unchanged.

## 2026-09-19 - Pure VAE seed-stability diagnostic implemented

**Evidence:** [Code] `run_baseline.py`, `tests/test_preprocessing_identity.py`,
`result/README.md`, and `knowledge/repository_map.md`; no [Run] artifact yet.

**Implementation:** Added the opt-in `--method pure_vae_seed_stability` path.
It reuses the already validated pure VAE encode/decode implementation and is
locked to ModelNet40-C severity 5, all 15 canonical corruptions, batch 32,
complete evaluation, direct corruption-file loading, raw VAE eval, and the
same gamma/eta/lambda, checkpoint, data, preprocessing, and FPS contracts.
Only seed 1 or seed 2 is accepted; seed 0 remains represented by the archived
`pure_vae_encode_decode` run. The new path is a stochastic stability diagnostic,
not a new TTA method, and records
`seed_stability_reference="pure_vae_encode_decode seed0 archive"`.

No priors, EMA, diffusion scheduler, guidance, GSD, PxP, alternate FPS policy,
or dataset mutation is added. The existing seed-0 pure VAE and source-only
paths retain their locked validation rules. Local tests cover seed-1 acceptance,
seed-2 config serialization, and seed-0 rejection.

**Decision/Open:** The implementation is ready for two separate Colab runs,
one at seed 1 and one at seed 2. Combine their complete seven-file ZIPs with
the archived seed-0 pure VAE ZIP to calculate mean and standard deviation. Do
not interpret the one-seed `+1.1048 pp` pure-VAE delta as stable until this
screen is complete.

## 2026-09-19 - Pure VAE seed-stability result

**Evidence:** [Run] the complete archives
`result/modelnet40_c/pure_vae_seed_stability/20260919-162638_pure-vae-s5-all15-seed1.zip`
and
`result/modelnet40_c/pure_vae_seed_stability/20260919-163345_pure-vae-s5-all15-seed1.zip`.
Their SHA-256 values are `5593e519efa0a4d7a87fae8e39bb551a78cbdc260d00172f96cbd2bf41101490`
and `a5fe7d7b1b21736ce6403f0371f2cb022e4ab68a1003c0351fd8a1153210db67`.

**Validation/provenance:** Both archives pass `testzip()`, contain exactly the
seven required files, have complete status, 15/15 rows, 2,468 examples per
corruption, and no traceback/error/exception/OOM marker. Both record method
`pure_vae_seed_stability`, raw VAE `encode -> decompose_eps -> sample`, no
priors, empty scheduler config, and the same batch-32 ModelNet40-C severity-5
all-15 contract. Both record commit `e8be9a4e0ef6a0289fb0a749dd0ac72d1600d48c`;
the archives also record the Colab working tree as dirty, so the commit and
runtime source hashes are the provenance anchors. The filenames both end in
`seed1`, but the earlier timestamp `162638` records seed 1 in config and
command, while the later timestamp `163345` records seed 2; this discrepancy
is preserved and the raw files are unchanged.

### Result

Seed 0 (archived pure VAE control) is **54.7947%** (20,285/37,020); seed 1 is
**54.9379%** (20,338/37,020); seed 2 is **54.8082%** (20,290/37,020). Across
seeds 0/1/2, mean accuracy is **54.8469%**, sample standard deviation
**0.0790 pp**, population standard deviation **0.0645 pp**, and range
**0.1432 pp**. The mean is **+1.1570 pp** over deterministic source-only at
53.6899% (19,876/37,020).

The paired pure-VAE minus preprocessing-identity differences are **-0.2296 pp**
(seed 0), **-0.1297 pp** (seed 1), and **-0.1405 pp** (seed 2). Thus VAE
reconstruction is consistently below the matched preprocessing-only control;
the one-seed localization is supported, although the absolute VAE delta is
still modest and stochastic.

**Decision:** [Run]/[Inference] The positive source-model effect persists in
the pure-VAE control, but the paired comparison assigns the aggregate gain
primarily to preprocessing rather than VAE reconstruction. This is not yet a
causal estimate of diffusion/guidance: the pure-VAE and available 3DD-TTA
context runs are not same-commit common-draw pairs. The next test should be a
same-commit, common-draw comparison between pure VAE encode/decode and the
operational eval/raw 3DD-TTA path, with preprocessing held fixed. Keep EMA,
GSD/PxP, alternate FPS policies, and other datasets parked. This was the
initial candidate; the later decision below defers it unless a stronger causal
thesis claim is required.

## 2026-09-19 - Common-draw control deferred

**Evidence:** [Run] the validated pure-VAE seed screen above, the validated
preprocessing identity seed screen above, and the operational eval/raw LION
screen documented in `knowledge/dropout_eval_mode_20260913.md` under
`result/modelnet40_c/3dd_original/`.

**Assessment:** The existing independent screens already establish the
operational ordering: source-only is 53.6899%, preprocessing identity averages
55.0135%, pure VAE averages 54.8469%, and the available eval/raw 3DD-TTA screen
averages 63.8547% over its two repeated seeds (with the historical seed-0
screen also archived). A common-draw run would not be expected to change these
accuracy values; its purpose would be to tighten the causal attribution of the
remaining 3DD-TTA gap by reusing one preprocessing realization in both branches.

**Decision:** [User report]/[Inference] Do not spend the next Colab run on this
paired control. Treat the result as an optional confirmatory experiment only if
the thesis requires the stronger claim that diffusion/guidance, rather than
unmatched stochastic preprocessing or VAE reconstruction, is causally
responsible for the remaining gap. Until then, report the preprocessing
positive effect and the consistently non-positive pure-VAE contribution, while
leaving diffusion/guidance causality [Open]. No common-draw code was retained,
committed, or pushed.

## 2026-09-20 - Source-only provenance manifest audit

**Evidence:** [Run] the complete severity-5 source-only archives
`result/modelnet40_c/source_only/20260912-111822_source-only_seed0.zip`,
`result/modelnet40_c/source_only/20260912-120122_source-only_seed1.zip`,
`result/modelnet40_c/source_only/20260912-120349_source-only_seed2.zip`, and
`result/modelnet40_c/source_only/20260915-185615_source-only-sev5-all15_seed0.zip`;
[Code] `data/readme.md`, `pointnet_ckpts/readme.md`, and the current
`datasets_mate/create_corrupted_dataset.py`.

**Result:** All four complete severity-5 archives contain the same 15 data
hashes, Point-MAE checkpoint hash
`507e0bbfc91b9293ef021b9078e86c0f333c04f408fa21e9c3320a83f53aec75`, Point-MAE
config hash `346f37e06fc73111ddbcd2a2c07ff85f057d180f27e3c664dda88c7f015dd3c6`,
and label hash
`97b6e660820103074ab192f10b6d9c33aa0446f1547ddb6ad2ca35a029a63b31`. The
recorded run commits differ (`ef87692`, `fd4caea`, and `262f3a6`), but no asset
hash difference appears between those source-only runs. The one archived run
for each severity 1--4 also has a self-consistent 15-file data manifest.

**Limitation:** The workspace's `data/` directory contains only `readme.md` and
`pointnet_ckpts/` contains only an empty readme; the actual `.npy` files and
Point-MAE checkpoint are Colab-side assets. Therefore these manifests prove
cross-run consistency, not byte identity with the canonical ModelNet40-C
Zenodo archive or the authors' checkpoint. `data/readme.md` identifies the
Zenodo corruption download, while author-published hashes are unavailable.
The LiDAR generator's replacement sampling has already been shown to be
upstream-consistent; no regeneration or alternate FPS policy is authorized.

**Decision:** [Run]/[Code]/[Open] The internal asset gate is consistent but not
closed. The next provenance action is to obtain or compare canonical archive
and checkpoint hashes, not to run another unmatched TTA method. Until that
evidence exists, keep the source-only gap as an unresolved data/checkpoint
provenance issue and keep the shared-trajectory decoder comparison queued
after the source-data gate.

## 2026-09-20 - Canonical Zenodo archive identified

**Evidence:** [User report] Colab's Zenodo API lookup returned the file entry
`modelnet40_c.zip`, size `1,970,686,633` bytes, with MD5
`c4a7fffaa52c80b33f7b3a0ac7782d3b`. [Run] The previously audited Colab
source-only manifests have matching checkpoint/config/label hashes and the
same 15 corruption-file hashes across complete severity-5 runs.

**Interpretation:** The API metadata pins the canonical archive identity to a
specific Zenodo file. It does not yet prove that the 15 `.npy` files used by
the Colab runs are byte-identical to the archive, because the archive contents
have not yet been extracted and compared against the recorded per-file
manifest. It also does not establish that the Point-MAE checkpoint is the
author's exact checkpoint; that checkpoint is a separate provenance object.

**Decision:** [Inference]/[Open] Download the identified archive outside the
repository, extract it without mutating `data/` or any raw result, and compare
per-file sizes/SHA-256 values with the Colab manifest. If all 15 files match,
remove the corruption-archive mismatch as an explanation for the 53.6899%
source-only result. If any file differs, rerun the direct source-only control
with the canonical archive before interpreting TTA. Keep the checkpoint gate
separate and do not change LiDAR generation or inference FPS.

## 2026-09-20 - Archive byte audit deprioritized (superseded)

**Evidence:** [User report] The ModelNet40-C data was downloaded from the same
fixed Zenodo address. [Run] Complete Colab source-only artifacts already share
the same 15 data-file hashes across seeds and recorded commits. [User report]
The long-running archive download is not considered worthwhile at this stage.

**Interpretation:** Same-record download provenance plus repeated identical
Colab manifests makes an archive mismatch unlikely enough that a 1.97 GB
byte-level re-download is not a useful current experiment gate. It does not
mathematically prove archive-content identity, so the caveat remains recorded
as [Open] rather than being silently declared resolved.

**Decision:** Stop/defer the archive download, do not rerun source-only solely
for this audit, and proceed to the predeclared shared-trajectory final-style
decoder control. Do not regenerate LiDAR, alter FPS, or add a new TTA method.

This decision is superseded by the supplied completed provenance report below.

## 2026-09-20 - Canonical archive byte identity confirmed

**Evidence:** [Run] `result/modelnet40_c/provenance_report/provenance_report.json`.
The report contains 15 unique corruption rows and complete fields for every
row. The downloaded archive is `1,970,686,633` bytes with MD5
`c4a7fffaa52c80b33f7b3a0ac7782d3b`, matching both Zenodo metadata and the
expected archive identity.

**Result:** `all_archive_members_match=true` and
`all_current_colab_files_match=true`. Every one of the 15 severity-5 archive
members has exactly one matching member, and its byte count and SHA-256 match
the audited source-only manifest. The corresponding 15 current Colab files
also match the same byte counts and SHA-256 values. This includes LiDAR; no
LiDAR regeneration or alternate FPS policy is justified by provenance.

**Decision:** [Run] The ModelNet40-C corruption archive mismatch is removed as
an explanation for the 53.6899% source-only result. The dataset provenance
gate is closed. The Point-MAE checkpoint's author/canonical identity remains a
separate [Open] question, but no source-only rerun is needed for the dataset.
Proceed to the predeclared shared-trajectory original-versus-updated
final-style decoder control after the normal code/protocol audit.

## 2026-09-19 - Preprocessing identity seed-stability diagnostic implemented

**Evidence:** [Code] `run_baseline.py`, `tests/test_preprocessing_identity.py`,
`result/README.md`, and `knowledge/repository_map.md`; no [Run] artifact yet.

**Implementation:** Added the opt-in
`--method preprocessing_identity_seed_stability` path. It reuses the validated
preprocessing identity chain with LION fully bypassed and is locked to
ModelNet40-C severity 5, all 15 corruptions, batch 32, complete evaluation,
direct files, seed 1 or 2, the same gamma/eta/lambda, data/checkpoint assets,
and FPS(1024) contract as the seed-0 identity archive. Seed 0 remains the
archived `preprocessing_identity` reference. The config records
`seed_stability_reference="preprocessing_identity seed0 archive"`.

This control is necessary because `upsample_all` uses NumPy random interpolation
and downsampling. It isolates preprocessing stochasticity separately from the
pure VAE seed screen, whose randomness includes both this preprocessing and VAE
latent sampling. No LION, VAE, EMA, scheduler, guidance, alternate FPS policy,
or dataset mutation is introduced.

**Decision/Open:** Run seeds 1 and 2 as separate seven-file ZIPs and compare
them with the archived seed-0 identity ZIP before interpreting the pure VAE
seed screen. The useful paired quantity is pure-VAE accuracy minus
preprocessing-identity accuracy at the same seed.

## 2026-09-19 - Preprocessing seed-stability routing failure and fix

**Evidence:** [Run] failed archive
`result/modelnet40_c/preprocessing_identity_seed_stability/20260919-164103_preprocessing-identity-s5-all15-seed1.zip`;
[Code] `run_baseline.py`, `tests/test_preprocessing_identity.py`.

The first Colab attempt reached the evaluation loop but failed before the first
corruption result with `AttributeError: 'NoneType' object has no attribute
'vae'`. Root cause: model setup recognized the new method as a LION-free
preprocessing route, but the batch-evaluation branch still matched only the
exact `preprocessing_identity` string and fell through to
`baseline.process_batches(..., lion=None, ...)`. The ZIP is preserved as a
failed/incomplete run and provides no accuracy evidence.

The fix centralizes the route predicate in
`is_preprocessing_identity_method()` and uses it for both model setup and batch
evaluation. The focused suite now covers both method identifiers; the failed
archive must not be overwritten or interpreted as a benchmark result.

## 2026-09-19 - Preprocessing identity seed-stability result

**Evidence:** [Run] the complete archives
`result/modelnet40_c/preprocessing_identity_seed_stability/20260919-165516_preprocessing-identity-s5-all15-seed1.zip`
and
`result/modelnet40_c/preprocessing_identity_seed_stability/20260919-165857_preprocessing-identity-s5-all15-seed1.zip`.
Their SHA-256 values are `a9afc629d81a8c1c08c2b7ab4b1b331d492f53d45ad82d60bbe2923599e7a358`
and `82720bc9378e4b235d31286007430d68c46af676f0ed08f95e572b3c34b56ae9`.

**Validation/provenance:** Both archives pass `testzip()`, contain exactly the
seven required files, have complete status, 15/15 rows, 2,468 examples per
corruption, and no traceback/error/exception/OOM marker. Both record commit
`9ad172848844467307427d7b7e1cbed72b3387d7`, raw preprocessing identity with
LION bypassed, empty scheduler config, matching classifier/data/label hashes,
and the same batch-32 ModelNet40-C severity-5 all-15 contract. The filenames
both end in `seed1`, but the earlier timestamp `165516` records seed 1 in both
config and command, while the later timestamp `165857` records seed 2; this
labeling discrepancy is preserved and does not alter the raw files.

### Result

Seed 0 (archived identity control, commit `4096d4e`) is **55.0243%**
(20,370/37,020); seed 1 is **55.0675%** (20,386/37,020); seed 2 is
**54.9487%** (20,342/37,020). Across seeds 0/1/2, mean accuracy is
**55.0135%**, sample standard deviation **0.0602 pp**, population standard
deviation **0.0491 pp**, and range **0.1189 pp**. The mean is **+1.3236 pp**
over deterministic source-only at 53.6899% (19,876/37,020); per-seed deltas
are +1.3344, +1.3776, and +1.2588 pp.

**Decision:** [Run]/[Inference] The preprocessing-only positive source-model
delta is stable across these three seeds at the aggregate level and is not
explained by a large interpolation-randomness swing. This strengthens the
finding that preprocessing itself raises source-only accuracy modestly. The
pure VAE seed screen remains necessary because it adds a second stochastic
source, VAE latent sampling; compare pure VAE and preprocessing identity at
the same seed before attributing any VAE contribution.

## 2026-09-12 — Initial repository and literature audit

**Evidence:** paper PDFs, current branch source, full Git history; no archived Colab artifacts.  
**Git branch/commit:** `pxp-gradient-projection` / `53ba252` at audit start.  
**Status:** mixed **[Paper]**, **[Code]**, **[User report]**, and **[Inference]** evidence.

### Confirmed from sources

- **[Paper]** Published 3DD-TTA ModelNet40-C mean is 65.7%; repository README says 66.1%.
- **[Code]** The original baseline path remains separated from GSD/PxP scripts.
- **[Code]** The main GSD path is a latent spectral regularizer, not full GSDTTA.
- **[Code]** Dynamic mode recomputes an eigenvector matrix/basis, not a single `U_0` vector.
- **[Code]** PxP variants project spectral and SCD gradients and therefore are PixelAsParam-inspired rather than direct implementations.
- **[Code]** Runs are stochastic and current output schemas do not capture enough provenance for definitive comparison.
- **[Code]** Loss reductions and scheduler/style choices have changed across commits, creating confounds.

### Provisional observations

- **[User report]** Original baseline is approximately 63% locally.
- **[User report]** A GSD variant reaches approximately 63.5%.
- **[Inference]** The first investigation should prioritize environment/checkpoint/data identity, seed variance, scheduler serialization, and metric aggregation before further method search.

### What would update this conclusion

A complete archived baseline run with per-corruption results, exact command/config, package/GPU environment, data/checkpoint hashes, and repeated seeds.

## 2026-09-12 — Follow-up code audit and clean restart decision

**Evidence:** [Code], [Paper], [User report], [Inference]; no new [Run].  
**Fork commit:** `53ba252519c7cf65f836a9c1c564027142ab1573`  
**Original LION commit:** `7711b3d185752eeb632d095494876e4de15f3195`  
**Run paths:** none; static audit only, not an accuracy experiment.

### Findings

- [Code] Original LION trainer inference disables VAE/prior dropout. Its demo wrapper does not; the fork wrapper is byte-identical. Current baseline/GSD setup sets only Point-MAE to eval. This verified discrepancy is inherited, not caused by GSD additions; accuracy impact remains [Inference].
- [Code] Scheduler, reverse steps, final style, batch and unequal gamma/eta semantics confound current baseline/GSD comparisons.
- [Code] Mean spectral MSE plus summed SCD changes relative guidance with actual batch/band/channel counts.
- [User report] Mean settings previously gave smaller reported spectral losses and higher accuracy than sum. Exact runs/configurations are not archived; a smaller mean number alone is not spectral-fidelity evidence.
- [Paper/Code/Open] Threshold normalization differs from GSDTTA Eq. (10). Keep visual/symbol/adjacency verification before correction; self-neighbors, distance units and isolated-node handling need small tests.
- [Code] Conditional missing-key failures, unsafe resume aggregation, symmetric CSV header/row mismatch, stale analyzer shapes and batch-flattened projection require targeted tests rather than wholesale legacy migration.
- [Code] SCD uses the first three local-latent channels; it is not computed after decoding. Earlier method/map wording is superseded and corrected.
- [Inference] Shared eigenvector sign flips/within-band rotations do not change complete-band same-basis MSE; changing projectors and band boundaries are the dynamic diagnostics.

Full source paths, wrapper hash, caveats and falsifiers: [code audit](code_audit_20260912.md).

### Decision and verification gates

The user endorsed an incremental clean restart from main. Local main/origin/main/upstream/main equal `107305fd7baf40b359f31c07d235599198be7324`. Proposed `baseline-repro-clean` is not created yet. Preserve legacy branches/user work; add artifact and source-only controls, then isolated dropout A/B, then lock the baseline ladder and require spectral-off parity. Sum plus smaller eta/gamma and dynamic/PxP tuning are deferred. [Small batches](clean_restart_batches.md) define scopes, tests, knowledge updates and Colab review gates.

This update changes documentation only. No branch switch or Python modification; no gain claimed. Gaussian/background seeds 0,1,2 under fixed configuration/common draws are next accuracy evidence. Repeated null/negative dropout effects weaken the gap hypothesis. A source-only mismatch redirects diagnosis to data/classifier; a failed spectral-off parity check exposes accidental method differences.

## 2026-09-12 — Batch 0 branch reference prepared, placement pending

**Evidence:** [Code] Git/ref/status checks; no numerical run.  
**Legacy checkout:** `pxp-gradient-projection` / `53ba252519c7cf65f836a9c1c564027142ab1573`  
**New branch/main:** `baseline-repro-clean` / `107305fd7baf40b359f31c07d235599198be7324`  
**Run paths:** none.

The user approved proceeding. Created the branch reference with `git branch baseline-repro-clean main`, without switching checkout, staging, commit or push. Ref equality and `git diff --exit-code` verified; pre-existing untracked knowledge/skill/protocol/PDF/notes remain. Worktree inspection found only the normal root checkout. Legacy tracked scripts and source PDFs would disappear from the folder on an in-place switch, though still retained on the old branch; asked the user for placement preference before this transition.

Batch 0 remains partial until safe placement, curated memory preservation and review. No Python changes, dependency install or local accuracy test. Keep Batch 1 on hold until the clean branch is actually checked out in its declared workspace. See `clean_restart_batches.md` for the next handoff. This supersedes the earlier status that the new branch did not exist; it does not supersede the audit's inference findings.

## 2026-09-12 — Batch 0 same-folder checkout and documentation preservation

**Evidence:** [Code] Git state, SHA-256 and parity checks; no [Run].  
**Active baseline source:** `baseline-repro-clean`, main `107305fd7baf40b359f31c07d235599198be7324`  
**Legacy experiments:** `pxp-gradient-projection` / `53ba252519c7cf65f836a9c1c564027142ab1573`  
**Run paths:** none.

User selected same-folder development and approved carrying skill/knowledge. Switched to the prepared clean branch. No tracked or staged code edits existed, so no new stash; existing dev stash `02ddaf533c93164d69643e43c55ad37df6fa0343` remains. Restored four absent scholarly PDFs from legacy Git history to local untracked files; did not overwrite the user's PixelAsParam PDF. All 23 selected memory/skill/protocol/PDF hashes matched across checkout before documentation updates. Tracked Python/requirements/environment match main; old variants are not imported.

Curated memory, researcher skill and result protocol are selected for a local documentation-only commit, with all PDFs and unrelated docs/tmp excluded. The containing documentation commit is recorded in the handoff rather than embedded as a self-referential hash. No push, dependency installation or numerical test. The prior placement-pending status is superseded. Next is Batch 1 after handoff review, not dropout modification yet.

## 2026-09-12 - Batch 1 baseline smoke artifact implementation

**Evidence:** [Code], not [Run].

**Base Git commit:** b31fd23193bbcb9a5c189cfb4118be41506f9333 on baseline-repro-clean; implementation commit reported in the handoff.

**Run paths:** none supplied yet. Expected result/modelnet40_c/3dd_original/<UTC-timestamp>_baseline-smoke_seed0/.

**Question:** can we produce an internally consistent, diagnosable original-TTA smoke bundle without changing adaptation math/modes?

Added run_baseline.py and research_artifacts.py, with optional read-only checkpoint/scheduler/batch observers in three baseline modules. The runner reuses the original preprocessing/TTA/classification path. Seeds and actual runtime flags/configs, checkpoint/data/source hashes, load incompatibilities, dropout/module modes, installed extension identities and count-based fraction CSVs are logged; subprocess capture retains Python/native stderr. Each invocation creates a fresh seven-file directory and a sibling ZIP, with partial/failed status rather than fabricated full accuracy. No resume, GSD, LION eval, scheduler/rate/style/reduction or dependency changes.

Local syntax/CLI and temporary artifact/count/macro-micro/duplicate/collision/failure-state checks passed. Observer-stripped ASTs of all three modified baseline files match main. The first AST comparison failed because its checker omitted a nested batch-observer branch; the corrected recursive checker passed. This was a verification-script limitation, not an adaptation-code change. No unit-test files were created per user request.

**Protocol:** pending Level 0 Colab smoke, Gaussian severity5, first two batches, seed0, explicit batch32 and repository lambda0.95; gamma/eta0.01, normal/background5/35, unchanged legacy modes. Runner default batch remains40. Same seed is not a guarantee of common-draw pairing.

**Decision:** request the complete smoke ZIP using colab_baseline_smoke.md; validate before Batch 2. No numerical result, dropout effect or accuracy-gap cause is inferred. A Colab runtime/import/schema/count failure or unexplained GPU behavior rejects the end-to-end handoff until resolved.

## 2026-09-12 - Chamfer import restoration for Batch 1 smoke

**Evidence:** [Code] plus [User report] Colab traceback; no successful run yet.

The Batch 1 smoke failed while constructing Point-MAE, before LION/TTA or classification. `models_mate/Point_MAE.py` referenced `ChamferDistanceL2` for `cdl2` but its import was commented out. The same import is active on the previously working `pxp-gradient-projection` branch. Git history identifies commit `8183863` as restoring it for Colab.

Decision: restore only the missing import. This is a baseline construction repair, not a TTA, dropout, scheduler or GSD change. Re-run the same Level 0 Gaussian two-batch command with seed 0. The new ZIP falsifies this diagnosis if it still reaches the same undefined-name error.

## 2026-09-12 - Batch 1 Gaussian smoke accepted

**Evidence:** [Run] `result/modelnet40_c/3dd_original/20260912-110541_baseline-smoke_seed0/` and its unchanged ZIP, SHA-256 `1f7db8dee1fe80bc2cb3a7b4d9d36b5bd19ce355b98e4a4cb17de36bfd8d1611`.

**Git commit:** `6a60b611b8ce03c236d541474fd4fd151c0da112` on `baseline-repro-clean`.

**Protocol:** Level 0 smoke; ModelNet40-C Gaussian severity 5; first two file-order batches; 64 of 2468 examples; batch 32; seed 0; gamma=eta=0.01; lambda=0.95; normal reverse steps=5. NVIDIA A100-SXM4-80GB, driver 580.82.07, CUDA 13.0; Python 3.8.20.

The seven required files have one safe archive root and no unexpected members. `execution_status=complete` and CSV `status=partial` correctly distinguish a finished prefix from full dataset coverage. Counts are internally consistent: 47/64 = 0.734375 for both recorded macro and micro values. Runtime is 4.3506 seconds and peak allocated GPU memory is 25748.2 MiB. `stdout.log` has no traceback or error line.

Point-MAE loaded with strict=False but zero missing/unexpected keys; both LION modules loaded strictly with zero missing/unexpected keys. The actual scheduler is DDIMScheduler with set_alpha_to_one=True, epsilon prediction and 100 timesteps from 990 to 0. Classifier is eval; LION VAE/priors are train mode, retaining the intended legacy-mode control. Source hashes match the recorded Git commit blobs; apparent local Windows hash differences were CRLF line endings. Colab git dirty state contains compiled extension/cache artifacts, not the runner source files.

**Decision:** accept Batch 1 artifact/output contract. This result is not an accuracy benchmark or reproduction claim. Next implementation gate is Batch 2 source-only full-corruption identity evaluation; do not yet change LION mode or add GSD.

## Entry template

## 2026-09-20 - Shared-trajectory final-style decoder control implemented

**Evidence:** [Code] `tta.py`, `run_baseline.py`, `research_artifacts.py`,
`tests/test_shared_trajectory_decoder_control.py`, `result/README.md`; no
Colab `[Run]` result yet. The implementation is committed on
`baseline-repro-clean` at `381d74adc98624b233c5007c793c5cd8189aeb33`.

**Question:** Does decoding the same final local latent with the updated
`style_cond` change predictions relative to decoding with the original
`shape_latent`, with the TTA trajectory held fixed?

**Implementation:** [Code] Added the opt-in
`shared_trajectory_decoder_control` method. Each batch runs one existing
`tta_reconstruct` trajectory with one initial noise/scheduler/SCD sequence,
returns its final local latent plus original/updated styles, and calls the
decoder twice with the shared local latent. The default `3dd_original` and
`source_only` routes remain unchanged; the new method is locked to ModelNet40-C
severity 5, Gaussian/Impulse, complete files, batch 32, seeds 0/1/2, raw LION,
eval mode, EMA disabled, and gamma=eta=.01/lambda=.95.

The seven-file artifact contract is preserved. [Code] Per-corruption and
summary CSVs additionally record original/updated-style counts and accuracy,
paired delta in percentage points, prediction disagreement, decoder-output
difference, and style displacement. `config.json` records the method contract,
RNG snapshot/restore policy, commit and asset manifests. [Code] The extra
classifier call snapshots/restores NumPy and Torch CPU/CUDA RNG state.

**Local verification:** [Code] 21 unittest cases pass; `py_compile` passes for
`tta.py`, `run_baseline.py`, `research_artifacts.py`, `main_3dd_tta.py`, and
`utilities_3dd_tta.py`; exact pilot CLI parsing and scope rejection pass;
`main_3dd_tta.py` `process_batches` AST and the `source_only` runner branch AST
match HEAD; `git diff --check` has no whitespace errors. No CUDA/model
evaluation was run locally.

**Decision/Open:** [Open] The control is code-ready but has no accuracy
evidence until three complete Colab ZIPs are supplied and validated. Updated
style is accepted for all-15 confirmation only if it is consistently better
on all three seeds and both pilot corruptions. Null/unstable results reject
the decoder-style hypothesis; negative results preserve the current original-
style baseline. The next separate factor after a null/negative result is Eq.
11 SCD normalization, without changing lambda, RNG, or scheduler together.

## 2026-09-12 - Source-only all-corruption identity result

**Evidence:** [Run] `result/modelnet40_c/source_only/20260912-111822_source-only_seed0/`; ZIP SHA-256 `bf1ff8884401b4617213299ff7e1f7a90476345e25a6ea79d8d514cfff09eabe`.

**Git commit:** `ef87692042e337cf628b9438bfc06a3e362b2e0b`.

**Protocol:** source-only identity evaluation, ModelNet40-C severity 5, all 15 corruptions, 2468 examples each, 37020 total; FPS(1024), frozen Point-MAE, batch32, seed0. No LION loaded, no normalize/rotation/diffusion/guidance. Execution complete with no traceback.

Macro and micro accuracy are both `0.536899` (19876/37020), or 53.69%. This is 3.91 percentage points below the repository README source-only reference 57.6%. Per-corruption lows are lidar 19.94%, background 28.16%, rotation 30.19% and occlusion 37.24%; highest is density_inc 77.35%.

**Follow-up code/data audit (2026-09-12):** [Code] the repository's data guide directs ModelNet40-C users to download the already-corrupted Zenodo package; it only directs users to generate corruptions for ShapeNetCore and ScanObjectNN. [Run] the archived package has the expected 15 severity-5 arrays, 2,468 examples and labels in `[0,39]` for every corruption. [Code] the source-only runner is behaviorally identical to the upstream `tools/runner_finetune.py` source evaluation for this path: direct `np.load(data_<corruption>_5.npy)` / `label.npy`, then `misc.fps(points, 1024)`, then frozen `classification_only(..., only_unmasked=False)`. It adds logging only; it does not normalize, rotate, denoise, or augment inputs.

**Interpretation:** data/checkpoint/FPS/classifier protocol is operational and the locally used source-only path is not a preprocessing divergence from the upstream source-evaluation path. The actual downloaded files and Point-MAE checkpoint still have no author-published checksums, so structural validity does not prove byte identity. Because only one seed and one Colab environment are archived, this is a diagnosed reproduction gap, not a causal conclusion. Do not interpret LION/TTA accuracy before this gap is investigated.

**Decision:** preserve this as the source-only comparator. Next, compare data/checkpoint hashes and Point-MAE preprocessing/evaluation details against the reference protocol before dropout A/B. No GSD work.

## 2026-09-12 - Source-only seed variance result

**Evidence:** [Run] `result/modelnet40_c/source_only/20260912-120122_source-only_seed1/` and `result/modelnet40_c/source_only/20260912-120349_source-only_seed2/`.
**Git commit:** `ef87692042e337cf628b9438bfc06a3e362b2e0b`.
**Protocol:** source-only identity evaluation, ModelNet40-C severity 5, all 15 corruptions, 2468 examples each; FPS(1024), frozen Point-MAE, batch32. Seeds 1 and 2.

### Result
Both Seed 1 and Seed 2 have identically matching configuration, dataset hashes, and per-corruption metrics compared to Seed 0. 
Zero variance across all 3 seeds: macro and micro accuracy are perfectly equal at 53.69% (19876/37020). 

### Interpretation
The source-only evaluation pipeline is deterministic across these three seeds. It confirms that the 53.69% accuracy gap observed for Point-MAE source-only is stable and not an artifact of random sampling in the FPS step (which was potentially stochastic if unseeded, but it appears to yield identical outcomes here, likely because numpy/torch seeds were fixed).

### Decision
Source-only baseline is fully verified and stable at 53.69%. Proceed with data/checkpoint provenance investigation and ShapeNet preparations.

### Falsifier / next evidence
A different checkpoint or data source showing the 57.6% source-only accuracy.

```markdown
## YYYY-MM-DD — Short finding title

**Evidence:** [Run]/[Paper]/[Code]/[User report]/[Inference]  
**Git commit:** full hash  
**Run paths:** `result/...`  
**Hypothesis:** falsifiable statement  
**Protocol:** level, dataset, corruptions, seeds, important config  

### Result

Exact values, uncertainty, failures, runtime/memory, and per-corruption pattern.

### Interpretation

What the evidence supports and what it does not support.

### Decision

Continue, modify, reject, reproduce, or escalate to full evaluation.

### Falsifier / next evidence

What result would overturn or materially revise the interpretation.
```

## 2026-09-12 � ScanObjectNN Gaussian source-only pilot

- **[Run]** Artifact: result/scanobjectnn_c/20260912-135346_source-only-gaussian-seed0-label-fix.zip (user-supplied; complete after validation).
- **[Run]** Dataset: main_split-derived ScanObjectNN, Gaussian severity 8, 581 examples, seed 0, batch size 32, frozen 15-class Point-MAE checkpoint scanobject_jt.pth.
- **[Run]** Result: 108/581 correct, accuracy 0.1858864028 (18.59%), runtime 2.884 s, no traceback, checkpoint missing/unexpected keys empty.
- **[Inference]** This is a valid corruption result but not yet interpretable as adaptation evidence. A clean-input control with the same checkpoint and preprocessing is required first; the checkpoint is user-supplied and its clean OBJ-BG parity is not established.
- **[Open]** Create data_original.npy from the official main_split test H5, run the complete clean source-only control, then compare Gaussian degradation.

## 2026-09-12 � ScanObjectNN clean control

- **[Run]** Artifact: result/scanobjectnn_c/source_only/20260912-135748_clean-control-seed0.zip (user-supplied; complete after validation).
- **[Run]** Same seed/checkpoint/protocol as Gaussian pilot; 581 clean main_split examples, source-only, severity 0.
- **[Run]** Result: 415/581, accuracy 0.7142857143 (71.43%), runtime 2.875 s, no traceback.
- **[Run]** Clean and Gaussian artifacts use the identical label SHA-256 bb145670...eeb7a68; both inventory shapes are 581 examples and both checkpoint loads have empty missing/unexpected keys. This rules out a run-to-run label-file mismatch.
- **[Inference]** The 52.84-point clean-to-Gaussian drop is not explained by an observed label shift. Remaining candidates are the severity-8 corruption strength, checkpoint/preprocessing mismatch, or a generator/data-content issue; external H5-label equality and a severity-1 control remain open.

## 2026-09-12 � ScanObjectNN 3DD-TTA smoke

- **[Run]** Artifact: result/scanobjectnn_c/3dd_original/20260912-154840_3dd-original-gaussian-smoke-seed0-device-fix.zip.
- **[Run]** LION priors/VAE and Point-MAE loaded with empty missing/unexpected keys; the CPU/GPU unnormalization error did not recur.
- **[Run]** First two batches, 64 examples, Gaussian severity 8: 11/64 correct (17.1875%), runtime 5.167 s; status partial by design.
- **[Open]** Full 581-example 3DD-TTA run remains necessary; smoke accuracy is not benchmark evidence.

## 2026-09-12 - LION eval-mode TTA autograd compatibility repair

- **[User report]** The ModelNet40-C 3dd_original Gaussian eval-mode pilot failed at ch_loss.backward() because PVCNN devoxelization ran with is_training=False, so it did not retain the interpolation indices/weights required by its custom backward function.
- **[Code]** models/pvcnn2.py and models/pvcnn2_ada.py now pass self.training or torch.is_grad_enabled() to trilinear_devoxelize. Thus lion.eval() continues to disable dropout, while gradient-enabled TTA retains the custom CUDA operator's backward state. Normal no-grad eval remains unchanged.
- **[Code]** Local structural verification: python -m py_compile models/pvcnn2.py models/pvcnn2_ada.py third_party/pvcnn/functional/devoxelization.py completed successfully. No local CUDA execution was attempted.
- **[Open]** The prior artifact 20260912-162954_3dd-original-gaussian-eval-seed0.zip is a failed run, not an accuracy result. Rerun the same smoke command after pulling this repair, using a fresh run name.

## 2026-09-12 - LION dropout mode A/B: full Gaussian pilot

**Evidence:** [Run] result/modelnet40_c/3dd_original/20260912-162758_3dd-original-gaussian-legacy-seed0/ and result/modelnet40_c/3dd_original/20260912-163734_3dd-original-gaussian-eval-fix_seed0/.

**Protocol:** Complete ModelNet40-C Gaussian severity 5, 2,468 examples, batch 32, seed 0, gamma=eta=0.01, lambda=0.95, 100 DDIM steps and 5 reverse steps. The classifier checkpoint, LION checkpoint, Gaussian data file, configuration assets, batch size, and all listed TTA settings have identical hashes/values. The independent variable is LION mode: legacy train versus --lion-eval-mode.

**Result:** Legacy LION mode: 1,826/2,468 = 0.739870 (73.99%), runtime 96.60 s, peak memory 25,750 MiB. Eval mode after commit 9ce5553: 1,843/2,468 = 0.746759 (74.68%), runtime 95.55 s, peak memory 25,249 MiB. The observed change is +17 correct examples, or +0.6888 percentage points. Both archives contain all seven required files, have complete status, and their stdout logs contain no Traceback, RuntimeError, or ValueError.

**Code verification:** Legacy config records priors/VAE training=True. Eval config records CLI lion_eval_mode=True and priors/VAE training=False; this confirms dropout is disabled. The successful eval run also accepts the PVCNN autograd repair. The config field lion_mode_policy remains the stale string 'legacy; unchanged' in the eval artifact, so module inventory and CLI are the authoritative mode evidence for this pair.

**Interpretation:** This is encouraging but inconclusive. The runner records seed-controlled, not common-random-number-paired sampling; stochastic interpolation/noise remains a confound. The two runs are also on adjacent commits, although 9ce5553 only repairs eval-mode autograd. One corruption and one seed cannot establish a reliable accuracy effect or a benchmark gain.

**Decision:** Keep eval mode as a viable candidate. Repeat the exact legacy/eval pair for seeds 1 and 2 before selecting a mode; then test background under the same paired design. Do not yet use this +0.69 pp pilot to change the full benchmark protocol or make a thesis claim.

## 2026-09-12 - LION dropout A/B: Gaussian three-seed result

**Evidence:** [Run] seed-0 archives in the preceding entry plus 20260912-165102 legacy seed1, 20260912-165259 eval seed1, 20260912-165454 legacy seed2, and 20260912-165650 eval seed2 under result/modelnet40_c/3dd_original/.

**Protocol:** Full Gaussian severity 5; 2,468 examples; seeds 0,1,2; batch32; gamma=eta=0.01; lambda=.95; 100 DDIM / 5 reverse steps. All six archives have seven required files, complete CSV status, matching within-seed assets, and no traceback/runtime error. Seed1/2 pairs both use 9ce5553; seed0 legacy is 2611da8 and eval is 9ce5553.

**Result:** legacy/eval: seed0 73.9870/74.6759 (+0.6888 pp); seed1 73.3387/75.2431 (+1.9044 pp); seed2 73.9870/75.2836 (+1.2966 pp). Means: legacy 73.7709% (SD .3743 pp), eval 75.0675% (SD .3398 pp); paired mean delta +1.2966 pp (SD .6078 pp). All three deltas favor eval.

**Interpretation and decision:** Gaussian replicates a favorable eval-mode effect, but this is not a significance or benchmark claim: n=3, seed-controlled rather than fully common-draw-paired sampling, and seed0 spans the repair commit. The matched-commit seed1/2 deltas are still positive. Run background at seeds 0,1,2 (35 reverse steps) before a full 15-corruption comparison.


## 2026-09-12 - LION dropout A/B: full Background three-seed result

**Evidence:** [Run] `result/modelnet40_c/3dd_original/20260912-171041_3dd-original-background-legacy-seed0.zip`, `20260912-171913_3dd-original-background-eval-seed0.zip`, `20260912-172738_3dd-original-background-legacy-seed1.zip`, `20260912-173612_3dd-original-background-eval-seed1.zip`, `20260912-174437_3dd-original-background-legacy-seed2.zip`, and `20260912-175310_3dd-original-background-eval-seed2.zip`.

**Git commit:** `9ce5553de9277f9b9d7e26fc729e70b912a7c2d7`.

**Protocol:** Complete ModelNet40-C Background severity 5; 2,468 examples per run; seeds 0, 1, 2; batch 32; gamma=eta=.01; lambda=.95; 100 DDIM steps and 35 background reverse steps. The six archives each contain the required seven files, one archive root, one complete summary/per-corruption row, and no Traceback, RuntimeError, or ValueError. Every artifact records the same Point-MAE, LION, config, label, and Background-file identities. Legacy CLI has lion_eval_mode=false; eval CLI has lion_eval_mode=true. Eval module inventory confirms LION dropout entries have training=false; legacy retains training mode.

**Result:** Legacy accuracies for seeds 0/1/2 are 60.6564%, 61.5073%, and 60.0486%; eval accuracies are 60.8185%, 60.3323%, and 60.7374%. Paired eval-minus-legacy deltas are +0.1621, -1.1750, and +0.6888 percentage points. Means are 60.7374% legacy (SD 0.7327 pp) and 60.6294% eval (SD 0.2605 pp), for a paired mean delta of -0.1080 pp (SD about 0.961 pp). Eval is faster by about 8.21 seconds per run on average (485.69 versus 493.89 seconds) and uses about 500 MiB less peak allocated GPU memory (about 25,250 versus 25,750 MiB).

**Interpretation:** Background does not replicate Gaussian's consistent eval advantage (+1.2966 pp mean across its three seed-controlled pairs). The current evidence falsifies a claim that disabling LION dropout uniformly improves 3DD-TTA over corruptions. It does not isolate a causal dropout effect because the runs are seed-controlled rather than common-random-number paired; changing the mode changes stochastic-draw consumption. The observed mode interaction is nevertheless large enough that a Gaussian-only mode selection would be unjustified.

**Decision:** Do not lock either LION mode as the global baseline yet. Keep batch 32 unchanged. The next protocol decision must evaluate mode behavior across more corruptions before any all-corruption baseline is declared; do not interpret the Background mean as a paper-level reproduction metric.

**Falsifier / next evidence:** A matched common-draw A/B or a broader multi-corruption paired evaluation that shows a stable same-direction difference would revise this conclusion.


## 2026-09-13 - 15-corruption LION-mode screen at seed 0

**Evidence:** [Run] Complete seed-0 legacy/eval ZIP pairs under `result/modelnet40_c/3dd_original/`, consisting of the existing Gaussian/Background pairs and 26 newly supplied `*-screen-seed0.zip` artifacts for Cutout, Density, Density Increase, Distortion, RBF Distortion, Inverse-RBF Distortion, Impulse, LiDAR, Occlusion, Rotation, Shear, Uniform, and Upsampling.

**Git revisions:** `9ce5553de9277f9b9d7e26fc729e70b912a7c2d7` for every newly added screen artifact, all Background artifacts, and Gaussian eval. Gaussian legacy seed 0 is `2611da8a7507a449f5c34c5788f92e4506a63ad3`; therefore that one pair spans the PVCNN eval-autograd repair commit.

**Protocol:** ModelNet40-C severity 5, all 15 corruptions, 2,468 examples per corruption, seed 0, batch 32, gamma=eta=.01, lambda=.95, 100 DDIM steps; Background uses 35 reverse steps and other corruptions use 5. Each included ZIP has exactly seven expected files under one root; each selected CSV row is complete, has 2,468 examples, and its stdout has no Traceback, RuntimeError, or ValueError. This is a seed-0 exploratory mode screen, not a locked Level-3 benchmark and not a common-random-number pair.

**Result:** Macro accuracy is 63.0578% legacy (23,344/37,020 correct) and 63.8817% eval (23,649/37,020), a +0.8239 percentage-point eval-minus-legacy difference (+305 correct). Eval is higher in 13/15 corruptions; it is lower only on Rotation (-.5267 pp) and Shear (-.3241 pp). Largest gains are RBF Distortion (+1.9854 pp), Cutout (+1.6613), Density Increase (+1.5802), LiDAR (+1.5802), and Upsampling (+1.2561). Total recorded adaptation runtime is 1,818.34 s eval versus 1,846.22 s legacy; mean peak allocated memory is 25,249.40 MiB eval versus 25,749.44 MiB legacy.

**Interpretation:** The full seed-0 screen strengthens the evidence that LION eval mode can improve the aggregate result under this implementation, but it does not establish a reproducible global advantage. Background seed variation already changes the comparison direction, the new 13 corruption pairs have only seed 0, draws are not common-random-number paired, and the Gaussian seed-0 legacy/eval pair crosses a code revision. The 63.8817% eval screen remains 1.8183 pp below the paper's 65.7% and 2.2183 pp below the README's 66.1%; it must not be used as a claim of paper-level parity.

**Decision:** Keep batch 32. Treat eval mode as the leading candidate for the next confirmed baseline, but do not lock it until matched-commit repeated-seed evidence is obtained. Do not resume GSD/PxP tuning from this screen alone.

**Falsifier / next evidence:** Re-run a predeclared full all-15-corruption evaluation for seeds 1 and 2 under a clean matched commit (or introduce common-draw pairing) and report the three-seed macro mean and variance.

## 2026-09-13 - Matched all-15 LION eval-mode screen, seeds 1 and 2

**Evidence:** [Run] `result/modelnet40_c/3dd_original/20260913-173819_3dd-original-all15-eval-raw-seed1.zip`, `20260913-183818_3dd-original-all15-eval-raw-seed2.zip`, `20260913-200206_3dd-original-all15-legacy-raw-seed1.zip`, and `20260913-203231_3dd-original-all15-legacy-raw-seed2.zip`. All are safe seven-file ZIPs with 15 complete 2,468-example rows and no error signature in `stdout.log`.

**Git commit:** `b999a1eb809690a625c1075b205cb042b384443f` for all four bundles.

**Protocol:** ModelNet40-C severity 5, all 15 corruptions, 37,020 examples/run, batch 32, gamma=eta=.01, lambda=.95, raw LION prior (`lion_ema_mode=false`) and seeds 1/2. The sole planned condition difference is `lion_eval_mode`: legacy has false and records LION prior/VAE dropout `training=true`; eval has true and records `training=false`. Recorded LION and Point-MAE checkpoint identities agree across all four bundles.

**Result:** Legacy macro accuracies are 63.1361% (seed 1) and 63.0578% (seed 2), mean 63.0970%. Eval/raw is 63.8088% and 63.9006%, mean 63.8547%. Eval minus legacy is +.6726 and +.8428 pp, respectively: **+.7577 +/- .1203 pp** sample SD, or +561 correct predictions across the two complete runs. Eval is higher in 13/15 two-seed per-corruption means; the largest mean gains are Density (+1.742 pp), Shear (+1.682), Impulse (+1.479), Cutout (+1.074), and LiDAR (+1.033). Uniform (-.122) and Background (-.101) are lower.

**Interpretation:** This is the first full, same-commit repeated-seed evidence that the LION eval-mode path is operationally preferable in this fork. It remains a seed-controlled, non-common-draw comparison, so it cannot isolate the causal effect of dropout alone; it also does not resolve the source-only gap or establish parity with the 65.7% paper mean.

**Decision:** Select `--lion-eval-mode` with raw weights as the provisional baseline for subsequent reproduction diagnostics. Keep legacy/raw as the comparator, retain EMA as an ablation, and keep GSD/PxP parked. Full table and protocol caveats: `knowledge/dropout_eval_mode_20260913.md`.

**Falsifier / next evidence:** A common-random-number legacy/eval control that reverses the result would overturn the operational choice. Independently, a labelled source-only severity 1--5 probe is the next P0 test for the reproduction gap.

## 2026-09-15 - Main/LION re-audit: FPS and integration candidates

**Evidence:** [Code], [Paper], [Inference]; [Run] reanalysis only of existing
source/eval bundles. Active HEAD `262f3a668b3f5a7bc44c6282c4a8a2723ac6f00a`;
3DD-TTA main `107305fd7baf40b359f31c07d235599198be7324`; LION
`7711b3d185752eeb632d095494876e4de15f3195`. Remote main refs agree with local.
Full source locations, exact archive paths, protocol and falsifiers are in
`knowledge/code_audit_20260915.md`. No new GPU evaluation or algorithm change.

**New observations:** [Code/Run] source-only always requests FPS(1024), although
Density/Cutout/LiDAR inputs contain only 649/724/768 points in
`result/modelnet40_c/source_only/20260912-111822_source-only_seed0/`. Gather-based
sampling necessarily repeats indices. The bundled FPS kernel also excludes
later candidates of squared radius <=.001, even when input/output counts match.
The binary's actual behavior requires Colab inspection. [Code] Point-MAE creates
unused NumPy random masks in all-token classification, which can alter subsequent
TTA interpolation; added classifier diagnostics need RNG isolation. Inherited
PVCNN interpolation/voxelization supplies only partial coordinate gradients.

**Reconfirmed:** [Paper/Code] final decoding uses old global style despite its
updates; Eq. 11 point-count denominators are absent from the SCD sum; paper
lambda=.96 differs from code .95. Decoder residual weight .01 makes the style
effect a measured question, not a promised gain. A shared-trajectory paired
decode is the smallest targeted TTA experiment. A preprocessing-only identity
control is missing from attribution of TTA-minus-source gains.

**Reference correction:** visually checked Table 2 confirms paper source=57.6%;
corrected the stale corruption headings in `papers/3dd_tta.md`. The earlier
2026-09-13 audit claimed that correction but the old headings had remained.

**Decision:** finish severity 1--5 first; if unresolved, prioritize installed
FPS/index and preprocessing controls before source-data gate closure. Queue
updated-style, SCD-scale and lambda as separate exploratory TTA tests after
reviewing that gate. Keep eval/raw, batch32, severity5 and parked-method decisions.
No candidate has a newly established accuracy benefit. Preserve all raw evidence;
commit only the relevant knowledge changes. The pre-existing runner note-only
working change remains uncommitted and was not modified by this audit.

**Falsifiers:** an installed FPS binary without the suspected behavior weakens
that runtime explanation; matched source controls with unchanged predictions
rule down sampling/preprocessing effects. Null/negative shared-trajectory style
results rule down the decoder candidate. Record full seven-file Colab ZIPs for
each condition/seed; do not infer causality from cross-paper gain subtraction.

## 2026-09-16 - Source-only severity 1--5 probe: severity explains a large descriptive component

**Evidence:** [Run] Five complete seven-file ZIPs under
`result/modelnet40_c/source_only/`:

- `20260915-184540_source-only-sev1-all15_seed0.zip` (SHA-256 `a99c8998212d006a94418e8168ab21d299989f022a5fc87ccf6f9d70b76e8c7b`)
- `20260915-184848_source-only-sev2-all15_seed0.zip` (SHA-256 `a5272e15c439772357ec1ef9d51b9dd67635158f08d725d6fa4091db400c23f6`)
- `20260915-185118_source-only-sev3-all15_seed0.zip` (SHA-256 `a716844b0974efeee723ae36d447cc5dcaea198cbec8b86dfe735b2d2f5b60f1`)
- `20260915-185346_source-only-sev4-all15_seed0.zip` (SHA-256 `49cef14e82ae709e9ed67c96ef4d6104d263dce7599fda71661c434b4fc6c458`)
- `20260915-185615_source-only-sev5-all15_seed0.zip` (SHA-256 `01fdcfdab370f06a4d9b950603174fb6b978cd0c3acc1b2fd2a812eb7a0ceea6`)

All five use commit `262f3a668b3f5a7bc44c6282c4a8a2723ac6f00a`, seed 0,
batch 32, frozen Point-MAE, direct corruption-file loading, FPS(1024), all
15 corruptions and 2,468 examples per corruption. Classifier checkpoint hash
is `507e0bbfc91b9293ef021b9078e86c0f333c04f408fa21e9c3320a83f53aec75`; the
label hash is identical across levels. Each archive has a safe single root,
all required files, 15 complete rows, 37,020 total examples, matching
config/CSV severity and no traceback/error signature. The generated `notes.md`
files retain the pre-patch generic smoke wording; this is documented metadata
debt and raw artifacts are not rewritten.

**Hypothesis:** released corruption severity could explain part of the source
Point-MAE discrepancy before LION/TTA.

### Result

| Severity | Macro = micro accuracy | Correct / 37,020 | Difference from paper source 57.6% |
|---:|---:|---:|---:|
| 1 | 75.8806% | 28,091 | +18.2806 pp |
| 2 | 73.2739% | 27,126 | +15.6739 pp |
| 3 | 68.5062% | 25,361 | +10.9062 pp |
| 4 | 62.0205% | 22,960 | +4.4205 pp |
| 5 | 53.6899% | 19,876 | -3.9101 pp |

Severity 1 to 5 changes the macro by **-22.1907 pp**. Thirteen of 15
corruption curves are non-increasing. Occlusion rises from 41.7747% (s1) to
43.7196% (s3); LiDAR rises from 20.2188% to 23.7439% before declining. The
severity-5 row exactly reproduces the earlier source-only 53.6899% result.
The largest s5 deficits against rounded paper source cells are Density
(65.2350% vs 75.1%), LiDAR (19.9352% vs 29.1%), Cutout (62.2771% vs 70.4%)
and Gaussian (51.2966% vs 57.0%).

### Interpretation and decision

**[Inference]** Severity is a strong descriptive determinant of source-only
accuracy and can account for more than the observed s5 gap if a different
severity were used. No tested severity is a provenance match for the paper:
s4 is 4.4205 points above 57.6%, while s5 is 3.9101 points below it. The paper
reports 57.6% in Table 2 but does not state severity; released 3DD-TTA code
uses `_5` files. Checkpoint/data identity and corruption-generation version
remain open. This is not TTA evidence and does not redefine the severity-5
benchmark.

Accept the probe as complete descriptive evidence. Keep severity 5 as the
operational protocol and retain all five levels as a diagnostic curve. Next P0
is provenance plus installed FPS/index inspection, followed by a preprocessing
identity control. Do not start GSD/PxP or select a lower severity post hoc.

**Falsifier / next evidence:** a verified paper-specific severity declaration
or byte-identical data/checkpoint bundle would revise provenance. A different
validated asset set would test asset-specificity. FPS diagnostics showing no
suspected repeats/origin filter in the actual Colab binary would weaken that
candidate explanation.

## 2026-09-19 - FPS diagnostic blocked by dependency drift

**Evidence:** `[Run]` The first Colab diagnostic artifact
`result/modelnet40_c/source_only/20260919-104821_source-only-fpsdiag-s5-seed0.zip`
failed before evaluation. Its traceback reaches `main_3dd_tta.py` ->
`models/lion.py` -> `diffusers.utils.peft_utils` ->
`diffusers.utils.torch_utils`, where the installed Diffusers code evaluates
`torch.xpu.empty_cache` and the installed PyTorch has no `torch.xpu` attribute.
The parent runner still sealed a failed ZIP; it is incomplete evidence, not an
accuracy result.

**[Code]** The source-only runner imports `main_3dd_tta` at worker startup,
which imports LION/Diffusers even though source-only does not use LION. The
repository's `env.yaml` pins `torch==2.0.1+cu121` but leaves `diffusers`
unpinned; `requirements.txt` contains the historical compatible pins
`diffusers==0.11.1` and `huggingface-hub==0.11.1`. This explains why older
environments could run while a newly resolved environment fails at import.
`ninja: no work to do` and `_pvcnn_backend` loading are preceding normal output,
not the failure source.

**Decision:** Do not add a fake `torch.xpu` attribute. First verify the Colab
package versions, then restore the historical Diffusers/Hub pins without
changing the dataset or FPS code. Separately consider lazy LION/Diffusers
imports so source-only diagnostics do not require unused TTA dependencies.

**[Code] Superseding update, 2026-09-19:** The diagnostic runner commit
`47d3e3b` was reverted by `cc52437` at the user's request before any valid FPS
diagnostic result. `run_baseline.py` is back to its pre-diagnostic behavior;
the failed import remains an environment/provenance finding, not evidence
against FPS and not an accuracy result.

**[Code/User report] Update, 2026-09-19:** After the user reported that the
environment-rebuilt source-only smoke completed successfully, the same
read-only `--fps-diagnostics` implementation was re-enabled. It remains an
opt-in source-only path; no alternate resampling policy or dataset mutation is
included. The complete smoke ZIP is still required before treating the
environment gate as `[Run]` evidence.

## 2026-09-19 - Legacy FPS diagnostic completed on four severity-5 corruptions

**[Run]** The complete archive
`result/modelnet40_c/source_only/20260919-122509_source-only-fpsdiag-s5-seed0.zip`
was validated without modifying it. SHA-256 is
`1397e8640b2b0e7688d5a55caaad1872a5a8f4c4d459515b5185d03c505f5539`.
It contains exactly the seven required files, four complete corruption rows
(2,468 examples each; 9,872 total), and no traceback/error signature. The run
records commit `36a2d602a121acf46a8462a58992ab648d446bb9`, Diffusers `0.11.1`,
PointNet2 extension `3.0.0`, and classifier hash
`507e0bbfc91b9293ef021b9078e86c0f333c04f408fa21e9c3320a83f53aec75`.

| Corruption | input N | mean unique indices | mean duplicate slots | input-origin total | selected-origin total | source accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Density | 649 | 648.7338 | 375.2662 | 657 | 0 | 65.2350% |
| Cutout | 724 | 723.7034 | 300.2966 | 733 | 1 | 62.2771% |
| LiDAR | 768 | 396.1528 | 627.8472 | 405 | 0 | 19.9352% |
| Gaussian | 1024 | 1023.6297 | 0.3703 | 914 | 0 | 51.2966% |

**[Code/Run]** The four accuracies exactly match the corresponding prior
source-only values, so the diagnostics did not change the classifier input or
predictions. Density, Cutout, and Gaussian duplicate totals are approximately
the unavoidable `1024-N` padding plus skipped near-origin points. LiDAR is
qualitatively different: it averages only about 396 unique indices and about
628 repeats per example; the 405 input-origin points cannot explain that scale.

**[Inference/Open]** LiDAR may contain repeated/degenerate coordinates,
non-finite values, or extension tie behavior, but these aggregate counters do
not distinguish them. The next diagnostic should record finite/NaN/Inf counts
and coordinate-unique counts, prioritizing LiDAR. No alternate resampling
policy has been implemented or benchmarked.

## 2026-09-19 - FPS diagnostic v2 prepared for LiDAR localization

**[Code]** `run_baseline.py` now records additional read-only counters behind
the existing opt-in `--fps-diagnostics` flag. For each selected corruption it
aggregates finite and non-finite input-point counts, scalar NaN and Inf counts,
finite-point coordinate-unique counts, and finite/non-finite selected-point
counts. The schema is explicitly marked
`legacy_fps_v2_finite_coordinate_unique` in `config.json`.

**[Code/Inference]** The legacy FPS indices, gather operation, classifier input,
and predictions are unchanged. Coordinate uniqueness is computed over exact
finite `[x,y,z]` rows only; non-finite rows are counted separately rather than
silently included in the uniqueness statistic. This is a localization
diagnostic, not a resampling-policy change.

**[Open]** No Colab v2 archive exists yet. The next run must use the same
severity-5, seed-0, batch-32, four-corruption scope so its counters remain
directly comparable to the validated v1 archive.

## 2026-09-19 - Uploaded v2-named ZIP used stale diagnostic code

**[Run]** Archive
`result/modelnet40_c/source_only/20260919-133003_source-only-fpsdiag-v2-s5-seed0.zip`
is structurally complete and error-free: seven required files, four complete
corruptions, 9,872 examples, and no traceback. SHA-256 is
`dfa4efd18637850b4cb0b5d62463fa797e3a7cd671cd799b28c524ea574d26a6`.
Its source-only accuracies reproduce the validated v1 values exactly: Density
65.2350%, Cutout 62.2771%, LiDAR 19.9352%, Gaussian 51.2966%.

**[Run/Provenance]** This is not v2 diagnostic evidence. `config.json` records
`git_commit=36a2d602a121acf46a8462a58992ab648d446bb9`, while v2 was added in
later commit `ceb9576`; `fps_diagnostics_schema` is absent and the new finite,
NaN/Inf, and finite-coordinate-unique fields are absent. `notes.md` also has
the v1 diagnostic wording. The run therefore confirms the old classifier path
only, not the LiDAR localization hypothesis.

**[Open]** Re-run after fetching `origin/baseline-repro-clean` at or beyond
`ceb9576`; verify `git rev-parse HEAD` and the schema field before accepting
the archive as v2 evidence. Raw ZIP remains unchanged.

## 2026-09-19 - FPS diagnostic v2 localizes LiDAR repetition

**[Run]** Archive
`result/modelnet40_c/source_only/20260919-133400_source-only-fpsdiag-v2-s5-seed0.zip`
is complete and valid (seven files, four complete rows, 9,872 examples, no
traceback). SHA-256 is
`9a9cc4cd8dcdd432344d19e43c70394bd8c05be6efae748b9a39e37d56802330`.
The run records commit `0003743b6362be322352ba42a70cbd8260c98f6d` and schema
`legacy_fps_v2_finite_coordinate_unique`. Accuracy is unchanged from v1:
Density 65.2350%, Cutout 62.2771%, LiDAR 19.9352%, Gaussian 51.2966%.

| Corruption | input N | mean finite points | mean finite-coordinate unique | mean FPS-index unique | mean input coordinate duplicates | mean FPS duplicate slots | input NaN/Inf |
|---|---:|---:|---:|---:|---:|---:|---:|
| Density | 649 | 649 | 649.0000 | 648.7338 | 0.0000 | 375.2662 | 0 / 0 |
| Cutout | 724 | 724 | 724.0000 | 723.7034 | 0.0000 | 300.2966 | 0 / 0 |
| LiDAR | 768 | 768 | 396.2273 | 396.1528 | 371.7727 | 627.8472 | 0 / 0 |
| Gaussian | 1024 | 1024 | 1024.0000 | 1023.6297 | 0.0000 | 0.3703 | 0 / 0 |

**[Run/Inference]** LiDAR has no non-finite input points, but about 372 exact
coordinate duplicates per example. FPS-index uniqueness nearly equals
finite-coordinate uniqueness, so the large duplicate-slot count is explained
by the input itself plus padding to 1024, not by NaN/Inf handling. The small
184-index aggregate difference is consistent with FPS selecting among repeated
coordinate rows. Density, Cutout, and Gaussian have no exact coordinate
duplicates; their earlier padding/origin-filter interpretation remains intact.

**[Code]** The repository generator's `simulate_lidar` uses
`np.random.choice(new_pc.shape[0], 768)` at
`datasets_mate/create_corrupted_dataset.py:655`; without an explicit
`replace=False`, NumPy samples with replacement. This is a direct code-level
mechanism consistent with the observed LiDAR duplicates, although the current
artifact does not by itself prove which historical generator invocation
created the archived `.npy` files.

**[Decision/Open]** Do not change inference resampling or claim an FPS bug yet.
First reconcile the corruption-file provenance/generator version. The v2 gate
is now complete; alternate policies remain parked.

## 2026-09-19 - Upstream generator confirms LiDAR replacement sampling

**[Code]** The canonical ModelNet40-C repository's `data/generate_c.py` uses
the same LiDAR construction at lines 240--242:
`index = np.random.choice(new_pc.shape[0], 768)` followed by `new_pc[index]`.
No `replace=False` is supplied. The fork's
`datasets_mate/create_corrupted_dataset.py:655-657` mirrors this behavior.
The upstream README documents both direct pre-corrupted download and generation
with `python data/process.py` / `python data/generate_c.py`.

**[Paper/Code/Run]** Together with the v2 counters, this strongly supports
that repeated LiDAR coordinates are an intended property of the ModelNet40-C
generator, not evidence that our inference FPS implementation is wrong. The
current archive still does not prove byte identity with the Zenodo package, so
asset identity remains an open provenance question, but `replace=False` is not
a justified benchmark correction.

**[Decision]** Do not regenerate `data_lidar_5.npy`, alter inference resampling,
or claim a LiDAR preprocessing contribution. Keep the validated archive as the
benchmark input and return to the broader source-only gap / asset-checkpoint
identity investigation.
this uncommitted batch is db1482ae3becb2e5f9f44a6811c775c5570b0501.
**Implementation commit:** `1e66374b7d9fbe3f193c51cdeb9895d1c7ecd5de`,
pushed to `origin/baseline-repro-clean`; no raw artifacts were included.
Identity is higher than source-only on 9/15 corruptions, equal on Upsampling, and lower on 5/15. Largest gains are Density Increase +8.1848 pp, Cutout +6.0373 pp, Density +3.6467 pp and Occlusion +2.8363 pp. Largest declines are LiDAR -4.6596 pp and Background -4.2950 pp.

Interpretation: [Run/Inference] The preprocessing chain has a real but modest positive aggregate effect under this seed and explains only a minority of the observed source-to-TTA difference. It is not sufficient to account for the TTA result, and the corruption-dependent signs prevent a claim of uniform preprocessing improvement. The run config has git_dirty=true because Colab generated or modified compiled extensions, caches and local data artifacts; the recorded source commit and runtime source manifest identify the intended code, and no method-source modification is visible in the recorded status.

Decision: This is a positive identity control under the predeclared decision rule, so plan the next pure VAE encode/decode control. Do not add a new TTA method or tune GSD/PxP. Keep the result exploratory because it is one stochastic seed and the source comparator is archived at an older commit, even though source-only behavior was structurally preserved.

Falsifier / next evidence: A pure VAE encode/decode result near source-only would localize the modest gain to preprocessing/interpolation/rotation/output normalization; a large pure-VAE gain would show that generative reconstruction, not guidance, explains more of the TTA difference. A repeat identity seed or common-draw control would test the stability of the +1.3344 pp estimate.
## 2026-09-22 - lambda=.96 eval provenance metadata repair

**[Code]** `scd_lambda96_control` already forces `lion_eval_mode=True` and
rejects EMA, but its immutable config metadata omitted the method from the
`raw LION eval; EMA disabled` policy set. The metadata and regression test now
agree with the runtime contract; no inference path or experimental factor was
changed.

**[Code]** Local CPU verification passed: 33 unit tests and `py_compile` for
`run_baseline.py`. The all-15 GPU run remains a Colab-only operation.
## 2026-09-26 - spectral-only latent guidance pilot

[User report] The user supplied three spectral-only pilot ZIPs under
`result/modelnet40_c/gsd_latent_spectral_v1/`:
`20260923-183420_gsd-v1-pilot-on-seed0-spectral-only.zip`,
`20260923-184326_gsd-v1-pilot-on-seed1-spectral-only.zip`, and
`20260923-185232_gsd-v1-pilot-on-seed2-spectral-only.zip`.

[Run] All three archives pass CRC validation and contain the required seven
files. They are complete Gaussian/Impulse pilot runs at commit
`761f47f`, with raw LION eval, EMA disabled, batch 32, severity 5, lambda
`.95`, `gsd_weight=1`, `gsd_scd_weight=0`, and 100 requested modes. The
archives record `git_dirty=true`; this is retained as provenance metadata and
does not alter the raw files.

[Run] Macro accuracy for Gaussian/Impulse is 72.3865%, 72.6297%, and
72.4271% for seeds 0/1/2. Against the matched `3dd_original` pilot ZIPs,
paired deltas are +0.1418, +0.4660, and +0.0810 percentage points; mean
delta is +0.2296 pp. This is a small exploratory pilot result, not evidence
for all-15 promotion or causality.

[Inference] Removing SCD did not collapse the pilot under this configuration,
but the comparison is against separate seed-controlled runs and only two
corruptions. The result supports retaining the ablation as a diagnostic
comparison; it does not establish that spectral guidance is better than SCD.

[Open] No matched spectral-only off trajectory is currently defined: the
zero-spectral path delegates the exact original SCD baseline. Do not interpret
an off arm with `gsd_scd_weight=0` as a no-SCD control. A larger corruption
scope or common-draw comparison would be required for a stronger claim.

## 2026-09-27 - smooth-profile smoke run-name failure

[User report] The hard-profile Gaussian smoke completed one batch at
81.25% (26/32), status `partial`, with reported peak GPU memory 21,010.9 MB.
This is a one-batch smoke result and is not accuracy evidence. The following
smooth-profile arm stopped before model execution while creating its artifact:
`RunBundle.create` rejected the generated run name
`gsd-smooth-v2-smoke-smooth-seed0-beta2.0` because periods are outside its
allowed run-name alphabet.

[Code] Root cause is the launcher formatting the beta value directly into the
artifact run name. `eval_gsd_smooth.py` now replaces decimal points with `p`
for the run-name label only (so beta 2.0 becomes `beta2p0`); the numerical
`--gsd-beta` argument is unchanged. A regression test passes the generated
name through the real `RunBundle.create` validator.

[Code] The focused GSD smooth launcher tests pass (6 tests), and the full CPU
suite passes (113 tests). These checks do not validate the Colab GPU path.

[Open] Re-fetch the branch containing this fix in Colab and rerun only the
smooth Gaussian smoke arm. Preserve the already completed hard smoke ZIP.
Then inspect the complete hard and smooth smoke bundles before starting any
pilot or interpreting accuracy. No calibration or profile conclusion follows
from the reported 32-example partial result.

## 2026-09-27 - smooth-profile Gaussian smoke validated

[Run] The user supplied
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/20260927-192156_gsd-smooth-v2-smoke-smooth-seed0-beta2p0.zip`.
ZIP CRC passes; all seven required files are present; config and both CSVs
agree on run ID; logs show no traceback and one completed batch. The run records
commit `d75a32d3c31b95d899a49a3e352bb74e2e243b37`, beta 2, smooth profile,
spectral/SCD weights 1/1, seed 0, Gaussian severity 5, and 32 examples.

[Run] Accuracy is 26/32 (81.25%), runtime 5.3296 seconds, and peak allocated
GPU memory 21,010.9 MB. This is a partial smoke prefix, not an accuracy
comparison. The separately reported hard smoke also had 26/32, but its ZIP is
not present in the canonical result folder, and equal prefix counts cannot
establish method equivalence.

[Run/Inference] Batch-mean effective smooth spectral mass is 641.79 with no
numerically zero weights, confirming the smooth filter ran without an observed
hard cutoff/underflow. The ratios of aggregate gradient-norm means are 0.00873%
for local spectral/SCD and 0.01380% for style spectral/SCD. This supports a
very weak relative spectral contribution at weight 1 in this smoke; it does
not establish a performance cause or calibration value.

[Provenance] `git_dirty=true`, but all manifested runtime/method Python files
match this checkout after normalizing Windows CRLF to LF. The recorded dirty
status is from generated build/cache artifacts plus a generated build-tree
Python file; no method-source divergence is detected in the manifest.

[Decision/Open] The earlier smoke-failure item is superseded: the fixed smooth
smoke now completes and its bundle is archived. Keep pilot accuracy runs
parked until beta candidates, calibration data, and a scale-matching rule are
predeclared; also archive the hard smoke ZIP if a direct artifact comparison
is needed. See the derived validation note beside the raw ZIP.

## 2026-09-27 - beta and weight calibration proposal

**Superseded by the later calibration review below.** The q95 prerequisite,
v1-scale target as a default and blanket target-input restriction were not
implemented and are no longer the recommended protocol.

[Inference/Proposal] Derive beta candidates from an active-spectrum attenuation
target rather than accuracy search: measure per-shape q95 for
`q=lambda/mean_active_degree`, take its calibration-set median, and set
`beta=-ln(tau)/q_ref` for predeclared attenuation targets such as 0.5, 0.1,
and 0.01. The existing smoke only logs scaled-eigenvalue min/max and is not a
valid calibration source because it is an inspected benchmark prefix.

[Inference/Proposal] For the scalar spectral weights, use an independent
unlabeled calibration pool and common diffusion draws. Match hard-v2 and each
smooth candidate's aggregate update-space spectral/SCD gradient ratio to the
v1 weight-1 ratio; retain local/style ratios separately. Freeze all values
before any accuracy-based validation. A distinct held-out accuracy-validation
set is required if pilot accuracy will be used to select a candidate.

[Open] A disjoint ModelNet40 training-partition calibration pool is the
practical same-domain option but uses source-domain examples offline and must
be disclosed; otherwise an external unlabeled pool is needed. No beta grid,
calibration data, q95 capture or calibration runner has been approved or
implemented yet. No run/accuracy result supports this proposal.

## 2026-09-27 - calibration efficiency and SCD-scale reassessment

[Code/Derivation] Review at `d75a32d`: mean active normalized eigenvalue is
exactly 1 in exact arithmetic, so beta candidates do not require a fitted
spectral quantile. The Gaussian smoke's batch-wide local SCD norm113.0058
corresponds to coordinate update RMS .002207 for B32, local dimension8192,
gamma=.01. State/DDIM scales are missing; SCD overshooting is unestablished.

[Inference] Recommend a small predeclared beta grid (.5,2,8), common-state
unit-gradient probes, and fixed local spectral/SCD contribution targets
(.01%, .1%, 1%) for exploratory screening. A v1 gradient match is an ablation
control, not an optimum. Monitor style independently and verify full guided
trajectories because fixed-state linear alpha scaling does not transfer
exactly across changed trajectories. Reusing eigendecompositions and probing
only selected timesteps saves work; candidate VJPs still have a real cost.

[Paper/Correction] Unlabeled target-input adaptation is compatible with
source-free TTA (Tent, https://arxiv.org/abs/2006.10726). The prior blanket
restriction was too strong. Predetermined target-input statistics require an
explicit adaptation/dependency protocol; final-test accuracy-based selection
remains distinct. TTAB discusses model-selection/batch-dependency pitfalls:
https://proceedings.mlr.press/v202/zhao23d.html .

[Decision/Open] Preserve the SCD=1 baseline, add relative-step diagnostics
before judging its scale, and use a staged development screen rather than
immediately changing the SCD objective or adding online norm balancing.
The detailed proposal is `gsd_calibration_review_20260927.md`. This is a
documentation/design revision, not a new implementation or model experiment.

## 2026-09-27 - approved calibration runner and staged test preparation

[User report] User approved updating knowledge and performing the revised
tests. Implementation extends `gsd-smooth-spectrum` from `d75a32d`; exact
implementation commit is the commit containing this entry.

[Code] Added SCD-only common-state probes for hard and beta .5/2/8, with one
graph eigendecomposition per example and no candidate gradient application.
Local/style metrics distinguish SCD, spectral and total update sizes; local
DDIM displacement and per-probe gradient ratios/cosines retain raw norms and
explicit null denominators. Ratios are per-example slices, not ratios of
batch-mean norms. The report includes median/p90 and per-step summaries.

[Code] A local RNG selects nested shuffled diagnostic/development index pools
(default 64/128 per Gaussian/Impulse corruption, split seed 20260927). Fixed
alpha uses pooled median unit local spectral/SCD ratio and rho 1e-4/1e-3/1e-2.
Zero spectral ratios remain in the median; missing denominators or near-zero
median block recommendations. There is no label/accuracy input to this fit.
The launcher adds baseline+beta2/three weights, then .5/8/hard only after an
explicit selected rho. No automatic winner or benchmark promotion.

[Code] Development requires a completed calibration reference, records its
hash/run ID, enforces matched coefficient/host/graph settings and checks
source/data/asset hashes before loading models. Raw individual diagnostics
and original indices reside in config.json; seven-file ZIP schema remains.
Successful subset execution has coverage partial. The exporter supports the
new smooth-v2 archives through `--stage all --name-contains gsd-cal-`.

[Verification] 125 CPU tests pass; diff whitespace check passes. Algebra,
five-step output/RNG parity under CPU adapters, worker/count/artifact plumbing,
calibration failure guards, staged commands and export have persistent tests.
Independent review caught a missing-reference CLI escape and it was fixed.
See `gsd_calibration_execution_20260927.md` and `colab_gsd_calibration.md`.

[Open/Falsifier] No numerical LION/CUDA run took place locally. Ingest the
first diagnostic ZIP before choosing any weight. OOM, nonfinite gradients,
missing probe rows, unexpected scale tails or CUDA trajectory discrepancies
would block progression. Identity correspondence across corruption files
remains unverified; a shuffled index pool does not establish held-out objects.
The small screen cannot establish a roughly 1 pp gain. Preserve SCD weight1
until measured evidence justifies a separate strength ablation.

## 2026-09-27 - compact analyzer and supplied calibration report

[User report/Code] The user placed the phase-report JSON at
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/report.json` (124,414
bytes). `scripts/analyze_gsd_calibration.py` reads that file in Python and
writes only a compact derived summary to
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/calibration_summary.json`;
the raw report is left unchanged. The analyzer also accepts a raw calibration
run and can rank the five completed same-rho development runs later.

[User report, derived by script] Diagnostic run ID is
`20260927-201522_gsd-cal-diagnose-reference-seed0-n64`, 64 examples per
corruption. Pooled local unit spectral/SCD median ratios are 0.00012286 for
beta .5, 0.00008842 for beta 2 and 0.00006719 for beta 8. At rho=.0001 these
imply alpha=.8139, 1.1310 and 1.4882; at rho=.001 alpha=8.1391, 11.3102 and
14.8822. Gaussian/Impulse local R are respectively .00011959/.00012703,
.00008763/.00008919 and .00006740/.00006687. The respective local gradient
cosine medians against SCD are positive and fall as beta rises: roughly
.229/.202, .186/.170, .151/.132. Hard-M has R=.00005333.

[Inference/Open] These scales alone do not identify an accuracy-optimal beta.
Beta 8 has the closest Gaussian/Impulse scale match, beta .5 has the strongest
median gradient alignment, and beta 2 is the predeclared middle candidate;
none of those properties proves better cleaning. Run the registered accuracy
screen at the explicit rho, then use the analyzer on its five matching run
directories to report the observed two-corruption development winner.

[User report, derived by script] Median local SCD update/state ratios are
about .14%--.18% across steps/corruptions, while SCD update/DDIM displacement
ratios are about .20--.27 through steps 0--3 and rise to 2.31--2.46 at step 4.
This last-step denominator is small and makes that ratio large; it deserves
review with the recorded displacement distribution, but is not by itself
evidence to change SCD weight. No accuracy labels were used in calibration.
The report JSON is a summary rather than a validated seven-file source ZIP;
retain and provide the original calibration run bundle for provenance.

## 2026-09-27 - beta2 contribution screen received

[Run] Four screen-weight ZIPs were added under
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/`: SCD-only baseline and
beta2 at rho .0001/.001/.01, seed 0, 128 examples per corruption. All four
archives pass CRC checks and contain the complete seven-file bundle. Their
run IDs are `20260927-203752_gsd-cal-screen-weight-baseline-seed0-n128`,
`20260927-203822_gsd-cal-screen-weight-smooth-beta2p0-rho0p0001-seed0-n128`,
`20260927-203909_gsd-cal-screen-weight-smooth-beta2p0-rho0p001-seed0-n128`,
and `20260927-203957_gsd-cal-screen-weight-smooth-beta2p0-rho0p01-seed0-n128`.

[Verification] Configurations agree on calibration ID/hash, shuffled indices,
seed/count, data/checkpoint manifests and runtime source manifests. The
analyzer reads ZIP members directly (without extraction) and writes
`screen_weight_summary.json` beside the archives. Equal-corruption macro and
paired accuracy differences against SCD-only are:

| Arm | Gaussian | Impulse | Two-corruption macro | Delta vs SCD |
|---|---:|---:|---:|---:|
| SCD-only | 76.5625% (98/128) | 71.8750% (92/128) | 74.2188% | reference |
| beta2, rho .0001, alpha 1.1310 | 77.3438% (99/128) | 71.8750% (92/128) | 74.6094% | +0.3906 pp |
| beta2, rho .001, alpha 11.3102 | 78.1250% (100/128) | 72.6563% (93/128) | 75.3906% | +1.1719 pp |
| beta2, rho .01, alpha 113.1024 | 78.1250% (100/128) | 71.8750% (92/128) | 75.0000% | +0.7813 pp |

[Inference] Rho .001 is the current development-screen leader: it adds two
correct Gaussian examples and one Impulse example relative to baseline. Rho
.01 has the same Gaussian count but loses the Impulse example; raising the
target contribution did not improve this screen. This is one seed and 128
examples per corruption; per-example paired predictions are not in the CSV,
so the aggregate cannot support a paired significance test or a 1 pp claim.
The next registered step is beta .5, beta 8 and matched hard at rho .001 on
the same seed/index pool, reusing this beta2 and SCD control. Then expand
promising arms and controls to other seeds/larger subsets before any claim.

## 2026-09-28 - beta profile screen at rho .001

[Run] The three beta-screen ZIPs supplied by the user were added beside the
previous two controls under
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/`. The compact analyzer
read the calibration `report.json` and five ZIPs directly, verified their
shared calibration hash, seed, 128-example scope and required run bundle, and
wrote `beta_screen_summary.json`. The five run IDs are:

- `20260927-203752_gsd-cal-screen-weight-baseline-seed0-n128` (SCD-only)
- `20260927-203909_gsd-cal-screen-weight-smooth-beta2p0-rho0p001-seed0-n128`
- `20260927-205045_gsd-cal-screen-beta-smooth-beta0p5-rho0p001-seed0-n128`
- `20260927-205132_gsd-cal-screen-beta-smooth-beta8p0-rho0p001-seed0-n128`
- `20260927-205219_gsd-cal-screen-beta-hard-rho0p001-seed0-n128`

All use seed 0 and 128 examples per Gaussian/Impulse corruption, with
calibration SHA-256
`e9f5ce3a435aea40a41e0ced3e33e085d052eeb473cf2e5400309ed2dcaff4c4`.
At rho .001, calibrated alpha is 8.1391 for beta .5, 11.3102 for beta 2,
14.8822 for beta 8 and 18.7515 for hard-M. Equal-corruption accuracies are:

| Arm | Gaussian | Impulse | Macro | Delta vs SCD-only |
|---|---:|---:|---:|---:|
| SCD-only | 76.5625% (98/128) | 71.8750% (92/128) | 74.2188% | reference |
| Smooth beta .5 | 77.3438% (99/128) | 72.6563% (93/128) | 75.0000% | +0.7813 pp |
| Smooth beta 2 | 78.1250% (100/128) | 72.6563% (93/128) | 75.3906% | +1.1719 pp |
| Smooth beta 8 | 77.3438% (99/128) | 71.0938% (91/128) | 74.2188% | 0.0000 pp |
| Hard-M | 76.5625% (98/128) | 71.8750% (92/128) | 74.2188% | 0.0000 pp |

[Inference] Beta 2 is the observed winner on this development subset. Its
delta is +1.5625 pp Gaussian and +0.7813 pp Impulse; beta .5 is positive on
both, while beta 8's Gaussian gain is offset by an Impulse loss. Hard-M ties
SCD-only. This favors the smooth profile at beta 2 in this particular screen,
but does not establish that smoothing caused the gain or that beta 2 is
accuracy-optimal.

[Open] This is one seed, 128 examples per corruption and five compared arms.
The CSVs do not contain per-example predictions, and cross-corruption object
identity correspondence has not been verified. Do not interpret the aggregate
as paired significance, independent confirmation or a stable 1 pp gain. The
report JSON is available locally, but the complete raw diagnostic run ZIP is
still absent. Keep beta 2/rho .001 as a frozen candidate for the next
validation only. First define an object-level disjoint validation pool and
verify its indices across corruption files; then compare the frozen candidate
with SCD-only under repeated seeds. If a disjoint pool cannot be established,
describe the next repeated-seed results as development-set stability only.

## 2026-09-28 - implementation and experiment-plan audit of 6a0b4da

[Code/Run/Inference] User requested a review of recent code and adherence to
the knowledge plans. Full findings are in
`gsd_calibration_audit_20260928.md`. The core smooth loss, shared-state probes,
fixed local-ratio coefficients and host updates follow the approved design;
128 CPU tests pass. All seven screen ZIPs were independently checked against
their counts, commands/logs, source/assets, scheduler and host settings; the
recorded ranking is unchanged. No runtime code or raw archive was changed.

[Code] The ranking analyzer can accept mismatched SCD/graph CLI settings,
missing manifests and counts inconsistent with declared subset size. In-memory
mutation checks reproduce these gaps; actual supplied bundles do not contain
them. Strict validator fixes remain open. Current sources match the archived
runtime source hashes after accounting for local CRLF line endings.

[Run] On guided rho=.001 trajectories, per-corruption median weighted local
ratios across profiles are .0009683--.0010329, supporting successful local
calibration. Style medians span .0006538--.0014786, so both routes are not
simultaneously matched. Mean effective masses for beta .5/2/8 are about
1259/647/329 on Gaussian and 1261/615/286 on Impulse. Hard requested M=100
expands to mean ranks139.3/121.2 and maxima291/240 under the existing tolerance.

[Correction/Decision] Supersedes the preceding immediate beta2-freeze/held-out
next-step recommendation. Beta2 beats beta .5 by just one aggregate correct
prediction. The registered plan still calls for a small interaction check and
larger/repeated-seed development comparisons, retaining multiple promising
candidates, before freezing. A proposed single extra condition beta .5/rho
.01 completes a 2x2 development comparison with three existing corners.
Its outcome is unknown. Independent confirmation must have a separate path:
current development code enforces the same split seed and calibration-prefix
overlap. Do not bypass that guard or call a larger nested prefix held out.

[Open/Falsifier] Native CUDA original/instrumented SCD parity, original raw
diagnostic ZIP, per-example paired predictions and object correspondence
remain outstanding. Losing the apparent gain on expanded development data
or repeated seeds would rule against promoting the current candidate. This
review supports continued development, not a confirmed accuracy improvement.

## 2026-09-28 - strict screen validation and beta-rho interaction handoff

[Code/Verification] `scripts/analyze_gsd_calibration.py` now requires an
exact seven-file bundle with one root/run ID, valid asset/dataset/runtime
manifest identities and agreement with the immutable calibration provenance.
It checks the fixed ModelNet40-C smooth-v2 host/graph protocol, deterministic
development indices and prefix, scheduler/batch/randomness metadata, CSV
headers/metadata/counts/correct-count bounds, and summary aggregates. ZIP and
run-directory inputs use the same checks. Regression fixtures reject the audit
examples: SCD weight `.5`, modes `400`, missing manifests, a mismatched CLI
count, inconsistent summary totals and a scheduler change.

[Verification] The stricter reader accepted the current four weight-screen and
five beta-screen ZIPs directly, preserving their recorded rankings and compact
summaries. This verifies internal archive consistency, not CUDA/native baseline
parity or a new accuracy result. No raw ZIP, report JSON or derived committed
result was changed.

[Code/Plan] Added `--interaction-screen` to compactly summarize SCD-only plus
the four beta `.5/2` by rho `.001/.01` cells after the proposed beta `.5`,
rho `.01` run arrives. The only registered new command uses the existing raw
calibration `config.json`, seed 0, count 128, batch 32 and alpha
`81.39104941932808`; it has not been executed. `eval_gsd_calibration.py` was
not changed because its recorded hash is required by that calibration reference.

[User report/Code] The user confirmed that the original diagnostic reference
`config.json` is absent in Colab (`commit afa9b7a`, expected path missing).
Added `scripts/run_gsd_interaction_from_scratch.py`: it runs the existing
diagnostic phase first, derives beta .5/rho .01 alpha from the resulting raw
config, and checks the four archived cells against the fresh split, manifests
and coefficients before launching the one new arm. The interaction analyzer
can compare calibration generations only when every included guided run's
stored coefficient matches the fresh report exactly under the existing tight
numeric tolerance, and the split/manifests agree. A mismatch stops before the
new guidance run; no existing ZIP is edited. The script has not been run in
Colab; no new model result or performance claim exists.

[Open/Falsifier] Ingest the printed complete seven-file ZIP, run the strict
interaction summary, then retain beta .5/2 candidates only if expanded
development examples and seed 0/1/2 comparisons warrant it. Do not call the
same/nested development pool held out or fit a new final coefficient from this
single result.

## 2026-09-28 - restart interaction cells under one calibration reference

[User report/Run] Colab completed a new diagnostic calibration, but the
existing beta .5/rho .001 ZIP had a different calibrated coefficient. The
launcher correctly stopped before the new guidance run; do not combine those
old cells with the new reference. The coefficient difference was reported,
but its numeric magnitude was not included in the traceback.

[Code] `scripts/run_gsd_interaction_from_scratch.py --rebuild-prerequisites`
now creates one fresh diagnostic reference, then regenerates only SCD-only,
beta .5/rho .001, beta 2/rho .001 and beta 2/rho .01 using coefficients from
that reference. It validates the four generated bundles and launches only the
missing beta .5/rho .01 condition before producing an interaction summary.
It does not repeat beta 8 or hard guidance cells. Run names and summary output
are tied to the fresh calibration ID, preserving previous raw artifacts.

[Verification] Two launcher unit tests and all 133 CPU tests pass. No Colab
model run was performed in this environment; the regenerated ZIPs and
interaction outcome are pending.

## 2026-09-28 - review of the current restart and next-agent handoff

[Code/Inference] Reviewed `c1c7467` against the calibration review, execution
plan and 2026-09-28 audit. The new six-run block (one diagnostic plus five
development conditions) preserves the registered beta .5/2 by rho .001/.01
question and fixed host/data protocol. Repeating the necessary controls under
one new reference is a user-authorized recovery from missing original raw
reference and reported coefficient mismatch, not independent confirmation.
See `gsd_interaction_review_20260928.md` and the copyable
`gsd_interaction_handoff_20260928.md` for complete context.

[Run/User report/Open] Seven original screen ZIPs were re-read with passing
CRC, strict analyzer validation and unchanged counts. No new rebuild or interaction ZIP exists locally
at review time. The supplied 095332 failure is the Diffusers .36.0/Hub .36.2
import failure; the subsequent successful .11.1/.11.1 import check is user
evidence, not a new archived experiment. The original alpha mismatch size and
cause remain unknown; it used a very tight numeric equivalence check.

[Inference/Open] The automated restart does not pause for scientific review of
new diagnostic tails. Inspect those metrics before interpretation/promotion.
Require all six raw ZIPs, one exact calibration identity across the five
development runs, and actual environment evidence. Do not mix in historical
cells or restart completed GPU work solely after an analyzer/export failure.
Retain beta .5/2 until expanded development data and seeds0/1/2 support a
decision; frozen disjoint confirmation remains a later separate stage.

[Verification] Re-ran the full local suite: 133 CPU tests pass. Env files match
`dev`. No runtime code or raw artifact was changed by this review.

## 2026-09-28 - rebuilt interaction accepted; ranking changes

[Run/Verification] On local `gsd-smooth-spectrum@ee12d91`, ingested all six
ZIPs and the supplied interaction JSON for
`20260928-113047_gsd-cal-diagnose-reference-seed0-n64` under
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/`. All runs record runtime
`c1c74672493284c323a66a558f31b57ca03c35f3`. Safe path/CRC/seven-file checks,
completion, command/config/log/CSV agreement, counts, sample/step coverage,
source/assets/host and recorded environment comparisons pass. Each of the five
development runs binds to reference config SHA256
`550d73dc83375395c905db2e6cda3845dc3362632117d3371f8d4ad4e787e2d6`.
The strict interaction analyzer reproduces the supplied JSON exactly.
Derived audit/config copy/recomputed summary are separate in
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/analysis_20260928_113047/`.
Raw files remain unchanged. No GPU work or full runtime test suite was run here.

[Run] Seed0, Gaussian/Impulse128 each, severity5, batch32, lambda .95,
raw/eval LION, EMA off: new baseline99/92 (74.609375%); beta .5/rho .001
99/94 (75.390625%, +.781250 pp); beta .5/rho .01 100/91 (74.609375%, null);
beta2/rho .001 98/91 (73.828125%, -.781250 pp); beta2/rho .01 100/94
(75.781250%, +1.171875 pp). Rho .01 minus .001 macro effects are -.781250
and +1.953125 pp for beta .5/2; difference +2.734375 pp is descriptive only.

[Run] The new diagnostic has384 valid probe ratios per candidate with no
missing denominator; state coverage is complete. Relative alpha drift from
old `report.json` is +.01297949% for beta .5 and +.00512817% for beta2.
New rho .001 alpha values:8.140161356429882 and11.310823980075076;
rho .01 values:81.40161356429881 and113.10823980075075. Actual local guided
medians stay within3.30% of target rho. Style is not simultaneously matched;
beta2/rho .01 Gaussian style ratio p90=.024986, max=.076052.
Step4 SCD/DDIM medians2.469/2.332 coexist with local SCD/state medians
approximately .0015; they alone do not justify changing SCD weight1.

[Run/Open] All six new recorded environments agree. Historical source/data/
checkpoint identities match, but NumPy1.21.2 ->1.24.4, SciPy1.8.0 ->1.9.1
and multiple extension hashes/package versions differ. Nondeterministic CUDA
settings and calibration changes remain confounded. Neither coefficient drift
nor environment changes isolate the cause of reversed beta2/rho .001 ranking.
The exact earlier failing reference is still unavailable. Environment data-order
text is generic/stale relative to config and explicit sample indices; preserve
that metadata caveat. Full details and exact ZIP names are in
`knowledge/gsd_interaction_results_20260928.md`.

[Inference/Decision/Falsifier] Accept the reference for continued development,
not a final optimum. Register a bounded next proposal: SCD-only plus beta
.5/rho .001 and beta2/rho .01, 512 examples/corruption, seeds0/1/2, fixed
split20260927 and fixed113047 calibration (nine new runs, not executed).
Report per-seed matched-control macro deltas, their mean/sample SD, corruption
effects and costs. Nonpositive mean, mixed seed directions or material
corruption regressions weaken advancement; no automatic freeze. This narrow
comparison will not reconfirm the entire2x2 interaction. Nested objects remain
development, with separate holdout/object-identity/native-parity gates open.

## 2026-10-01 - full ModelNet40-C screen: spectral candidates do not improve

[Run/Verification] Inspected all nine `gsd-full-screen` ZIPs and
`full_test_screen_summary_20260928-113047_gsd-cal-diagnose-reference-seed0-n64.json`
under `result/modelnet40_c/gsd_latent_spectral_smooth_v2/` on
`gsd-smooth-spectrum@4be6afd86629f3d52648fb543fc2eb350a5f9f1d`. Each ZIP passes
the strict seven-file, safe-path, CRC, completion, config/CLI/log/CSV,
batch/timestep/count, and manifest checks. The nine archives contain exactly
one run for each of SCD-only, beta .5/rho .001, and beta2/rho .01 at seeds 0/1/2.
All cover the 15 severity-5 corruptions and 2,468 examples per corruption
(37,020 examples per run), bind to calibration config SHA-256
`550d73dc83375395c905db2e6cda3845dc3362632117d3371f8d4ad4e787e2d6`, and agree
on commit, data/assets/source manifests, extensions, and runtime. Recorded
runtime is PyTorch 2.1.2+cu121, CUDA 12.1, NVIDIA A100-SXM4-80GB. Local strict
recomputation agrees with the supplied summary after ignoring machine-specific
paths and allowing Python's final-bit floating-point differences (maximum
absolute difference 2.22e-16). Raw ZIPs and supplied summary were not changed.

[Run] Equal-weight macro accuracy across the 15 corruption rows, mean +/-
sample SD across seeds: SCD-only **63.879885 +/- 0.132590%**; beta .5/rho .001
**63.851972 +/- 0.035323%**; beta2/rho .01 **63.821358 +/- 0.118373%**. Matched
per-seed macro deltas versus SCD-only are respectively **+0.083739,
-0.043220, -0.124257 pp** (mean **-0.027913 pp**, sample SD 0.104839 pp) and
**-0.010805, -0.105348, -0.059427 pp** (mean **-0.058527 pp**, sample SD
0.047278 pp). Beta .5 is mixed across seeds and slightly lower on average;
beta2/rho .01 is lower in all three seeds. Across corruption means, beta .5
improves 8 rows and regresses 7; beta2 improves 6 and regresses 9. Guidance
runs take about 76.5 minutes each versus 29.6 minutes for SCD-only; peak memory
is about 21.0 GB versus 14.6 GB as recorded by the runner. Total recorded
runtime is about 9.14 GPU-hours.

[Inference/Decision] This full-test-set screen supplies no evidence to advance
either candidate over SCD-only under the locked protocol. Do not label these
test-set comparisons independent confirmation: the ModelNet40-C test outcomes
were used to compare candidate settings. The prior proposal to repeat these
conditions on 512 examples/corruption is superseded by the full-file runs.
Preserve SCD-only as the development reference; any future parameter search
needs a separately declared, genuinely independent evaluation source or split.
This does not establish equivalence or prove that spectral guidance cannot
help under another predeclared setting. Raw evidence is the nine screen ZIPs
and the summary at the path above; the conclusion would change only with
independent, protocol-matched evidence showing a reproducible gain.


## 2026-10-01 ModelNet40-C all-15 results matrix

[Run/Verification] Audited 141 local ModelNet40-C ZIPs against full severity-5
coverage: 40 contain all 15 canonical corruption rows with 2,468 examples each
and internally consistent bundle/CSV/macro data. The consolidated matrix is
`knowledge/modelnet40_c_all15_results_matrix_20261001.md`; it reports aggregate
results, per-corruption accuracies and paired deltas across source-only severity
1-5, preprocessing identity, pure VAE, 3DD-TTA controls, decoder/SCD ablations,
and the nine-run GSD smooth-v2 screen. Raw ZIPs were read only.

[Run/Verification] The local GSD v1 spectral-only `ablation14` result covers
14/15 corruptions (Background absent), so it is recorded separately and not
counted as an all-15 result. Earlier 2-corruption beta-rho interaction and
external paper/upstream reference scores are also explicitly kept outside the
all-15 comparison. The GSD full-test candidates are lower on mean macro than
matched SCD-only in the same screen; the matrix marks the full-test candidate
selection as descriptive rather than independent confirmation.

## 2026-10-01 - smoothing null and historical small-gradient diagnosis

[Code/Run/Inference/Open] At `gsd-smooth-spectrum@4be6afd86629f3d52648fb543fc2eb350a5f9f1d`,
reanalyzed the nine full-screen ZIPs and raw 113047 calibration ZIP under
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/`. Exact input identities,
derived metrics and a CPU-only archive-reader script are in
`analysis_20261001_smoothing/`; the full interpretation is
`knowledge/gsd_smoothing_diagnosis_20261001.md`. No model run or source-method
change was made; raw bundles are unchanged.

[Run] Full Gaussian/Impulse-only candidate deltas are -.054025 and -.148568
pp across seeds 0/1/2, versus +.781250/+1.171875 in the 128-example-per-
corruption seed-0 subset. The small-pool gains therefore do not vanish solely
because 13 other corruptions were added. Gaussian full-run local weighted
spectral/SCD ratios of batch-step mean norms are .096322% and .980377%;
Background ratios are .428373% and 4.914854%. These are not per-example
medians. Gaussian profile masses are 1259.76 and 646.17, showing broad
spectral support rather than a minor adjustment of the M100 boundary.

[Run] Shared SCD-reference probes have no negative local cosine for either
smooth profile in Gaussian/Impulse. Beta2 style conflicts occur in
38.0208%/36.9792% of those probe rows. These are not full-guided-trajectory
measurements, and conflict does not establish classification harm.

[Code/Inference] The objective remains fidelity to a corrupted encoded
reference; smoothing does not repair reference topology or establish semantic
usefulness. Legacy raw MSE logging, batch-mean reduction, graph filtering,
low/mid bands and host defaults differ from current runs. A small raw loss
or gradient is not a sufficient measure of applied influence. Historical
gains require a matched legacy host-off/on comparison; full-screen smoothing
causality also remains open because no matched all-15 hard arm was run.

[Decision/Falsifier] Prioritize recovering the successful legacy bundle and
same-state graph/profile/conditioning diagnostics with paired predictions.
A repeatable legacy on-minus-off gain would support an actual old spectral
benefit; a host-off gain without that increment would favor a host explanation.
These proposals do not launch new Colab work. Update method synthesis and
open questions; preserve the full-screen negative/null finding without
claiming that spectral guidance or smoothing is universally ineffective.


## 2026-10-03 - proposed factorial control for spectral-only interpretation

[Code/Inference/Proposal] On `gsd-smooth-spectrum@4be6afd`, the user asked
which experiment to run next and what missing evidence can run in parallel.
Registered `knowledge/gsd_next_experiment_proposal_20261003.md`: all15 full
files at seeds0/1/2, unguided diffusion/SCD-only/v1 spectral-only/SCD+spectral
(12 conditions). Hold v1 M100/weight1 and the current .95 host fixed; replay
common input/latent/noise states and record paired predictions. The key
missing contrast is spectral-only minus unguided diffusion. Pure VAE is not
an unguided diffusion control; smooth-plus-SCD null is not proof of spectral
uselessness. Include Background, absent from the prior 14-corruption run.

[Code] Current trajectory rejects simultaneous zero guidance weights and
protocol guards prevent the required all15 spectral-only benchmark. This is
a proposed experiment needing explicit ablation support, not a ready launcher.
No implementation/model run/commit/push occurred. Parallel priorities are
shared-state graph/direction diagnostics and recovery of the actual successful
legacy bundle; avoid guessing historical runtime settings from defaults.

[Decision/Falsifier] C-A positive but D-B null supports a spectral contribution
without incremental benefit under SCD; null C-A weakens attribution of C's
performance to spectral guidance, without proving equivalence. Report seeds,
corruptions and paired uncertainty. Existing result paths and exact evidence
are linked from the proposal; no new empirical accuracy result is claimed.


## 2026-10-03 - existing-run audit corrects unnecessary repetition proposal

[Run/Code/User report/Decision] The user explicitly rejects repeating tests
whose results already exist. At `gsd-smooth-spectrum@4be6afd`, read config.json
and per_corruption.csv from all 144 local ZIPs (141 ModelNet40-C, three
ScanObjectNN-C), without read errors; standalone configs added no unarchived
run identities. Exact paths/config hashes/CSV rows are in
`result/modelnet40_c/diagnostics/gsd_existing_run_inventory_20261003.json`.
This was metadata/coverage verification, not a new CRC/runtime parity audit.

[Run] All15 SCD-only exists at seeds0/1/2 both in original eval/raw and the
latest full-screen control block. V1 spectral-only exists for full Gaussian/
Impulse at all three seeds and for 14 corruptions excluding Background at
seed0. SCD+v1 spectral exists for Gaussian/Impulse at M100/240/400, three
seeds per M, with off controls. Both selected SCD+smooth candidates already
have all15/three-seed results. No unguided diffusion archive was found;
v1 off is SCD-only, and pure VAE omits diffusion.

[Decision] Withdraw the blanket 12-new-run proposal; retain its scientific
contrasts but reuse existing evidence. Minimal new main proposal is unguided
diffusion, all15/seeds0-2 (three new full runs). Any later coverage extension
should identify missing cells, avoid duplicate evaluation, and retain scope/
randomization/environment differences rather than splice a synthetic paired
benchmark. Missing per-example predictions are a known evidence limitation,
not an automatic reason to repeat all tests. Reuse existing calibration/
full-screen diagnostics before scheduling new captures. Full correction:
`knowledge/gsd_existing_runs_audit_20261003.md`. Updated proposal, backlog,
README and thesis scope; no experiment, code change, commit or push occurred.

## 2026-10-03 ? Requested unguided and smooth-only launchers prepared

[User decision/Code] Added two missing full-test ablations, each all15 severity5,
2468 examples/corruption, seeds0/1/2. No existing SCD or combined run repeated.
Unguided uses zero losses/gradients while retaining DDIM; smooth-only sets SCD0
and preserves beta=.5, alpha=8.140161356429882 from reference113047. Per-example
indices/labels/predictions are recorded post-inference. Resume skips validated
complete seed ZIPs; failed attempts are retained. Base commit
`4be6afd86629f3d52648fb543fc2eb350a5f9f1d`; local changes only, no push/GPU run.

[Verification] 158 CPU tests passed, six real-reference CLI/config builds and
both dry-runs passed; nine archived full-screen ZIPs still validate. Independent
review caught the tta_gsd source-identity regression on old calibrated stages;
new compatibility records explicitly cover the added branch, while old records
retain strict source validation.

[Open] Accuracy and CUDA execution remain Colab work. Historical contrasts are
not common-draw paired; v1-versus-smooth also changes normalization/scale.
Exact protocol, outputs, transfer bundle and falsifiers:
`knowledge/gsd_guidance_ablation_handoff_20261003.md`.

## 2026-10-04 - v1 spectral-only Background accepted; descriptive 14+1 composite

[Run/Verification] Ingested the user-supplied archive
`result/modelnet40_c/gsd_latent_spectral_v1/20261004-095901_gsd-v1-background-completion-seed0-spectral-only-m100.zip`
at `gsd-smooth-spectrum@f04bfbdb24d5e9617602b50f1711f835861b6eb9`.
Archive SHA256 is `49b6883694e231413c1415b18f62041a13cf3c9a4c283ab8c4170b5d35546b43`.
The run records the same commit with a dirty checkout; all ten recorded
inference-source hashes exactly match that commit's Git blobs.
Seven unique safe ZIP members, CRC, statuses, CLI/config/stdout/CSV agreement,
counts, scheduler and model inventories pass. Background has 77 batches of 32
plus one of 4, 2468 graph records and 2730 batch-step records (78 x 35).
Seed 0, severity 5, raw/eval LION, no EMA, frozen Point-MAE, original final style,
batch32, lambda=.95, gamma=eta=.01, spectral weight1/SCD0, M100/k10,
delta=.1/graph gamma=.6. This is one full-corruption single-seed result;
it does not meet the three-seed Level 2 requirement or constitute an all15 run.

[Run] Background **572/2468 = 23.176661%**, runtime 877.007984 seconds,
peak 20521.495117 MB. Revalidated and reused
`result/modelnet40_c/gsd_latent_spectral_v1/20260926-141029_gsd-v1-ablation14-on-seed0-spectral-only.zip`
(SHA256 `a083cf795dc7e2b951fa80f47ea32e939cbeb8f9e41c027449b02431ee6b804a`,
commit `9650770f75cf0c37e1e16b873bd6b8ddd0a4276e`). Its 22083/34552 plus the
new Background 572/2468 give **22655/37020 = 61.196650%** equal-corruption
macro/micro. This is a locally derived cross-run **14+1 composite**, with
one seed and no repeated-seed uncertainty or independent confirmation.

[Run/Inference] Compared descriptively with
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/20260928-133819_gsd-full-screen-20260928-113047_gsd-cal-diagnose-reference-seed0-n64-scd-seed0.zip`,
SCD-only Background is 60.899514% and all15 is 63.752026%.
Composite-minus-reference is -2.555375 pp; Background contributes -2.514857 pp
and the other 14 together -0.040519 pp. Other-14 means alone are 63.912364%
versus 63.955777%. The observed deficit is concentrated in Background;
this does not identify a causal spectral/SCD effect. The v1 ZIPs have no
per-example predictions, and the unguided/smooth-only artifacts remain awaited.

[Code/Run/Open] Old/new assets match; all 15 recorded data identities match
the archived full-screen reference. Raw dataset files are absent locally,
so no new check of Colab/current file bytes is claimed. PyTorch/CUDA/cuDNN/GPU
metadata match, while ConfigArgParse/OpenEXR/tzdata versions and native hashes
for Chamfer, chamfer_3D and PointNet2 change. Four inference-source files differ,
including `graph_spectral.py`. Static review retains the v1 graph/loss/update
math, but does not establish numerical equivalence across native builds.
The launcher allows the other three source differences but omits the graph
file from its allowed set; it would reject these archives after current-data
checks. No Colab composite JSON or parent-launcher final stdout was supplied.
The completed child run remains valid; no inference rerun is needed to address
summary handling. The missing Colab summary has not been fabricated.

[Decision/Falsifier] Mark Background seed0 complete and reuse the new archive.
The remaining v1 spectral-only coverage gap is 26 cells (13 each at seeds 1/2);
do not expand automatically. Await the two ongoing guidance-ablation families
before deciding on mechanism experiments. Conflicting counts/metadata,
nonzero SCD weighting, asset mismatch or unexplained source identity would
reopen acceptance; none was found within the stated verification scope.

Derived files, kept separate from immutable raw inputs:
`result/modelnet40_c/gsd_latent_spectral_v1/analysis_20261004_background/validation_and_composite.json`,
`per_corruption_comparison.csv`, and `validation.md` in the same directory.
Updated README, completion handoff, method synthesis, coverage audit, result
matrix addendum and open questions. No model/code change, GPU execution,
commit or push occurred during ingestion.

## 2026-10-04 - unguided and smooth-only full-file results accepted

[Run/Verification] The user supplied six ZIPs and both launcher summaries
under `result/modelnet40_c/gsd-guidance-ablations/`, preserving the Drive
hierarchy. Raw files remain at their supplied paths, unchanged and without
duplicate canonical copies. Ingestion Git context and all six recorded run
commits: `gsd-smooth-spectrum@f04bfbdb24d5e9617602b50f1711f835861b6eb9`.
Calibration: `20260928-113047_gsd-cal-diagnose-reference-seed0-n64`, raw config
SHA256 `550d73dc83375395c905db2e6cda3845dc3362632117d3371f8d4ad4e787e2d6`.

Raw directories:

- `result/modelnet40_c/gsd-guidance-ablations/unguided/20260928-113047_gsd-cal-diagnose-reference-seed0-n64/`
  contains seed0/1/2 ZIPs timestamped20261003-145004/150745/152505 and the
  `guidance_ablation_summary_unguided_<reference>.json` supplied summary.
- `result/modelnet40_c/gsd-guidance-ablations/smooth_only/20260928-113047_gsd-cal-diagnose-reference-seed0-n64/`
  contains seed0/1/2 ZIPs timestamped20261003-141149/152811/164407 and the
  `guidance_ablation_summary_smooth_only_<reference>.json` supplied summary.

Every ZIP passes the strict full-file ablation reader, safe seven-file/CRC,
config/CLI/calibration/count/prediction checks, and independent stdout/CSV,
eval/frozen module, checkpoint-load and Git-source-blob reconciliation.
Both supplied summaries agree with raw recomputation, allowing only per-run
machine directory differences and final-bit floating-point differences
(max1.110223e-16 and5.551115e-17). The six reused historical SCD-only and
same-beta combined ZIPs also validate. Exact paths and input SHA256 values
are in the derived analysis JSON linked below. Raw dataset/checkpoint files
were not rehashed locally; archived manifests agree across all12 runs.

[Run] All15 severity5, 2468 examples/corruption, seeds0/1/2, batch32,
gamma=eta=.01, lambda=.95, raw/eval/noEMA, frozen classifier, original final
style. Both new arms have SCD0; smooth-only retains beta .5 and
alpha8.140161356429882, while unguided has spectral0. Every new Background
run records35 actual reverse steps (2730 batch-step records, indices0-34,
times340-0); other corruptions record5. Unguided local/style guidance norms
are exactly zero; smooth-only records the fixed nonzero spectral weight.
This closes the missing full-test conditions, with development coverage
rather than independent benchmark confirmation.

| Condition | All15 mean +/- sample SD (%) | Background mean (%) |
|---|---:|---:|
| Unguided | 61.202053 +/- 0.127389 | 23.622366 |
| Smooth-only | 61.359625 +/- 0.072095 | 23.878984 |
| Reused SCD-only | 63.879885 +/- 0.132590 | 60.669908 |
| Reused SCD + same smooth | 63.851972 +/- 0.035323 | 60.913020 |

[Run/Inference] Smooth-only minus unguided is **+0.157572 +/-0.103226 pp**,
with seed deltas+.113452/+.083739/+.275527 and12/15 positive corruption
means. Aligned predictions show corrected/broken counts531/489,497/466,
534/432: net42/31/102 extra correct per37020 exposures. These are cross-run
outcome counts, not proven guidance-caused corrections. The corresponding
increment with SCD remains **-.027913 +/-0.104839 pp**, with one positive
seed. Smooth-only minus historical SCD is-2.520259 pp. Other14 means are
63.886316% unguided,64.036814% smooth-only,64.109169% SCD-only; most of the
large descriptive SCD-versus-no-SCD gap is concentrated in Background.
The earlier v1 Background23.1767% is consistent with the low no-SCD scores,
but differs in operator/scale/build and is not a homogeneous fourth seed.

[Run/Open] New arms have identical runtime source/data/assets and nominal
Python/platform/packages/PyTorch/CUDA/GPU metadata, but `chamfer`,
`chamfer_3D` and `pointnet2_ops._ext` hashes differ between the two arms.
Each arm's three seeds share its own native inventory. Native functional
equivalence is unverified; method and build are confounded despite repeated
seeds. Historical controls at `4be6afd86629f3d52648fb543fc2eb350a5f9f1d`
also differ in runtime source and package inventory. Equal seed numbers and
aligned indices do not prove common random draws. No causal interaction,
significance, projection benefit or held-out generalization claim is made.

[Run] Mean recorded per-seed runtimes are1017.621s unguided,4538.678s
smooth-only,1776.273s SCD-only and4597.439s combined. Smooth-only/unguided
observed ratio is about4.46, with mean peak memory21008.48 versus11686.34 MB.
These are logged evaluation costs, not a controlled performance benchmark.

[Decision/Falsifier] Reuse all completed conditions. The small positive
fixed-alpha observation supports a mechanism investigation, not promotion
over SCD or another test-set parameter grid. First inspect existing shared
reference-state graph/update/style probes, then identify only the missing
measurement needed by a concrete hypothesis. Counts/prediction disagreement,
nonzero unguided updates, wrong reverse steps or identity mismatch would
reopen acceptance; none was found in the stated checks. Independent evidence
resolving native-build/draw confounds could weaken or strengthen the causal
interpretation of the small smooth-only increment.

Detailed report: `knowledge/gsd_guidance_ablation_results_20261004.md`.
Derived outputs under
`result/modelnet40_c/gsd-guidance-ablations/analysis_20261004/`:
`analysis.json`, `per_corruption.csv`, `prediction_transitions.csv`.
Updated README, handoff, coverage audit, all15 matrix, method synthesis,
open questions and result README. No model experiment, inference-source
change, commit or push occurred during this ingestion.

## 2026-10-04 - Background reverse-step sensitivity plan

[Code] Plan recorded on branch `gsd-smooth-spectrum`, checkout commit
`aa8b725ba4daaf3448f0cda75bfc6aaec6c86d48`; no inference source was changed.

[Run] The validated 35-step Background values provide the reference condition
for the next diagnostic. Unguided accuracy by seeds 0/1/2 is
23.703404/23.946515/23.217180% (mean 23.622366%, sample SD 0.371359 pp).
Smooth-only (beta .5, alpha 8.140161356429882) is
24.149109/23.662885/23.824959% (mean 23.878984%, sample SD 0.247573 pp).
The separate v1 spectral-only seed-0 Background result is 23.176661%; it is
not a matched seed or method control. Full prior results and provenance are
in `gsd_guidance_ablation_results_20261004.md` and
`gsd_v1_background_completion_20261003.md`. The accepted smooth/unguided
analysis is at `result/modelnet40_c/gsd-guidance-ablations/analysis_20261004/analysis.json`;
the v1 completion is at
`result/modelnet40_c/gsd_latent_spectral_v1/20261004-095901_gsd-v1-background-completion-seed0-spectral-only-m100.zip`.

[Code] `run_baseline.py` currently chooses 35 reverse steps for Background
and 5 for other corruptions. `tta_gsd.py` interprets this argument as a
percentage of a 100-step schedule, so values 5/10/15/20/25 correspond to the
requested number of reverse steps. The underlying runner files are unchanged
in this plan. The Colab cell prepared in this session temporarily adapts the
runtime copy to accept Background-only full-file runs and a configurable step
count, then restores the two source files on exit; resulting artifacts should
retain the adapted source fingerprints and CLI step value.

[User report/Decision] Because the 35-step smooth-only result is unexpectedly
low, the user requested a Background-only step scan. The declared matrix is
five step counts x two fixed arms x seeds 0/1/2 = 30 full-file runs. Each run
uses ModelNet40-C severity 5 Background (2,468 examples), batch 32, raw/eval
LION, EMA off, frozen Point-MAE, original final decode style, lambda=.95,
gamma=eta=.01 and the pinned calibration reference. Both arms have SCD weight
0. Smooth-only keeps beta=.5 and alpha=8.140161356429882; unguided keeps
spectral weight 0. Reuse, rather than rerun, each arm's existing 35-step
seed0/1/2 archive as the comparison condition.

[Superseded by the 2026-10-04 sweep result below] The pre-run protocol and
first launch failure are retained in `gsd_background_step_sensitivity_20261004.md`.

[User report/Run failure] The first Colab attempt started only the 5-step
smooth-only, seed-0 condition. It created
`20261004-121037_gsd-bg-step-5-smooth_only-seed0-20261004-121036.zip`, then
failed before model inference in `verify_calibration_inputs` with
`dataset_hash_manifest/gaussian` mismatch. The worker had recorded only the
selected Background file in `dataset_hash_manifest`, while the pinned
calibration reference requires current Gaussian and Impulse hashes too. The
shell stopped after this first failed condition, so the other 29 runs did not
start. Treat this ZIP as a failed pre-inference artifact; preserve it for
provenance and exclude it from accuracy summaries.

[Code/Decision] Correct the Colab-only launcher patch at the verification
boundary: compute hashes for any calibration-reference dataset files missing
from the selected-run manifest, call `verify_calibration_inputs` on a copy
containing both sets, and record those calibration-input hashes in a separate
config field. Keep `dataset_hash_manifest` scoped to the Background file being
evaluated. This retains calibration data identity checking without labeling
Gaussian/Impulse as evaluated in the Background-only run. No repository
inference source has been edited for this fix.

## 2026-10-04 - Imported GSD improvements default all-15 CSV

**Evidence:** [User report] The user ran the `gsd-tta-improvements` branch's
`eval_gsd_tta.py` with defaults and supplied
`result/modelnet40_c/gsd_tta_improvements/eval_results.csv`. [Code] The locally
available branch worktree is at `6992587`; its defaults specify batch 70,
M=400/M_mid=600, low/mid spectral weights 16/2, normal/Background reverse
steps 10/30, and low/mid losses with `reduction='mean'`. The CSV does not
record which commit, seed, command, runtime environment, checkpoint/data
hashes, or per-row example counts produced it.

**[Run/Inference]** The CSV has 15 unique corruption rows. Every accuracy is
consistent with an integer correct count out of 2,468 (inferred from the
rounded CSV values; explicit counts are absent). Equal-corruption macro is
64.3868% over all 15 and 64.7459% with Background excluded. The current
smooth-v2 full-test screen's SCD-only three-seed means are 63.8799% and
64.1092% on those same respective scopes, so the imported single-run CSV is
descriptively +0.5069 pp / +0.6367 pp higher. It is higher on only 6/15 rows
(6/14 excluding Background); its largest same-corruption gains are Impulse
(+8.16 pp), LiDAR (+5.58 pp), and Gaussian (+2.04 pp), while Shear is lower
by 3.82 pp. This is an unmatched comparison, not evidence that mean reduction
caused the higher macro.

**[Inference/Decision]** A batch-mean spectral-loss ablation in the current
smooth-v2 implementation is warranted. Hold profile, beta, weight, SCD,
trajectory and all other settings fixed; compare the existing sum-over-samples
condition against dividing only the spectral loss/gradient by the actual
batch size. That scales the spectral gradient by `1/B` while preserving its
direction, but changes its balance against summed SCD. Report per-corruption
accuracy and local/style spectral-to-SCD gradient ratios. Current all-15
candidate outcomes already use these test files, so any follow-up remains
descriptive development evidence, not independent confirmation.

**Open evidence:** Preserve the supplied CSV unchanged and request its full
run directory (command, config, environment, stdout, counts, seed, and hashes)
before promoting it to a fully auditable result.

## 2026-10-04 - Background reverse-step sensitivity accepted

[Run/Verification] Ingested 30 valid Background-only runs at
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/background_step_sensitivity_20261004/`:
smooth-only and unguided x steps 5/10/15/20/25 x seeds 0/1/2. Every ZIP CRC,
seven-file member set, and ZIP-to-directory content check passes. All runs
complete all 2,468 examples, with config/CSV/summary completion consistent.
Within the new block, asset, Background data, calibration-input, runtime
source, and extension manifests are identical. LION VAE/priors and Dropout
are eval; EMA is off. One failed pre-inference 5-step smooth-only seed-0 ZIP
is retained, documented, and excluded; its initial calibration-input hash
error did not proceed to model inference.

[Code/Run] The saved `scheduler_timesteps` array contains the full 100-point
DDIM grid, not the consumed step count. Per-batch diagnostics show exactly
78 x requested reverse steps in every valid run, with step index 0 through
N-1. The sampler consumes the grid suffix, so both loop count and initial
noising timestep change (25-step starts at t=240; 35-step starts at t=340).

[Run] Background accuracy by seed0/1/2; mean +/- sample SD (%):

| Arm | Steps | Seed 0 | Seed 1 | Seed 2 | Mean +/- SD (%) | Delta vs same-arm 35-step (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Smooth-only | 5 | 24.0681 | 23.8655 | 23.6224 | 23.8520 +/- 0.2232 | -0.0270 +/- 0.2079 |
| Smooth-only | 10 | 25.5267 | 24.4733 | 24.7974 | 24.9325 +/- 0.5396 | +1.0535 +/- 0.2922 |
| Smooth-only | 15 | 24.9190 | 23.3387 | 23.9060 | 24.0546 +/- 0.8005 | +0.1756 +/- 0.5531 |
| Smooth-only | 20 | 24.4733 | 23.3387 | 23.5413 | 23.7844 +/- 0.6051 | -0.0945 +/- 0.3632 |
| Smooth-only | 25 | 25.7699 | 24.1086 | 25.0000 | 24.9595 +/- 0.8314 | +1.0805 +/- 0.5932 |
| Unguided | 5 | 24.1896 | 24.0681 | 24.1491 | 24.1356 +/- 0.0619 | +0.5132 +/- 0.4059 |
| Unguided | 10 | 24.7974 | 24.7569 | 24.4733 | 24.6759 +/- 0.1766 | +1.0535 +/- 0.2256 |
| Unguided | 15 | 25.0000 | 23.4603 | 23.5413 | 24.0005 +/- 0.8665 | +0.3782 +/- 0.8926 |
| Unguided | 20 | 24.3517 | 23.1767 | 23.8250 | 23.7844 +/- 0.5886 | +0.1621 +/- 0.8073 |
| Unguided | 25 | 25.1621 | 24.5543 | 25.2836 | 25.0000 +/- 0.3907 | +1.3776 +/- 0.7327 |

[Run/Inference] Scores stay low and non-monotonic. The best means, at step
25, are about +1.08 pp smooth-only and +1.38 pp unguided against the 35-step
references; step depth through 25 does not explain the roughly 23–25% no-SCD
outcome by itself. Historical 35-step SCD-only and smooth+SCD Background
means are 60.6699% and 60.9130%, respectively. This makes SCD presence the
stronger descriptive correlate, not a causal finding: old/new comparisons
also differ in `run_baseline.py`/`gsd_protocol.py` source hashes and native
Chamfer/PointNet2 hashes. All step conditions within the new block are
matched; same seeds do not establish common random draws. This is
full-test-set development evidence; do not select step 25 as a final setting
or launch another accuracy grid on the same examples without a separate
mechanistic hypothesis.

Derived validation and tables are stored separately from the raw archives in
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/background_step_sensitivity_20261004/analysis_20261004_step_sensitivity/`:
`validation.md`, `analysis.json`, `per_step_summary.csv`, and
`run_validation.csv`.


## 2026-10-04 ? SCD/spectral composition: dominance and conflict are distinct

[Paper/Code/Run/Inference/Open] User requested research into why close
standalone scores fail to yield a better combined result. Inspected current
`gsd-smooth-spectrum` HEAD `aa8b725ba4daaf3448f0cda75bfc6aaec6c86d48`,
legacy `pxp-gradient-projection` `53ba252519c7cf65f836a9c1c564027142ab1573`,
and primary PCGrad, PixelAsParam and CAGrad papers. Full report:
[composition review](gsd_scd_gradient_composition_review_20261004.md).

[Run/Inference] New offline analysis of archived SCD-only common-state
probes, seed0, 64 Gaussian + 64 Impulse examples, three timesteps each:
weighted smooth beta.5 local sums deviate from SCD by median .05430/.05791
degrees; beta2 by .55512/.56816 degrees. No local conflicts in this scope.
Style negative-cosine rates are 10.417/8.854% and 38.021/36.979%, respectively.
These are hypothetical sums reconstructed from norms/cosines, not applied
trajectories, classification gains, or hard-v1 evidence. Repeated timestep
observations are not independent examples. Raw archive remained unchanged:
`result/modelnet40_c/gsd_latent_spectral_smooth_v2/20260928-113047_gsd-cal-diagnose-reference-seed0-n64.zip`.
Derived script/JSON/CSVs are in the sibling
`analysis_20261004_gradient_composition/` directory; SHA256 and formulas
are recorded in `analysis.json`.

[Decision/Open] First fill missing v1 gradient geometry and SCD/v1 paired
prediction complementarity on a declared small diagnostic subset. Conditional
symmetric projection per example and initially style-only is the first
direction candidate if v1 conflicts confirm this pattern. Include magnitude
controls. SCD-priority one-way projection need not preserve spectral progress;
legacy projection flattens whole batches and must not be transplanted.
Positive weights do not change pairwise cosine. PixelAsParam's selective-pair
ablation is Table6. Updated stale branch/diagnostic descriptions in method
and paper notes. No model code, GPU run, commit or push was performed.

[Falsifiers] No conflicts makes conditional projection inactive; no prediction
complementarity limits separate-trajectory fusion. Better gradient geometry
without better classification rejects conflict repair as the performance
explanation at that scope. Do not repeat completed full benchmarks to collect
these initial missing diagnostics; current inspected samples are development
evidence, and future comparison requires matched runtime/common draws.


## 2026-10-04 - Local/style routing assessment and implementation handoff

[User report/Code/Run/Inference/Planning] User requests a critical assessment
of local-SCD/style-spectral routing and an implementation/Colab plan for a
separate agent. Source inspected at gsd-smooth-spectrum
`aa8b725ba4daaf3448f0cda75bfc6aaec6c86d48`; no source changes or GPU runs.
Created [design](gsd_block_routing_design_20261004.md),
[implementation batches](gsd_block_routing_implementation_plan_20261004.md),
and [Colab scenarios](colab_gsd_block_routing_20261004.md).

[Code/Inference] SCD-only already updates style conditioning through the
local prior. Final decoding uses original shape latent; the last style
update is therefore unused downstream. Global diffusion is a separate model
on raw z and is not called on this path. Low-frequency XYZ spectral guidance
does not imply a matching semantic style gradient after the denoiser Jacobian.
LION section3 trains local diffusion with clean global conditioning; noisy
synchronized conditioning from legacy dual code needs an independent audit.

[Run] Reused completed shared-trajectory decoder evidence: all15/seeds0-2,
original63.7484%, updated63.7169%, mean delta-.0315pp. Artifacts remain at
`result/modelnet40_c/shared_trajectory_decoder_control/`. This is not evidence
about disabling conditioning guidance or enabling global diffusion.

[Decision/Planning] Start hard-v1 per-block routing with style-off anchors;
if hard-v1 nonterminal style conflicts exist, compare style-only norm-capped
symmetric PCGrad against same-route sum and applied-norm-matched sum.
Scope: severity5, raw/eval, noEMA, B32, lambda.95, gamma/eta.01, v1weight1,
M100, DDIM100 with actual5/35steps, original final decode. Proposed diagnostic
and pilot use64 samples/corruption at Gaussian/Impulse/Background/Shear,
seed0; next256 indices with seeds0/1/2 replicate one selected mechanism.
All indices/draws/provenance are explicit; no full-grid repetition and no
independent-confirmation claim from already inspected test data. Additional
scale/CAGrad/ensemble/schedule/global-prior studies are conditional follow-ups.

[Falsifiers] Routing that matches style-off may merely remove harmful style
updates; projection matched by step-norm control does not establish a useful
direction effect; seed-unstable gains do not justify full15 promotion. Even a
replicated style-guidance gain does not predict a global-diffusion gain.
The requested documents are ready for a separate implementation agent;
new sampler options/runners do not yet exist. No commit or push performed.


## 2026-10-04 - Clarify spectral gradient magnitude and calibration

[Code/Run/Inference] User asks why spectral style guidance is small and whether
local guidance is similarly small. Verified current SCD sum, v1 division by
3*actual_rank, smooth division by3*N, and calibration rule in
`gsd_calibration.coefficient_summary`. Both local/style receive the same
scalar loss normalization; smooth alpha explicitly targets local norm ratios
rho=.001/.01 for the two discussed settings. Style has no independent target.
Existing hard-v1 M100 weight1 aggregate norm ratios are local.0838/.0968%
and style approximately.164/.0905% for Gaussian/Impulse. These are historical
ratios of mean norms, not the smooth reference-probe medians. The smallness
is relative to SCD, not a diagnosed style-specific vanishing gradient.
Added this clarification to the block-routing design; no new experiment or
implementation change. No research conclusion beyond existing evidence.


## 2026-10-04 - Registered GSD gradient-scale hypothesis

[User decision/Open] Add to `open_questions.md`: can the small effective v1
spectral gradient explain its limited accuracy gain? The planned next scale
pilot holds SCD, loss reduction, graph, trajectory and decoder fixed; only v1
`gsd_weight` varies over 0/1/100/1000 on matched prepared inputs. It records
local/style spectral-to-SCD norm ratios, guidance-to-DDIM displacement, state
stability and paired accuracy. If one scale merits follow-up, replicate only
one plus 0/1 controls on new manifest indices/seeds 0-2. Keep this study
distinct from block routing, projection, smooth profiles and mean normalization.
Larger applied gradients changing predictions without accuracy gain would
falsify gradient magnitude as a sufficient explanation. The scale phase is
documented in `colab_gsd_block_routing_20261004.md` and the implementation
handoff; the CPU runner and protocol are now implemented locally. The four
composition/algebra, protocol, runner and analyzer suites passed in focused
runs; trajectory tests also passed. Independent review approved the final fixes.
No GPU run has been launched, so there is no accuracy evidence yet. Code is
uncommitted and no Colab execution ref is available.


## 2026-10-04 - Block-composition algebra implemented

[Code/Verification] Batch1 added `gsd_composition.py` with independent per-example
route/project arithmetic and `tests/test_gsd_composition.py`. RED observed
(`ModuleNotFoundError` before helper existed), then 12 focused tests passed:
`python -m unittest discover -s tests -p "test_gsd_composition.py"`. Reviewer
approved spec compliance/quality. `git diff --check` clean. Uses float64 reductions
then returns source dtype; norm-capped symmetric PCGrad and same-state matched-sum
control expose separate cap/applied scales. Sampler, CLI, Colab artifacts and the
registered gradient-scale experiment remain unimplemented. No GPU run.

## 2026-10-04 - Smooth Spectral Guidance and Batch Invariance
[Code/User report] Transitioned to `gsd-tta-smooth-integration` branch.
1. Fixed LION prior evaluation mode `.eval()` dropout bug.
2. Replaced hard cut-off frequency filtering (M, M_mid, M_high) with a continuous exponential decay function: `weight = exp(-beta * lambda)` where `lambda` is the graph Laplacian eigenvalue and `beta=2.0`.
3. Discovered that PyTorch's default `reduction='mean'` in MSELoss was inadvertently dividing the per-sample spectral gradient by the batch size (`1/B`), causing guidance strength to fluctuate heavily with `batch_size`.
4. Fixed the loss calculation to be batch-invariant by summing over the batch dimension instead of averaging, and mathematically calibrated the default spectral weight (from 16.0 -> 1.17) to match the exact effective gradient magnitude of the previous optimal run.
5. Grid search subset (120 samples/corruption) confirmed `M_max = 800` (cutting off eigenvalues > ~0.95) acts as an optimal noise filter, yielding ~64.72% subset accuracy.
6. [Run] Full evaluation on ModelNet40-C (all 15 corruptions, 37020 samples) with `batch_size=70`, `M_max=800`, `weight_spectral=1.17` yielded a new baseline accuracy of **64.53%**, successfully surpassing the prior 64.39% record with a more mathematically principled formulation.
[Run/Inference] 2026-10-04 GSD composition scale pilot, attempt-0001 is
incomplete. The initial artifact review below is superseded by the immediate
follow-up after the missing partial Background/SCALE_100 ZIP was supplied.
The phase manifest and ten completed arm ZIPs under
`result/modelnet40_c/gsd_guidance_composition_v1/scale/attempt-0001/` show
Gaussian and Impulse completed at spectral weights 0/1/100/1000, and
Background completed at 0/1. Background/SCALE_100 stopped with
`FloatingPointError: GSD nonfinite gradient` in the SCD gradient extraction;
the raw SCD loss had passed its finite check. The failed manifest points to a
partial arm bundle, but that bundle was absent from the copied artifacts, so
the failing step, example, and number of completed predictions are unknown.
Background/SCALE_1000 and Shear were not run. Descriptive pilot accuracies:
Gaussian weights 0/1/100/1000 = 71.875/71.875/70.3125/68.75%; Impulse =
59.375/60.9375/64.0625/60.9375%; Background 0/1 = 62.5/60.9375%. These
64-example cells are not a complete paired scale screen and do not support
selection or a gain claim. Successful Gaussian/Impulse SCALE_1000 local
guidance/DDIM ratios stayed below .47; Background SCALE_0/1 had about 2.3%
of nonterminal example-steps above 2x, below the predeclared 10% threshold.
The isolated Background/SCALE_100 failure is nevertheless an instability
signal at coefficient 100 on that corruption; it does not establish a
general coefficient threshold. Preserve completed ZIPs, inspect the missing
partial bundle if available, and do not restart the entire phase before
deciding whether a bounded follow-up is warranted. Commit `e0c1733`.

[Run/Inference] Follow-up after ingesting
`attempt-0001_background_seed0_SCALE_100.zip`: the partial arm contains 32/64
examples, each with all 35 denoising steps and finite recorded diagnostics;
the exception occurred in the second batch. That batch's in-progress observer
events were buffered and not persisted, so the failing timestep/sample and
whether the latent first became nonfinite remain unknown. On the matched first
32 examples, SCALE_100 is 17/32 (53.125%), versus SCALE_0 19/32 (59.375%) and
SCALE_1 18/32 (56.25%); this incomplete prefix is descriptive only. For the
first batch, local guidance/DDIM ratio exceeded 2 on 32/1088 nonterminal
sample-steps (2.94%) overall, but on 26/32 examples at the first step (median
2.75; max 7.49). The predeclared aggregate >10% threshold is not met on
persisted steps, while the later nonfinite failure independently makes this
Background/SCALE_100 cell unstable. This does not locate a safe coefficient
or establish general instability. The partial bundle is preserved beside the
other attempt artifacts; no rerun was made at result-ingestion time.

[Code/Verification] 2026-10-05 Added scale-only scale-corruptions and
scale-arms filters plus continue-on-arm-error to avoid rerunning completed
scale cells and let later selected arms execute after an arm failure.
Inference code and coefficients are unchanged. py_compile and CLI dry-run
previews for Background/SCALE_1000 and Shear/0,1,100,1000 passed; no model
tests or Colab execution were run. Exact commands are recorded in
colab_gsd_block_routing_20261004.md.

## 2026-10-05 - M_max=1800 Full Evaluation and Parameter Confirmation
[Run/User report] Full evaluation on ModelNet40-C using `M_max=1800` with smoothed GSD (`weight_spectral=1.17`, `beta=2.0`) yielded an accuracy of **64.51%**.
[Inference] Comparing the full dataset runs, M_max=800 (64.53%) and M_max=1800 (64.51%) perform virtually identically (difference of ~8 samples out of 37,020). The slight peak at 1800 observed during the 120-sample grid search was subset variance.
[Decision] `M_max=800` remains the optimal theoretical and empirical choice, as it properly discards high-frequency noise (eigenvalues > ~0.95), reduces computational overhead slightly, and prevents potential instability without sacrificing accuracy. The 64.53% record stands as the definitive smoothed GSD baseline.

## 2026-10-05 - Background SCALE_1000 continuation failure reported

[User report] The user supplied the Colab traceback for the planned
Background/SCALE_1000 seed0, 64-example scale continuation. It reports
`Scale arm failed; recording and continuing: background / SCALE_1000:
GSD nonfinite gradient`. The call fails in `tta_gsd.py:164` while extracting
SCD gradients via `_paired_loss_gradients`, then `_require_finite`.
No new attempt archive has been supplied. Its exact attempt ID, actual
Colab commit/runtime, completed sample count and final phase status are
unverified. Expected parent path:
`result/modelnet40_c/gsd_guidance_composition_v1/scale/`.

[Code] Inspected local `gsd-smooth-spectrum@5b21382`, with continuation
support from `83e06b3`. Both SCD and hard-v1 spectral scalar losses are
checked for finiteness before this SCD backward call. The generic gradient
error does not distinguish local from style, NaN from infinity, or identify
the failing sample/timestep. The handler prints this traceback and continues
selected arms; a normally finalized attempt with caught arm failures is
`partial`. Finalization must still be verified from the supplied manifest.

[Decision/Inference] The reported nonfinite failure meets the predeclared
SCALE_1000 instability gate independently of the guidance/DDIM ratio test;
exclude SCALE_1000 from replication. Retain the separate archived
Background/SCALE_100 failure. Continue the already planned Shear pilot
0/1/100/1000 cell even if Background finishes partial. Do not rerun completed
or failed Background arms, smoke or diagnose, and do not introduce clipping,
normalization, coefficient or update-rate changes. This failure supplies no
complete 64-example accuracy and does not establish a generally safe scale
or prove that spectral amplification caused the SCD backward failure.

[Open] Request both new complete attempt directories as ZIPs, including
phase manifests, raw logs and any partial arm bundles. Compare prepared
input hashes, indices, assets, runtime/native identities and inference-source
hashes before combining attempts. Archive validation may refine the reported
scope; locating the first nonfinite operation requires evidence absent from
this traceback. Review scale results before deciding Phase 3 routing, reusing
the existing diagnose reference. No model code change or local GPU run.

## 2026-10-05 - Shear scale attempt-0004 ingested and validated

[Run] At the user's request, copied the five newest Downloads files (four
Shear arm ZIPs and phase_manifest.json) unchanged to
`result/modelnet40_c/gsd_guidance_composition_v1/scale/attempt-0004/`.
Source/destination SHA-256 matches; existing user edits and raw results are
preserved. Colab commit `5b21382a9c0cb5e3572d383f11a8446e45cb12f0`.
All four arms and the phase manifest are complete. ZIP CRC/path/schema,
internal artifact hashes, phase/arm identities, finite logits/diagnostics,
CSV/prediction counts,64 indices and64x5 actual steps pass. Within this
attempt all four arms share prepared-input/runtime/assets/draw identities.
Each arm has256 nonterminal observations after excluding timestep0.

| Spectral coefficient | Correct/64 | Accuracy (%) | Delta vs0 (pp) | Corrected/broken vs0 |
|---:|---:|---:|---:|---:|
| 0 | 47 | 73.4375 | 0 | 0/0 |
| 1 | 49 | 76.5625 | +3.1250 | 2/0 |
| 100 | 47 | 73.4375 | 0 | 1/1 |
| 1000 | 46 | 71.8750 | -1.5625 | 1/2 |

[Run/Inference] All four arms have0/256 guidance/DDIM ratios>2; respective
maxima are .299941/.299966/.300936/.397509. Nonterminal median weighted
local spectral/SCD ratios at1/100/1000 are .10166/10.08685/94.38713%; style
ratios .12006/11.43351/105.81907%. Stronger gradients change predictions
without improving this Shear subset. Gradient smallness alone is therefore
insufficient at this scope; weight1 is only an observed single-seed pilot
leader, not an optimum. Its paired bootstrap95% interval versus0 includes
zero ([0,7.8125]pp,2,000 resamples over64 indices). No larger scale nominated.

[Run/Limit] Cross-attempt audit finds identical locked settings, indices,
common model/config/data hashes and seven inference/preparation source hashes;
runner/protocol source hashes differ. Python/Torch/CUDA/GPU/platform fields
match, but Chamfer, Chamfer3D and PointNet2 extension binaries differ.
Diagnose Shear actual prepared-input hash differs despite identical draw
keys. Old C_SCD/C_SUM each score48/64, with three prediction differences
against new SCALE_0/SCALE_1 respectively. These controls are not paired
reusable; no attempts were pooled. Old scale attempt-0001 lacks completed
Shear preparation evidence. Empty arm stdout files and compact environment
records limit trace-level provenance; full console logs were not supplied.

[Decision/Open] Preserve the archived Background100 nonfinite result and
user-reported Background1000 failure;1000 remains excluded from replication
even though Shear1000 passes its recorded stability gate. The five supplied
files contain no Background1000 attempt manifest/bundle; request that ZIP.
Routing remains a separate mechanism pilot, but Phase3's control-reuse gate
is unresolved for the new runtime/prepared inputs. Use the existing diagnose
evidence without rerunning diagnose; restore demonstrable compatibility or
explicitly scope minimal new matched controls before launch. No new GPU run
or inference-code change. A matched repeated-seed accuracy benefit would be
needed to overturn this pilot-only no-promotion decision.

Derived script, full audit hashes, analyzer output, uncertainty and report:
`result/modelnet40_c/gsd_guidance_composition_v1/analysis_20261005_shear/`.

## 2026-10-05 - Background SCALE_1000 attempt-0005 manifest ingested

[Run/User report] The user supplied `Downloads/phase_manifest (1).json`,
copied byte-for-byte to
`result/modelnet40_c/gsd_guidance_composition_v1/scale/attempt-0005/phase_manifest.json`.
SHA-256 source/destination agrees:
`a21d2a2d9638b228b176bbf39ef75ac5e27a3872c4db92b6119c7cbd350310d7`.
It identifies scale attempt-0005 on Colab commit
`5b21382a9c0cb5e3572d383f11a8446e45cb12f0`, Background, seed0,
SCALE_1000 only. Phase status is `partial`, execution status
`finished_with_arm_failures`; the failure is `FloatingPointError:
GSD nonfinite gradient`. Its `completed_indices` is empty and `bundle_path`
is null. No per-arm ZIP, prediction, diagnostics, or accuracy was produced.
The manifest records input hash
`a52b838bb8b8492c1bed70ebb9ede531d3d801ec7b36854823a937dc7cb0bd6f`, but
without a completed arm this is not sample-level failure localization.

[Inference/Decision] This repeat reproduces the Background/SCALE_1000
nonfinite failure and independently satisfies the predeclared instability
gate. It remains excluded from replication; do not run it again. No root
cause is established: the generic gradient check does not say local/style,
sample, step, NaN/Inf, or which backward operation first became nonfinite.
The earlier Background/SCALE_100 failure remains separate evidence. Preserve
Shear attempt-0004's validated results; no pooled/complete four-corruption
scale score follows from these artifacts.

[Open] Only an available raw Colab traceback/log could add execution detail;
the attempt manifest itself cannot. Phase3 routing remains gated on resolving
diagnose-control runtime/prepared-input mismatch as recorded above. No
inference code change or local model execution.

## 2026-10-05 - Hard-v1 block-routing pilot attempt-0001 ingested

[Run/Code] Validated `result/modelnet40_c/gsd_guidance_composition_v1/routing/attempt-0001/`.
Phase manifest is complete on commit `5b21382a9c0cb5e3572d383f11a8446e45cb12f0`;
all16 arm ZIPs pass the repository analyzer, comprising four complete paired
blocks (Gaussian/Impulse/Background/Shear, first64 indices, seed0). No arms
were reused from diagnose. Exact archive, prediction, count, diagnostic and
paired-transition output is in `analysis/analysis.json`; interpretation is in
`validation.md`.

[Run] Per-corruption correct counts and four-corruption equal-weight macro:

| Arm | Gaussian | Impulse | Background | Shear | Macro (%) |
|---|---:|---:|---:|---:|---:|
| R_S0 (local SCD, style off) |45/64|38/64|34/64|47/64|64.0625|
| R_SG (local SCD, style spectral) |46/64|40/64|33/64|48/64|65.2344|
| R_G0 (local spectral, style off) |46/64|41/64|14/64|46/64|57.4219|
| R_GS (local spectral, style SCD) |45/64|38/64|23/64|46/64|59.3750|

[Run/Inference] Primary `R_SG-R_S0` deltas are +1.5625/+3.1250/-1.5625/
+1.5625 pp (Gaussian/Impulse/Background/Shear), macro +1.1719 pp; paired
transitions correct4 and break1 of256 corruption-example rows. Per-corruption
paired 95% bootstrap intervals include zero at or touch zero: Gaussian
[0,6.25], Impulse [0,7.8125], Background [-4.6875,0], Shear [0,4.6875] pp.
Reverse `R_GS-R_G0` is -1.5625/-4.6875/+14.0625/0 pp, macro +1.9531 pp;
its improvement is Background-concentrated, with Gaussian/Impulse losses.
Cross-corruption object correspondence is unverified; no pooled bootstrap.
One seed and64 examples/corruption are development-only evidence.

[Run/Mechanism] On R_SG nonterminal observations with valid nonzero style
gradients, negative style SCD/spectral cosines occur on Gaussian96/256,
Impulse115/256, Background1227/2176 and Shear80/256 (31.25-56.4%). This
meets the registered condition to consider the conditional style-projection
pilot; conflict frequency alone is not evidence of accuracy harm or repair.

[Run/Limit] Routing references the complete diagnose manifest from commit
`2acd05a2ec5f282ef3d9d1d51442ac1d8dbd448b`, but its runtime fingerprint
`0ec676...` differs from routing `088dc8...`; native extension and actual
prepared-input hashes also differ. Every route arm record has `reused:false`.
Thus no direct paired comparison to old C_SCD/C_SPEC/C_SUM is valid. R_SG's
positive aggregate versus its same-run style-off anchor is a routing-specific
pilot signal, not promotion versus ordinary SCD.

[Decision/Open] The next bounded mechanism pilot is Phase4 projection:
P_SUM/P_PC/P_NORM on the same first64 indices, only to test projected style
direction against additive style guidance and its norm control. This pilot
cannot establish practical improvement against C_SCD. Resolve a compatible
C_SCD comparator before any replication. Do not rerun diagnose; no additional
full-set or scale experiment is warranted from this pilot alone. User runs
Colab GPU; no local model inference was performed during ingestion.

## 2026-10-05 - Conditional style-projection pilot attempt-0001 ingested

[Run/Code] Validated `result/modelnet40_c/gsd_guidance_composition_v1/projection/attempt-0001/`.
The manifest is complete on commit `5b21382a9c0cb5e3572d383f11a8446e45cb12f0`;
12/12 arm ZIPs pass repository validation: P_SUM/P_PC/P_NORM on Gaussian,
Impulse, Background and Shear, seed0, first64 indices. All four paired blocks
share actual prepared inputs and runtime/config/assets within this phase.
Derived counts/transitions/bootstrap are in `analysis/analysis.json` and the
validation report is `validation.md`.

[Run] Four-corruption equal-weight accuracy is P_SUM67.5781%, P_PC68.3594%,
P_NORM67.1875%. P_PC-P_SUM is +.78125 pp (2 net correct rows/256), with
per-corruption deltas Gaussian0, Impulse+1.5625, Background+1.5625, Shear0.
P_PC-P_NORM is +1.171875 pp (3 net correct rows/256), with deltas Gaussian
-1.5625, Impulse+3.125, Background+4.6875, Shear-1.5625 pp. Per-corruption
paired bootstrap intervals include/touch zero: P_PC-P_SUM Gaussian[0,0],
Impulse[-3.125,6.25], Background[-6.25,7.8125], Shear[0,0]; P_PC-P_NORM
Gaussian[-4.6875,0], Impulse[0,7.8125], Background[0,10.9375],
Shear[-4.6875,0]. No pooled cross-corruption interval: object correspondence
is unverified. One seed/64 examples is exploratory.

[Run/Mechanism] Among valid nonzero style gradients on nonterminal P_PC
observations, negative cosine counts are Gaussian100/256, Impulse115/256,
Background1589/2176 and Shear71/256; none of these projection updates was
skipped. P_PC changes predictions versus P_SUM but net accuracy gains only
two rows; against P_NORM it gains three net rows. The norm-control trajectory
matches projected norm at its own state, so actual norm sequences may diverge.
Frequent conflicts and active projections do not establish useful accuracy
repair.

[Run/Limit] Projection and routing share runtime fingerprint
`088dc88dba75449d401d3cc65f5b8558ba1156c0e1174782afa0267d28e1ca00`, source,
native identities, indices and preparation keys, but actual prepared-input
hashes differ on every corruption. Do not combine with R_S0. Diagnose
C_SCD/C_SPEC/C_SUM remain incompatible by runtime/native/prepared-input
identity. No matched ordinary C_SCD practical comparator is available.

[Decision/Open] Do not select P_PC for replication from this pilot; per-cell
paired intervals include/touch zero and effects are mixed. Stop projection
accuracy work here. A practical method claim needs a same-runtime/same-input
block containing C_SCD, but no such GPU run is selected now. Do not repeat
completed scale, diagnose, routing or projection cells. No inference code
change or local model inference during ingestion.

## 2026-10-05 - Frequency Cutoff (M_max) vs. Corruption Type Analysis
[Inference] A deep dive into the per-corruption results between `M_max=800` (64.53%) and `M_max=1800` (64.50%) revealed a critical theoretical confirmation of the Graph Spectral method:
1. **Geometric/Structural Corruptions:** `M_max=1800` performs consistently better on corruptions that alter geometry but don't add random points (e.g., `distortion_rbf`: 63.17% vs 62.03%, `shear`: 62.93% vs 62.36%, `density`, `occlusion`). Including high-frequency bands (even with tiny weights) helps preserve fine structural details.
2. **Noise/Outlier Corruptions:** `M_max=800` performs consistently better on corruptions that inject noise or add points (e.g., `background`: 60.09% vs 59.81%, `impulse`: 79.01% vs 78.77%, `gaussian`). Cutting off the high-frequency spectrum entirely makes the model robust against confusing pure noise with structural information.
[Decision] This proves `M_max` acts as a direct dial controlling the model's trade-off between structural detail retention and noise filtering, rather than just being an arbitrary performance limit. `M_max=800` remains the robust default since additive noise is common, but adaptive frequency filtering per-corruption is theoretically possible.


## 2026-10-05 - GSD pilot gate review and proposed control completion

[Run] Reviewed existing routing/projection manifests and derived analyses at
`result/modelnet40_c/gsd_guidance_composition_v1/{routing,projection}/attempt-0001/`.
Both phases are complete (16/12 ZIPs), commit
`5b21382a9c0cb5e3572d383f11a8446e45cb12f0`, seed0, four corruptions,64 indices.
R_SG-R_S0 is +1.171875pp; P_PC-P_SUM is +0.78125pp (5 corrected/3 broken)
and P_PC-P_NORM is +1.171875pp (5 corrected/2 broken). These are exploratory
within-phase effects. Corrected the projection report's conflict-frequency
lower endpoint: Shear71/256 is27.734375%, not31.25%.

[Inference correction] The earlier decision to stop projection solely on
intervals touching/including zero was stronger than the registered Phase4
gate. That gate requires positive aggregate change versus C_SCD and both
projection controls, without a pilot significance threshold. Two contrasts
pass; C_SCD is absent. The gate is unevaluated, not demonstrated to fail.
This entry supersedes the earlier permanent-stop inference while preserving
its historical record. No reliable method benefit or replication selection
is claimed.

[Run/Code/Open] Routing/projection have equal runtime/source/native identities
but different actual prepared-input hashes in all four corruptions. Diagnose
C_SCD also has incompatible native/runtime identity. Cause and magnitude of
tensor differences remain unknown. Only aggregate input hashes were archived;
a standalone new C_SCD run cannot guarantee the earlier prepared states.

[Inference/Plan] Propose explicit runner support for one shared-preparation
C_SCD/P_SUM/P_PC/P_NORM block: first64 indices, seed0, four corruptions,
1,024 classifications. Re-evaluating the three projection conditions is
necessary for this missing comparison; it is a scoped proposal, not a GPU
launch. P_PC is prioritized for completing its two positive mechanism
contrasts, not by comparing unmatched absolute routing/projection accuracy.
If all three mean contrasts are positive, freeze one candidate and use the
original next256/seeds0-2 Phase5 gates (12,288 classifications). If a complete
block fails an accuracy contrast, do not promote projection. No scale retry,
diagnose/smoke repeat, new hyperparameter grid or local GPU run is planned.
Background100 and1000 failures remain separate instability evidence.

Full protocol, dependencies, acceptance criteria and implementation handoff:
[gsd_pilot_review_action_plan_20261005.md](gsd_pilot_review_action_plan_20261005.md).
No inference code changed and no tests/model inference ran in this review.


## 2026-10-05 - Matched projection control-completion runner implemented

[Code] On branch `gsd-smooth-spectrum` at base HEAD
`5b21382a9c0cb5e3572d383f11a8446e45cb12f0`, added the opt-in
`control_completion` phase. It fixes C_SCD/P_SUM/P_PC/P_NORM, the locked first64
indices, seed0 and four pilot corruptions. The existing runner prepares each
batch once and runs all arms sequentially with cloned common inputs. No old
phase arm is reused. Each arm identity records per-batch SHA-256 hashes for
input points, shape/local latents, style, noise, timesteps, alpha-bar and the
scheduler config. The analyzer now treats those component hashes as part of
paired identity and avoids counting both a retained arm directory and its ZIP.

[Verification] `py_compile` passed for the four touched Python files. A local
plan-only `build_plan` preview returned four paired blocks, four arms,64
indices, seed0, no reference manifest, and1,024 classifications. No automated
tests or GPU inference ran. No user files were staged or committed.

[Open/Run] Updated sources are local and must be uploaded into the Colab clone
before the new preview/execution cells. The user executes one four-arm block
(16 archives). Then download the full attempt ZIP with manifest, bundles,
analysis and console log. Accuracy gate remains positive equal-corruption mean
versus each of C_SCD, P_SUM and P_NORM; a positive pilot only permits the
registered next256/three-seed replication.

Implementation and separate Colab cells:
[gsd_pilot_review_action_plan_20261005.md](gsd_pilot_review_action_plan_20261005.md)
and [Colab phase handoff](colab_gsd_block_routing_20261004.md).


## 2026-10-05 - Matched projection control completion attempt-0001 ingested

[Run/User supplied] The user supplied `C:/Users/batuo/Downloads/attempt-0001_control_completion.zip`.
It passes ZIP CRC/safe-path checks. An unchanged copy is stored at
`result/modelnet40_c/gsd_guidance_composition_v1/control_completion/attempt-0001_control_completion.zip`;
source and copy SHA-256 are both
`b283afd09b499295dcdd306648d701e3ff6a343fc1fda1bfd1b1667e748b16e1`.
It extracts to `control_completion/attempt-0001/`.

[Run] Manifest is complete, phase `control_completion`, seed0, first64 indices,
four corruptions, commit `86fb15544f1a82a31afccd99427bb39f3a3c53e4`.
All16 arm archives validate; there are four complete paired blocks, no partial
or failed arms. All four arms share exact prepared-input/component, index,
runtime and configuration identities within each corruption. All nine
recorded inference-source hashes match the recorded commit. Step logs cover
all64 samples:320 rows/arm for each five-step corruption and2,240 rows/arm
for35-step Background. Local analysis is separate from the raw ZIP at
`control_completion/attempt-0001/analysis_ingested/analysis.json` and
`validation.md`.

[Run] Four-corruption macro accuracy is C_SCD67.1875%, P_SUM68.3594%,
P_PC69.53125%, P_NORM67.578125%. P_PC paired deltas are +2.34375pp versus
C_SCD (7 corrected/1 broken), +1.171875pp versus P_SUM (5/2), and +1.953125pp
versus P_NORM (6/1). Per-corruption P_PC deltas (Gaussian/Impulse/Background/
Shear) are +1.5625/+4.6875/+4.6875/-1.5625pp vs C_SCD,
+1.5625/+1.5625/+3.1250/-1.5625pp vs P_SUM, and
+1.5625/+4.6875/+1.5625/0pp vs P_NORM. Every contrast has mixed or null
corruption behavior; per-corruption paired bootstrap intervals touch/include
zero. Cross-corruption object correspondence is unverified, so no pooled
interval is reported.

[Decision/Inference] P_PC passes the registered Phase4 pilot criterion of
positive aggregate mean against C_SCD, P_SUM and P_NORM. Nominate it for the
registered Phase5 development replication: next256 indices, same four
corruptions, seeds0/1/2, retaining all three comparators. This single-seed
pilot does not prove stable benefit or qualify as independent confirmation.
Keep Shear's negative/mixed results visible. Do not start all15 before Phase5
is assessed. Recorded sum of arm runtimes is175.58s; setup/serialization are
outside that sum. Peak GPU allocation is about15.16GB.

## 2026-10-05 - Phase 5 P_PC selection and plan prepared

[Code] On `gsd-smooth-spectrum@fa03d5032a63cd2c283b2f07236f4201fc221de8`, audited `gsd_composition_protocol.py`, `scripts/run_gsd_composition.py` and `scripts/analyze_gsd_composition.py`. The `replicate` phase, frozen selection-manifest schema and P_PC canonical route already exist; no inference source changes were required. The replicate runner requires a `projection` phase reference for a P_PC selection. Keep the final candidate-gate evidence separately tied to `control_completion/attempt-0001`; do not relabel that phase as the selection source.

[Run/Code verification] Generated `result/modelnet40_c/gsd_guidance_composition_v1/replicate/selection_manifest.json` with `make_selection_manifest` and validated it with `validate_selection_manifest`. Frozen selection SHA-256 is `56a256da5b4c5d789f83ce8ea4230b8746ec4f9db242ad22597c436decceaa2d`; candidate P_PC, comparators C_SCD/P_SUM/P_NORM. Pure `build_plan` preview against completed `projection/attempt-0001/phase_manifest.json` resolves branch `gsd-smooth-spectrum`, HEAD `fa03d5032a63cd2c283b2f07236f4201fc221de8`, four corruptions, 256 unique replication indices, seeds0/1/2, 12 paired blocks, exactly48 planned arms and12,288 classifications. No runner CLI, model, CUDA or inference call ran. The preview used the installed local Python3.13/NumPy2.3.2 only as CPU planning code; Colab commands explicitly use conda environment `3dd_tta_env` for NumPy and analysis.

[User report/Scope] User requested Colab execution and did not authorize local GPU inference. No Colab run was launched. I ran no stage/commit/push/reset/delete command. The read-only reflog shows HEAD advancing from `f2a152c` at22:43:45 +0300 to user-authored `fa03d50` (`docs(knowledge): sync research notes`) at22:45:57 +0300 while this task was active; this was not a command issued by this preparation. Preserve that observed commit as-is. Existing user changes and untracked results, including the separate M_max=1800 notes, were not selected or altered; this entry is a separate Phase5 append.

[Open] User must review the preview and start the GPU cell in Colab. Afterward validate the phase manifest, all48 arm ZIPs, ordered indices, eight prepared batches and component hashes per arm, runtime/assets/native identities and all recorded inference-source hashes. Only complete arms in a complete phase can supply the paired accuracy result. Report four corruption means, per-seed deltas and per-corruption uncertainty; no cross-corruption pooled bootstrap because object correspondence is unverified. Evaluate the frozen Phase5 thresholds without tuning. No outcome automatically authorizes `all15`.

[Handoff] Four separate Colab cells and the post-run audit/analyzer/download steps are in `gsd_phase5_colab_handoff_20261005.md`. `knowledge/open_questions.md` keeps execution and result validation open.

## 2026-10-06 - Phase 5 Colab download cell corrected

[User report/Code] The user reports that Phase 5 post-run validation succeeded for48 complete arm ZIPs across12 paired blocks, and `analyze_gsd_composition.py` wrote `replicate/attempt-0001/analysis/analysis.json`. Packaging then failed at `from google.colab import files` because it ran under `%%bash` in a subprocess without the notebook's `google` module. This is an output-transfer failure after analysis, not an inference or artifact-validation failure.

[Code] The first documentation correction separated bash packaging from the notebook-kernel download. The user clarified that they need the entire post-run cell fixed. The current Cell4 is a normal Python notebook cell: it invokes audit/analyzer as `conda run` subprocesses, then packages and calls `google.colab.files.download` in the notebook kernel. This fixes the process-boundary cause without rerunning inference. Remote Colab data was not available to this workspace, so ZIP creation/download was not executed locally.


## 2026-10-06 - Phase 5 P_PC replication attempt-0001 validated

[Run/User supplied] Raw ZIP `result/modelnet40_c/gsd_guidance_composition_v1/replicate/attempt-0001.zip`, 44,022,540 bytes, SHA-256 `028d31bec666bf0bd0e4427e7a64799ade78f2b3f3eb2e283b0285a6ed1e3a29`, is retained unchanged. All51 archive entries pass CRC/safe-path checks and match fresh extraction. Derived audit, recomputation and report are separate in `replicate/attempt-0001/analysis_ingested/`.

[Run] Phase and execution status complete:48 complete arm ZIPs,12 paired blocks, zero partial/failed arms, next256 locked indices, seeds0/1/2, Gaussian/Impulse/Background/Shear,12,288 classifications. Fixed config, canonical arm routes, index/label/prediction/logit counts, artifact hashes and sample-step coverage validate. All four arms share eight prepared batches per block; component hashes, reconstructed aggregate input hashes and derived RNG keys match. Phase/config/runtime fingerprints recompute exactly. Recorded assets/native/runtime match across arms and the earlier control-completion pilot. Original tensor/model/native binary bytes are absent here, so their recorded hashes cannot be independently remeasured locally.

[Run/Code] Colab records `gsd-smooth-spectrum@86fb15544f1a82a31afccd99427bb39f3a3c53e4`, rather than preparation HEAD `fa03d5032a63cd2c283b2f07236f4201fc221de8`. All nine inference-source hashes match the run commit, current HEAD and LF-normalized working files; the analyzer is also unchanged. Runtime is Python3.8.20/torch2.1.2+cu121/CUDA12.1/A100-SXM4-80GB using `3dd_tta_env`. The local NumPy-only audit reproduces Colab counts and decisions;18 floating fields differ by at most1.78e-15. Both analyses and exact roundoff differences are retained. No inference ran locally.

[Run] Equal-corruption macro mean +/- sample SD across seeds: C_SCD65.104167 +/-0.203288%, P_SUM65.332031 +/-1.184019%, P_PC65.950521 +/-0.298345%, P_NORM65.266927 +/-0.056382%. P_PC-C_SCD seed deltas are +0.683594/+0.976562/+0.878906pp, mean +0.846354pp (SD0.149172). P_PC-P_SUM mean +0.618490pp (SD1.368350), P_PC-P_NORM +0.683594pp (SD0.292969). P_PC loses to P_SUM in seed0 (-0.78125pp). P_PC corrects80/breaks54 vs C_SCD,79/60 vs P_SUM and73/52 vs P_NORM across all recorded predictions.

[Run/Decision] Every unchanged Phase5 development criterion passes: mean vs C_SCD +0.846354 >=+0.2pp; all three seed differences positive; Background +2.083333 >=-1pp; mean vs both P_SUM and P_NORM positive. The pilot direction replicates at this scope with a smaller mean effect than the first64/seed0 pilot (+2.34375pp). This is not statistical proof, independent held-out confirmation or automatic all15 promotion. No new run, tuning, stage, commit or push was performed.

[Run/Inference] P_PC-C_SCD per-corruption deltas and95% paired intervals (pp): Gaussian0 [-1.1719,+1.3021], Impulse+0.2604 [-1.0417,+1.6927], Background+2.0833 [0,+4.2969], Shear+1.0417 [+0.1302,+2.0833]. Intervals use2,000 per-corruption bootstrap resamples, clustering three seed repeats within original index. Cross-corruption correspondence is unverified; no pooled object bootstrap. Mechanism-contrast intervals all touch/include zero; Impulse P_PC-P_NORM is negative. P_NORM matches the hypothetical projection norm at its own state, not identical norms along diverging trajectories. Thus the favorable aggregate controls do not establish a unique directional causal explanation.

[Run] Diagnostics contain153,600 timestep rows, verified against256 examples per arm at5/35 steps; these are not additional accuracy samples. Nonterminal P_PC style conflict rates are43.39% Gaussian,50.07% Impulse,70.63% Background and29.72% Shear; no style projection skipped. Sum of recorded arm runtimes2118.41s excludes setup/shared preparation/packaging; peak allocation15185.17MiB. The existing analyzer's `total_seconds` aggregate is empty due to its field lookup; cost above is computed directly from raw `total_runtime_seconds`. No production-source change was made.

[Open] Generalization beyond these four development corruptions and causal separation of direction/norm effects remain unresolved. A provenance/pairing error would invalidate this acceptance; broader separately authorized evaluation could contradict a general benefit claim. Keep the completed pilot/replication and Background SCALE_100/1000 nonfinite failures; no repeats or optimum-scale claim follows. Separate user M_max=1800 notes remain untouched.

[Evidence] [Full validation, paired tables and fixed gate decision](../result/modelnet40_c/gsd_guidance_composition_v1/replicate/attempt-0001/analysis_ingested/validation.md); machine-readable `phase5_audit.json`, `analysis.json`, `colab_comparison.json` and reproducible offline scripts in the same derived directory.


## 2026-10-06 - Phase 6 all15 preparation explicitly authorized

[User report/Decision] After reviewing the successful Phase5 result, the user authorized preparing the P_PC versus matched C_SCD full15 evaluation and requested runnable Colab cells with reliable download handling. Scope:15 corruptions,2468 indices each,seeds0/1/2,45 paired blocks,90 arm ZIPs,222120 classifications. No new model/algorithm setting, pilot repeat or Background100/1000 retry is included. Full-test-set development performance evaluation; mechanism contrasts remain limited to Phase5.

[Code] Added `scripts/gsd_all15_colab.py` and `knowledge/gsd_phase6_colab_handoff_20261006.md`. Existing runner/protocol/inference sources already support all15 and remain unchanged. The helper validates the accepted Phase5 reference ZIP/manifest, creates a separate relocated reference manifest pointing at original arm ZIPs, freezes a new selection (source `replicate`, P_PC, C_SCD), and calls pure `build_plan`. New selection SHA-256 is `33e39ba3f601451122581fe335fd0810704c87f6abae42b4b3c7e75e857e29b7`. Old raw and selection manifests are retained unchanged.

[Run/Code verification] CPU preview at preparation HEAD `fa03d5032a63cd2c283b2f07236f4201fc221de8` confirms45 blocks/90 arms/222120 classifications,78 batches per block with last batch4. No all15 attempt directory or inference was created. Python3.8 helper syntax and all four cells' embedded Python parse. Exercised packaging on the existing Phase5 artifact: all51 original entries and48 nested ZIPs match byte-for-byte, CRC passes; evidence is `result/preparation/gsd_all15_20261006/packaging_verification.json`. This is packaging verification, not a new accuracy run or a live browser download check.

[Code] Post-run audit rejects partial/failed phases as complete accuracy, verifies all90 arm bundles, indices, shared components/RNG keys, config/runtime/assets/native/source identities and sample-step coverage, and runs the existing analyzer in `3dd_tta_env`. Separate derived postrun directories preserve supplied raw analyses. Even audit/analyzer failure leads to a clearly named UNVALIDATED archive of available raw files. Only byte-identical extracted copies of ZIP members are omitted; incomplete/divergent files remain. Unique archive/receipt names, CRC and SHA-256 checks avoid selecting stale packages. `google.colab.files.download` runs only in the notebook kernel; browser failures retain the verified ZIP for manual download.

[Run/Inference] Three historical full-screen SCD ZIP configs lack the current composition prepared-input/component identity contract; no prior full all15 composition attempt is present. New same-process paired C_SCD is necessary for this newly authorized P_PC comparison; other archived baselines remain descriptive controls.

[Open] User-run Colab execution and subsequent complete artifact ingestion remain pending. Frozen reporting: macro15 primary; macro14, Background, per-corruption and per-seed differences, sample SD, paired uncertainty, runtime/memory. No automatic outcome claim or post-result tuning. Existing dirty user notebook, result files and M_max notes are excluded from staging/commit/push.


[Code/Git verification] Phase6 helper and new handoff only were committed as `3c80105c828245a31aaa3dec4af22fd565f4a718` (`feat(gsd): add all15 Colab handoff`) and pushed to `origin/gsd-smooth-spectrum`. Read-only `git ls-remote` confirms the exact remote commit. Default `.git/index.lock` access was denied; the scoped Git operations succeeded with approved escalation. User notebook, existing knowledge edits, M_max notes, raw results and local derived artifacts were not staged or committed.


## 2026-10-06 - Phase 6 Cell1 Colab dirty-tree blocker corrected

[User report/Code] The first Phase6 Cell1 aborted on any tracked Colab change (`git diff --quiet`) before synchronization or environment checks. This was overly broad; it could block harmless notebook edits. Replaced it in `gsd_phase6_colab_handoff_20261006.md`: fetches commit objects only (no checkout/pull/reset/stash), installs just the pinned helper while preserving a differing helper copy, checks the nine Phase5 inference-source files against run commit `86fb155`, then checks `3dd_tta_env` and assets. It prints the current branch/status and stops with per-file hashes only if an inference source differs. The user Colab state and the original erroring tracked files remain untouched.

[Code verification] Re-parsed all four documented cells and embedded Python bodies; all parse. The inference helper remains commit `3c80105` unchanged. No inference was started in Colab or locally by this fix.


## 2026-10-06 - Phase 6 Colab helper placement fixed

[User report/Code] On retry, Colab fetched successfully but the first cell failed writing `scripts/gsd_all15_colab.py` because the existing checkout has no `scripts/` directory. Avoid creating files inside this dirty checkout. The latest Cell1 creates a detached worktree at the pinned Phase6 commit under `/content/3DD-TTA-phase6`, links read-only source data/checkpoints/compiled Chamfer and the shared result tree, verifies all nine inference files against Phase5 commit `86fb155`, and checks `3dd_tta_env`. Cells2-4 now use the isolated workspace; output paths are shared through the result-directory symlink. The finalize audit accepts detached provenance (empty branch name), while requiring exact commit-bound source hashes. No reset, pull, checkout or source overwrite is done to the user's original tree.

[Code verification] All four documented cells and embedded Python blocks parse; user-reported first-cell failure has been traced to the absent parent directory. No GPU run was launched. Isolated worktree creation/symlinks and live Colab remain to be exercised by the user in Colab.

[Code/Git verification] Isolated workspace helper changes were committed only with the Phase6 helper/handoff as `32a6c6b50f69e9236b66c2ecc7c4d219f7e1077b`. Cell1 is pinned to that commit. Existing user notebook and knowledge edits remain unstaged.


## 2026-10-07 — Phase 6 all15 independent audit (run completed 2026-10-06)

[Run] Raw `result/modelnet40_c/gsd_guidance_composition_v1/all15/attempt-0001_all15_validated_20261006T201838Z-796974.zip`
is unchanged:479306228 bytes, SHA-256
`c0d4aedffc03379dbf7ccd5fc0d0154c57230ef9496de1e1d948e282572b62c2`.
Recomputed outer CRC/safe paths and all90 inner ZIP CRCs/ten-file inventories,
artifact hashes, finite40-class logits/argmax, indices, counts, CSV schemas,
manifest/config identities and diagnostic coverage.45 complete matched blocks,
90 complete arms,222120 classifications; no missing/duplicate/partial/failed arm.
There are222120 graph rows and1554840 sample-step rows, not additional accuracy
samples. All15 uses ordered0-2467, not the shuffled Phase5 next256 list.

[Run/Code] Run and ingestion HEAD are
`gsd-smooth-spectrum@c18926ff7751ed9023313869229f5d4dffe218be`.
All nine inference-source identities match that commit and Phase5's86fb155
Git bytes. Six working files match raw; main_3dd_tta.py,run_baseline.py,tta.py
match after CRLF-to-LF only. Frozen selection recomputes to
`33e39ba3f601451122581fe335fd0810704c87f6abae42b4b3c7e75e857e29b7`.
Phase5 reference ZIP SHA028d31...1e3a29 matches; its bundled relocated manifest
differs only in96 storage-path fields. All3510 batch component/state/noise
identities and preparation/classification draw keys agree between paired arms.
Runtime/assets/native identities are constant within Phase6. Three native
binary hashes differ from Phase5; no cross-phase common-state claim is made.

[Run/Code/Open] Handoff Cell1's full pin32a6c6b50f69e9236b66c2ecc7c4d219f7e1077b
is unavailable in local Git; history records32a6c6baa3d1228c75712e799c78ac65bef441e0.
The actual preview/log/manifest consistently use c18926f and /content/3DD-TTA,
not the documented detached /content/3DD-TTA-phase6. This documentation/setup
deviation does not imply an inference-source mismatch. Original tensor/data/
checkpoint/binary bytes are absent from the ZIP. kNN's recorded hash covers
__init__.py, not a compiled kNN binary; full package/dirty-state/determinism
inventory is unavailable.90 empty arm stdout files are supplemented by the
shared execution log; completion is established from artifact coverage.

[Run] Macro15 mean +/- sample SD: C_SCD63.974428 +/-0.209487%,
P_PC64.011345 +/-0.241410%. Paired deltas by seed0/1/2:
-0.002701/+0.056726/+0.056726pp; mean +0.036917 +/-0.034310pp.
Macro14 excluding Background: +0.017365 +/-0.053130pp; Background:
+0.310643 +/-0.244235pp.6 corruption means positive,8 negative,1 zero.
All per-corruption95% intervals include zero.20,000 per-corruption paired
bootstrap resamples cluster all three seed repeats inside original index;
no pooled cross-corruption or macro object interval. The original analyzer's
2000-resample method was also replayed unchanged. Counts:1464 corrected,
1423 broken,5822 disagreements; net41 correct among111060 prediction pairs.

[Run/Inference] Phase5's +0.8464pp and Background +2.0833pp are retained at
their four-corruption/next256 scope. The all15 effect is much smaller and has
mixed seed directions; a broadly stable gain is not supported. This is full
test-set development performance, not independent confirmation, equivalence,
automatic promotion or full-scope proof against P_SUM/P_NORM. No new outcome
threshold or algorithm tuning was introduced. Background100/1000 nonfinite
failures and the separate M_max=1800 research record remain unchanged.

[Run/Code] Packaged audit/counts/transitions agree. Local Python3.13/NumPy2.3.2
CPU replay uses the unchanged commit-bound analyzer calculation code with a
documented streaming I/O adapter after independent validation; local conda/
3dd_tta_env was unavailable.20 float fields differ by <=5.55e-16, no substantive
analysis difference. Existing analyzer total_seconds is empty due to a field
lookup error; raw manifest totals are C_SCD13544.839s and P_PC13629.588s,
peak15376.960MiB. Shared preparation640.756s is counted once; graph is within
sampling. These are instrumented-suite timings, not plain standalone SCD cost.

[Evidence] [Dated report](../result/modelnet40_c/gsd_guidance_composition_v1/all15/analysis_20261006_independent/validation_20261007.md), all45 per-seed count/accuracy rows,
15 corruption mean/SD/interval rows, code/artifact audits and replay receipts
are in `all15/analysis_20261006_independent/`. Raw ZIP rehashed unchanged.
Only derived outputs and dated Phase6 knowledge additions were made; pre-existing
tracked changes/notebook, untracked user artifacts and M_max notes were preserved.
No GPU/model inference, reset/clean/stage/commit/push or new test suite was run.
This later result supersedes the preceding preparation/pending-output statements
without deleting their history.


## 2026-10-07 ? User sets all15 accuracy as the immediate priority

[User decision] The user prioritizes +1?2 absolute percentage points in all15
macro accuracy as the intended empirical foundation of a paper and expresses
disappointment with the style results. Treat this as the forward research
objective; do not substitute additional mechanism-only ablations for that goal.
The target does not alter any registered Phase5/6 interpretation threshold.

[Run/CSV-only] Read the existing standalone eval_results.csv files under
result/modelnet40_c/gsd_smooth_optimal/ and gsd_smooth_optimal_1800/. Fifteen-row
equal-weight means recompute to64.532684% (M800) and64.505672% (M1800). These
directories contain only CSVs; they do not supply the full manifests, seed
replication or matched SCD control required to call the differences verified
method gains. Their historical notes refer to the separate
gsd-tta-smooth-integration branch, B70, beta2/weight1.17. Preserve that branch
and its notes; no configuration/result was changed or pooled with Phase6.

[Inference/Proposal] Stop prioritizing additional P_PC/style variants or
routing reruns after the near-zero all15 result. First locate existing exact
source/config/provenance and comparator evidence for the higher descriptive
smooth-branch score; its corruption pattern can identify the next concrete
accuracy hypothesis, but cannot justify label-based corruption-specific
selection. Current C_SCD63.974428% implies a same-protocol target near65?66%;
this is an aspiration, not an established achievable effect. +1?2pp represents
roughly370?740 net extra correct predictions per37020-example seed.

[Code/Scope] Context c18926ff7751ed9023313869229f5d4dffe218be,
gsd-smooth-spectrum; separate smooth-integration branch exists in another
worktree. Only read-only inventory/CSV arithmetic and these dated knowledge
additions were performed. No GPU/model inference, new run, source edit,
reset/clean/stage/commit/push.


## 2026-10-07 - Accuracy branch audit completed; bounded next candidate

[Run/Code] Read the separate smooth-integration worktree at5c3ed883 and
recomputed three CSV means: multiband64.386817%, M80064.532684%,
M180064.505672%. Seven tracked sources match that HEAD after CRLF
normalization, but CSV executed-source identity remains missing. M800
versus Phase6 C_SCD is an unmatched descriptive+0.558256pp, with large
Impulse/LiDAR gains and Shear/Distortion losses. No same-host SCD-only
result was located; a launcher for a different entry point is not evidence
that this control ran. The October3 inventory has144 archives, zero normal10.

[Inference/Proposal] Park further style/projection variants. Propose one
current-host SCD candidate: normal10/Background35 versus5/35, other settings
fixed, all15 development coverage and seeds0/1/2. This changes starting noise
strength as well as update count; no +1-2pp improvement is promised. The
completed SCD-off Background step scan does not answer this question.
No GPU run or implementation was performed. Details, limits, commands and
prospective action sequence: [accuracy branch audit](gsd_accuracy_branch_audit_20261007.md).
Historical M_max1800 and failed Background100/1000 records remain intact.


## 2026-10-08 - User identifies legacy command; smooth-v2 restored locally

[User report] The64.532684% result used origin/gsd-tta-smooth-integration
and eval_gsd_tta_v2.py with B70, spectral1.17/SCD1, M800/beta2,
gamma=eta=.01, lambda.95, normal10/Background30. This resolves the earlier
missing-command question; exact historical commit, seed and build identities
remain unrecorded. The user requests porting this structure into the current
branch and testing it, superseding the proposed normal10/Background35-only
next action. No parameter sweep is authorized or launched by this restoration.

[Code] Main basec18926f; locally available origin source5c3ed883. Restored
exact graph_spectral_v2.py/tta_gsd_v2.py plus eval_gsd_tta_v2.py with explicit
legacy eval modes and an auditable execution shell. Current calibrated smooth
uses normalized eigenvalues/all modes; legacy uses raw eigenvalues/M800,
stronger symmetric-degree filtering, isolate penalty/jitter, updated decoder,
DDIM final-alphaFalse and10/30 steps. These differences are not all bugs.

[Code/CPU tests] 51 tests passed: source/AST parity, CLI and eval modes,
synthetic graph and gradient math, artifact success/failure counts, existing
GSD regressions. No actual GPU/model execution or accuracy result. Source
overlay/Colab smoke/full cells and remaining native-runtime limits are in
[restoration report](gsd_legacy_smooth_restore_20261008.md). No shared inference
source defaults were edited, no stage/commit/push; user changes and raw results
are preserved. Phase6 raw size479306228 and SHA256c0d4aedffc03379dbf7ccd5fc0d0154c57230ef9496de1e1d948e282572b62c2 rechecked unchanged.


## 2026-10-10 - Mathematical audit and minimal isolate control handoff

[Code/CPU] See `gsd_spectral_math_audit_20261008.md`: self-query KNN retains
self edges, so the legacy full-row degree-zero mask misses self-only vertices.
The minimal opt-in `--isolate_policy offdiag` counts nonzero nonself edges and
applies the existing penalty1000. No arbitrary epsilon, filter, cutoff,
decoder, scheduler, guidance or batch change accompanies it. Legacy stays the
default; `graph_spectral_v2.py` and `tta_gsd_v2.py` preserve the reference core.
Base commit c18926ff7751ed9023313869229f5d4dffe218be; reference
5c3ed88314f1c3d50ab77d17f7c6ba22da59c441; changes remain uncommitted.

[Code/CPU] 89 CPU tests pass, including single-mask source-diff restriction,
self-only vertex penalty, unchanged connected graph, original inference parity,
artifact lifecycle and existing graph/trajectory/composition regressions.
A read-only independent review found no important issue; its suggestion to
hash the optional graph even before import is included. Seven notebook cells
parse; source ZIP passes CRC, source hashes and Python3.8 grammar checks.
Records: `result/modelnet40_c/diagnostics/isolate_control_20261010/`.

[Open/Inference] `scripts/gsd_legacy_isolate_control_20261010.ipynb` schedules
Gaussian/Background two-batch integration checks for each policy, followed by
all15 severity5 full2468/seed0 per policy (74040 full classifications).
Parameters remain the user-reported historical B70, M800, beta2, spectral1.17,
SCD1, gamma=eta=.01, lambda=.95, normal10/Background30. Historical seed/build
identity remains unknown. New runs are seed-controlled, not prepared-input
hash-proven pairs. No CUDA/model inference, broad sweep or new result exists.
A null/negative delta would refute an accuracy benefit in this seed setting;
a positive single-seed delta would still require replication. Test-set
development evidence cannot serve as independent validation or a guaranteed
+1?2pp contribution. Preserve the original64.5327% observation as unmatched.
Raw archives, M1800 notes and failed Background100/1000 records are untouched.


## 2026-10-10 - Authorized Git publication of legacy isolate control

[Code/CPU] User explicitly authorized pushing the new scripts. Commit
12525b8191a2af18aa00eba5dc3129ec2fbcdc0a is verified on
origin/gsd-smooth-spectrum. It adds five runtime files, two CPU test files,
`scripts/gsd_legacy_isolate_git_colab.ipynb` and
`knowledge/gsd_isolate_git_colab_20261010.md`. The notebook continues after
the original notebook's first six code cells; source ZIP upload is no longer
required. Previews, experiments, analysis and packaging run in3dd_tta_env.
89 relevant CPU tests passed freshly; notebook dispatch was mocked and all
expanded conda payloads parse with Python3.8 grammar. Independent review
found no blocker. No local GPU/model run or accuracy evidence was added.
Only the nine new files were committed; prior tracked user modifications and
raw archives remain outside that commit. Older no-push/ZIP-transfer notes
describe the earlier handoff and are superseded for this deployment.


## 2026-10-10 - Colab setup guard corrected from user trace

[User report/Run] After preparation cells1-6, Colab is at HEAD535e48a,
base c18926f is an ancestor, required scripts are tracked, and
`3dd_tta_env` reports CUDA=True on NVIDIA A100. The first handoff cell failed
because Cell4's PointNet2 build changed the tracked generated file
`Pointnet2_PyTorch/pointnet2_ops_lib/build/lib.linux-x86_64-cpython-38/pointnet2_ops/pointnet2_utils.py`; the broad `*.py` dirty-tree guard returned1.

[Code] Cell7 and the repeated launch guard now exclude only that exact generated
helper. Other changed Python sources still fail the guard. The code alteration
is committed/pushed separately; no inference or result archive was produced.


## 2026-10-10 - Legacy isolate control smoke ingested

[Run] User-provided handoff `20261010T114156946419Z_handoff_20261010T114914115459Z.zip` is preserved byte-for-byte at `result/modelnet40_c/legacy_isolate_control/attempt-0001_smoke_seed0/`. Size243729 bytes, SHA-256 `bd1aae3f9c827c5e7f0baf5dab58f1bf1b633cea7220151f82c36328e53c9a18`. Outer ZIP and all four nested arm ZIP CRCs/path inventories validate. Each arm completed two batches/140 indexed examples with finite40-class logits and accuracy counts matching persisted predictions. All are correctly marked partial smoke, not full corruption results.

[Run] Prefix counts: Background legacy89/140 (63.5714%), offdiag91/140 (65.0000%); Gaussian legacy107/140 (76.4286%), offdiag104/140 (74.2857%). By original index, Background had7 corrected/5 broken (net+2); Gaussian0 corrected/3 broken (net-3). Signs differ; these first140-example prefixes do not estimate all15 or full-corruption accuracy and do not support a gain claim. Pair targets, six asset hashes, 226-entry native inventories, external Python sources, model modes and common CLI parameters match. Prepared input hashes were not recorded, so this is not a hash-proven paired-input result.

[Run/Code] Torch2.1.2+cu121, CUDA12.1, NVIDIA A100-SXM4-80GB. Each arm peaks around60.76GiB allocated. The session manifest records commit535e48a while arm configs resolve80931d6; all five declared runtime source hashes match, and intervening commits only updated notebook/handoff docs. Manifests also show generated PointNet2 build outputs/native files and pycache dirt after setup. See `validation.md`, `validation.json`, and `smoke_summary.csv` beside the preserved ZIP.

[Decision/Open] Smoke implementation completed for all four short arms. Proceed with Cell10 legacy all15 only; inspect its ZIP before Cell11 offdiag all15. No GPU run was performed locally.

## 2026-10-10 - Legacy isolate correction all15 ingested

[Run] The handoff ZIP `20261010T114156946419Z_handoff_20261010T141536060023Z.zip`
is preserved byte-for-byte at
`result/modelnet40_c/legacy_isolate_control/attempt-0002_all15_seed0/`.
It is 12,277,729 bytes, SHA-256
`534c8634ed16aa0a0787e3be2f92294268453029a0d0a175ebcd7b6618726968`.
The outer archive and all six nested arm ZIPs pass CRC, duplicate-path and
traversal checks. The two full arms each report complete coverage of 15
severity-5 corruptions x 2,468 indices at seed0; four smoke arms remain partial
as expected. Each full arm's 540 NPZ predictions have finite logits, logits
argmax matches saved predictions, indices cover 0-2467 once per corruption,
and counts reproduce the CSVs.

[Code] Session manifest commit is `535e48a`; resolved run commit is
`80931d6` (descendant); reference commit is `5c3ed88`. All 77 full-run source
hashes match the resolved Git tree. The five session-declared inference source
hashes match both full arms. Fixed configuration, assets, 226-entry native
inventories, external Python sources, model modes, scheduler and RNG protocol
match; only isolate policy/output path differ. Runtime is PyTorch2.1.2+cu121,
CUDA12.1, A100-SXM4-80GB. No prepared-input/common-random-draw hashes exist.

[Run] Legacy macro15 is64.570502% (23,904/37,020); offdiag is64.554295%
(23,898/37,020), delta -0.016207 pp. Macro14 delta -0.014471 pp; Background
-0.040519 pp. Per-corruption results and index-aligned transitions are in
`result/modelnet40_c/legacy_isolate_control/attempt-0002_all15_seed0/analysis_ingested/`.
The bundled Cell12 comparison matches independent recomputation. Prediction
transitions total872 corrected and878 broken (net -6), with3,571 differing
predictions. This is descriptive same-index comparison, not hash-proven paired
inference.

[Inference/Open] One seed per method gives no seed SD or inferential interval;
separate stochastic trajectories prevent causal attribution of the tiny delta.
This correction does not deliver the stated +1 to 2 pp accuracy objective and is
not promoted for accuracy. Historical user-reported64.5327% remains separate:
the new legacy arm is descriptively +0.0378pp, but historical seed/build/runtime
identity is missing, so parity is unestablished. The earlier pending/smoke-only
status is superseded by this completed artifact; retain it as history. Do not
combine with M_max=1800 or the failed Background100/1000 scale runs.

## 2026-10-11 - Practical legacy reproduction; accuracy research and offline selection

[User report/Run] The user accepts legacy64.570502% as practical reproduction
of historical64.5327% and requests accuracy-focused research. Historical
bitwise provenance is still unknown but no longer blocks development. Current
branch/HEAD: gsd-smooth-spectrum/f670c07440533f01e10fd149fad2480d36f9194c.
The October10 pending-parity priority is superseded by this user decision.

[Run] CPU-only fixed-rule analysis of the existing all15 seed0 logits:
probability averaging64.848730% (+0.278228pp, corrected496/broken393), logit
averaging64.816316%, minimum-entropy selection64.800108%, maximum-probability
selection64.854133%. No parameters were fitted. Probability averaging improves
13/15 rows. The label-using selector ceiling66.925986% is explicitly nondeployable.
Raw ZIP SHA534c8634ed16aa0a0787e3be2f92294268453029a0d0a175ebcd7b6618726968
verified before/after; archive untouched. Script/JSON/CSV:
`result/modelnet40_c/legacy_isolate_control/attempt-0002_all15_seed0/analysis_20261011_selection/`.

[Inference] Probability-average conditional95% bootstrap interval is
[+0.1162,+0.4349]pp:20,000 independent within-corruption paired-index resamples,
RNG20261011, equal macro15 weighting. Assumes within-stratum exchangeability;
does not model seed variance/cross-corruption dependence, adjust multiple
comparisons or establish independent validation. This narrower conditional
interval is possible despite no seed SD. Two reconstruction costs and one
seed limit its usefulness; do not attribute diversity specifically to offdiag.

[Code/Paper] Reviewed current legacy spectral fidelity, classifier CLS/max
pooling and BN, plus Purge-Gate official commit894d4b6372897986eb468038dc6ffbc93f89e38c.
Official PG-SF prunes before first transformer block, uses entropy over purge
sizes0/2/4/8/16/32, and recommended commands also reset BN buffers. It uses a
PointTransformer wrapper/random FPS/different grouping implementation; porting
the small operation while preserving our Point_MAE/checkpoint is required.
Other literature scoped: Point-Cache, Uni-Adapter, BayesMM, adaptive diffusion
and FOCUS. Their task/backbone/training differences preclude direct gain transfer.

[Inference/Open] Proposed next pilot: all15,280 fixed indices/corruption,
seeds0/1/2; input/no-diffusion, same-host spectral-off SCD, and legacy GSD input
states, each with gate on/off x frozen/current-batch BN. Only two diffusion
trajectories per sample; cache geometry for classifier variants. No new GPU
work or algorithm implementation. Earlier normal5->10 proposal is operationally
superseded because legacy already uses10/30. Conditional second idea: choose
among clean decoded trajectory outputs by prediction consistency/entropy.
Full proposal, falsifiers, costs and references:
[accuracy research plan](gsd_accuracy_research_plan_20261011.md).
No guarantee of1-2pp or novelty; no rerun of style/projection, failed100/1000,
or changes to separate M1800 work. No stage/commit/push.



## 2026-10-11 - User trajectory proposal and advisor agenda created

[User report] User requests a persistent record of advisor discussion topics,
including Purge-Gate link/summary, and proposes low-entropy clean diffusion-step
selection, temporal prediction averaging, early stopping and conditional
GSD/SCD runtime ablation/removal. New advisor_meeting_log.md separates pending
topics from actual meeting records; no completed meeting is reported.

[Code] Inspected f670c07440533f01e10fd149fad2480d36f9194c: tta_gsd_v2.py
produces pred_original_sample before guidance and decodes physical points only
at the end. Probes require extra decode/preprocessing/Point-MAE forward. Match
pre-update style to the clean estimate; retain final guided decode separately.
Spectral weight0 still builds a graph; either loss can retain shared prior
backward. These limit anticipated savings from component removal/early exit.

[Inference/Open] Proposed sparse observation study: terminal vs min entropy vs
equal probability mean, same trajectories, all15 and repeated seeds. Confidence
is not stability/correctness. Follow with causal prefix stopping only if useful;
measure actual active-batch wall time. GSD/SCD2x2 controls follow conditionally.
Existing legacy/offdiag +0.2782pp averaging at
result/modelnet40_c/legacy_isolate_control/attempt-0002_all15_seed0/analysis_20261011_selection/
is contextual evidence only, not a temporal-run result. Primary calibration
reference: https://proceedings.mlr.press/v70/guo17a.html .

The earlier PG-first assistant recommendation is superseded as immediate
research emphasis by this user proposal, without deleting its literature review.
Full assessment: [trajectory selection](gsd_trajectory_selection_20261011.md).
No implementation/model test/GPU run, raw archive mutation, stage/commit/push.
Historical nonfinite100/1000 and separate M1800 records are unchanged.


## 2026-10-11 - Clean-session implementation handoff and online correction

[User report] User chooses accepted legacy64.570502% as the baseline for the
next development session and requests a copyable prompt with knowledge/code
references. User clarifies that online TTA uses single/small batches, so early
stopping can skip work without large-batch waiting.

[Code/Inference/Open] Inspected HEAD remains f670c07440533f01e10fd149fad2480d36f9194c.
At B1 a true early exit skips future diffusion calls; the earlier B70 caveat
is not applicable to single-sample scheduling. Net latency gain depends on
saved work minus extra probes. Plan separate B70 benchmark and B1 matched
latency/accuracy evaluations, causal stopping and explicit horizon assumptions.
The old B70 result must not serve as a measured B1 baseline. Online unknown
corruption does not automatically supply the legacy10/30 corruption identity.

New [session handoff](gsd_trajectory_session_handoff_20261011.md) fixes the
baseline settings/raw artifact, initial opt-in observer/analyzer scope, code
map, conda-only Colab execution, CPU validation expectations and future stages.
No inference implementation, tests or GPU execution occurred in this turn;
only documentation. Dirty/untracked user files and raw results preserved.


## 2026-10-11 — Legacy trajectory observation/analyzer implemented

[Code/CPU/Open] Base HEAD f670c07440533f01e10fd149fad2480d36f9194c on
gsd-smooth-spectrum; changes remain unstaged/uncommitted. User authorized
implementation, synthetic CPU tests and separate Colab continuation cells.
Local conda was unavailable; user explicitly approved existing Python3.13.5
for CPU tests. No local GPU or trained-model inference was launched.

Implemented default-off Legacy observer, audit-only mode, clean latent decoded
with its matching pre-update forward style at3/5/8 or8/15/23, original terminal
as a separate untouched candidate, RNG/buffer isolation and model-state audit.
Added indexed logits/entropy/timing/state/noise/source/assets/native provenance,
file SHA manifests, CPU-only terminal/minimum-entropy/equal-probability-mean
analysis, fixed-probe and labelled oracle diagnostics, paired transitions,
seed SD and original-index clustered development intervals. No thresholds,
accuracy increase, speedup or early-stop policy are claimed.

[CPU verification] `python -m unittest discover -s tests -q`:
**234 tests passed in28.480s**, exit0. New tests exercise the actual Legacy loop
with synthetic CPU dependencies; outputs/guidance/RNG agree across off/audit/
observe, and probe styles are exactly pre-update. Tests also cover buffer
exception restoration, untouched version counters, policy arithmetic/ties,
index selection, corrupted artifacts and simulated all15 audit packaging.
Python3.8 AST syntax passes for the six inference/observer/analysis/runner files.
Notebook Python and embedded conda-Python blocks parse. Its source installer
was executed against a disposable CPU fixture:81 files installed, an unknown
edit was rejected before writes and retained. Source ZIP CRC and all81 current
source hashes match. Partial independent review identified missing cross-run
runtime provenance matching; native/external/environment/model-state comparisons
were added. The reviewer then hit its usage limit; full final independent review
was not completed, and no claim to that effect is made.

Receipt and complete log:
`result/modelnet40_c/diagnostics/legacy_trajectory_20261011/verification.json`
and `cpu_tests.log`. CPU evidence is not native CUDA parity or model accuracy.

[Run integrity] The original Legacy raw ZIP SHA remains
534c8634ed16aa0a0787e3be2f92294268453029a0d0a175ebcd7b6618726968.
Operational reference remains Legacy B70/M800/10-30 seed0 **64.570502%**.
Offdiag/Phase6, M1800 and failed Background100/1000 are not substituted or rerun.
The original user-modified notebooks, graph, Point-MAE and classifier config
were not edited. No reset/clean/stage/commit/push.

[Colab handoff] See [implementation and cells](gsd_trajectory_implementation_20261011.md).
New notebook: `scripts/gsd_legacy_trajectory_colab_20261011.ipynb`, used after
the original notebook's first6 code preparation cells. Source upload:
`result/preparation/legacy_trajectory_20261011/legacy_trajectory_source_20261011.zip`,
SHA256 c44c243929b64c5628bfc3d49152cdd9416d06e0c07fb8ef67aea83e545dcc9c.
Conda-only compute cells; off/audit/observe Gaussian+Background smoke first,
then STOP and review/download; separate all15/280/seeds0–2 development pilot,
then STOP. Each sealed arm and the full timestamped handoff ZIP have verified
Drive backups; download full logs/logits, not screenshots. Pilot remains unrun.

[Inference/Open] Falsifier remains absent/harmful selection or averaging gains,
confident wrong minima, fixed-probe equivalence or terminal voting explaining
any effect. Low entropy, correctness and temporal stability remain distinct.
Later onlineB1 stopping must use observed prefixes and measure real net latency
against same-B1 full horizon including probes. B70 throughput is separate;
unknown-corruption horizon, actual GSD/SCD compute skips, novelty and independent
evaluation remain open. Purge-Gate is still only advisor agenda/comparator.


## 2026-10-11 — Historical step-count evidence rechecked for trajectory hypothesis

[Run/Code/Inference/Open] At HEAD f670c074 with observer working-tree changes,
rechecked24 raw Background ZIP hashes/CRCs/counts for two SCD-off arms,
steps5/10/15/20, seeds0/1/2. Smooth-only5-to10 improves+1.080497pp; unguided
improves+0.540249pp, both positive in all three seeds.10-to20 falls-1.148028pp
and-0.891410pp respectively, also consistently across seeds. Existing25-step
results rebound, so10 is not declared optimal. B32 no-SCD results do not
substitute the current Legacy B70/M800/SCD-on baseline.

Updated unmatched Phase6 normal5 versus restored Legacy normal10 contrasts:
Impulse+8.684495pp, LiDAR+5.294435pp, Gaussian+1.755808pp, Shear-3.552134pp,
Distortion-1.580227pp (Phase6 seeds0–2 mean versus Legacy seed0). Batch,
guidance/graph, scheduler and final style also differ; no step-only attribution.
No completed same-Legacy all15 step5/10 control was identified in the searched
knowledge. The earlier October7 proposal was not an executed experiment.

Critical distinction: changing5 to10 also changes initial timestep t40 to t90.
This is not stopping a fixed10-step trajectory after five steps. Evidence
motivates adaptation-depth sensitivity, but same-trajectory selection/entropy
benefit remains unproven. [Full assessment](gsd_step_count_evidence_20261011.md).
Derived CPU results (no model inference):
`result/modelnet40_c/diagnostics/trajectory_step_evidence_20261011/analysis.json`
and its two CSVs. Raw archives/code unchanged; no repeats or Git writes.
Falsifier: no same-trajectory policy/candidate advantage in the planned pilot.


## 2026-10-11 — User-directed seed0-only trajectory screening

[User decision/Code/CPU/Open] User requests saving time by evaluating all15
at seed0 first, with seeds1/2 conditional on useful policy benefit. Updated
`scripts/legacy_trajectory_colab.py` session manifest, launch generation,
preview and automatic analyzer inputs to seed0 only. Smoke remains6 seed0
arms/840 examples; pilot is now15×280×1 =4,200 examples (previous12,600).
B70/M800, normal10/Background30, probes and fixed original IDs are unchanged;
index-selection seed20261011 is retained. No full2468 benchmark is scheduled.

Notebook `scripts/gsd_legacy_trajectory_colab_20261011.ipynb` now launches and
analyzes only `pilot_seed0.zip`. Multi-seed analyzer capability remains available
for later replication. Single-seed summary SD is null; index-bootstrap intervals
are conditional evidence, not cross-seed stability or a general significance
claim. Review gains/losses and probe cost, then lock the policy before a separate
seed1/2 evaluation. No numerical gate or accuracy benefit is asserted.

Updated source package:
`result/preparation/legacy_trajectory_20261011_seed0/legacy_trajectory_source_seed0_20261011.zip`
SHA256 `0e6114c6a5049ce171e121547113c1e871184ab8c968120ecfd84f53581a722b`.
Old source package remains preserved. The installer recognizes its exact prior
manifest/source hashes, backs up known files and refuses unknown edits. Existing
run directories are untouched; prior completed smoke evidence must be reviewed
before any redundant run is scheduled.

[CPU verification] The launcher contract test first failed with3 pilot jobs
instead of1; after the update, `python -m unittest discover -s tests -q`
passes234 tests in29.834s, exit0. Tests cover seed0-only commands, session
pilot/deferred seeds,4,200-index scope and undefined single-seed SD. Notebook
Python blocks parse as3.8; no seed1/2 input remains in executable cells. The
source upgrade was exercised in a disposable fixture:81 sources, backup of old
manifest, unknown edit retained/rejected. Source package CRC/current hashes
match. Receipt/log:
`result/modelnet40_c/diagnostics/legacy_trajectory_seed0_20261011/verification.json`
and `cpu_tests.log`.

Base HEAD remainsf670c074; no GPU/model inference, stage/commit/push or raw
archive modification. Baseline SHA remains534c8634ed16aa0a0787e3be2f92294268453029a0d0a175ebcd7b6618726968.
Updated README, protocol, handoff, implementation and open questions record the
new launch order while preserving historical three-seed planning entries.


## 2026-10-11 ? Trajectory smoke stopped at terminal parity

[Run/Inference/Open] User handoff ZIP preserved and CRC-checked:
`result/modelnet40_c/legacy_trajectory/20261011T135333Z_trajectory_handoff_20261011T142247Z.zip` (SHA-256 `748af41956fa7f958a557a81bed9c6357f157c2f0bc773e77d5b128b728bf532`). Six smoke arms completed 140 examples
per arm; no pilot started. Provenance, assets, environment, source hashes, IDs
and labels match across modes. Off/audit terminal predictions differ on9/140
Gaussian and24/140 Background examples; audit/observe differ on6/140 and22/140.

Audit and observe share input-point, explicit diffusion-noise, and captured
Python/NumPy/Torch CPU/CUDA RNG hashes per batch, but VAE style/local latent
hashes already differ before the first clean probe. GPU run used A100-SXM4-80GB,
PyTorch2.1.2+cu121, cuDNN8.9.2, with deterministic algorithms and cuDNN
determinism disabled. [Inference] This implicates uncontrolled variability in
or beneath VAE encoding before any clean probe; probe causality is not shown.
A same-mode repeat was subsequently completed and confirmed run-to-run VAE
latent variability before changing the gate. Keep failed parity gate;
no accuracy or observer-safety claim. [Detailed audit](../result/modelnet40_c/diagnostics/legacy_trajectory_smoke_20261011/validation.md).


## 2026-10-11 - Same-mode Gaussian audit repeat confirms run variability

[Run/Inference/Open] Preserved repeated arm:
`result/modelnet40_c/legacy_trajectory/20261011T135333Z_trajectory/diagnostic_gaussian_audit_repeat.zip`
(SHA-256 `2d784fbe468000f39df896d97e96994dc85148d5abf9ffa389b9c4adbd323c93`).
Against the original Gaussian audit, source/assets/native/environment, initial
model state, indices/targets, input-point hashes and captured RNG before/after
match. Style/local encoded-latent hashes differ in both batches; terminal
predictions differ9/140. This confirms the strict cross-process parity gate
fails even between same-mode runs. The exact nondeterministic GPU operator or
uncaptured randomness is not localized. It does not show the observer caused
the change and does not test the selection hypothesis. Keep pilot stopped until
a revised smoke gate retains within-run RNG/buffer/provenance invariants and
accounts for measured repeat variability. [Audit](../result/modelnet40_c/diagnostics/legacy_trajectory_smoke_20261011/repeat_validation.md).


## 2026-10-11 - Smoke gate now measures within-run invariants

[Code/CPU/Open] After the repeated audit confirmed cross-process variability,
replaced strict inter-arm prediction equality as the smoke pass criterion.
Each arm now validates its locked example IDs, complete finite logits and,
when trajectory mode is enabled, unchanged model state. Audit repeats VAE
encode from the saved pre-encode RNG state and records sampled-latent and
buffer equality; observe records RNG/buffer hashes around every clean probe.
Cross-process differences remain summarized as diagnostics. CPU unit tests
for the replay and probe invariants pass. This does not establish GPU replay
behavior, explain the observed variability, prove observer neutrality across
processes, or test accuracy/selection. The smoke must be run again under a
fresh session/commit; pilot remains stopped pending ZIP review.


## 2026-10-11 - Trajectory smoke recovery and pilot guard review

[Run/CPU/Inference/Open] Preserved handoff ZIP SHA-256 `7cd75452ce7d64f3e3359ee66edadb5f08c9cf2d7a57c074b0c12bbf1bed488e`; six seed0 smoke arms each cover140 examples. Observe Gaussian terminal/min-entropy/probability-mean accuracy is76.43/79.29/79.29%; Background is57.14/54.29/55.00%. Off terminal controls are75.00% and57.86%, respectively. These partial figures have opposite directions across corruptions and are exploratory only. Observe vs audit predictions differ10/140 Gaussian and22/140 Background. Identical-RNG VAE latent replay differs in4/4 audit batches with RNG/buffer guards intact; the operation causing variability is unknown.

[Code check/Open] Pilot normally preserves completed work on exceptions: batch artifacts and result rows are written incrementally; the runner's `finally` records status and seals a ZIP; the launcher backs up that ZIP to Drive even on subprocess failure. CPU analysis is downstream of that backup. A hard runtime reset may skip both `finally` blocks and lose local partial batches; there is no periodic Drive checkpoint or auto-resume. Ensure Drive mount and available runtime before launch; if an ordinary failure occurs, package/download the attempt before making any new run.

[Open] Entropy-weighted probability averaging may be compared after the seed0 all15 screening, on the same traces and alongside equal averaging/min-entropy/fixed-probe controls. Freeze the weighting function and tau or calibrate separately. No empirical gain or entropy guarantee is asserted.


## 2026-10-11 - Seed0 all15 pilot completed

[Run/CPU/Inference/Open] Preserved and CRC-checked the recovered handoff; all15 corruption types completed 280 shared seed0 IDs (4,200 total). Local CPU analyzer reproduced the per-corruption report. Equal probability mean was+0.7619pp and minimum entropy+0.5238pp versus the same-trace terminal, but both lost3.5714pp on Background. This is a single-seed development subset, not full-data baseline or independent confirmation. The per-corruption table, conditional bootstrap limits, cost and next-step proposal are recorded in [trajectory evidence](gsd_trajectory_implementation_20261011.md) and [selection analysis](gsd_trajectory_selection_20261011.md). Entropy-weighted averaging remains an offline exploratory follow-up; no early stop or speedup was tested.

## 2026-10-11 - Full-data trajectory inference running by user report

[User report/Open] User confirms `Preflight passed` and that the full all15
seed0 inference cell is running. Earlier launch-pending statements are
superseded; completion and accuracy remain unverified until the full ZIP arrives.
Scope remains 37,020 examples, Legacy B70/M800, horizons10/30 and probes3/5/8
or8/15/23. Local branch/HEAD rechecked: `gsd-smooth-spectrum` at
`a351e66ec58f08f3a2104e46cab2cb8b20cdf961`. No local model execution or rerun.

[Code] Read current notebook and source: full-data eval seals available outputs
on ordinary exceptions; Drive backup is performed by the separate packaging
cell after inference ends. Preserve pointer/session and use package then
download, including on ordinary failure while runtime remains alive. Full-data
artifact path and SHA are not yet available. Raw Legacy baseline ZIP SHA-256
rechecked as `534c8634ed16aa0a0787e3be2f92294268453029a0d0a175ebcd7b6618726968`.
No code/notebook/raw-result edits or Git index/history changes. Only dated
knowledge continuations record this operational update.

[Open] Accept completion only after archive/coverage/provenance/model-state
checks; reject a completion claim if any fail. Analyze policies against the
same trace terminal and explicitly report Background. This update supplies no
new method result or basis for changing the accepted baseline or selecting tau.
See [active session handoff](gsd_trajectory_session_handoff_20261011.md).

## 2026-10-11 - Full-data seed0 trajectory screen: modest gain, Background regression

- [Run/CPU] Preserved the user's full handoff at
  `result/modelnet40_c/legacy_trajectory/full_all15_seed0_20261011T154536Z_handoff_20261011T171147Z.zip`
  (33,579,609 bytes; SHA-256 `44f5366448263dc02d7932111685948ed0a5ead39d4a8f53c3bda4ec2969d07a`).
  Outer7-member and nested3,249-member ZIP CRCs pass; members are path-safe.
  Independent CPU analysis is beside the ingested bundle. All15x2,468,
  seed0=37,020 examples; source commit a351e66, all79 source hashes match its
  Git tree, model state unchanged, execution/coverage complete. Baseline raw
  archive SHA still matches the accepted record.
- [Run/Inference] Same-trace terminal64.592112% (23,912),
  minimum entropy65.051324% (24,082; +0.459211pp,1,073 corrected/903 broken),
  equal probability mean65.156672% (24,121; +0.564560pp,953/744). Conditional
  1,000-replicate index-cluster95% intervals are[+0.2269,+0.6942] and
  [+0.3431,+0.7915]pp. One seed only; intervals do not measure seed or path
  variation. Equal mean is +0.586170pp versus separate accepted64.570502%
  Legacy baseline descriptively, not paired; result does not reach+1pp.
- [Run/Inference] Background regresses3.4846pp under minimum entropy and
  2.6742pp under mean (mean:77 corrected/143 broken). Mean improves10 rows
  and regresses5; full paired table is in
  `..._ingested/independent_analysis/per_corruption_seed.csv`. Macro14 mean
  is65.7560% versus terminal64.9601%. Fixed probe3 is64.7299% and has no
  positive interval versus terminal.
- [Run/Cost/Open] Wall timestamps span86.1min; instrumented sum is80.4min vs
  prior Legacy68.98min (~17% by sums, approximate, separate-run comparison);
  observer includes probe and artifact overhead. Peak62.16GiB allocated /
  69.05GiB reserved. No measured early-exit or speed benefit. Same-cost
  terminal voting and matched timing remain open.
- [Inference/Decision] Full scope strengthens a modest same-trace selector/mean
  signal, but Background harm and one-seed evidence prohibit broad promotion.
  Keep accepted Legacy baseline. Next candidate is exploratory entropy-weighted
  probability averaging from saved logits; do not fit/select tau confirmatorily
  on these same outcomes. If policy retained, seed1/2 test repeatability before
  any independent dataset evaluation. Details and falsifiers:
  [implementation report](gsd_trajectory_implementation_20261011.md).


## 2026-10-11 - Proposed bounded offline follow-up

[Run/Inference/Open] Background early probes are much weaker than terminal,
while Uniform/Gaussian benefit from early candidates. Recommend comparing a
parameter-free entropy-weighted probability mean (w proportional to1-H,
normalized H; equal fallback at zero total weight) and latest-clean-plus-terminal
equal mean on saved logits. Both are proposals, not implemented/evaluated.
Use one rule across corruptions, no tau/threshold fitting, paired transitions
against terminal and equal mean. Merely repairing Background's mean loss would
hypothetically raise macro gain from+0.5646pp to about+0.7428pp, still below1pp.
Freeze a supported candidate before conditional seeds1/2. See
[proposal and limits](gsd_trajectory_selection_20261011.md).


## 2026-10-11 - Common-horizon development focus (user decision)

[User decision/Run/Open] Prioritize the14 non-Background corruptions sharing
10 reverse steps. The user points out that selecting30 steps specifically for
Background assumes corruption identity at inference; Background repair is no
longer the next development objective or candidate-selection requirement.
Preserve and report the existing Background/all15 legacy results separately.
On the existing full-data seed0 trace, macro14 terminal/minimum entropy/equal
mean are64.960060/65.700972/65.755962% (+0.740912/+0.795902pp vs terminal).
Use one shared label-free policy across14; per-corruption reporting must not
become corruption-specific inference routing. These are macro14 development
results, not all15 improvements or demonstrated unknown-corruption deployment.
No horizon/model/code/raw-artifact change or new inference. Entropy-weighted
averaging remains a proposed offline candidate, with no tau/threshold selected.
See [updated decision and limits](gsd_trajectory_selection_20261011.md).

## 2026-10-11 - Parameter-free entropy weighting on saved full-data logits

- [Run/CPU] New strict macro14 analyzer validated the complete frozen-state seed0 all15 archive and evaluated only the14 common10-step corruptions (34,552 examples). Results are written to `..._ingested/macro14_policy_analysis_v2/`; the source archive was read-only.
- [Run/Inference] Terminal64.9601%; equal probability mean65.7560% (+0.7959pp;876 corrected/601 broken); normalized entropy weighted by `1-H` gives65.7270% (+0.7670pp;875/610). Weighted vs equal mean:26 corrected,36 broken (net -10; -0.0289pp). This parameter-free weighting therefore nearly matches but does not beat equal averaging in this seed0 screen.
- [Run/Open] Weighted accuracy exceeds terminal in10/14 corruption rows and is below it in4/14 (Occlusion, Lidar, Cutout, Density). Latest-clean/terminal equal control:65.4752%. No policy promotion, tau, speed or generalization claim. Same-seed index bootstrap excludes seed variability.
- [Code/Validation] `scripts/analyze_legacy_trajectory_macro14.py` strictly validates provenance, all15 coverage, unchanged model state and the locked Legacy protocol; writes paired CSVs against terminal and equal mean. Focused3 tests and45 existing regression tests pass.

## 2026-10-11 - Error complementarity and next accuracy proposal

[Run/CPU/Inference] From the saved full-data macro14 paired CSV,24,569/34,552 examples have a correct clean03/05/08 or terminal prediction (label-using selector oracle71.1073%; not deployable). Equal mean is wrong on1,850 examples with a correct candidate;6,461 have unanimously wrong candidates. Proposed next independent reliability signal is prediction agreement across two point-sampling views, with frozen Point-MAE/BN/token algorithm and common10-step horizon. Compare equal multi-view averaging and an H+JS selector to equal trajectory mean and same-pass-count terminal voting. Existing archive saves zero decoded geometries per batch, so this needs a new Colab probe run. Prepared-input plus trajectory mean is a separate diversity candidate. These are unimplemented hypotheses; no new accuracy gain or runtime claim. Source, exact artifact path, diagnostic recipe, primary literature and falsifiers are in the latest section of `gsd_trajectory_selection_20261011.md`.

## 2026-10-11 - Sampling proposal attribution clarified

[User requirement/Paper/Code] Explicit source mapping added to `gsd_trajectory_selection_20261011.md`: Bahri et al. WACV2025 sections3.1-3.2 (FPS/KNN variation with TENT and weight averaging); MEMO NeurIPS2022 section3.1 (marginal entropy across augmentations with parameter updates); AugMix ICLR2020 is an additional related JS-consistency precedent. The frozen-classifier trajectory selector and normalized H+JS score are our unvalidated synthesis, not a reproduced paper algorithm or established novelty. Code confirms each input view has1024 points after shared normalization. Two views overlap and represent the whole shape; they are not disjoint halves. Alternative external FPS initialization requires explicit implementation/verification because the current wrapper has no start-index argument.

## 2026-10-11 - Sampling-consistency test implementation

[Code/CPU/Open] Implemented the user-approved two-view FPS trajectory experiment with unchanged Point-MAE weights/BN/token algorithm and Legacy10-step macro14 host. Six policies include existing four-A mean, eight-view mean, H selector, H+JS selector and terminal8 vote control. Acquisition14 forwards is explicitly distinct from eight-forward policy cost. Original A/RNG/guidance CPU preservation, artifact/provenance rejection, partial recovery and regressions pass66 tests. No GPU run or new accuracy. Exact plan/test and reference titles (Bahri et al. WACV2025 sampling variation; MEMO NeurIPS2022; AugMix ICLR2020) are in `gsd_sampling_consistency_20261011.md`; full source ZIP/SHA and notebook continuation are in the latest implementation record. Next is user-run Gaussian140 smoke, full ZIP review, then conditional macro14x280 pilot.


## 2026-10-12 - Sampling source delivery v2 (current)

[Code/CPU/Open] Base remains `gsd-smooth-spectrum@a351e66ec58f08f3a2104e46cab2cb8b20cdf961` plus the declared hashed working-tree overrides. Use `result/preparation/trajectory_sampling_source_20261011_v2.zip` (642,170 bytes; 318 source files), SHA-256 `d0c48e7f5a90f8fe19bfc615961e0ed1db3451b19cf5c98494cb613181b57295`. This supersedes v1 for new launches; v1 is preserved.

The standalone CPU analyzer now independently compares recorded checkpoint/config/label/selected-data SHA-256 and sizes with the accepted baseline specification and verifies that specification against source delivery. Changed or absent identities are rejected before scoring. The launcher still hashes actual assets before inference.67 targeted CPU tests pass; extracted v2 CRC, all source SHA checks, CPU macro14 preview (34,552 full-scope examples; the staged runs remain140/3920), and Python3.8 syntax checks pass. Tests use synthetic CPU fixtures, not native CUDA.

The notebook now requests v2 and its exact SHA. Only the filename/hash in the newly added section were revised; original21 cells are unchanged. Amendment receipt: `result/preparation/trajectory_sampling_notebook_receipt_20261012_v2.json`. The plan and its explicit paper attribution remain in `knowledge/gsd_sampling_consistency_20261011.md` (sampling variation/weight averaging paper, MEMO, AugMix; our H+JS selector is an unvalidated synthesis).

Next: user-operated Colab preparation, new sampling preflight once, Gaussian140 seed0 smoke, then download/provide its complete handoff ZIP for review. Pilot macro14x280 remains separate and conditional on smoke review. No Run all, old-run repetition, local GPU, stage/commit/push, or raw baseline changes. Native CUDA behavior, accuracy, cost and repeatability remain open; failed invariants or no paired gain over the controls would reject promotion. Acquisition14 forwards is not deployment latency for the8-forward method.
[The entry below is the latest workspace handoff snapshot; prior entries remain historical evidence.]

## 2026-10-17 - Current status reconciled and next-agent handoff prepared

[Run/Code/Inference/Open] Reconciled README and current artifacts: operational
Legacy all15 seed0 is64.570502%; Phase6 P_PC-C_SCD is+0.036917pp; Phase5
P_PC65.9505% is a four-corruption result. Full all15 Legacy trajectory policies
on one seed0 trace score64.592112% terminal,65.051324% minimum entropy and
65.156672% equal probability mean (+0.564560pp versus its same-trace terminal).
This is not a matched comparison against the separate baseline, not seed
stability, and not external validation; Background loses2.6742pp under mean.

[Code/CPU/Open] Sampling-consistency v2 is implemented and source-pinned, but
the Gaussian140 CUDA smoke handoff is still the next gate according to the
latest dated knowledge and local `legacy_trajectory` inventory. No sampling
accuracy result is recorded. Smoke ZIP review must precede the distinct
macro14×280 pilot. No local GPU run was performed for this handoff.

[Code/Open] Added `knowledge/new_agent_handoff_20261017.md` with ordered
knowledge/code/artifact references and a copyable prompt. Updated the README
front matter to distinguish current facts from older dated status notes. The
working tree remains dirty; HEAD is
`a351e66ec58f08f3a2104e46cab2cb8b20cdf961`; no source/results were changed,
and nothing was staged, committed, or pushed.

## 2026-10-17 - ScanObjectNN severity mismatch confirmed; Colab plan prepared

[User decision] User switches current work to ScanObjectNN source accuracy
and asks to ensure severity5 generation using the original dataset on Drive.
Sampling-consistency smoke remains pending; it is not the immediate task.

[Code/Run] `main:data/readme.md` shows severity5 filenames but references an
absent `datasets/create_corrupted_dataset.py`. The actual main generator in
`datasets_mate/` hardcodes severity8; the current HEAD generator exposes
`--severity` but defaults to8. Reopened three ScanObjectNN ZIPs (CRC passes).
Gaussian source command/config/CSV all say severity8 and581 examples,
108 correct (18.588640%). Local Gaussian/label SHA identities match their
runtime manifest. This is not a severity5 source result. Gaussian sigma
is0.03 at5 versus0.045 at8, followed by clipping[-1,1]; low accuracy's full
cause remains open. The current `--skip_ply` flag is parsed but has no effect.

[Code/Inference/Open] Prepared
`colab_scanobjectnn_severity5_20261017.md`: original main_split H5 audit,
fresh isolated generation with explicit severity5/seed0, label/order/hash
checks and CPU deterministic replay, direct clean control, complete581-example
Gaussian source-only evaluation, verified Drive handoff, then conditional
13-array-corruption expansion. Occlusion/lidar require a separate mesh
protocol. No source code, raw results or inference were changed; no local
GPU or tests were run. No new accuracy or severity-causality claim.

## 2026-10-17 - Primary-source ScanObjectNN severity and preparation audit

[User report/Code] User confirms notebook's first6 code cells prepare their
Colab GPU session. Inspected cells1..6: environment/Drive/extensions/data/
weights setup is reusable. They checkout `dev` and copy ModelNet/LION weights,
so later ScanObjectNN cells must record actual source and separately verify
the ScanObjectNN checkpoint. Do not rerun preparation or old experiments.

[Code] Upstream initial author commit `e5b7278` already hardcodes generator8;
fork `1f28b29` preserved8 when introducing the severity CLI. Thus prior pilot8
was inherited generation behavior, not documented ScanObjectNN paper protocol.
Live official `main_3dd_tta.py` and `utilities_3dd_tta.py` confirm ScanObjectNN
evaluation selects the shared `_5.npy` loader. Generator8 is verified against
local upstream/main `107305f`; remote generator fetch was unavailable.

[Paper/Inference] Official supplement Appendix A says Gaussian sigma0.03,
uniform+/-0.05, background5%, impulse10%, shear+/-0.25, rotation+/-15degrees;
all map to inherited severity5 entries. Main Sec4.1 gives no explicit severity
number. This independently supports Gaussian5 and the released evaluation
setting. It does not establish exact author data provenance or full appendix/
code equivalence (cut-out descriptions differ). Updated paper note and
`colab_scanobjectnn_severity5_20261017.md` with primary links, history and
after-six-cell workflow. No notebook/source edit, local GPU or accuracy run.

## 2026-10-17 - ScanObjectNN author-code Gaussian5 Colab workflow implemented

[User decision] User authorizes fresh generation/Drive backup and notebook
restore integration; explicitly selects Gaussian+clean first and emphasizes
matching the paper's dataset procedure. Keep original assets and raw results.

[Code/CPU] Added `scripts/scanobjectnn_severity5_colab.py`, tests and a pinned
author-source snapshot from upstream/main `107305f`. The adapter executes
unchanged author normalization/Uniform/Gaussian functions; no added raw-data
normalization. It preserves the author's MAP order through Gaussian (Uniform
draws first, output discarded), point permutations, severity5 sigma0.03,
float32 and clipping; saves direct clean H5 data and flat labels. Independent
CPU replay must exactly match. Seed0 is declared locally, not attributed to
the authors. Exact paper data identity remains unestablished without original
assets/seed. This supersedes the earlier Gaussian-only CLI draft RNG sequence.

[Code] Notebook cell5 appends verified Drive restore; three new cells after
the original six preparation code cells implement generation, verified Drive
backup and download/recovery. Original cell objects other than the cell5
addition are preserved; source payload is embedded so Colab's dev checkout
requires no commit/push. Snapshot and preservation receipt are in
`result/preparation/scanobjectnn_author_generator_107305f.py` and
`scanobjectnn_s5_notebook_receipt_20261017.json`. Drive destination is
`thesis/dataset/scanobjectnn_c_s5_seed0/runs/<fresh-ID>/dataset.zip`;
only complete verified data can update `latest_gaussian.json`.

[CPU/Open] Six focused unittest cases pass with synthetic numpy arrays:
generation/order/replay/clean identity, verified roundtrip and repeated load,
severity/label and ZIP tampering rejection, unsafe paths, failed-attempt
non-promotion, and H5 split/ambiguity rejection. Python3.8 syntax, payload
identity, pinned source SHA and notebook preservation checks pass. Initial
default Windows temp-root permissions blocked test setup; rerunning in a
unique workspace-owned test root passed. Real h5py I/O, Colab Drive behavior
and original-data generation await user execution. No local real-data/GPU
evaluation, accuracy, Git stage/commit/push, or old ZIP modification.

## 2026-10-17 - Mac Colab CLI skill and continuation audit

[User decision/Code] The user now delegates Colab operations through the
installed CLI and requires approval before new runs. Added
`.codex/skills/colab-research-operator/SKILL.md`, repository `AGENTS.md` routing,
and aligned the existing research skill. The workflow specifies bounded phase
approval (CPU generation included), exact source/assets/config provenance,
shared-session preservation, timeout inspection before retry, immutable
Drive/local SHA-verified archives, and dated evidence-labelled knowledge updates.
CLI0.7.4 and local help for exec/download/log were inspected; bundled auth-default
prose conflicts with installed help/code, so the skill uses the actual interface.
Help/version required sandbox escalation for the CLI's local log file; this
does not constitute approval for research execution.

[Code] Actual Mac branch/HEAD is `gsd-smooth-spectrum` at
`7fcfef71641b2b623ee737ae1ce404a29116d6c4`, whose latest commit updates research
documents. Initial status contains only pre-existing untracked `.codex/`.
The documented ScanObjectNN severity5 adapter, pinned source/receipt under
`result/preparation/`, and updated notebook section are absent here. The local
guidance-ablation notebook has12 cells and no severity5 section, rather than
the recorded33. This checkout cannot execute the documented cell sequence as-is.
The existing generator's default remains8; the source-only runner supports
ScanObjectNN and15 output classes. This is a source-delivery discrepancy,
not new evidence against any archived accuracy result.

[User report/Open] The user confirms result files exist in another environment
and is transferring them through Drive. Do not classify their local absence as
lost evidence or authorize reruns. Research context remains ScanObjectNN
Gaussian5+clean first; sampling-consistency smoke is pending and deferred.
Historical ModelNet40 scores retain their recorded scopes and limits; raw
archives were not independently revalidated during this continuation.

[Decision/Open] Continue result-independent skill/knowledge work. Once delivery
is available, reconcile source and coverage, recover a complete Gaussian5
package if present, otherwise prepare the exact missing generation phase and
request approval. Source-only evaluation is a later reviewed/approved phase.
Falsifier for the source-delivery blocker: the intended adapter, pinned source
and notebook are recovered with matching identities. No remote session/auth
was inspected, no VM or experiment started, and no source/notebook/raw result
was changed. No stage, commit or push performed.

[Validation] Both skill frontmatters and UI metadata pass YAML/name/description/
invocation checks using Ruby's installed YAML library; new workflow links and
`git diff --check` pass. The bundled `quick_validate.py` could not run because
PyYAML is absent in the local Python environments; no dependency was installed.
An independent dry scenario review covered approval boundaries, successful
CPU generation before unapproved inference, timeout recovery, cross-environment
transfer and shared-session cleanup. It prompted explicit source-byte archiving
and local salvage when Drive backup fails. The baseline already respected
approval, so this is an instruction review, not measured behavioral improvement.
No project test suite, real Colab execution or result validation was performed.

## 2026-10-17 - Downloads result transfer verified and source copy removed

[User decision/Code] At the user's explicit request, copied
`/Users/batuhan/Downloads/result` into the existing repository `result/` without
overwriting existing files. All1,087 source files (1,351,309,810 bytes) matched
their mapped destinations by size and SHA-256, and the source inventory was
unchanged before deletion. One identical calibration config was reused. The
incoming README differs only by CRLF/LF; the existing README stays intact and
incoming bytes are preserved as `source_README.md` beside
`result/import_receipts/downloads_20261017T102815Z/transfer_manifest.json`.
That manifest records every source/destination mapping, size/hash and deletion
confirmation. Removed only the Downloads/result tree after verification and
confirmed every mapped destination file remains present. System escalation
was required because Downloads is outside the writable workspace.

[Code/Open] `result/preparation/` now includes the author generator, severity5
notebook receipt and sampling source v1/v2 ZIPs previously absent on this Mac.
Source checkout discrepancies remain separate. This operation verifies file
transfer only; no ZIP internals, numerical results or historical scientific
claims were revalidated, and no Colab session/run was started.

## 2026-10-17 - Colab CLI OAuth configuration started

[User decision/Code/Open] User authorized CLI setup. Initial existence-only
checks found no cached OAuth token, local session registry or ADC credentials;
gcloud is absent and is unnecessary for the installed CLI's bundled OAuth2
flow. Read installed auth/command source and opened a user-facing Terminal
running `/Users/batuhan/.local/bin/colab --auth oauth2 whoami`. Google sign-in
and authorization-code entry must occur there, not through chat. Awaiting user
completion; no identity or backend-access success is claimed. No credential
contents read or archived. Setup-time HEAD is `e955799de89476a5d58105c4f8622d0481bdecdc`;
earlier checkout hashes remain dated snapshots.

[Code/Open] Normal CLI execution targets locally registered sessions; the
installed0.7.4 interface lacks a browser-session attach/adopt command. Next:
verify whoami and read-only backend session listing after interactive sign-in.
New VM allocation, Drive mounting, environment installation and experiments
remain outside this setup authorization. Details:
`knowledge/colab_cli_setup_20261017.md`. No Colab VM or GPU run started.

[Later Code/User report/Open] User completed Google sign-in in the Terminal.
Token-file existence was checked without reading contents. Separate CLI
`--auth oauth2 whoami` succeeded, followed by `--auth oauth2 sessions`:
one A100 High-RAM assignment is visible as `[?]`, not registered locally.
This supersedes the pending-auth status above, but does not verify access to
that runtime's kernel, Drive or project environment. No VM allocation,
remote code or experiment occurred. The Terminal window and entered OAuth
code were not read; the separate CLI identity command returned email,
audience, expiry and scopes in conversation tool output, with no access or
refresh token. No account identifier or credential values are copied here.
Next is a separately approved runtime/setup plan if CLI execution is needed;
preserve the existing browser runtime. Setup record updated accordingly.

[Later User decision/Code/Open] User conditionally requests a new2026.07
runtime with A100 and High-RAM if CLI version selection is supported. Inspected
installed0.7.4 session-command signature and assignment URL construction:
GPU/high-memory flags are supported, but runtime image/version selection is
not exposed or sent. Official backend-info lists2026.07 as a past runtime;
that does not establish CLI selection support. No new VM was allocated and
no default runtime was substituted. Preserve the requested image/hardware
combination while deciding an execution route. Details and primary links:
`knowledge/colab_cli_setup_20261017.md`.

## 2026-10-17 - Six-cell setup extraction and failed A100 CLI attempt

[User decision/Code] User explicitly authorized saving the first6 preparation
code cells, allocating A100/High-RAM and verifying their execution, reconnecting
after cell1. Extracted exact notebook indices1–6 from the now33-cell source at
HEAD`e955799` into `scripts/colab_environment_setup.ipynb`, without historical
outputs. Original source SHA-256`dd3146508be8a717d260418a312d00c127291672cb2dc1e20c40b642cd1b9315`.
Source equality checks pass; original notebook is unchanged. AGENTS and the
operator skill route future setup to this file and its current validation note.

[Code/Run/Open] CLI allocation reported READY for
`tta-setup-a100-20261017`, A100/High-RAM, endpoint
`gpu-a100-hm-kkb-ass1c2-jah5ciy1qndo` at10:42:38Z. Cell1 installed Conda and
restarted the kernel. Same-session reconnection and cell2 condacolab check,
clone and `dev` checkout passed. `conda env create` then failed in its pip
phase: CuPy pulled source`fastrlock0.8.4`, whose wheel build failed;
`CondaEnvException: Pip failed`. Actual compiler cause is not in the captured
output. The guarded cell stopped; cells3–6 never ran. CLI exited0 despite the
remote RuntimeError, so completion markers/errors must supplement exit codes.

[Code/User report/Open] A subsequent prepared diagnostic never ran because
the CLI prelude received404/401 and pruned its local registration. The exact
created VM is absent from later active assignments; two other A100 endpoints
were visible and untouched. User reports modifying only their own browser
sessions, not this VM. Cause of VM loss is unknown; do not attribute it to
user action or token expiry without evidence. No duplicate allocation or retry.

[Artifact/Decision] Failed-attempt logs, exact cell sources, wrappers and
manifest are archived locally in
`result/preparation/cli_setup_20261017T104109Z/setup_attempt.zip`,72,382 bytes,
SHA-256`2f512b3aaf492c305151fa4283e1f66ce3dbd416e49c6b0f9ac1968726e98c2d`;
CRC passes. Drive backup unavailable because the mount phase was not reached.
Next is renewed approval for a fresh diagnostic/setup attempt, minimally
capturing the Python3.8 wheel compiler error before any dependency change.
No successful six-cell validation, GPU-kernel test, model accuracy or new
research result is claimed. Full status: `knowledge/colab_cli_setup_20261017.md`.

## 2026-10-17 - cu121 repair, approved r2 setup and revised approval threshold

[User decision/User report/Code] User defers known cell2 fastrlock diagnosis
and supplies actual PointNet++ failure: toolkit13.0 versus torch CUDA12.1.
Prepared an environment-local12.1.1/GCC12.2 build helper, reused from the
earlier build-script pattern, and embedded it in cell4 of both notebooks.
It preserves system CUDA/driver, targets the GPU, fixes dev's architecture
override and checks native imports/FPS/gather forward/backward. Local syntax,
version-guard and notebook-preservation checks pass; GPU repair is unverified.

[User decision/Code/Open] User explicitly approved r2 A100/High-RAM setup.
Later changed the ongoing rule: require approval only for GPU runs expected
to exceed60 minutes; shorter runs, CPU/setup/allocation/retries proceed within
scope. Updated AGENTS and both applicable skills, preserving historical notes.
r2 preflight confirms A100-SXM4-80GB and MemTotal175,166,472kB. After cell1's
Conda restart, cell2 initially lost connection in the CLI prelude. The VM was
still active; an explicit same-VM kernel restart recovered access. Cell2 is
now solving the environment. No duplicate allocation, model evaluation or
native CUDA success claim. Pinned source/logs:
`result/preparation/cli_setup_20261017T130314Z_r2/`; use its layout-revised
cell4 snapshot. See `knowledge/colab_cli_setup_20261017.md` for exact metadata.

[User decision/Code/Open, later update] Approval is required only for a GPU
phase reasonably expected to exceed 60 minutes; exactly 60 minutes and shorter
phases do not require additional research approval. Assess the whole phase,
including any planned continuation. The active r2 setup reached the known
deferred cell2 fastrlock failure and is now awaiting user-operated Drive
authorization in Terminal. Terminal contents and credentials are not read.

## 2026-10-17 15:12 UTC — A100 setup validated, consolidated and archived

[User decision/Code/Run/Open] r2 is ready/idle on A100-SXM4-80GB / High-RAM.
CUDA12.1/GCC11.4/PyTorch2.1.2+cu121 passed native imports, FPS/gather
forward/backward, KNN, Chamfer and EMD checks; ModelNet40-C clean +15 severity5
arrays and both checkpoints passed, with24 asset SHA256 identities recorded.
Fixed the GCC12.2 pybind11 failure and missing EMD cost kernels using the
project's existing complete source. The user confirmed ModelNet40-C as the only
required archive and explicitly authorized removal of the empty original ZIP.
ScanObjectNN's invalid receipt stays unaccepted in its separate research flow.

Delivered six-cell scripts/colab_environment_setup.ipynb, embedded build and
verification helpers, synchronized original prep cells and README/AGENTS/skill
routing. Final acceptance uses exact output markers, JSON status and archive
validation; the earlier sys.path/substring-marker diagnostic failures remain in
raw logs. Only cell2 fastrlock is deferred. No second-clean-VM replay and no
model accuracy run. Actual remote dev@a458cd46 differs from local research HEAD;
see the [final handoff](colab_cli_setup_20261017.md#final-validated-status).

Local result: result/preparation/cli_setup_20261017T130314Z_r2/.
Drive: MyDrive/thesis/result/preparation/cli_setup_20261017T130314Z_r2/setup_attempt.zip.
Archive461,401 bytes, SHA256
0cc4a67a67ab1a53ef97dc89cc4abbbdd2bafa373d72060c4f295536deff798a;
local/Drive size, SHA and CRC verified. Scope had explicit user setup approval;
standing approval threshold is now only GPU phases expected to exceed60 minutes.
Next gate: inspect ScanObjectNN receipt/actual artifacts and intended source;
no new accuracy or method-comparison claim follows from environment setup.

## 2026-10-17 20:22–20:49 UTC — ScanObjectNN Gaussian severity diagnosis paused

[User decision/Run] The user authorized the short A100 diagnostic phase and
later requested a pause plus teardown of all Colab runtimes. Session
`tta-scanobjectnn-s5-a100-20261017`, A100-SXM4-80GB/High-RAM, used remote
`dev@a458cd46`; setup/native/data/checkpoint verification passed. Checkpoint
SHA-256 was `53f6c2e...35dac`; main-split original/Gaussian5/label SHA-256 were
`47c641b3...175fe`, `9bff59ad...2a7e7`, and `bb145670...b7a68`.

[Run] Exact author-order seed0 Gaussian5 generation and complete source-only
evaluation produced clean415/581=71.4286% and Gaussian5
183/581=31.4974%. The historical Gaussian8 result is108/581=18.5886%, so the
severity correction recovers+12.9088pp but remains27.5026pp below the paper's
Gaussian59.0%.

[Run/Inference] Controls reject point order and clipping: permuted clean70.40%;
Gaussian clipped permuted31.50%, clipped original-order31.33%, unclipped
permuted32.53%, unclipped original-order32.01%. PB_T50_RS is also incompatible
with this checkpoint: clean1579/2882=54.7883%, Gaussian5
620/2882=21.5128%.

[Run] Same-noise Gaussian severity1–5 results are352,296,248,210,183 correct
out of581:60.5852%,50.9466%,42.6850%,36.1446%,31.4974%. Severity1 is close to
Table3 but contradicts the published Appendix-A sigma0.03/severity5 parameter;
it is a diagnostic, not a replacement benchmark.

[Inference/Open] The remaining paper gap is best recorded as an unpublished
data/checkpoint/evaluator-asset mismatch. Exact author array/checkpoint hashes
or clarification would falsify or refine that attribution. Do not tune
severity/seed to59.0 or expand all15 before this provenance gate.

[Artifact] Local pause handoff:
`result/preparation/cli_scanobjectnn_s5_20261017T190028Z/scanobjectnn_pause_handoff_20261017.zip`,
139,672 bytes,24 members, SHA-256
`eab1be91726d5bb7f7aef3c957fdbd88c45936fec310e692597975b28083d9a7`;
CRC and downloaded SHA passed. It retains state/manifests plus one failed and
six complete runner archives, excluding large NPY arrays. CLI history is
adjacent and credential-pattern scan was empty. Next action is intentionally
paused. The named A100 session and sole orphan CPU assignment were released;
final server/local CLI checks reported no active sessions.

## 2026-10-18 - Planned severity/provenance falsification

[Run plan/Open] The severity5 Gaussian result (31.4974%) agrees with the
independent official SVWA Point-MAE source-only Gaussian result (32.5%), while
our severity1 Gaussian result (60.5852%) is close to 3DD-TTA Table3 (59.0%).
Run one seed0 A100 source-only profile over the13 non-rendered Table3
corruptions at actual severity1, preserving the released generator's order and
recording every generated-array hash. Hypothesis: if several corruption
accuracies and the macro profile approach Table3, the paper/released-protocol
severity mismatch is the dominant explanation; otherwise retain unpublished
dataset/checkpoint/evaluator provenance as the unresolved cause. This is a
diagnostic and must not relabel severity1 as the published severity5 benchmark.

## 2026-10-18 10:02 UTC - Severity1 profile setup VM lost

[Run/Failed] Session `tta-scanobjectnn-s1-a100-20261018` was allocated as an
A100 High-RAM VM for the planned seed0 severity1 source-only profile. Cell1
completed sufficiently to install Conda and restart the kernel; cell2 reached
only the previously deferred `fastrlock` wheel failure and its recovery check
passed on remote `dev@a458cd46` with Python3.8.20. The user completed Drive
authorization and cell3 passed with `SETUP_CELL_3_COMPLETED`.

[Run/Open] Cell4 installed the pinned requirements, including torch2.1.2 and
torchvision0.16.2, then entered the CUDA12.1.1/GCC11.4 Conda toolchain step.
Before any native-build completion marker or forward/backward result appeared,
the CLI reported `RuntimeError: Connection was lost`; an immediate server
query pruned the stale local record and returned no active sessions. Therefore
cell4, cells5-6, ScanObjectNN restore and all severity1 inference remain
unexecuted. No result archive or accuracy was produced. Do not treat package
installation output as a validated environment. A continuation requires a new
runtime and the complete six-cell setup from cell1; the remaining planned GPU
phase should be re-estimated before allocation.

[User decision/Planned] The user explicitly approved a fresh A100 High-RAM
retry after being told the complete replacement phase is estimated at60-75
minutes. Approved scope: new session, all six setup cells, verified
ScanObjectNN main-split restore, seed0 severity1 generation for the13
non-rendered Table3 corruptions, Point-MAE `scanobject_jt.pth` source-only
evaluation at batch32, hash-verified local/Drive archiving, and cleanup.
Stop on native, dataset/checkpoint identity or artifact validation failure.

## 2026-10-18 10:31–10:58 UTC - Second setup VM lost; Cell4 dependency duplication removed

[Run/Failed] Replacement session `tta-scanobjectnn-s1-a100-r2-20261018`
reached the same validated preconditions: Cell1 passed on an A100-SXM4-80GB
High-RAM VM, the deferred Cell2 `fastrlock` failure was verified against
Python3.8.20 and remote `dev@a458cd46`, Drive mounted successfully, and Cell3
emitted `SETUP_CELL_3_COMPLETED`. Cell4 then ran for approximately26 minutes
without a completion marker. The CLI ended with `RuntimeError: Connection was
lost`, and the immediate server query returned no active sessions. No Cell4
success, later setup cell, dataset restore or inference result exists from r2.

[Code/Diagnosis] The last successful setup history from2026-10-17 proves the
old Cell4 first installed unpinned torch2.4.1/torchvision0.19.1 and their CUDA
packages, then the repository requirements replaced them with
torch2.1.2/torchvision0.16.2 before native compilation. This avoidable double
installation materially increases setup time, downloads and disk churn. It is
a reproducible setup defect and a plausible contributor to the two VM losses,
but the absent in-progress remote log means it is not proven as their server-
side termination cause.

[Code/Test] Cell4 in both `scripts/colab_environment_setup.ipynb` and
`scripts/gsd_guidance_ablations_colab.ipynb` now installs the required
torch2.1.2+cu121, torchvision0.16.2+cu121 and torchaudio2.1.2+cu121 first;
KNN, repository requirements, CLIP, toolchain and native-build steps retain
their order. `tests/test_colab_environment_setup.py` failed against both old
cells and passes after the synchronized change. A fresh six-cell runtime replay
is still required before treating this repair as Colab-validated.

## 2026-10-18 12:20–12:21 UTC - r3 setup and severity1 profile completed

[Run/Code] Fresh r3 A100/High-RAM completed the revised six-cell setup. The
single pinned torch2.1.2+cu121 installation survived KNN, requirements and CLIP;
CUDA12.1/GCC11.4 compiled EMD, Chamfer, PointNet++ and PVCNN. Final native,
dataset and checkpoint verification passed. This validates the Cell4 repair on
a new VM; it does not establish why r1/r2 disappeared.

[Run] The13 non-rendered ScanObjectNN-C corruptions were generated at actual
severity1, seed0, released RNG order (including discarded scale), with every
array hash recorded. Point-MAE checkpoint
`53f6c2e...35dac` evaluated all581 examples per row. Results (%): uniform41.14,
Gaussian60.59, background42.00, impulse34.42, upsampling28.40, shear43.72,
rotation44.41, cutout71.94, density70.74, density-inc71.60, distortion44.06,
RBF43.20, inverse-RBF44.41. Macro13=49.2784%; Table3 macro over the same13
columns=69.0%; mean absolute difference=19.9654pp.

[Inference] Gaussian (+1.59pp) is the only row within2pp of Table3; the other12
are6.36–36.00pp lower. Thus Table3 is not a simple severity1 profile. Our
Gaussian-s531.50% and independent SVWA source-only Gaussian-s532.5% agree,
supporting the released severity5 baseline and leaving unpublished/mixed
Table3 data, checkpoint or evaluator provenance unresolved. Do not relabel
severity1 as severity5 or tune seeds.

[Artifact] `result/preparation/cli_scanobjectnn_s1_20261018/` contains the
state, streamed runners, CLI JSONL and seven-file result ZIP. Validation passed
CRC, regular safe paths,13 complete rows and independent macro recomputation.
Local/Drive ZIP SHA-256:
`885a1f16f866b64c179b0c48948f11d5ac534b5aef4d37322647c197f7486a79`.

[Correction/Code] The run itself is valid, but the initial state's derived
comparison zipped paper values to generator order although Table3 uses RBF,
RBF-inverse, density-decrease, density-increase, shear, rotation, cutout and
distortion order. Correct name-based mapping leaves macro49.2784% and
MAE19.9654pp unchanged but replaces the false density-inc -0.30pp comparison
with -10.80pp. Corrected derived CSV/notes are adjacent to the immutable raw
artifact. The runner now uses an explicit dictionary; its regression test
failed on the old `dict(zip(...))` form and passes after the fix.

[User correction/Operational failure] The agent terminated r3 after artifact
validation based on the earlier cleanup plan, before the user declared task
completion/close permission. Server and local CLI then showed no sessions; the
VM is not recoverable. The user requires costly Colab environments to remain
live for follow-up tests. The Colab operator skill now prohibits teardown until
the user explicitly states both task completion and permission to close, for
agent-created and shared runtimes alike. A focused skill-contract test passed
after first failing on the prior wording; official skill validation also passed.

## 2026-10-18 - Official SVWA source-only protocol audit

[Paper] SVWA reports a Point-MAE source-only ScanObjectNN-C row with Gaussian
32.5% and all-15 mean33.1%. The first13 non-rendered entries average36.7385%.

[Code] Official repository commit
`59935d68d0ef12811619ce4776e1dc4a711997d1` fixes evaluation to severity5,
uses the same15 corruption order as the paper/3DD table, loads
`data_<corruption>_5.npy`, applies FPS(1024), sets15 output classes and calls
Point-MAE `classification_only(..., only_unmasked=False)`. Its corruption
generator reads the581-example ScanObjectNN main-split test H5. The published
Gaussian32.5% therefore closely corroborates our Gaussian-s531.4974% under the
same released protocol family.

[Artifact/Code] Direct public-Drive downloads establish that SVWA does not
reuse 3DD's checkpoint. 3DD `scanobject_jt.pth` is351,525,407 bytes with
SHA-256 `53f6c2e...35dac`, exactly matching our evaluated asset; SVWA
`objectnn_src_only_PointMAE.pth` is294,085,061 bytes with SHA-256
`011a9efc...a432`. Both PyTorch ZIPs pass CRC. Their model state dictionaries
have227 keys each:225 common names and shapes, but zero equal raw tensor
payloads; the remaining classifier-head key pair is named differently. The
recorded epochs are93 (3DD) and100 (SVWA).

[Limit/Inference] SVWA does not publish corruption-array hashes and its
evaluator uses `drop_last=True`. Consequently the row is an independent
severity5/protocol-family cross-check, not an exact reproduction. Agreement
despite genuinely different weights makes the much higher 3DD Table3 source
row still more anomalous. Because our checkpoint is exactly the official 3DD
download, the remaining candidates are Table3's unpublished/mixed checkpoint,
corruption arrays or evaluator conditions; exact experimental assets or author
clarification are still required to identify which one conclusively.

## 2026-10-18 13:02–13:44 UTC - r4 no-background setup runtime lost

[Run/Failed] Fresh A100/High-RAM session
`tta-scanobjectnn-nobg-a100-r4-20261018` completed Cell1, reached only the
explicitly deferred Cell2 `fastrlock` failure, mounted Drive after a second
authorization attempt, and emitted `SETUP_WRAPPER_CELL_3_COMPLETED`. Cell4
installed the pinned PyTorch2.1.2+cu121 stack and KNN-CUDA, but no Cell4
completion marker or later setup/inference result appeared.

[Run/Diagnosis] A server inventory query returned no active sessions; the
local status command pruned the stale session at13:43:49 UTC. The still-waiting
local `colab exec` client had accumulated about27 minutes and was interrupted
only after server absence was confirmed. This wait is not evidence of a
40-minute native build. The exported CLI history contained an ephemeral Drive
authorization URL and was deliberately not retained; the sanitized receipt is
`result/preparation/cli_scanobjectnn_nobg_20261018/runtime_loss_receipt.json`.
The server did not expose a definitive quota, compute-unit, or backend cause.

[Run/Inference/Open] The prior successful fresh r3 history places Cell3
completion at11:50:06 UTC and Cell4 completion at12:13:31 UTC, about23m25s.
Thus the2400-second CLI timeout was a safety ceiling, not a runtime estimate;
roughly10-minute observations likely reflect a warmer or partial setup rather
than this full fresh Cell4. r4 produced no no-background accuracy. A new runtime
must replay all six setup cells before the planned clean/Gaussian severity5
diagnostic.

[User decision/Code] The Colab operator skill now states that managed lifetime,
quota and compute-unit termination cannot be prevented; forbids fake-click,
JavaScript and empty-loop anti-idle workarounds; requires same-session/server
inspection before retry; and requires verified Drive persistence of material
intermediate state. It also clarifies that a mobile/browser tab need not remain
open after interactive authorization for CLI-managed execution. The focused
contract tests and official skill validator pass.

## 2026-10-18 13:47–16:17 UTC - r5 lost during Cell2; heartbeat rule clarified

[Run/Failed] Session `tta-scanobjectnn-nobg-a100-r5-20261018` completed Cell1,
reconnected to the same A100 VM, mounted and verified Drive, then entered Cell2.
No Cell2 completion marker was produced. At16:17:10 UTC the server inventory
returned zero sessions and the local record was pruned while its orphaned CLI
client had waited about2h24m. The client was interrupted only after server
absence was confirmed. The account still had106.16 compute units, so exhaustion
is not supported as the cause. Sanitized evidence:
`result/preparation/cli_scanobjectnn_nobg_20261018/runtime_loss_receipt_r5.json`.

[User decision/Code] The user requested periodic meaningless print cells to
avoid disconnects. This was not encoded as anti-idle behavior: a busy kernel
would queue the second cell and Colab-managed retention is not guaranteed.
Instead, the operator skill now requires long phases to emit meaningful UTC/
phase/progress heartbeats from the running process and permits independent
server-inventory checks without launching a second cell. The added contract
test failed before the change; all four skill tests and validation pass after it.

## 2026-10-18 16:52 UTC - future setup Cell4 split into restartable phases

[User decision/Code] The user approved splitting the extracted setup notebook's
long Cell4 for future sessions. The canonical notebook now has ten code cells:
Cell4 installs pinned packages/toolchain and patches sources; Cells5–8 build
EMD, Chamfer, PointNet++, and PVCNN plus native GPU smoke; the former data and
final-verification cells move to9 and10. The full research notebook is retained
unchanged.

[Code] `scripts/build_cuda_extensions_colab.sh` now supports ordered
`prepare`, `emd`, `chamfer`, `pointnet2`, and `pvcnn-smoke` phases plus the old
`all` behavior. It checks prerequisite completion markers, skips confirmed
phases, rejects unknown phases before environment access, and emits UTC phase
heartbeats during long builds. Standalone and notebook-embedded helper bytes
match SHA-256 `bd2baffb...3bb6`.

[Code validation/Open] The focused test was observed failing first because the
old notebook had six rather than ten code cells and the old helper reached
missing Conda before rejecting an invalid phase. After the change, all three
focused tests, Bash syntax, notebook JSON, diff checks, and embedded-helper byte
comparison pass. Local IPython transform compilation was unavailable because
IPython is not installed in the Mac environment. The ten-cell notebook remains
unvalidated on a fresh Colab VM; active r6 uses the earlier combined Cell4 and
must not switch numbering mid-run.

## 2026-10-18 16:32–17:06 UTC - r6 lost; first split replay started on r7

[Run/Failed] The r6 A100/High-RAM session used the pre-split six-cell notebook.
Its combined Cell4 printed successful pinned PyTorch2.1.2+cu121 and KNN-CUDA
installation but emitted no Cell4 wrapper marker. At about27 minutes the named
runtime disappeared from the server inventory. The user then directed stopping
the wait and continuing with split components; interrupting the local executor
returned exit130 and the CLI pruned the stale r6 record. No Cell5/6 or
no-background inference ran. As with r4, the backend exposed no definitive
termination cause, so package output is not treated as environment validation.

[User decision/Run/Open] The user directed a new session and per-component
execution. Fresh session `tta-scanobjectnn-nobg-a100-r7-20261018` is live on
A100/High-RAM endpoint `gpu-a100-hm-kkb-euw4a2-1d8qxj97k4u94`. Cell1 completed
and the CLI reconnected to the same VM. Cell2 created the Python3.8 environment
and stopped only at the known, explicitly deferred fastrlock wheel failure.
Planned gates: mount and verify Drive in Cell3, execute split Cells4–8 sequentially
with exact wrapper and phase markers, finish Cells9–10, then run and archive the
581-example no-background clean/Gaussian severity5 Point-MAE diagnostic. Keep
r7 live until the user explicitly declares task completion and permits closure.

[Code validation] The split setup and Colab skill contract run eight focused
tests successfully; Bash syntax, notebook JSON and scoped diff checks pass.
Initial bare-Python discovery failed only because numpy/torch were absent. A
fresh isolated uv environment with numpy, torch, scipy, h5py and PyYAML then ran
the complete suite:266 tests passed. The skill quick validator also reports
`Skill is valid!` in that environment. The first Cell3 attempt on r7 ended with
`ValueError: mount failed`. After user authorization, the TTY-backed CLI
`drivemount` reported `Mounted at /content/drive`; independent listing verified
MyDrive and the KNN wheel. The Cell3 retry then copied the wheel and emitted the
exact `SETUP_WRAPPER_CELL_3_COMPLETED` marker. Split Cell4/prepare is next.

[Code/Diagnosis] Inspection of CLI0.7.4 showed that `colab status` prints the
local session-state record's `running` field, not independently queried remote
kernel state. This explains the transient IDLE/BUSY contradiction during Cell3;
the lack of output was also expected while `drive.mount()` had not returned.
The operator skill now forbids conclusions from one status snapshot or output
silence and requires the same primary exec output, exact wrapper marker, and
native `.complete` marker. The regression test was RED before the change; all6
skill tests and official validation are GREEN afterward.

## 2026-10-18 17:17–18:02 UTC - r7 setup and no-background diagnostic complete

[Run] r7 completed split Cells4–8 with every exact wrapper marker and matching
`prepare`, `emd`, `chamfer`, `pointnet2` and `pvcnn-smoke` persistent marker.
Cells9–10 completed; the final verifier returned `status: passed` for
PyTorch2.1.2+cu121, CUDA12.1, A100-SXM4-80GB, native GPU operators, ModelNet40-C
and checkpoint assets. The r7 runtime remains live under the explicit lifecycle
contract.

[Run] Exact official `main_split_nobg` H5 SHA-256
`b7176ebd4b8f2218c8cca84b59617d96f5145d864924cc930b36eaf55931c9e1`
and released Point-MAE checkpoint SHA-256
`53f6c2e46d3c982c9c144a9c822acf5852ef626e2e3124ec0d165c64b9535dac`
produced clean504/581=86.74699% and author-order Gaussian severity5
248/581=42.68503%. Both complete batch32/seed0 runs loaded the checkpoint with
no missing or unexpected keys. Compared with the validated `main_split` runs,
the no-background gains are+15.3184pp clean and+11.1876pp Gaussian.

[Inference/Open] The dataset split is a material cause of the earlier low
accuracy but cannot explain Table3 by itself: no-background Gaussian-s5 remains
16.3150pp below59.0%. Exact Table3 corruption bytes and training/checkpoint
provenance remain required. The identical248/581 count for no-background-s5 and
main-split-s3 is not treated as protocol equivalence.

[Artifact] Local state/manifest and two validated ZIPs are in
`result/preparation/scanobjectnn_nobg_20261018T180104Z/`. Clean ZIP SHA-256 is
`f655a6524932dbefa20d12d57ac7c01b4b289873f5c9cb83af0ad73715f22e1e`;
Gaussian ZIP SHA-256 is
`b07c50d3169d70f16136f94559a583a4afb7ee8f73d8b451fe304bfd3dc602e3`.
CRC, exact seven-file membership, summaries and581-example totals pass. Drive
copy is `MyDrive/thesis/result/preparation/scanobjectnn_nobg/20261018T180104Z/`.

[Code/Diagnosis] The first diagnostic launch failed before state creation on an
exact source-hash guard: r7's `dev` checkout lacked `run_baseline.py`,
`research_artifacts.py` and `gsd_protocol.py` and had an older
`utilities_3dd_tta.py`. Uploading the exact four-file, SHA-guarded local source
snapshot allowed the safe retry. A separate monitoring audit proved that bare
notebook `subprocess.run` hid child heartbeats from the CLI IOPub stream even
though the remote helper emitted them. Cells5–8 now reuse the existing
line-streaming `_tta_run_checked`; the Colab skill requires IOPub forwarding and
independent browser-attachment verification. Focused tests were RED before both
rules and GREEN afterward; the skill validator passes.


## 2026-10-18 — multibackbone asset and classifier preparation

[User decision/Code] `gsd-multibackbone-study` was created at exact
`2684f11922d77696a26c2b954dcd0c43de5f5a6c`. The user has no author checkpoints
and authorizes published dataset-trained alternatives. Concurrent edits to the
Colab operator skill/setup record and their tests are preserved outside this
study's commits.

[Paper/Open] ICCV2025 GSDTTA Tables1–2 give all15 source macros of
66.51/71.38/66.99 (ModelNet40-C) and55.72/53.06/50.66 (ScanObjectNN-C), in
DGCNN/CurveNet/PointNeXt order. Main paper and supplement do not identify exact
checkpoint bytes, variant or inference preprocessing. Six published alternatives
were downloaded and strict CPU-loaded; none is asserted to be a GSDTTA paper
checkpoint. Two misleadingly named Scan CurveNet candidates were rejected
because their classifier heads have40 outputs rather than15. Full identities,
source revisions and uncertainties are in
[the study](gsd_multibackbone_study_20261018.md) and
[provenance summary](gsd_multibackbone_provenance_20261018.json).

[Run] The BFTT3D released ScanObjectNN-C clean581x1024 arrays have the same label
order as official `main_split`, and every point is an exact coordinate member
of its corresponding581x2048 H5 cloud (maximum nearest distance0). This verifies
split/order membership, not GSDTTA corruption-byte or seed identity. Select its
canonical15 severity5 arrays, excluding extra scale. Existing severity8 Drive
arrays and the Gaussian-only receipt are not reused as all15.

[Code/Run] Added a separate frozen classifier boundary and opt-in source/parity
runners, leaving existing Point-MAE callers unchanged. Ten focused boundary CPU
checks pass; real CUDA Point-MAE parity remains pending. PointNeXt's native batch
extension compiled/imported in existing r7's CUDA12.1/GCC11.4 environment without
GPU inference. A stalled local CLI stream was resolved only after completion
state/binary verification, then a bounded recovery archive was sealed. Drive and
local archive bytes478900/SHA-256
`1043480475cfc0f4262ad175ce22a092921a90ffb5ea507ce1bf43af3c089bfd`, CRC and
safe paths match. Raw evidence:
`result/preparation/multibackbone_20261018/`. Actual runtime source is dirty
`dev@a458cd4`, distinct from the planned local snapshot. The native binary SHA is
recorded in the provenance summary.

[Decision/Open] No accuracy experiment or GSD integration has run. First require
real Point-MAE parity, six source smokes and full15 source diagnosis; subsequently
compare “GSD-inspired latent spectral guidance + <backbone>” against the same
checkpoint/preprocessing's source-only result. Whole planned GPU phase exceeds
60min; comprehensive user approval is still pending. No numerical paper-parity
claim follows from strict-load success. r7 must remain live pending explicit
combined task-complete/close authorization.


[Run/Diagnosis/Artifact] Multibackbone preparation addendum19:51 UTC: all26
focused CPU tests pass. Real r7 Python3.8/torch2.1.2 CPU preflight strict-loads
all6 models, with CUDA uninitialized and no forward calls. First preflight's
wrong inferred ModelNet label shape was rejected; actual headers are2468x1,
not2468. A fresh revision2 manifest fixes only observed metadata, preserves
failed v1 and all data/code/weight bytes. Correct manifest SHA is
`e6421333fdaab6fdd30167ea905f3d829d40de77f78fe91b696c035caa02a07a`.
Passed CPU ZIP SHA is
`782225ef24f418fe4cdf41c9752a378684f02f0eed66921a21391075f8941d7e`;
Drive/local SHA and CRC match. Source snapshot SHA
`683924c4e8caad6459dfdf48caccfd545185501d3ea04257ae7f114028e09dd5`
describes base2684 plus the study overlay, distinct from dirty remote dev.
The full249654807-byte payload and39060-byte revision2 delta are verified on
Drive. Detailed recovery/failed-phase evidence is in the study note. GPU scope
is concretely prepared at [the phase note](gsd_multibackbone_gpu_phase_20261018.md),
but no long-GPU approval or GPU accuracy exists yet.


## 2026-10-18 20:08 UTC — approved campaign, persistence and first parity stop

[User decision] The user approved the prepared whole conditional8-hour GPU
campaign, seed0, and required Drive persistence after each model. Added verified
immutable per-corruption/parity-condition checkpoints plus final per-model ZIP
receipts; interrupted copies without a completed receipt are incomplete. All28
focused CPU tests pass; real r7 strict CPU preflight again loads all six models
with unchanged state hashes and CUDA uninitialized. Revision3 asset/source IDs
and Drive receipts are recorded in the current GPU phase note/provenance JSON.

[User decision/Run] The user subsequently explicitly requested closing all
assignments unused by this task. This supersedes the earlier don't-touch-other
assignments instruction for the two observed CPU assignments. They were released
using the installed Colab CLI client's unassign method (plain CLI stop accepts
only locally named sessions); server re-listing proves only protected r7 remains.
Receipt: `result/preparation/multibackbone_20261018/unused_assignments_release_receipt.json`.
The skill's foreground monitor remains live for r7. The agent explicitly states
that monitoring cannot guarantee Colab quota/maximum-lifetime retention; no
runtime-lifetime guarantee or fake GPU/anti-idle work is claimed.

[Run/Diagnosis] First actual parity phase started20:08:05 UTC and stopped before
any forward. SHA-verified original Point-MAE ModelNet payload contains NumPy
scalar training metadata unsupported by torch2.1.2's weights-only unpickler.
Strict-load success of the six alternative backbones does not test this legacy
payload. Failure was sealed and copied to Drive automatically; local ZIP SHA
`84b108a8ca186d3b0f171feb14acc832010f8f5ae5046a0279fcc7a208357599`
matches Drive receipt, CRC and failed config. GPU-job budget consumed11.328s.
No parity or accuracy passed. Use the existing legacy payload loading semantics
only behind exact known Point-MAE SHA guards; keep all six alternative loads
weights-only. A fresh snapshot and CPU check precede the short approved retry.


[Run/Artifact] 2026-10-18 20:14 UTC — Point-MAE real CUDA boundary parity
accepted on both datasets (3 conditions x32 IDs). All logits/predictions, RNG
post-states, inputs and model-state hashes match, max difference0.0. Accepted
ZIP SHA values are `61cef430...b7a456` (ModelNet) and `ab42b3b3...f87a19d`
under canonical `result/<dataset>/pointmae_boundary_parity/` paths listed in
the study. Drive/local SHA, CRC, full member manifests and NPZ pair equality
pass. Phase elapsed30.967s; no alternative backbone accuracy exists yet.
Legacy metadata failure was fixed with exact-open-handle SHA-gated original
Point-MAE payload loading only;29 CPU tests and8 actual strict CPU loads pass.
Revision4 source/manifest/Drive preparation details are in the study and current
GPU plan. The user approved8GPU hours and per-model/per-corruption persistence.
Only r7 remains after explicitly authorized release of two unused CPU
assignments; the single local monitor preserves CLI ownership, not a guarantee
of externally imposed runtime lifetime. Proceed to six source smokes.


[Run/Artifact] 2026-10-18 20:17 UTC — six source-only GPU smokes accepted:
all3 backbones x both datasets, Gaussian-s5 first32 original IDs, seed0/batch32.
Finite logits, exact class/output sizes, NPZ indices/argmax/counts, strict weights
and frozen-state hashes pass. Six final archives and corruption checkpoints
are verified on Drive; local CRC/safe paths/full manifests also pass. Elapsed
54.388s. No macro benchmark inference follows from prefixes. Advance
unchanged to six full15 rows; source discrepancies must precede GSD integration.


## 2026-10-18 20:35 UTC — full source and clean controls accepted

[Run/Artifact] Six full15 seed0/severity5 source evaluations and six clean
controls complete on existing r7, all2468 ModelNet/581 Scan main_split objects.
Independent validation recomputes137205 corrupted +9147 clean predictions from
indexed finite logits, pinned labels and argmax/counts. Strict weights and
full frozen-state hashes pass; every raw archive has matching Drive/local
SHA, CRC, safe paths and member manifest. Source macros DGCNN/CurveNet/PointNeXt
are58.7979/64.0113/65.8320% ModelNet and32.7826/52.0711/49.0878% Scan.
Clean values are89.7083/89.9109/92.5041% and68.6747/77.4527/92.0826%.
All15 phase20:18:18–20:24:20 UTC; clean20:26:51–20:28:04 UTC. Focused source
runner16 CPU tests pass; clean is explicitly singleton severity0 and does not
change default all15. Revision5 strict CPU preflight is again verified.

[Artifact] Derived immutable archive SHA
`35a3676efa75dc39084760a476ba086f6579de80ceee5faf03e6fa5c19cedfed`,19410 bytes,
local `result/preparation/multibackbone_20261018/source_clean_analysis_v1.zip`,
Drive `MyDrive/thesis/result/preparation/gsd_multibackbone_study/20261018T203352Z/source_clean_analysis_v1.zip`.
It contains exact12 run indexes, paper row mapping and independent validation/
comparison files; raw ZIPs remain separate and immutable. All per-corruption
and final per-model Drive receipts passed before advancing.

[Inference/Open/Decision] Exact GSDTTA weights and corruption/protocol identities
remain unknown. Known alternative checkpoint/training and preprocessing
confounds, unequal corruption deltas and weaker clean Scan DGCNN are recorded
in the source-results note. These do not isolate a unique quantitative cause.
Severity8->5 previously partially improved Point-MAE; severity1 failed to
reproduce13-column 3DD Table3. That is a different paper/backbone investigation,
not proof of GSDTTA severity. No tuning to published targets. Retain all six
fixed published alternatives for already-approved exploratory matched-source
GSD-inspired guidance; paper-reproduction gate remains open. First verify
three GSD native backend identities/no-build import, then integration CPU tests,
new immutable source deployment, GPU smokes and conditional full15.


[User report/Inference/Open] 2026-10-18 20:43 UTC — user proposes parking
DGCNN and prioritizing two-backbone matched guidance, then original3DD-TTA as
a subsequent comparison. PointNeXt+CurveNet is the provisional interpretation
of “ModelNet and CurveNet”; clarification pending. No guidance GPU launch yet.
The old severity1/Point-MAE investigation concerns3DD Table3, not a causal
explanation of GSDTTA's six new source rows. CurveNet/ModelNet still has a
7.37pp source gap. Fixed legacy800 guidance is a selected historical setting,
not a new-backbone optimum. Implementation preparation narrows to two heads;
source ZIPs remain immutable, future3DD/spectral0 studies stay proposals.

[User decision] 2026-10-18 20:44 UTC — user explicitly confirmed
PointNeXt+CurveNet; preserve both datasets, park DGCNN. Proceed within the
previously approved fixed guidance campaign, with two-head shared geometry.


## 2026-10-18 20:47 UTC — two-head guidance integration CPU gate accepted

[User decision] PointNeXt+CurveNet explicitly confirmed on both datasets;
DGCNN parked, its six source/clean results preserved. Original3DD-TTA and a
same-flow spectral0 comparator remain proposed next stages, not launched.

[Code/Run] New opt-in shared reconstruction runner and scoped native binding
pass33 focused CPU tests (plus10 unchanged FrozenClassifier checks earlier).
Actual r7 Python3.8/torch2.1.2 CPU preflight loads all4 audited native binaries
without JIT build, restores the original loader, leaves CUDA uninitialized,
strict-loads six alternative and two original Point-MAE models, and verifies
four selected matched-source rows against original all15 manifest/data bytes.
The original Point-MAE/GSD entrypoints and equations remain unchanged. Real
LION loading, B70 GPU memory/time and adaptation metrics remain the next smoke
gate; CPU checks do not establish those.

[Artifact] Revision6 manifest SHA
`c88e96de38aa3498f3e3989b286d52e1970a4f1a62d33f86d8e71bd8c9329e25`;
sourceZIP SHA `a43b60d5e62c3a25c6a302cb7509b0042b04846bfe40918570dbfe6bc3e01c5e`.
Preparation delta5523990 bytes SHA
`9dfca4fe1fe6595326a77f95646273826612f6553ce818366b4477551c207706`.
Actual CPU proof ZIP28303 bytes SHA
`e7a69695ff9cc09650040fb2c607b67f598ef62b230521454f2c00a2e37167ee`,
local `result/preparation/multibackbone_20261018/cpu_preflight_v6.zip`;
Drive `MyDrive/thesis/result/preparation/gsd_multibackbone_study/20261018T204639Z/`.
Source/preparation and CPU proof copies match Drive/local SHA; CRC, all nested
phase source members and exact executed deployer bytes pass. Audit v2 native
ZIP SHA `c77d71e934e7b52f65493e49957f2ff3f45986babf4cd4b6f3d862b10932fc2e`
also passes all99 member hashes and Driveroundtrip. CPU phase elapsed21.095s.

[Decision/Next] Retain fixed legacy800/beta2/spectral1.17/SCD1, normal10/BG30,
seed0/B70, all other predeclared raw/eval/updated-decoder policies. Each head's
full source preprocessing is separately RNG-isolated on the same decoded2048
geometry. Batch shards and corruption/final ZIPs have immutable SHA-verified
Drive receipts. Proceed to3-condition one-batch GPU smoke per dataset/head;
only after artifacts/finite geometry/logits/losses/frozen states/RNG guards pass, run full15.
Continue within the user's unchanged28800s GPU-work cap and preserve r7.


## 2026-10-18 20:53 UTC — two-backbone CUDA smokes accepted

[Run/Artifact] Existing r7 completed both selected heads on Gaussian,
Background and Density, first70 original IDs each, seed0/B70. All840 indexed
predictions independently validate finite logits/argmax/pinned labels/counts;
shards exactly concatenate to corruption NPZs. Six shared geometry batches
match across the two heads, all RNG guards and frozen classifier/LION state
hashes pass. Native bootstrap reports all4 pinned binaries/no-build. Raw/eval
LION loads successfully; peak whole-process allocation32381.92MiB (~31.62GiB).
Reconstruction takes~7s/normal batch and~13.8s/Background; full two-dataset phase
is estimated1.5–2h, within the existing8h approval. Smokes are partial subsets,
not all15 accuracies and not evidence of improvement over full source macros.

All4 final ZIPs and12 batch NPZ/diagnostic receipts were independently checked
against exact local/Drive bytes, in addition to per-corruption checkpoints.
Raw ZIPs live under canonical `result/<dataset>/gsd_inspired_latent_spectral_guidance/`;
run IDs and full hashes are in the provenance JSON and guidance smoke validation.
Smoke jobs consumed57.106+56.524s; no model/parameter setting changed afterward.

Immutable evidence ZIP local
`result/preparation/multibackbone_20261018/guidance_smoke_evidence_v1.zip`,15264bytes,
SHA `4760b814c94b3bab81f26b9954e872a85663dd106407f72184af2922df44de75`;
Drive `MyDrive/thesis/result/preparation/gsd_multibackbone_study/20261018T205237Z/`.
It contains the exact executed CPU verification phase, ledger, final phase
state,12 Drive receipt audit and independent derived analysis/source bytes.
Local/Drive SHA, CRC and all member identities pass. Current code batch is
pushed as fbb096b; executed snapshot remains separately identified by revision6.

[Decision/Next] Run fixed full15 seed0 for CurveNet+PointNeXt, both datasets,
with batch-level immutable receipts and per-corruption/final model ZIPs. Compare
only to each own fixed full source baseline. Original3DD-TTA and spectral0
controls stay future proposals. Preserve r7 and the sole local monitor.


[Run/running] 2026-10-18 20:53:36 UTC — fixed full15 two-head phase launched
on protected r7 through monitor97631. Exact controller SHA
`c609a312d72068154c244ddeaccb3c9b3f8620c9431c17fc4b3a76f84f6981d7`,
revision6 manifest/source unchanged. Phase path
`/content/gsd_multibackbone_study_20261018/gpu_phases/20261018T205336Z_guidance_all15/`.
ModelNet run IDs `20261018-205338_curvenet-seed0` and
`20261018-205339_pointnext-seed0`; Scan follows automatically only after both
ModelNet final ZIPs verify on Drive. First Uniform batches are producing
verified immutable Drive shards. Prior GPU-job consumption645.614s of28800s.
Estimate1.5–2h for full phase, existing approval unchanged; no new3DD-TTA run.
Do not start another cell or duplicate job while this phase is active.


[Run/Partial campaign] 2026-10-18 21:00 UTC (local date2026-10-19) — first
full corruption accepted while the unchanged full15 phase continues. ModelNet
Uniform has2468 indexed predictions per head. CurveNet source1661/2468=67.3015%
versus guidance1774/2468=71.8801%, +4.5786pp (271 corrected/158 harmed objects).
PointNeXt source1117/2468=45.2593% versus guidance1880/2468=76.1750%, +30.9157pp
(844 corrected/81 harmed). Both immutable corruption ZIPs were downloaded from
Drive; receipt SHA/bytes, safe paths, CRC, every checkpoint member hash, labels,
IDs, finite logits/argmax/counts and original-source predictions independently
pass. Local paths are
`result/preparation/multibackbone_20261018/full_modelnet_<backbone>_uniform_checkpoint.zip`;
ZIP SHA values are `d2ed9e9edb465f28d85b41652fba4c56ece8976986fc011ec80ef66a1dd6cf32`
(CurveNet) and `579b5a7b74ecb9076e8515a152fc7c627e342453d218b0e5a97ef4367b80526c`
(PointNeXt). Drive roots are the current205338/205339 run directories,
`corruption-uniform.zip` plus receipt. Derived counts are in
`uniform_full_checkpoint_validation.json` under the same local preparation root.
These are single-corruption descriptive gains, not all15 means or isolated
spectral contributions. No setting changed after observing the labels.


[Run/Partial campaign] 2026-10-18 21:07 UTC — full ModelNet Gaussian
checkpoint downloaded from Drive and independently verified for both heads:
CurveNet source1902/2468=77.0665% ->1770/2468=71.7180%, -5.3485pp
(175 corrected/307 harmed); PointNeXt1356/2468=54.9433% ->1871/2468=75.8104%,
+20.8671pp (641 corrected/126 harmed). Receipt size/SHA, CRC/safe paths,
checkpoint member hashes, pinned IDs/labels, finite logits/argmax/counts and
frozen classifier hashes pass. ZIP SHA values:
CurveNet `b1251937f74ee9ecb1a9457c9db405826bfd80c461f30a1e8e8e0d44f5ad0379`;
PointNeXt `ef5424b8f100ba9e8bdccfd808c23a6e379e2c567e2e19cf0a77e1e92d5a48a5`.
Local files are `full_modelnet_<backbone>_gaussian_checkpoint.zip` and
`gaussian_full_checkpoint_validation.json` in the preparation root. Drive
roots remain205338/205339, `corruption-gaussian.zip` plus receipt. Mixed
positive/negative corruption effects preclude an all15 benefit claim now.
Full15 continues unchanged; no target-based configuration selection occurred.


[Run/Artifact] 2026-10-18 22:05 UTC — ModelNet full15 accepted: CurveNet
64.0113->65.1864%, +1.1750pp; PointNeXt65.8320->66.4722%, +0.6402pp. Independent
74040-prediction/540-shared-batch checks pass, full classifier/LION states and
RNG guards unchanged. Each head improves6/worsens9 corruptions; no universal
benefit or isolated spectral claim. Joint duration4165.243s; raw final ZIPs
are verified on Drive and locally. Derived8837-byte analysis ZIP SHA
77ff619a008b881702358b83e4fbe54e6518bf3904cbdb17c13a6500389f1eff passes actual
Drive upload/download roundtrip and all member identities. Full identities,
per-corruption table and interpretation are in the new guidance-results note.
Scan full15 now runs; no extra GPU phase or config change.


[Run/Artifact/Inference] 2026-10-18 22:23 UTC / 2026-10-19 local — complete
two-backbone guidance phase accepted. Scan main_split581 full15: CurveNet
52.0711->55.0086% (+2.9375pp), PointNeXt49.0878->45.2094% (-3.8784pp).
Combined with ModelNet +1.1750/+0.6402pp, the fixed legacy policy benefits3/4
matched cases descriptively and harms Scan PointNeXt. Single seed; no universal
benefit, isolated spectral attribution or new optimality claim. Scan CurveNet
improves7/worsens8 corruptions; PointNeXt improves5/worsens9/ties1.

Independent91470-prediction/675-shared-batch analysis and actual Drive reads
verify all4 final ZIPs,1350 batch receipts and60 corruption receipts. Frozen
classifier/LION states, RNG/geometry guards, source/data/preprocessing linkage,
CRC and all member hashes pass. Exact raw/source identities and per-corruption
results: [complete report](gsd_multibackbone_guidance_results_20261018.md).
Final immutable evidence183296 bytes, SHA
`ef34d122fcf38f36a9a85a497f3aee0fc1584d1876f797167f7ff310574f90a3`, local
`result/preparation/multibackbone_20261018/guidance_all15_evidence_v1.zip`;
Drive preparation root `20261018T222327Z/` has the exact archive/receipt.
All downloaded and nested member bytes verify. Full guidance5169.979s;
whole GPU-job ledger5815.594s of28800s. Executed revision6/source hashes remain
unchanged from accepted smokes; code batch fbb096b, prior accepted record e19cb75.
No re-evaluation or test-label tuning followed the mixed result. Backups retain
completed outputs, not raw decoded geometry/latent/RNG restart state.

[Decision/Open] Original3DD-TTA with matched heads and same-flow spectral0
remain subsequent proposals, not run. Replication could falsify the one-seed
pattern; matched controls could attribute the benefit or harm. Exact paper
weights remain unavailable. Preserve r7 and monitor; no teardown authorized.


[User decision/Code/CPU/Open] 2026-10-19 06:02 UTC — user requests original
3DD-TTA for CurveNet/PointNeXt, then DGCNN with original3DD and GSD. DGCNN
parking is superseded for this extension; retain its fixed weaker source model.
Opt-in runner adds method/head selection while defaultGSD and unchangedtta.py
math remain intact. Root47CPU tests pass. Actual r7 CPU gate strict-loads8
models, binds6source rows, audits4no-build native binaries and actualDDIM
5/35 schedules; CUDA uninitialized. CPU proof33902bytes SHA
`c725f6cfe02de9a845562e7bb938f979e9c1a8709fe084d452ad0ebf04f5c769`;
Drive/local roundtrip of delta5464063bytes also verifies. Revision7 manifest
`78cdb53891bc0714dacd100eb220a5f6deb26bfe36f4e10b0aaa16f9aced60f9`;
sourceZIP `f82cf5052b8100591df679b159acec9f172144c5f6a0a916c5a5255cadeed4cf`.
Parent acc27d3; exact execution source is the separately sealed overlay.

Prepared6joint full jobs/8new model rows,182940predictions, seed0, severity5,
ModelNet2468/Scan main_split581. OriginalB32/5–35/originaldecoder/alphaTrue
versus GSD B70/10–30/updated/alphaFalse is whole-policy, not spectral causality.
Estimate2.5–3.5h, new4h cap; single explicit duration approval still pending
before any extension GPU smoke/full. Old four GSD rows are reused.
Detailed commands/hashes/checkpoint links/stop/persistence/acceptance plan:
[extension note](gsd_multibackbone_3dd_extension_20261019.md).
Drive root `.../preparation/gsd_multibackbone_study/20261019T060200Z/`.
Protected r7/monitor remain live; only stale local liveness client was replaced
by a fresh successful bounded audit. No runtime rebuild/teardown or GPU run.


[User decision/Run/running] 2026-10-19 06:16 UTC — user “Devam et”
approves the prepared2.5–3.5h extension with14400s cap, selected smokes and
conditional full15. Exact scopeSHA e0eafe5938907d6de45803daa550f486567e86e532cd1f3cbb81362541b74f41
unchanged; accepted preparationcommit fd7a82d. Approvalactivation is persisted
to Drive and locally,3756-byte immutable ZIP SHA
`a85a588bfaf49e6c389da4525864aed6581dd13c934167f2544013783a8e0bee`,
Drive preparation root20261019T061550Z; exact scope/approval/executed source
bytes, CRC and Drive/local SHA pass. No additional launch approval is needed
for this same phase within its cap.

GPU smoke starts on protectedr7 via solemonitor97631: phase
`/content/gsd_multibackbone_study_20261018/gpu_phases/20261019T061610Z_extension_smoke/`.
Firstjob original3DD CN+PN ModelNet/B32; remainingpredeclared6joborder and
all8outputmodels unchanged. Full15 still requires independent smoke acceptance.
Each batch/corruption/model writes verified Drive evidence. Runtime preserved.


[Run/Artifact] 2026-10-19 06:21 UTC — all6selected extension CUDA smoke
jobs/8model bundles pass independent996-prediction/18shared-geometry validation.
Native4no-build, exact checkpoint/source preprocessing, finite geometry/logits,
strict/frozen classifier+LION hashes and RNG isolation pass. Original method
actual full/5-or35 DDIM schedules match the locked config. All24batch receipts,
24corruption receipts and8final ZIPs physically match Drive/local SHA.
Smokes remain partial prefixes, not full15 accuracies or gain evidence.
Peak whole-process allocation: originalCNPN ModelNet35447.222MiB,
Scan17931.125MiB; DGCNN GSD32366.378MiB, original14494.007MiB (maxdatasets).
Cumulative smoke jobs250.287s of14400s new cap; fixed source/settings unchanged.

Immutable smoke evidence21819bytes SHA
`0b1a91476eb42a649225f8bf2c91ac004ccdab9eb7adf64afddcb4598de0808b`;
local `result/preparation/multibackbone_20261018/extension_smoke_evidence_v1.zip`,
Drive preparation root20261019T062114Z. Actual download, CRC, all nested
manifest members, exact executed finalizer and analysis source verify.
Nested analysis ZIP10896bytes SHA
`a863fea56c71b469ff08c3794440be1f7ec0a39a0df1d490d212dfb83be62404`.
Standalone analyzer revision3 fixes a not-yet-executed revision1 local variable
shadow and adds declared partial/full job coverage checks; actual raw inference
source is unchanged. No GPU rerun was needed for that CPU-only analyzer fix.

[Run/running] Fixed full15 begins06:21:48UTC on protectedr7/monitor97631:
`/content/gsd_multibackbone_study_20261018/gpu_phases/20261019T062148Z_extension_all15/`.
Exact controllerSHA ccd395b0fbda7662da17daa13542151fcbc410e9368d10f98775645238cdb041.
OriginalCNPN ModelNet first, then Scan, then DGCNN GSD/original pairs.
Batch/corruption/model Drive persistence and whole14400s job cap remain active.
No further approval required for this approved scope; no teardown authorized.


[CPU/Artifact] 2026-10-19 — verification hardening during unchanged full GPU
phase: finalizer review required exact NPZ+diagnostic receipt membership and
comparison to phase-pinned sealed ZIP member identities, rather than mutable
bundle-directory files alone. New `finalize_extension_all15_template_v2.py`
implements both. Rechecked all24 actual smoke receipts against pinned sealed
ZIPs: all contain exactly2 expected files and every byte identity matches.
No missing/mismatched actual artifact or inference/source change occurred.
Derived binding verifier+validation ZIP1399bytes SHA
`693b2bc329802b53845d160424de4676ca8f513aa97c1e049b44ba8b3453657a`,
local `result/preparation/multibackbone_20261018/smoke_sealed_member_binding_v1.zip`;
Drive062114Z preparation folder has exact uploaded/downloaded bytes and CRC.
This closes the generic receipt-verifier gap without repeating any GPU work.


[Run/Artifact/Inference] 2026-10-19 06:56 UTC — ModelNet original3DD full15
accepted: CurveNet67.0719% (source64.0113,+3.0605pp), PointNeXt68.2928%
(source65.8320,+2.4608pp). Previously accepted GSD65.1864/66.4722% is lower
than original by1.8855/1.8206pp. Exact paired IDs show GSD corrects2250/2273
but harms2948/2947 events relative to original. Single-seed whole-policy
comparison, not isolated spectral causality; no setting changed.

74040predictions/1170shared batches, frozen states/RNG, actual scheduler, all
member hashes and Drive/local raw ZIP SHA pass. Joint original job2023.697s.
Derived16321-byte matched analysis ZIP SHA
`85ac78483c9ad5eb32e41aa7a40d6b5c9d82e4676ae76b6d957681d26418c5a8`
passes actual Drive roundtrip and every manifest member. Full raw identities,
source/oldGSD links and per-corruption results in
[matched comparison](gsd_multibackbone_method_comparison_20261019.md).
Scan original CN/PN now running; DGCNN jobs follow unchanged within4h cap.
Replicated seeds or matched same-flow controls could falsify/attribute the
one-seed ordering. Preserve r7/monitor; no additional GPU policy/search.


[Run/Artifact/Inference] 2026-10-19 07:06 UTC — Scan main_split581
original3DD accepted: CurveNet55.2381% (source52.0711,+3.1670pp),
PointNeXt49.6845% (source49.0878,+0.5967pp). PriorGSD55.0086/45.2094%
is0.2295/4.4750pp lower than original. Whole-policy seed0 comparison only;
small CurveNet difference is not stable superiority evidence. No settings
changed after observations. Both original datasets now91470 predictions/1455
shared batches independently pass frozen/RNG/scheduler/labels/logits/ZIP
checks. Joint Scan job508.593s; ledger2782.578s before active DGCNN job.
Immutable22758-byte combined analysis ZIP SHA
`8f3be7464f78c12dcf4eb588019fa131ba41f9241980eda71a21d2b7ccd35d64`
passes actualDrive upload/download, CRC/all members. Exact paths/raw SHAs and
paired corruption analysis are in the current method-comparison note.

Primary CLI stream became silent after07:01, but read-only file-service
audits confirmed Scan had completed normally and DGCNN GSD ModelNet was
active/advancing (run20261019-070402_dgcnn-seed0). Server still lists the
exact r7/A100 endpoint. Do not rerun/duplicate or kill/restart the runtime;
continue solemonitor plus immutable file-progress snapshots. At final phase
completion, independently check .complete/state/ledger before repairing any
stale local client and submitting the CPU finalizer.

## 2026-10-19 08:09 UTC — Unexpected r7 loss interrupts DGCNN GSD

[Run/Code/Open] Approved4h original3DD/DGCNN extension, source batchfd7a82d /
executed v7 snapshotf82cf505…deed4cf, accepted-result HEAD389dea3. r7 A100
assignment disappeared from repeated server inventories around08:05UTC;
backend cause unknown and no stop/release requested. Last read-only log
08:03:20UTC proves13 complete ModelNet corruptions plus Occlusion batch6 /
490 examples:32574 observed prediction events,475 batch Drive acknowledgements.
Full DGCNN accuracy is incomplete; ScanGSD and both originalDGCNN jobs did not
start. Accepted CN/PN original4rows and matched source/priorGSD artifacts remain
unchanged and verified. Real RNG state was not saved; no exact mid-run resume.

Local loss bundle `result/preparation/multibackbone_20261018/r7_runtime_loss_20261019T080916Z.zip`,
62808bytes SHA25668986b855cfc1e1d30633aa5ace7d84a81ab0e302ed02fd8a140d12aa6853b3c;
CRC/all15 manifest entries/16members pass. Drive backup and actual interrupted
shard recovery pending: saved browser site permission blocksDrive, user asked
to enable it. Completed-job ledger2782.578s excludes approximately61min active
interrupted job; do not undercount. Only stale local CLI client58698 killed
08:07:03UTC after runtime absence; monitor34633/97631 preserved, reportsLOST.
Decision: rescue existing Drive evidence, retain source/checkpoint/protocol,
reassess fresh remaining4-job duration/cap, no GPU rerun yet. Falsifier: a
complete hash-verified DGCNN final artifact or surviving exact endpoint would
supersede the partial/lost status; neither is currently observed.

## 2026-10-19 08:33 UTC — New r8 CLI recovery awaits Drive consent

[User decision/Run/Open] User reports no Drive entry in browser blocklist and
explicitly authorizes a new CLI session/Drive connection for artifact rescue.
A100 High-RAM `tta-multibackbone-recovery-a100-r8-20261019`, endpoint
`gpu-a100-hm-kkb-ass1c0-xawnnd6jnsdw`, allocated08:15UTC; no alternate GPU
selected. Cell1 exact wrapper/reconnect passes; Cell2 only the previously
user-deferred fastrlock0.8.4/Pip failure. Official CLI Drive mount80871 awaits
user Google consent; no new research GPU run or artifact recovery claimed.
Local evidence50859byte/27member ZIP SHA256
`9b803b9f53078050ee1d9bcd6655ba2df285ab8afdf85b9aa82536f92cf38f35`,
`result/preparation/cli_multibackbone_recovery_20261019_r8/r8_setup_cells12_evidence_v1.zip`;
CRC/all member identities pass, consent state excluded, Drive backup pending.
Local monitor63286/session69569 temporarily suspended during external Drive
mount to prevent false-idle probing; resume exact PID after mount. No runtime
stop/release requested; old r7 monitor remainsLOST. Next: obtain consent,
verify Cell3, recover/hash-bind r7 batch/corruption artifacts on CPU, backup/
download/verify then Cells4–10. Full DGCNN rerun requires duration/cap review;
accepted4CNPN original triplets remain unchanged. See current recovery note.

## 2026-10-19 08:52 UTC — Independent remote Drive auth deadline diagnosed

[Code/Run/Open] r8 first interactive mount80871 timed out locally (600s).
Second40124 returned remoteValueError/mountfailed despiteCLIexit0 and user
consent. Installed `google.colab.drive.mount` has an independent120s auth
request deadline. DriveFS auth failure08:38:49UTC precedes user confirmation
around08:41, consistent with that remote timeout. Expected Drive path absent;
no artifact recovered. Read-only CLI console inspections detached normally.
Scoped local helper preserves installed CLI/account and extends only this
mount call toVM900s/local1200s; self-test and actual remote command verify.
Third TTY83156 awaits fresh consent; monitor63286/69569 remains suspended to
avoid concurrent notebook probes, resume after mount. No researchGPUforward.
Diagnosis ZIP12956bytes SHA2561fb90f4db8a829637349b291de0134a49c919fa12055cbfcc6e29fd75b42f070,
`result/preparation/cli_multibackbone_recovery_20261019_r8/r8_drive_timeout_evidence_v1.zip`;
CRC/10members/all identities pass; no OAuth state/URL included. Drive copy
pending. Unchanged v7 full asset payload247002524bytes SHAce9c797c…ac1333,
623members,8upload parts complete; not deployed or executed. Next action is
finish current Google consent, Enter83156, verify filesystem/Cell3 then CPU
recovery; do not infer successful mount from user consent or exit0 alone.

## 2026-10-19 09:05 UTC — r8 fresh Drive request after expired consent window

[Run/Code/Open] Third extended mount returnedValueError09:01 after its15min
VM deadline. One assistant-displayed URL also contained a transcription error;
new consent URLs are copied from CLI verbatim, no invented causality. Fresh
helper remote30min/local35min passes scope test, SHA605fc98d…8c4a2. First new
call lost WebSocket; server/file service survived. Read-only kernel audit and
guarded interrupt cleared only abandoned auth kernel44896965; setup kernel
preserved, all kernels idle before retry. Current TTY77142 now awaits new
Google consent from09:05; Drive still physically unverified, monitor63286/
69569 suspended during external mount, no GPU research or runtime teardown.
Next: user consent/Enter77142, verify Drive/Cell3, then recover actual DGCNN
shards. Prior accepted results and source snapshot remain unchanged.


## 2026-10-19 09:21 UTC — Timely r8 Drive consent hit a hidden HTTP reset

[User report/Code/Run/Open] Within-window consent forTTY77142 failed at
09:09:56.523UTC with ConnectionResetError / Connection reset by peer inside
the propagation hook; installed runtime suppresses this exception at DEBUG.
Therefore timeout alone is insufficient for the latest failure. Stale HTTP
pool is an unconfirmed explanation. Fresh-challenge same-request recovery
returned dry-run false and sent no reply/cell. Guarded interrupt cleared only
that auth kernel; setup kernel/runtime preserved and all idle before retry.
Fresh helper clears only its HTTP pool before finalPOST, sets45s deadlines;
scope/header checks pass, actual mount unverified. TTY87017 now awaits fresh
consent; remote1800s/local2100s. Monitor63286/69569 remains suspended during
external mount. No r7 shards retrieved or researchGPU run. Local9member/12625byte
ZIP SHAa0a3fff927224cf1fac7a4a02ad3b3011b3cbaedf325ba0f71fa8c593601ae38,
`result/preparation/cli_multibackbone_recovery_20261019_r8/r8_drive_connection_reset_evidence_v1.zip`,
CRC/all manifest identities pass; Drive copy pending. Sanitized evidence omits
URLs/state/credentials. Next: user confirms newest URL, Enter87017, verify
filesystem then Cell3/CPUrecovery; do not infer mount from consent/exit0.


## 2026-10-19 09:32 UTC — Drive consent renewed at user request

[User decision/Run/Open] New consent URL generated by unchanged CLI helper,
TTY53559. Old waiting-auth kernel interrupted after identity audit; all kernels
idle before retry, old local CLI terminated, VM/setup preserved. Approximate
remote deadline10:02UTC. No researchGPU/artifact recovery or new method evidence;
existing diagnosis archive remains applicable. Next: user confirmation/Enter
sameTTY, verify physical Drive before Cell3/CPU recovery. OAuth URL/state excluded.


## 2026-10-19 09:39 UTC — User-requested Drive link renewed

[User decision/Run/Open] CurrentTTY44538 supersedes53559, same unchanged helper
and r8 endpoint. Prior auth call/local client ended after guard/audit; setup
preserved. New consent deadline approximately10:09UTC. No inference or recovery;
existing diagnosis evidence unchanged, consent URL/state excluded.


## 2026-10-19 09:56 UTC — r8 Drive mount and Cell3 actually verified

[User report/Run/Code/Open] User confirms latest request; fresh HTTP propagation
succeeds09:48:39UTC and mount completes. Actual research directory and exact
Cell3 marker verify09:52:16. Python3.8.20/remote dev@a458cd46/KNN wheel hash
recorded in recovery note. Same monitor63286/69569 resumed and due liveness
probe finished before Cell3. CPU inventory now running; no new researchGPU.
Local immutable mount ZIP77324bytes/9members SHA2ca5392ee2efb91eaf89fac2f53b09cc48ce7b7c9a690b7cd2802ee2e1828cb4
CRC/all identities pass; uploaded, Drive backup/roundtrip pending. Includes
earlier setup/diagnosis ZIPs and safe success/receipt evidence. Next backup,
parallel CPU recoveryv2 (all hash guards retained), download/verify, Cells4–10.
No recovered coverage or accuracy accepted until physical archive validation.


## 2026-10-19 10:02 UTC — Mount evidence accepted; r7 rescue copying

[Run/Artifact/Open] Mount evidence77324bytes SHA2ca5392ee2efb91eaf89fac2f53b09cc48ce7b7c9a690b7cd2802ee2e1828cb4
passes physicalDrive and fresh local download/CRC/all members. Drive directory
r8_mount_20261019T100157Z under study preparation; full paths in recovery note.
Serial read-only inventory intentionally interrupted after9min10s; v2 retains
all receipt guards and copies8files concurrently. Active10:02:19 on same69569;
1469files enumerated,100copied by10:02:33. No recovered result yet accepted and
no GPU inference. Next exact recovery marker, actualDrive ZIP download and
independent partial prediction validation, then remaining setup.


## 2026-10-19 10:09 UTC — r7 DGCNN partial evidence independently accepted

[Run/Artifact/Code/Open] Parallel CPU rescue1469files completes10:04:56UTC.
32994indexed predictions,481batch receipts,13complete corruption ZIPs plus
Occlusion910/2468 validate;420more events than last local loss observation.
Raw147769635bytes SHAe411595190ec043f964f42d84e4aeb4e23312d7403b4735310933a6f3f48bc8a
and derived13512bytes SHA84aca14c813280630740c80d6245ec7f226b2560ffcacbc81432f60f36f8bf35
pass actualDrive/local roundtrip/CRC/member and indexed prediction/source/
frozen classifier checks. Exact local/Drive paths and verifier/source hashes
in current recovery note. Original loss ZIP nested unchanged onDrive. Not
full15, no actual RNG state or final interrupted LION state check. First tiny
derived backup lost local WS during cwd bootstrap; audited kernel idle/server
live before local-client cleanup/retry; second passed, no inference repeated.
Decision: retain partial evidence, complete fresh setup (Cell4 running10:08:35),
then CPUproof and concrete remaining-phase/RNG plan/approval if>60min. Existing
source/CNPN comparisons unchanged; no new researchGPU or runtime shutdown.


## 2026-10-19 10:33 UTC — Setup Cells4–7 evidence Drive/local verified

[Run/Artifact/Code/Open] Cells4prepare/5EMD/6Chamfer/7PointNet++ each pass
exact wrapper and physical phase marker before advancement. Same63286/69569
now runsCell8/PVCNN, no researchGPU. Partial setup ZIP118027bytes SHA256
f0d83589a168bc70cebef273d4531410acf8597bbd0eaa601fab53cffb65c020
passes actualDrive/file-service upload/freshdownload/CRC/all identities.
Paths and exact times in current recovery note. Includes exact4execution
events/sources and nested prior evidence, no consentURLs/state. Fullsetup/
compiled binaries/proof pending finalCell10 collector. Prepared DGCNN scope
reuses13full rows, newOcclusion/LiDAR RNG boundary,59386new full-eval events
plus408smoke; estimate65–90min/cap120. Scope/controllers parse and actual pure
command assertions pass; no user run approval or inference launch. Complete
setup/strictCPUproof/immutable readiness before requesting the one >60min
approval. Existing accepted results/partial rescue remain unchanged.


## 2026-10-19 11:01 UTC — Complete r8 environment evidence accepted

[Run/Artifact/Code/Open] All10setup cells complete (sole Cell2fastrlock
deferred). Cell8 original stream lost, actualnative marker/serveridle verified;
revalidation60s SDK request timeout emitsalready-complete skip and exactmarker,
no rebuild/VM restart. Cell9passes10:45:43, Cell10nativeGPU/environment verifier
passes10:48:22. NVIDIAA100-SXM4-80GB/Python3.8.20/Torch2.1.2+cu121/CUDA12.1,
FPS/KNN/Chamfer/EMD/data/checkpoints pass. Complete3045275byteZIP SHA256
f1590dc98a1c8f44a34bb46af0c238f309bbf8b0b36fd659e8728d9b6be81f81
passes actualDrive/local CRC/all31entries/source-log equality. Includes3native
.so bytes,5markers and full publicsource/env/toolchain/verification. Paths
and timeout audit in recovery note. Same69569 begins unchangedv7 restoration/
CPUproof11:01:00; no new researchGPU or approval activation. Next immutable
CPUproof/readiness archive and one concrete >60min remaining-phase approval.


## 2026-10-19 11:35 UTC — r8 lost after native identity guard; r9 setup

[Run/Code/Artifact/Inference/Open] v7CPUproof rejects freshchamfer_3D.so vs
pinnedr7bytes before model loads; source/payload identities pass. Failed30128byte
ZIP SHA7f332f7936cfad75421f10c3fec372085a50fae054eb5c0f9e78caf9ea6765a4
onDrive, localreceipt saved. Exact4native archive members validate offline;
restoration source prepared, not executed. r8lastassigned11:03, firstmissing
11:26 and repeated inventories empty; no teardown. HostIdleSleep11:03:30
withwake11:30 overlaps monitor gap, but backend loss reason remainsunknown.
Local3041193byte/8member lossZIP SHAaa219a45161dd1b0b28553bb1d7c846be87bb3644fc8d9a5c9ee4f664bf5cff2
CRC/all identities pass, Drivependingnewmount. Complete setup/native3.so and
32994DGCNNpredictions remain accepted/Drive-local safe. Under existing setup/
retry authorization allocatedr9 A100HighRAM, Cell1passed/sameVMreconnect and
Cell2running. Monitor70119/63241 envREQUEST_TIMEOUT60; caffeinate70055/51775
bounded3h hostawake, no Colab fakework or lifetimeguarantee. No researchGPU or
remaining-phase approval. Full paths/exacttimestamps in current recovery note.


### 2026-10-19 11:46 UTC — r9 Drive-consent gate

[Run/Open] r9 Cell2 exactmarker completed11:40:39UTC; only known deferred
fastrlock failure. Cell1/2 complete, Cells3–10 pending, no new accuracy.
Fresh r9 interactive Drive authorization (TTY94406) must be completed before
checkedCell3; previous r8 confirmations are historical. Same monitor70119/63241
temporarily suspended for exclusive mount, to resume after verified mount.
Consent nonce is not archived. Full handoff and immutable accepted evidence:
[recovery note](gsd_multibackbone_recovery_20261019.md#1146-utc--r9-cell2-complete-new-drive-consent-pending).


### 2026-10-19 12:33 UTC — r9 Drive/Cell3 verified

[User report/Run/Open] Timely fresh consent83619 propagated and mountedDrive;
actualdirectory listing and downloadedCell3 receipt verify. ExactCell3 marker
12:31:02, Python3.8.20/dev@a458cd4/wheel809a43da…586cd0. Same70119/63241 runs
Cell4; no new accuracy. Mount bundle19598bytes SHAda9491d0…5231e6 localvalid;
Drive backup/roundtrip pending afterCell4. Prior failedr8 CPU rawZIP now
Drive/local size/SHA/CRCverified. r9v2 remaining scope preparedonly, no GPU
approval. [Full handoff](gsd_multibackbone_recovery_20261019.md#1233-utc--r9-drivecell3-accepted-cell4-running).


### 2026-10-19 12:40 UTC — r9 mount/r8 loss archival accepted

[Run/Artifact/Open] CLI uploads into absent actualDrive filenames and fresh
Drive-download roundtrips verify mount19598bytes SHAda9491d0…5231e6 and
r8loss3041193bytes SHAaa219a45…bf5cff2, including CRC/allmanifest members.
Cell4 still installingCUDA packages; no new inference. Known pip conflict
warnings retained for final actual verification. [Full paths/current state](gsd_multibackbone_recovery_20261019.md#1240-utc--mount-and-r8-loss-bundles-verified-on-actual-drive).


### 2026-10-19 12:53 UTC — r9 native preparation stage archived

[Run/Artifact/Open] Cells4–7 each pass exactwrapper plusactual requiredmarker;
Cell8 PVCNN running. Partialsetup2928313bytes SHA668852b7…83be677 includes
3actualbaseline binaries,4markers and exactexecution evidence. ActualDrive/
local freshdownload SHA/CRC/safe paths/allmembers pass. No inference or GPU
research approval. [Full paths/gates](gsd_multibackbone_recovery_20261019.md#1253-utc--r9-cells47-archived-pvcnn-running).


### 2026-10-19 13:03 UTC — r9 full environment accepted

[Run/Artifact/Open] All10 exactsetupmarkers and actualnativeGPU/data/checkpoint
checks pass. FullsetupZIP2984884bytes SHA82737111…d0601e actualDrive/local
size/SHA/CRC/safe paths/all31members verify; all11collectorcommands exit0.
Source/env/native binaries archived; remote dev@a458cd4 differs fromresearch
snapshotf82cf505…deed4cf. Same70119/63241 restores unchangedv7 assets/raw
recovery; pinnednativeCPUproof and >60minGPUapproval stillpending. No new
accuracy. [Full paths/evidence](gsd_multibackbone_recovery_20261019.md#1303-utc--r9-ten-cell-setup-accepted-unchanged-v7-restore-running).


### 2026-10-19 13:13 UTC — r9 CPU proof/readiness accepted

[Run/Code/Artifact/Open] Four exactpinnednatives restored withfreshbytes
preserved; missing r7-specific multimethod1.9.1 andexactlegacyScanPointMAE
asset restored after immutablefailedproofs. No broaderpipchanges. Unchanged
CPUproofpasses8strictloads/6matchedsource/no-build/CUDA-uninitialized/DDIM5/35.
Finalproof2978673bytes SHAa06fbba2…7df72a3 andreadiness11411412bytes
SHAfa3cb67a…7222786 passactualDrive/local SHA/CRC/allmembers. No inference.
SoleliveA100r9/monitor70119/63241, newboundedlocalawake73723/64954 retained.
Distinct65–90min/shared120min remainingDGCNNphase readyforoneexplicitapproval;
Driveconfirmationisnotthatapproval. [Full paths/failed-to-passed chain](gsd_multibackbone_recovery_20261019.md#1313-utc--cpu-proof-and-immutable-readiness-accepted),
[concreteplan](gsd_multibackbone_dgcnn_recovery_plan_20261019.md).


### 2026-10-19 15:10 UTC — four DGCNN GPU smoke tests accepted on r9

[User report/Run/Code/Open] “Tamam bu testleri de çalıştır” authorizes only
the4shortGPU tests, scope4c2c4854…a4b139/separate1800s ledger; no longphase
activation. Existingr9A100, frozenv7source/assets/checkpoints/nativebytes.
Gaussian+Background/seed0/s5, GSD B70/originalB32, Scanmain_split581.
All4jobs complete15:04:33–15:07:08UTC:408predictions/8batches,154.552s jobwall.
Independent rawlogit/ID/label/CSV/frozenstate/RNG/no-build/source/preprocessing/
originalDDIM checks pass. ActualDrive4finalZIPs/8batch/8corruption receipts
verify; local rebinding ties16receiptfiles to sealedmembers. Evidence17855bytes
SHAeacc97ac…07f4aa andbinding1631bytes SHAc519af6c…c8d81f passphysicalDrive/
localSHA/CRC/memberchecks. No all15 accuracy claim; remainingfullphase pending
explicitapproval. r9/monitor retainedlive. [Exact paths/source/cost/limits](gsd_multibackbone_dgcnn_smoke_20261019.md).


## 2026-10-19 — Scan four-head trajectory implementation (GPU pending)

[User report/Code/Open] User selected only GSD-inspired guidance for the new
ScanObjectNN-C main_split581/all15/s5/seed0 four-head comparison. Existing
CN/PN Scan archives contain terminal logits, no recoverable clean candidates.
Fixed clean3/5/8 or Background8/15/23 plus terminal reuse class-count-independent
minimum entropy (terminal-first ties) and equal probability mean. Shared probes
use the exact terminal Scan inverse-bbox frame and restore RNG/model buffers;
no GSD update change, labels in selection, new tuning or early stopping.
52 focused local CPU tests pass, including existing source/guidance/original3DD
and Point-MAE boundary regressions. Actual CUDA observation, memory, timing
and fresh immutable Drive/local proof remain pending. Planned whole new GPU
phase25–45min, to be recalibrated by Gaussian+Background one-batch pilot; stop
for comprehensive approval if the phase is expected to exceed60min.
Separate pending full DGCNN completion is not activated by this scope selection.
See [study and batches](gsd_scan_trajectory_selection_20261019.md).


### 2026-10-19 15:37UTC — Scan trajectory sealed CPU proof accepted; pilot running

[Code/Run/Open] Fresh source746bc30/v8 manifest7c3b55fe…616806c and
sourceZIPf30c224d…058948c retain old guidance math/native bytes. Allfour
Scan checkpoint strict CPU loads and pinned no-build imports pass without
forward/CUDA initialization. CPUevidence51514bytes SHAc15bbe0c…5506c9a and
delta5487366bytes SHAa050f0dc…005e008 pass actual Drive/local SHA roundtrip.
Gaussian+Background first70ID shared four-head observer pilot started15:37:49
UTC in existing r9; no trajectory accuracy accepted yet. Fullrun awaits
purity/memory/independent-artifact review and whole-phase timing gate.
[Exact identities and paths](gsd_scan_trajectory_selection_20261019.md).


### 2026-10-19 15:41UTC — Scan trajectory GPU pilot accepted; all15 running

[Run/Inference/Open] Four-head GSD-only observer passes Gaussian+Background
first70IDs:2240candidate predictions/2sharedbatches,65.653s,35.484GiB peak.
Four strict frozenclassifier/LION states and probe RNG/buffers/live latents
pass; allhead indexedtrace hashes and originalmain_split labels match.
FourrawZIPs and phase48595byte evidence SHA380a8046…1fcb036b verify actual
Drive/local hashes. Acceptedanalysis+20physicalreceipts binder37464bytes
SHA182a8f24…2e9cdd9 passes allmembers andactualDrive/local roundtrip.
Wholeplannedphase central29.923min/upper42.505min includespilot, IO andmargin;
same3600s accumulatedcap. FullScanall15 started15:41:44UTC in r9 using
unchanged746bc30/v8 source/manifest. No benchmark outcome yet; no newlong
DGCNNoriginal/ModelNet phase activated.
[Evidence and gates](gsd_scan_trajectory_selection_20261019.md).


### 2026-10-19 16:07UTC — full Scan four-head trajectory accepted

[Run/Artifact/Inference] GSD-inspired only, main_split581/all15/s5/seed0;
source746bc30, manifest7c3b55fe…616806c, sourceZIPf30c224d…058948c. All325
executed project source files exactly match commit746bc30. Four same-run
terminal/minentropy/probmean accuracy percentages:
CurveNet55.134825/56.408491/56.477338;
PointNeXt45.358577/46.769937/46.815835;
DGCNN36.075731/37.131383/37.326449;
Point-MAE34.125072/35.720023/35.685600.
Mean deltas+1.342513/+1.457258/+1.250717/+1.560528pp; entropy deltas
+1.273666/+1.411360/+1.055651/+1.594951pp. Both fixed label-free readouts
improve allfour terminals in this seed; additional seeds remain needed.
CurveNet mean exceeds prior original3DD by1.239243pp; PointNeXt remains
2.868617pp below its original and2.271945pp below source. Whole-flow,
separate-run comparisons do not isolate spectral effects. No Point-MAE full
matched main_split source/original row exists in this study. DGCNN remains
exploratory with its weak fixed source checkpoint.

Fulljob1413.941804s; pilot+full1479.594484s=24.659908min, peak35.484GiB.
139440candidate predictions/135shared batches: strict frozenclassifier/LION,
probe RNG/buffers/live latents, sharedhead geometry/trajectory, declaredsource,
original IDs/labels,15classes, fourcandidates and allterminal CSV/NPZ counts
pass. Actual Drive/local raw4ZIP hashes and sealedmembers verify.
540batch/60corruption/4final physical receipts are preserved in accepted
659325byte evidence SHAa85ca9c6e2925daf50e010b5ac9f688fcef99eab0300479bc9cb78c176852e97.
Local `result/preparation/scan_trajectory_20261019/all15_accepted_evidence_drive_roundtrip.zip`;
Drive `MyDrive/thesis/result/preparation/gsd_multibackbone_study/scan_trajectory_all15_accepted_20261019T160659Z/`.
[Full values, rawhashes and policy transitions](gsd_scan_trajectory_selection_20261019.md).

Decision: accept the selected Scan trajectory study, retain unchanged policies;
do not tune on these labels. New terminals differ modestly from earlier r7
CN/PN runs; use same-run terminal for readout deltas. DGCNN Scan GSD36.075731%
now fills that fullrow. Remaining DGCNN original bothdatasets and ModelNet
Occlusion/LiDAR are unexecuted; old59386-event proposal includes redundant
8715ScanGSD events and must be revised to50671 residual events before launch.
No further GPU phase or teardown; same r9 monitor63241 remains owner.
Falsifier: missing IDs/source/state/receipt binding or policy recomputation
failure would invalidate acceptance; these checks pass. Repeatability and
isolated guidance attribution remain open.


### 2026-10-19 17:44UTC — reduced DGCNN completion authorized and preflight accepted

[User report/Code/Run/Open] User requested remaining tests if r9 remains live.
Same r9 confirmed; scopecc77f0d3…ee2355b removes already accepted ScanGSD8715
from obsolete four-job scope. Three jobs50671events: MN GSD Occlusion/LiDAR,
MN originalall15, Scan originalall15. Whole expected49.8–58.8min based on
actual full-original reconstruction and DGC smoke timings; one3600s cap.
No additional long-run approval required under60min expected total. Existing
four smoke-only authorization is preserved and admitted explicitly under new
scope with unchangedv7 source/assets/runtime; no smoke/source/CNPN rerun.

Preflight actualDrive/local14928byte evidence SHA4214776d…27f6158 verifies622
assets/four native binaries/LION and prior smoke/ScanGSD identities; no active
worker, exact global a458cd4 checkout remains separate from v7 researchsource.
SourceZIPf82cf505…5cadeed4cf/manifest78cdb538…ced60f9 unchanged. Controller
SHA707dc790…a6b1759e submitted to solemonitor63241. Old13 MN GSD corruptions
are preserved; oldpartialOcclusion910 excluded from composite. No exact RNG
resume and old13 finalLION-state limitation remain. NewGPU results pending.
[Concrete scope/protocol/budget/evidence](gsd_multibackbone_dgcnn_residual_20261019.md).


### 2026-10-19 17:57UTC — DGCNN ModelNet GSD composite accepted; original running

[Run/Artifact/Inference] Fresh Occlusion/LiDAR4936predictions/72batches pass
full raw/source/state/RNG/labels validation; firstjob519.251s, raw7036942bytes
SHA3ebdb4e6…dfb1230d actualDrive/local. Old13 revalidated32084events and468
batch receipts; partialOcclusion910 excluded. Complete37020-event all15
composite63.833063%, ownsource58.797947% (+5.035116pp). Two attempts and no
exact RNG resume; old13 lack finalLION state proof, though oldinitial matches
new before/after and all per-corruption classifiers remain frozen.
Derived5487419byte bundle SHA6298278e…a47cd4ea passes actualDrive/local and
allmembers; all15 arrays/provenance/limits retained separately from raw.
Second job ModelNet original3DD started17:54:46UTC; finalScanoriginal follows.
No original-vs-GSD conclusion yet. [Scope, rawpaths and evidence](gsd_multibackbone_dgcnn_residual_20261019.md).


### 2026-10-19 18:25UTC — DGCNN ModelNet original3DD accepted; Scan last job running

[Run/Artifact/Inference] ModelNet originalDGCNN37020predictions/1170batches
completed29.439616min. Accuracy65.586170%, ownsource58.797947% (+6.788223pp),
qualifiedGSD13+2composite63.833063% (GSD-original-1.753106pp). Samecheckpoint/
preprocessing/data/source binding, strict frozenclassifier/LION, exactoriginal
DDIM5/35/finalalphaTrue and allindexedCSV/NPZ/logit/RNG checks pass. No paper
reproduction or isolatedspectral claim; old13 GSD finalLION/RNG limits persist.
Raw18629467bytes SHAf6339944…943e698e actualDrive/local; immutable11156byte
analysis SHA6154f546…d25c3738 passes allmember andactualDrive roundtrip.
Same r9 lastScanoriginal started18:24:12UTC; one3600s cap includes allthree.
[Paths, protocols and acceptance](gsd_multibackbone_dgcnn_residual_20261019.md).


### 2026-10-19 18:33UTC — all remaining DGCNN tests and six-case matrix accepted

[Run/Artifact/Inference] Three new jobs50671events/1527batches complete in
45.441790min (wholecap3600s). New Scanoriginal8715events36.442915%, source
32.782559%, GSDterminal36.075731%: GSD-original-0.367183pp. MNoriginal
65.586170% vsqualifiedGSD13+2composite63.833063% (-1.753106pp), source58.797947%.
New Scanraw7006542bytes SHAbe908813…8d7674139 actualDrive/local verified.
Allfrozenstates/source/native/DDIM/logits/IDs/labels/RNG/CSV/NPZ checks pass.
Complete six-case/18accuracy matrix recomputed from411615joinedmethod-role
events. GSDterminal beloworiginal6/6, abovesource5/6; fixed Scanprobabilitymean
beats original forCurveNet+1.239243pp andDGCNN+0.883534pp, remains below for
PointNeXt-2.868617pp. Single seed/whole-policy only; no spectral attribution.
Old13 MN GSD lack finalLION/RNGresume proof; composite explicitly labelled.

Phase38057byte evidence SHA87201e96…8df05f3 andfinal1105309byte accepted
analysis/physicalreceipts binder SHA227af658…1ead693f pass actualDrive/local
andallnestedmembers;1527batch/32corruption/3final receipts preserved.
Local `result/preparation/dgcnn_residual_20261019/final_acceptance_drive_roundtrip.zip`;
Drive `MyDrive/thesis/result/preparation/gsd_multibackbone_study/dgcnn_residual3_accepted_20261019T183309Z/`.
[Exact tables/paths/protocol/limits](gsd_multibackbone_dgcnn_residual_20261019.md).
Decision: requested missing tests complete; no new GPU studies. Final report
backup then lifecycle cleanup follows the user's conditional close instruction.
Repeated seeds, isolated controls and exact paper checkpoint reproduction
remain distinct unexecuted research questions, not missing requested cases.


### 2026-10-19 18:40UTC — requested cleanup completed after full result backup

[User report/Run] All three remaining tests and final18-row matrix were
accepted, satisfying the user's prior conditional close instruction. Final
238340byte report SHA22ca2442…e27735f verifies actualDrive/local, allmembers
and pushed results commitbf28603. r9 stopped through ColabCLI (exit0,
“Session terminated”); bounded serverinventory confirms0active sessions.
All3monitor PIDs34633/63286/70119 and hostawakePID83891 stopped/absent.
An unbounded verificationinventory hung; only localPID85667 was ended, then
boundedREQUEST_TIMEOUT20 succeeded. No new runtime or research inference.
Postclosure receipt is local/Git-recorded; allresearch data backed onDrive
beforeteardown. User's pre-existing modified/untracked files remain untouched.
[Final report/evidence and lifecycle record](gsd_multibackbone_dgcnn_residual_20261019.md).


### 2026-10-19 20:44 UTC — fresh closure audit and consolidated final interpretation

[User report/Run/Code] User requested verification that no Colab runtime or
background terminal remains, then detailed knowledge consolidation. Bounded
`REQUEST_TIMEOUT=20 colab sessions` returned exit0 and no active server
sessions. Local inspection found no task Colab CLI, monitor, evaluation worker
or host-awake process; former PIDs34633/63286/70119/83891/85667 are absent.
One existing interactive zsh onttys001 has no child processes and was preserved.
No runtime allocation, research run or process termination was needed.
Audit base is `gsd-multibackbone-study@422cb3c7d3b8daeaac3877a26e303df84ac91c86`;
executed research v7/v8 snapshots remain distinct from this local HEAD and the
remote global `dev@a458cd4` checkout. Protected user edits are outside the batch.

[Run] Revalidated23 local ZIPs against accepted SHA-256, CRC and safe-path
records. Independently recomputed the18 method accuracies from90 corruption
count rows and12 Scan readout accuracies from180 rows; all agree. No raw ZIP,
sealed CSV or historical attempt was altered. The prior Scan readout CSV was
sealed before DGCNN original finished and still has empty original fields;
the new synthesis explicitly joins the later accepted original reference.

[Inference] Final whole-policy results: original3DD exceeds own source6/6;
GSD terminal exceeds source5/6 and loses to original6/6. Scan PointNeXt loses
3.878371pp versus source and4.475043pp versus original. Scan probability mean
improves own terminal by1.342513/1.457258/1.250717/1.560528pp for
CurveNet/PointNeXt/DGCNN/Point-MAE; minimum entropy also improves all four.
Against separate original runs, probability mean gives+1.239243pp CurveNet,
+0.883534pp DGCNN and−2.868617pp PointNeXt. These remain seed0 observations.
No matched full Point-MAE Scan source/original row or online speedup exists
in this study. Preserve new same-trace CN/PN terminals separately from their
earlier terminal-only attempts.

[Code/Inference/Open] The comparison changes batch, horizon, decoder style
and DDIM final-alpha/cuDNN policy, so spectral causality is not established.
Two previously recorded validation studies remain unexecuted: same-flow
spectral0/SCD1 control and additional locked-policy seeds1/2. Exact GSDTTA
checkpoint/protocol/corruption identity is a separate unresolved asset gap.
ModelNet CurveNet source remains7.3687pp below the target despite its small
Scan gap; Scan DGCNN clean68.6747% already exposes weak source performance.
The earlier Point-MAE severity1 full13 profile and no-background diagnostic
do not support a severity-only fix or establish a three-head severity sweep.
ModelNet DGCNN GSD retains13+2 complete-corruption coverage, missing old13
final LION state and no exact RNG continuation. No mandatory rerun is inferred
from that disclosed provenance limit.

[Run] Immutable fresh local audit:
`result/preparation/multibackbone_final_audit_20261019T204359Z.zip`,11731bytes,
SHA `f277f3d56e7219ce8c5cc2c2c178efb25a479356d0df143677a60a0677102000`.
Contains server/process result,23 archive identities, protected-file hashes,
count tables and manifest. Prior final report/accepted analyses were physically
Drive/local verified before teardown; this new post-teardown audit checks
local copies and has no fresh Drive upload. Documentation is preserved in Git
without creating a VM solely for backup. No GPU duration estimate applies.

Decision: current requested experimental scope and cleanup are complete;
future research controls remain open without an active runtime. Added the
[detailed synthesis](gsd_multibackbone_final_findings_20261019.md) and reconciled
README, open questions, scope, reproduction diagnosis, method synthesis and
the relevant guidance/comparison/trajectory/residual notes. Historical entries
are explicitly superseded, not erased. Next proposed experiment, if requested,
is the matched spectral-off control followed by seed replication. Changed
assets, missing IDs/state/provenance or failed count/hash checks would falsify
acceptance; seed/control outcomes may falsify broader benefit hypotheses.


### 2026-10-25 10:56 UTC — attribution review for trajectory averaging and entropy selection

[User report/Code/Paper/Inference/Open] User asks whether the recommended
GSD readouts copied prior work and requires relevant attribution. At review
base `ee8d218a923259ac8695e94df5aabd492fd242e2`, dated2026-10-11 trajectory
and advisor G-002 records identify the local idea as the user's proposal.
They do not document a direct paper implementation or establish originality.
The earlier review did not adequately cover diffusion-timestep ensembles;
related work identified now must not be retroactively called the original
inspiration. Existing candidate/probability/entropy code is unchanged.

[Paper/Inference] Verified primary precedents: Rosnati/Roschewitz/Glocker,
ML4H2023 section4/equation9 (timestep prediction-map mean); Wang et al.,
2025 section4.1/equation4 (single-trajectory intermediate-answer voting);
Li et al., NeurIPS2025 appendixB.4 (timestep classifier-logit ensembles);
Purge-Gate, ICCV2025 section3.3.1/equations20–21 (minimum-entropy selection
over token-purging candidates). Task, representation, training and aggregation
differences from our frozen-head decoded-point-cloud readouts are explicit.
DiffusionDet, DDA and MEMO are additional context, not exact implementations
of our inference rule. Generic ensembling/entropy selection is not novel.

[Code/Paper] Seven primary documents downloaded successfully; source URLs,
resolved URLs, sizes and SHA identities retained. Immutable local evidence
`result/preparation/trajectory_attribution_review_20261025T105306Z.zip`,
8897535bytes/14members, SHA
`4c5b8d2bd0b79e0253a1c3adb3057519d7bde0cf91bdb55eea67cc48c743fec3`;
all source hashes, ZIP CRC and member hashes pass. Local-only literature
archive; no fresh Drive upload, runtime query/allocation or GPU run. No new
accuracy, runtime/memory result, inference-source change or numerical rerun.

Decision: cite the relevant precursors, distinguish retrospective related-work
discovery from recommendation provenance, and describe the present study as
evaluation of established readout ideas in this GSD-inspired frozen-classifier
setting. Added [attribution note](gsd_trajectory_attribution_20261025.md) with
exact sections/equations and manuscript wording; linked original proposal,
final findings, README and open questions. Broader novelty assessment and
existing controls/seed replication remain open. A newly found exact method
match or earlier local reference would revise contribution/provenance claims;
this bounded review does not certify their absence.


### 2026-10-25 — user reading list and logit-mean research question recorded

[User report/Code/Paper/Open] At `gsd-multibackbone-study@921d329`, the user
requests saving the four previously verified papers by full title and primary
URL for later reading, and recording whether logit averaging could outperform
probability averaging. Added a reading checklist and relevant section/equation
pointers to `gsd_trajectory_attribution_20261025.md`; linked it from README and
the ModelNet/Scan trajectory notes. No new literature-priority claim or user
reading completion is inferred.

The new `open_questions.md` entry specifies the same saved GSD candidates,
frozen head, IDs and temperature1 for logit mean versus probability mean.
Reuse available Point-MAE ModelNet/four-head Scan logits; report paired and
per-corruption effects, logit-scale limits and all15/macro14 scope. Historical
two-trajectory logit averaging is a different experiment and does not answer
this question. Li et al.(NeurIPS2025, appendixB.4) is related motivation, not
evidence that logit averaging wins in this pipeline.

Documentation only: no new offline policy scoring, GPU execution, runtime
allocation, inference-source change or accuracy result. Existing evidence stays
at `result/preparation/trajectory_attribution_review_20261025T105306Z.zip`
(SHA4c5b8d2b…c743fec3, local-only) and the accepted immutable trajectory
archives. User files remain protected. Next action is the user's paper review
or a separately requested saved-logit comparison; a nonpositive matched delta
would refute any superiority hypothesis, and one seed cannot show stability.


### 2026-10-25 11:04 UTC — next ModelNet trajectory handoff audited

[User report/Code/Run/Open] User requests a correct knowledge state and a
concise next-agent prompt to obtain the missing ModelNet40-C minimum-entropy
and probability-mean results with DGCNN/CurveNet/PointNeXt. Audit base
`7017fa81254f0b2af86b446543b565be7014136a`, same research branch; user edits
remain protected. This is handoff preparation, not experiment activation.

Accepted six-case matrix and four-head Scan trace retain18/12 policy accuracy
values. SHA/CRC-checked ModelNet CurveNet/PointNeXt GSD archives each contain
555NPZ members with no `trajectory_logits`; DGCNN13+2 composite NPZs also
lack candidate logits. Old terminal predictions cannot supply the six missing
readouts. Existing Point-MAE ModelNet/Scan results and source/original rows
must be reused, not repeated. Matching probe geometries/logits, if located
elsewhere, should be audited before new reconstruction.

[Code] Runner `--trajectory-observe` currently rejects ModelNet; shared
observer enforces15 logits, and the analyzer enforces Scan581/15classes.
Existing ModelNet output conversion rotates back and normalizes, unlike the
Scan inverse-bbox contract. The handoff identifies strict40-class/schema/
geometry extension and Scan/default-path regressions as gates, reusing current
class-agnostic policies and reconstruction hooks. No code implementation yet.

[Run/Inference/Open] Prior shared two-head ModelNet guidance took4165.243s
(69.421min), including3934.254s shared reconstruction. New probe/head work
requires a fresh whole-phase estimate and comprehensive >60min GPU approval;
no permission is inferred from the historical campaign or this handoff request.
Next target: seed0/s5/all15/2468 IDs/head, fixedB70 legacy policy,540 shared
batches,3 terminal controls+6 newreadouts. Use each new trace's own terminal,
not historical terminals, for selection deltas. Preserve full candidate logits
for the separately parked logit-mean question; do not add that test implicitly.

Decision: added [next-agent handoff](modelnet_multibackbone_trajectory_handoff_20261025.md),
updated README/scope/open questions/final findings with new pending scope while
preserving completed historical scope. No runtime query/allocation, GPU work,
new accuracy, native rebuild or inference-source change. Last server-empty
verification remains dated19Oct; next agent must inspect current assignments.
Drive persistence/model receipts and local SHA gates remain required for new
runs. Missing candidate coverage/state/source/receipt evidence would prevent
acceptance; no new result or speedup is asserted.


### 2026-10-25 — parallel component-study assignment and isolation prompts prepared

[User report/Code/Inference/Open] User selects a second future agent for
guidance-component tests and bounded improvement trials while Agent A completes
ModelNet readouts. Planning base `gsd-multibackbone-study@47e69be`. Current
Git worktree inventory shows only the original checkout; no worktree, VM,
monitor or experiment was created for either task in this turn. The user
requires derived branches/separate worktrees, clear session names and strict
protection of the other agent's Colab runtime.

Added [ownership contract](parallel_colab_agent_contract_20261025.md):
A=`gsd-modelnet-trajectory`/`modelnet-trajectory` worktree/
`tta-mn-trajectory-a100-<UTCdate>-r<N>`;
B=`gsd-guidance-components`/`guidance-components` worktree/
`tta-guidance-components-a100-<UTCdate>-r<N>`. Both use independent output/
Drive roots, explicit session/endpoint ownership and one monitor; no peer exec,
setup, auth reset, stop-all, broad process cleanup or live-state sharing.
Original uncommitted operator skill/monitor/setup changes remain read-only
inputs, not automatically inherited by a new worktree or silently committed.

[Code] `tta_gsd_v2.py` computes its graph even at spectral0; Chamfer creation
is conditional, while both active losses share the backward. Actual eta updates
local latent, gamma updates style, and lambdaa/p controls selective-Chamfer
retention; graph gamma and loss weights are distinct. Speed benefits need
verified skip paths and actual end-to-end/profile measurements. Existing older
Point-MAE ablations and all six current terminal contrasts remain contextual,
not an isolated spectral causal result or a universal readout win.

[Decision/Open] Agent B's fixed same-host matrix is C+S(1,1.17), C(1,0),
S(0,1.17), U(0,0), each with the same terminal/entropy/probability readouts.
Screen both datasets/four frozen heads on registered small IDs; budget before
expanding96 possible full policy rows/seed. Separate any bounded parameter/
method development from fixed ablation and freeze candidates before prospective
held-out/seed confirmation; balanced dataset/head macros and per-case failures
remain visible. Label prior test-set exposure; do not select a favorable final
test maximum as generalization or a universal necessity result.

Added [Agent B handoff](guidance_component_study_handoff_20261025.md) and
[both copyable prompts](parallel_agent_prompts_20261025.md); updated Agent A's
handoff, README, open questions and scope. No inference code or accepted raw
artifact changed. Whole proposed GPU phases expected >60min still need one
concrete approval; this planning turn does not launch them. Acceptance requires
matched identities/states/IDs/receipt hashes and measured cost; contrary arm/
seed outcomes would refute a claimed spectral advantage or speed improvement.


### 2026-10-25 — bounded3DD citation/reproduction audit completed

[Paper/Code/Run/Inference/Open] On isolated`gsd-3dd-citation-audit` from committed
study base`4c5be0eaf0ac933923129fe26738e0db5f96744a`, audited Scholar title/
Cited-by, SemanticScholar/OpenAlex inventories,31 webqueries and primary texts/
supplements/public pinned code. Verified15 citing publication identities;
12 full primary texts and3 publisher-preview/reference-only cases. Five later
numerical3DD rows occur in GSDTTA and Uni-Adapter. Their author-stated reruns
use DGCNN/Uni3D-Large, respectively; Uni also shares original authors and has
B1/s5/step search. No independently verified exact original Point-MAE rerun
was found. Original paper remainsMN65.7/Scan64.3/Shape69.8, source57.6/61.5/59.3.

[Paper/Code] Fresh SVWA primary/source checks support its ScanGaussian32.5/
source33.1 cross-check; existing read-only checkpoint comparison receipt records
225 common same-shaped tensors differing from released3DD. Repeated PG/LN/
SATOR source fingerprints have unspecified rerun provenance. LoTT explicitly
reports all-severity aggregation, so equal57.6/59.3 means do not prove reuse
or s5 parity. Original3DD AppendixAσ.03 supports5; upstream generator8 versus
evaluator5 is real, with seed call commented out. Existing s5/s1full13/split
controls and canonical ModelNet byte parity prevent claiming random generation
alone explains the remaining gaps. README66.1 also conflicts with its65.44
rounded-cell mean. No new causal attribution or accuracy is claimed.

[Artifact/Decision] [Full report, matrices, ledger and bundle receipt](3dd_tta_citation_reproduction_audit_20261025.md).
Raw literature lives in own`result/preparation/3dd_citation_audit_20261025T123834Z/`
and adjacent sealedZIP; the coordinating root also preserves an identical sealed
ZIP under its canonical `result/preparation/` directory. Small evidence
tables/manifests are committed. No GPU,
Colab command, peer-runtime operation, external message or change to historical
run artifacts occurred. Exact authors' arrays/checkpoints/protocol/logs, or an
accessible exact originalPoint-MAE rerun, would change the conclusion. Current
alternative-backbone studies do not establish exactGSDTTA reproduction.

[Artifact] Coordinator review accepted `e661b33` as study commit `659610f`.
Independent ZIP SHA/CRC/path,107member-hash, extracted-validator and CSV-field
checks pass:72rows,690facts,15publications. Canonical ZIP SHA256 is
`04cc873fc3a696213a9657ae0551b31c1cef1eb1656260f286db86cd05c8217b`;
the raw evidence remains local, without a Drive backup in this literature task.

### 2026-10-25 — expanded source-only and cross-paper reporting audit

[Paper/Code/Run/Inference/Open] From study`51dd03b`, three isolated research
workers and coordinator reviewed16 numerical publications:15TTA papers plus
original corruption benchmark. No model/Colab/GPU execution. The
[expanded audit](pointcloud_tta_reporting_audit_20261025.md) records823 macro
observations,128source rows and77paired original→later cases, retaining repeated
compact/detailed tables and different training/batch/cohort variants.744rows are
accuracy,69ordinary classificationerror,10macrorecall. Explicit100−error is
separate; no mCE/recall conversion or independent-replication count is implied.

[Paper/Run] Newly reviewed SVWAsuppTable3 PDFp3 sourceCurveNet64.0 agrees
with our64.0113, complementing DGCNN58.8/58.7979. CloudFixer full15suppI3
sourcePoint-MAE53.70 agrees with our53.6899. This supersedes the previous
missing SVWA CurveNet comparison cell. DGCNN/CurveNet MN weights were selected
from SVWA; numerical agreement is source-family validation, not independent
training/asset-bitwise proof. ScanDGC32.7826 remains5.1174pp belowSVWA37.9.

[Paper/Inference] BFTsupp explicitly reuses MATE/TENT errors fromMATE. MATE
MNstandard64.3→SMART adaptation-only58.9→PG58.90 is a rerun then explicitly
inherited result; SMARTfullretraining63.0 remains separate. SMART reports rerun
SVWA57.1/37.4/50.5 vs original75.0/46.1/67.0 under changed settings. SATOR
PG/LN changed means remain execution-provenance-unknown. CFsix/all15 and
input-only/model-update variants must not be pooled. PointCache/BayesMM48paired
rows have identical clean+7cells but generally7versus8term Avg;14/112displayed
mean arithmetic flags are preserved, not repaired. These are reporting/protocol
observations, not proof of copying, a bug, or a quantified cause of our gaps.

[Artifact/Decision] Raw papers/extractions/vectors/validators are under
`result/preparation/tta_literature_expansion_20261025/` and adjacent sealedZIP;
committed CSV/readable tables and SHA/CRC receipt link all observations.
No Drive transfer occurred in this literature-only phase. Earlier sealedaudit
is retained; SATOR PDFtable offsets are corrected to6/7 in newrecords.
Authors' exact assets/logs, explicit reuse/rerun declarations or corrected
reductions would resolve/falsify specific open interpretations. No further
GPU experiment, peer-runtime work or test-label tuning was authorized here.

### 2026-10-25 — final accuracy-reliability interpretation recorded

[User report/Inference/Decision/Open] The user asks whether accuracy differences
appear to be a literature-wide corruption-generation issue rather than our
implementation. From committed audit`794ddb8`, recorded the
[qualified conclusion](tta_accuracy_reliability_conclusion_20261025.md): three
ModelNet source-family matches and internal validation weaken a blanket local
failure explanation; documented training/protocol/subset/aggregation/reuse
variation limits cross-paper comparability. Universal regeneration, complete
local correctness and a quantitative causal explanation are not established.
ScanDGC5.1174pp gap, exact author assets and isolated spectral benefit remain
open. Canonical ModelNet byte parity and prior Scan controls are unchanged.

[Artifact] No new search, accuracy measurement, GPU/Colab operation, author
contact or Drive transfer. The original sealed88,986,715-byte literature ZIP
SHA`e5c57dfb54ad3e6448006821d937658b408d0e4255d819b2c65b9fb88348f578`
is retained unchanged; a separate small interpretation receipt under
`result/preparation/tta_reliability_conclusion_20261025/` binds the new note to
that evidence. Matching author assets/reruns, a demonstrated local defect or a
controlled corruption-variance experiment could change specific conclusions.

### 2026-10-25 — requested source-only / original3DD paired table published

[User report/Paper/Run/Code/Open] At user request, paired every source-only
observation in the823-row matrix with an actual original3DD row when present,
then added known GSDRSCNN/PGPointMamba sources(5) and Uni-Adapter other-VLFM
appendix sources(6). The [paired overview](source_only_3dd_all_papers_20261025.md)
and147-setting CSV preserve139paper source observations and8local head/dataset
settings; one source is macro-recall, not accuracy. Fifteen3DDvalues comprise
8paper rows from3DD/GSD/Uni and7accepted local terminal results. Missingfull15
ScanPoint-MAE source/original3DD remains unavailable; GSD readouts are not
substituted. LocalPoint-MAE MN uses historical eval/rawseed0 reference63.7061.

[Paper/Code] Uni fullarXivPDFp13Table8 has ULIP-2 source45/33.05/42.22 and
OpenShape67.43/30.10/54.35 (MN/Scan/Shape); no3DDrow. RSCNNsupp§1/caption
ambiguity is retained. Old823/72matrices and raw research ZIPs remain unchanged;
new focused view adds supplementary coverage without rewriting prior counts.
Five-severity benchmark,7atomic-corruptionVLFM,6-typeCF andmacro-recall stay
separate. Elevenother examined publications have no matching numeric scope
or limitedaccess as explicitly recorded, never invented missing percentages.
No new search, accuracy evaluation, GPU/Colab operation or Drive transfer.

[Artifact] Focused table evidence starts from`29bb403`; raw derived ZIP
`result/preparation/source_3dd_table_20261025.zip` is35,762bytes,
SHA256`d5a38341e9b99fefa6b27519b0ce45083a8995f6aa3af24a0989fd41d2d84caf`.
CRC/member hashes and extracted portable validator pass. Primary/evidence
provenance could change a missing-cell classification if additional numerical
3DDresults or matching author assets become available; no missing value is
inferred from another method's accuracy.

## Agent B activated — 2026-10-25

[User report/Code/Open] User assigned this session to Agent B. Own branch/worktree was created from committed base `4c5be0eaf0ac933923129fe26738e0db5f96744a`; original user edits and Agent A worktree remain untouched. Existing Point-MAE original-host ablations are reused as historical context, not relabeled matched B70/M800 controls. Initial fixed screen:70 label-free development IDs/dataset across15 corruptions, four arms/four heads, three readouts;70 object-disjoint IDs reserved per dataset. Exact manifests and [execution plan](../result/preparation/guidance_component_study_20261025/execution_plan.md) are prepared. Whole initial research GPU phase estimate25–45min, cap55min including smoke/screen/retries; real smoke projection gates screen. No research GPU has run; no accuracy or speed result yet. Tuning and full benchmark remain future scoped decisions. Evidence artifacts: `result/preparation/guidance_component_study_20261025/`; separate Drive root per contract.


### Agent B CPU controls accepted — 2026-10-25

[Code/Open] On own branch from `54ae61f`, opt-in C+S/C/S/U controls, strict ModelNet40/Scan15 observation/analyzer, nonprefix original-ID selections and immutable z0/h0/noise plus post-preparation RNG replay are implemented. Default combined/terminal equations and dataset coordinate contracts are preserved. Inactive graph/Chamfer/backward call counters verify genuine skipped computation in CPU fake-native tests. Component run IDs include task+arm. Final local seven-module suite passes43 tests; independent review found no blocking issue before the final run-ID test. Source checks include Python3.8 syntax and `git diff --check`. This is CPU contract evidence, not native CUDA/model accuracy. Smoke will measure encode-inclusive normal execution; development cache replay timing is separately labeled and cannot establish deployment speedup. No research GPU run yet; own runtime remains in setup. Raw CPU log: `result/preparation/guidance_component_study_20261025/local_cpu_tests.log`. GPU smoke plus physical Drive/local receipts remains the next acceptance gate.


### Agent B ten-cell setup and phase safety accepted — 2026-10-25 13:06 UTC

[Code/Run/Open] Own A100-SXM4-80GB/High-RAM session `tta-guidance-components-a100-20261025-r1`, endpoint `gpu-a100-hm-kkb-ass1c2-36gbz99z2hf98`, completed all ten setup cells. Cell1 restart/reconnect passed; Cell2 only known fastrlock pip wheel error was deferred and Python3.8.20 verified; Drive consent was user-completed, Cell3 retry copied KNN wheel. Cell4 first CLI failed before sending setup code (kernel inventory idle); same-VM retry with REQUEST_TIMEOUT60 passed. EMD/Chamfer/PointNet++/PVCNN markers and actual GPU FPS/gather forward/backward/KNN/Chamfer/EMD checks passed. Cell10 returned status=passed for PyTorch2.1.2+cu121/CUDA12.1, data and checkpoints. No accuracy research has run.

Setup ZIP56156bytes SHA`13338f05cf2fc67418911e3eafba7723a746f948ef6997aa36ee05f0acaa132a` matches actual Drive and downloaded local bytes/CRC/member identities. Local `result/preparation/guidance_component_study_20261025/setup/setup_evidence_drive_roundtrip.zip`; exact Drive path in adjacent setup_evidence_receipt.json. Current source62e9a2b plus reconstructible accepted v8 asset overlay is sealed: manifest`7012c30a...f625ed75`, source ZIP`f5bca11a...576d0c6`, delta`1646533c...07e5065c`; exact SHA/bytes in preparation_identity.json.43 tests pass from the sealed source too;32 head configurations pass CPU preview.

Reviewed three task-local deployment/CPU/GPU phase scripts. Fixed controller cleanup on start-callback failure and SIGTERM, and fail-closed Drive-ledger restoration so retries cannot reset the shared3300s cap. Meaningful CPU subprocess regressions pass, including watchdog action during a blocked callback, external SIGTERM cleanup, retained123s/history and conflicting-ledger rejection. A Darwin dead-but-unreaped process-group EPERM was reproduced and corrected by reaping leaders before signaling remaining groups. Independent re-review reports no blocker. All this is CPU/control evidence; CUDA model smoke and physical result acceptance remain pending. Same monitor stays active; own runtime preserved, no peer operations or teardown. Next: sealed asset deployment/eight strict CPU loads, then the initially budgeted four-arm smoke; development needs independently accepted smoke and whole-phase projection within the cap.


### Agent B initial GPU smoke starting — 2026-10-25 13:11 UTC

[Code/Run/Open] Own sealed deployment validates637files and preserves fresh native bytes before restoring the audited four binaries. Deployment1421359bytes SHA07d769d35c38d9af490776a795bb699d24e0d88224165994649440a2eac668e7 and eight-load CPU proof24936bytes SHA2ee054d6ed9f5520177cf1e378749a7ebd1bda7e52799e7ec72c12d8f2687ffb match actual Drive/local SHA, CRC and source/native/class/checkpoint guards. PyTorch CUDA stayed uninitialized in CPU proof. Exact paths/receipts in `result/preparation/guidance_component_study_20261025/`.

Begin the registered initial GPU phase in own r1 under the same single monitor: two datasets×four arms×four heads, Gaussian/Background×70fixedIDs, seed0,17,920candidate predictions expected. Smoke uses fresh encode (no paired cache) for real instrumented end-to-end timings. The prior25–45min whole smoke+development estimate and shared3300s cap include short retries; no >60min phase is authorized. Independent local smoke acceptance and updated whole-phase timing projection precede any all15/70-ID development launch. No accuracy result is accepted at launch; stop on identity/state/RNG/skip/source/receipt mismatch or budget gate. Runtime stays live; peer untouched.


### Agent B smoke accepted; fixed development launching — 2026-10-25 13:33 UTC

[Run/Code/Inference/Open] Eight smoke jobs completed: two datasets×four arms×four heads, Gaussian/Background×70 fixed IDs;32 raw head ZIPs,4480 terminal events and17920 candidate predictions. Same-run terminal/probe state/RNG/class/coverage/receipt/skip guards pass; all32 archives independently reanalyzed locally and copied byte-identically into canonical own-worktree result paths. Phase358337730bytes SHA2d05389f514d766f5d8cbbb9b590231ccccb050d41e78e6c73fe02b8dc09e2a1 matches actual Drive/local SHA/CRC. Smoke is fresh-encode, two-corruption technical/timing evidence, not full benchmark or causal cross-arm accuracy evidence.

Initial controller runtime extrapolation incorrectly scaled ~19–20s fixed model startup7.5times per case, projecting67.87min development. The separately archived derived analysis counts only a conservative startup lower bound once (last-head constructor timestamp before first corruption, minus2s slack), scales all residual overhead15/2 and adds10s/case for extra input reads. Independent arithmetic agrees:40.993min expected development+8.445min smoke=49.439min active research;20% development uncertainty scenario totals57.637min. This is a projection, not a statistical bound or measured speedup. Original raw projection remains immutable in the phase archive and smoke_validation_initial.json. Derived report hash is bound by local_smoke_acceptance.zip and accepted_smoke.json. The existing3300s hard active-phase cap is unchanged; an overrun stops partial rather than silently extending. No expected>60min research phase is launched. CPU analysis, setup, idle/billing lifetime are separate from active research job-time metrics.

Proceed with registered70 development IDs/dataset, all15, seed0, four arms/four heads/three readouts;96 descriptive policy rows and134400 candidate predictions expected. Exact z0/h0/noise and post-preparation RNG cache is shared between arms and must verify. Report cached-comparison cost separately from fresh-encode smoke time. Heldout IDs, tuning, seed replication and full2468/581 benchmarks remain unexecuted. Same own r1/monitor52794; peer untouched, no teardown. Local evidence: `result/preparation/guidance_component_study_20261025/{smoke_phase_receipt.json,local_smoke_analysis/,smoke_local_acceptance.zip}`; raw32 ZIPs under canonical dataset/method paths.


## 2026-10-25 — Agent B matched fixed component development accepted

[Run/Inference/Decision] On own A100,70 fixed development IDs per dataset across all15 corruptions/four frozen heads produce32 accepted raw ZIPs and96 case/policy rows. Balanced terminal/entropy/probability mean: C+S53.8690/55.2024/55.1071%, C54.4167/54.8095/55.1905%, S50.3690/52.5595/52.6190%, U50.6548/52.5714/52.8095%. C improves over U in all eight cases under each policy. Incremental spectral effect is mixed and small at this uncalibrated coefficient; no universal necessity claim. C probability mean is frozen without tuning for reserved-ID three-seed C/C+S confirmation. Its development accuracy is unresolved against C+S entropy. Fresh-encode two-corruption shared reconstruction is24.94% lower for C; development replay comparison costs are not deployment timing. Drive/local405066186byte phase archive and30 latent-cache NPZs verify exact SHA/CRC/source/state/IDs. Initial active phase34.8947min completed within55min. [Full evidence and limits](guidance_component_development_results_20261025.md). Confirmation remains unrun at this entry.


## 2026-10-25 — Agent B frozen three-seed confirmation accepted

[Run/Inference/Decision] Frozen C probability mean on70reservedobjectIDs/dataset/all15/fourheads,seeds0/1/2 averages56.8929%, versus C+S same-readout56.7222%;+0.1706pp conditional95%objectCI[-0.0397,+0.3651],6positive/2negativecases,436corrected/393harmed events. Perseed differences+0.1786/+0.1071/+0.2262pp. Secondary versus frozen C+S entropy56.6984% gives+0.1944pp CI[-0.0714,+0.4683], including negative seed1. All48rawZIPs and90physical Drive/local cache files verify. No tuning/reselection/accuracy-superiority/equivalence/generalization claim. C is the supported fixed-setting accuracy/cost candidate; spectral-only remains uncalibrated seed0development evidence. Fresh-encode smoke cost24.94% lower shared reconstruction for C; confirmation replay timings are not deployment latency. Three-seed phase41.7519min under55min, initialphase34.8947min separately retained. [Full tables, rawidentities and limitations](guidance_component_confirmation_results_20261025.md). Own runtime+monitor remainlive; full benchmark/calibration/matched70-IDsource deltas remain unrun.


## 2026-10-25 — Agent B additional sensitivity prepared; approval pending

[User report/Code/Run/Open] User requests GSD parameter/loss tests and a stronger original3DD/Chamfer comparison. Fixed prior C−C+S+0.1706ppCI[-0.0397,+0.3651] is not superiority/equivalence; GSD-Chamfer is not original3DD. Addedopt-in legacyL2/Huberδ1/truepermodepower and actualoriginalPointMAEterminal boundary, preservingdefaultmath/configs.54CPUtests/12exactconfiggroups,2calibrationautogradtests,5controllerregistrytests/selfchecks,184head-configpreviews pass. SameownA10016strictGSD/originalcheckpointloadsnoforward/noCUDA pass; physicalCPUarchive11715bytesSHAeb7af9e0c8ae2e460f6307b071538a4832e8f9c3c4c3760991dc3553b137cde3 verifies. Source8169271,manifest599b8dcb...9cd8eef/sourceZIP73d9fbe1...acb37b8 are sealed. New140IDs/dataset exclude olddevelopment+oldconfirmation;3oldbaselinesretained,15newconfigs/30datasetjobs registered,actualoriginalcontrolandfreshconfirmationconditional. WholecampaignplanSHA4f633535772d84a42e40e99b77becc60e844a3ecfbd0473678867be6109289c1 expects4.1934h,20%+1200sreserve5.3654h,hard5.5h. One explicitGPUbudgetapprovalrequested; noGPUcalibration/smoke/accuracyrun launched. [Design,equations,gates](guidance_component_sensitivity_study_20261025.md).


## Explicit approval and launch — 2026-10-26

[User report/Run/Open] User replied **“Tamam onaylıyorum”** to the exact
registered whole-campaign5.5h duration request. Recorded beforeGPU at
2026-10-26T05:53:05.669817+00:00 with planSHA
`4f633535772d84a42e40e99b77becc60e844a3ecfbd0473678867be6109289c1`;
nominal4.1934h/margin5.3654h/hard19800s unchanged. Approval466bytes SHA
`2f3e2a4f9efe9bdfe6a68e1345506f96f2a2f8aff848da849959f5e6005313da`
exists identically in own runtime and Drive, local`gpu_approval.json`.
SameA10080GB/endpoint and16-load CPU proof reverified; free disk151784640512bytes.
Calibration wrapper submitted through solemonitor52794; actualGPU outcome and
raw archive pending. No new accuracy result. Preserve single cumulative ledger,
source/identity failure stops and runtime lifecycle contract. Next: accept
calibration evidence, then registered14-job smoke beforedevelopment.


## Calibration preserved; unexpected runtime loss — 2026-10-26

[Run/Open] Actual calibration phase state completed in155.460578s; physical
Drive archive5,806,352bytes SHA256
`3431f2a15e67892429fcc663b7fd2c0d6e3d93083daee078dc4b3e884d61c8f2`
was downloaded before runtime loss and passes localSHA/ZIPCRC. The retained
ledger records155.866607s spent and no activeworker. Report coefficients:
legacyL2=9373.767440639811,Huber=19729.987388376365,power=13.76292805636293.
These are gradient scale coefficients, not accuracy outcomes; independent
2100-row calibration/parity review remains pending. PrimaryCLI stream never
returned the exactwrappermarker; it later reported Connection was lost.
Repeated serverinventories showed ownr1A100 absent at07:36/07:37UTC; monitor
52794 subsequently reportsLOST. No teardown was issued. No smoke/development
orconfirmation from this campaign ran. Localhost scheduling/sleep gaps occur;
servertermination cause remains unknown. A bounded21600s localcaffeinate
assertion is active to reduce idlehostsleep; it does not guarantee Colablifetime.

Newr2 allocation printedREADY but later inventory/status found no suchassignment;
no setup/researchcell was submitted. A sameA100/HighRAM r3 allocation is being
checked. No peer/unknownCPUassignment is touched. NewVM requiresall10setupcells
and exactnative/assets/Drive recovery before campaigncontinuation. Approved
19800s cumulativecap and trialscope persist; never resetspenttime or rerun
acceptedcalibration silently. Rawlocal:`calibrate_evidence_drive_roundtrip.zip`
and`calibrate_receipt.json` under sensitivitypreparationroot.


## Independent calibration acceptance; recovery waits for stable host — 2026-10-26

[Run/Code/Open] IndependentCPU validation and rootrevalidation accept actual
5,806,352byte calibrationarchive. Every ZIPmember/source/native/frozenLION
binding and registeredapproval verifies. All30physical cachedNPZ files were
rehashed and joined to accepted latent/noise/input/RNG metadata. All2100/2100
ratios are valid for eachloss, no tiny/nonfinitepair. Recomputed globalmedians
exactly equal L2=9373.767440639811,Huber=19729.987388376365,power=13.76292805636293.
30/30 scalar and directcoefficientgradients are exact, RNG unchanged; native
helperrelativeL2 maxima local0.00025963/style0.00035591 pass individualdeclared
repeatabilityfloor/caprules. These are first-stepgradientcalibrationresults,
not accuracy evidence or fulltrajectoryequivalence. Rawreport99029bytes SHA
`82ebc1fdb2784a0663968a20d46909e3020e127310f237971382c78c40e211e0`.
Local`calibration_local_acceptance.json`, `calibration_root_revalidation.json`,
`validate_calibration_local.py` retain independentchecks. No GPU repeat needed.
Post-seal ledger downloaded beforeloss preserves155.866606843s spent; archive
ledger155.460578268s is the earlierpre-seal snapshot. Use the largerknowncost.

[Run/Open] r3A100HighRAM was actualserver-verified at10:06UTC, endpoint
`gpu-a100-hm-euw4a0-ws8p7xzfs0gu`, solemonitor9752. Cell1installedConda and
restarted; primaryCLI laterlostconnection, serverinventory at10:42UTC showed
noA100. No reconnect or cell2+ passed; freshsetup is incomplete. r2also
vanished beforeanysetupcell. At11:06UTC server reportedzero activeassignments;
no runtime was stopped bythisagent. Bothmonitorprocesses remainrunning/LOST;
no activeevaluationworker. No smoke/development/confirmationaccuracy exists.

[Run/Inference/Open] `recovery_20261026/host_sleep_evidence.txt` retains161
Macsleep/wakeevents today, including longMaintenancesleep/deepidle onbattery
duringCLIstreamgaps. Local21600s caffeinate-i assertion didnotpreventthese
sleeps. This establishesinterruptedlocal supervision, not the server'scause
oftermination. Repeatedallocation alone is not a soundrecovery. An asynchronous
question now asksuser toconfirmMacawake/stable beforeanotherallocation;
existing5.5hGPUbudgetapproval staysvalid and is NOT beingrequestedagain.
Oncehoststable: allocate sameA100HighRAM, replayall10setupcells, exactpinned
native/assets/DriveCPUproof, restoreacceptedcalibration andspentledger with
explicitmigrationprovenance; then registered14-jobsmoke. Do nottouchunknown
orpeerassignments. Fullscopeandhardcap19800s remain unchanged.


## User-directed recovery r4 — 2026-10-28

[User report/Run/Open] User directs “Yeni oturum açıp çalışmaya devam et”.
Existing whole-campaign approval/cap19800s and spent155.866607s remain binding.
Server inventory initially0active; new ownA100HighRAM session
`tta-guidance-components-a100-20261028-r4`, endpoint
`gpu-a100-hm-euw4a0-3s9zrjduwd03k`, actualA100-SXM4-80GB/175166460kBRAM
verified. Solemonitor execsession5314; bounded21600s localhost-awake assertion
execsession85660. These supervise legitimatework and do not guaranteeVMlifetime.
Canonicaltennotebookcells unchanged; receipt-onlysessionliteral adapted in
newsetupwrappers under`recovery_20261028_r4/setup`. Cell1ranseparately, restarted,
and sameVMreconnectexactmarker passed13:21:02UTC. Cell2environment creation
submitted13:21:20UTC. No researchGPU or newaccuracytest yet.

Next: finishcells2–10 (onlyknownfastrlockfailuredeferred), mountDrive through
CLI/userconsent ifrequested, exactpinnedassets/native restore and freshCPUproof,
explicitplan/session/ledger migration preservingacceptedcalibrationbytes and
approvedscope/spenttime, then14-jobsmoke. No teardown authorization.


[Run/Code/Open] r4cell2 createdPython3.8.20 and failedonlyatknownfastrlockwheel;
explicitdefer remainsapplicable. Independentenvironmentmarker passed13:29:11UTC.
Cell3Drive/KNN submitted13:30:04UTC. Ownership-onlycontinuationplanSHA
`1403356329a8edfc717a505b2d27e2be683f314a99d310eaf6255af4202c4d42`,
controllerSHA`0095e5af256f4fb980f2666b089b86c7b126bad3994506054cf2f43b9ed2a3fc`;
changesonlysession/ledgerownership andstrengthenedacceptedreport/spentfloor
guards. Sealedassets/source/IDs/objectives/trials/readouts/capunchanged.
TwoCPU migrationtests, controller selfcheck andPython3.8syntaxpass.
Fresh8+16CPUproofs and actualDrive/recoveryinstallation remainpending.
No newresearchGPUexecuted andnoaccuracyclaimed.


[Run/User action required/Open] r4cell3 firstattempt failed`ValueError:mountfailed`
at13:32:07UTC (exactmarkerabsent). TTYCLI`colab drivemount` execsession37218
received actualDriveOAuthrequest for ownendpoint; actualGoogleconsentscreen
opened inuserbrowser andasynchronousquestionasksuser tocompleteauthorization.
Noaccountpermissionclickedbyagent; noauthURI/tokeniscopiedtorepository.
Solemonitor5314remainsrunning, withprobesinhibitedafterfailedcell3; nosecond
notebookcellwillbesubmittedwhilemountautomationwaits. Thisisinteractive
accountconsent, notnewGPUbudgetapproval. Runtimepreserved/liveatlastinventory.
Nextafteruserconfirms: sendnewline to37218, requiremountsuccess, reruncell3
andverifyDrive/KNN; thencells4–10inorder. ResearchGPUstillnotstarted.


[Code/CPU/Open] r4localanalysis preparation isready. Sharedhelper nowaccepts
explicitmigratedplan+hash whileoriginalcalibration isverifiedagainstitsown
oldplan/session/archive/report/acceptance; seed0defaultsretained, registered
seed1/2 andseed-specificpreparationpairingvalidated. Confirmationanalyzer
requiresactual140-IDlabels, 180physicalcaches, exactdevelopmentfreeze and
280objectclusters jointlyacrossseeds. Root9CPUchecks pass0.172s, previous5
fixturechecks0.033s, selfcheck+Python3.8ASTpass; actualmigratedplan+original
calibrationingestionpasses. Noactualnewsmoke/dev/confirmationdataexists, so
thoseacceptancepathsremainunverified. ModelNetfullsealedlabel.npy mustbe
downloadedaftercell9; Scanlabelsareinassets. Source, checksandCLIhandoffunder
`result/preparation/guidance_component_sensitivity_20261025/`; nosealed
researchconsumer/source/objectivechange. R4stillawaitsactualDriveuserconsent
inTTY37218; asyncquestionpending. No newGPUapprovalrequest oraccuracyresult.


## Drive consent completed; same r4 resumes — 2026-10-28

[User report/Run/Open] User says “Başla”, then explicitlyconfirms
“Drive erişim iznini tamamladım”. OldmountTTY37218exitedwithtimeout after
itslongwait; remote2kernelswereidle andDriveMyDrive404, so no duplicateactive
cellwasstarted. SameVMnewmountTTY57259receivedactualfreshconsent; usercompleted
it, CLIreportedCredentialspropagated and`Mounted at /content/drive`, exit0.
Cell3retry submitted14:37:23UTC viaunchangedsolemonitor5314; markerpending.
Accountpermissionwasuser-operated; existingGPUbudgetapprovalunchanged.
No researchaccuracyrun yet. Next: acceptcell3Drive/KNN andrun4–10inorder,
exactpinnedassets/freshCPUproofs, installreviewedownership-onlyrecovery,
thenregistered14-jobsmoke. Oldcalibrationand155.866607sspentremainbinding.


[Code/CPU/Run/Open] Independentanalysisreviewfoundtwofutureacceptanceblockers:
ledgerkey`resolved`vsproducer`resolved_model_config`, andNumPy2pickleRNGmodule
spellingdiffersfromremoteNumPy1. Both reproducedbeforefix: actualcontracttest
failed; genuinecachehashmismatchfirstfile, independentreview0/30. Fixedexact
producerfield; isolatedCPUanalysisPython3.10.18+NumPy1.21.6 nowmatches30/30
genuineoldcacheRNGhashes, withoutrewritingrawbytesorweakeningchecks. Explicit
NumPy1guardpreventsfalsecorruptionreports. Full11CPUtestspass(.292sNP1,
.168sNP2unsupportedguard). GPUconsumer/source/manifest/planunchanged.
Actualconfirmationacceptanceisstillunexecuted. Seeanalysis_environment.json
andanalysis_review_fixes.json under recovery_20261028_r4.

[Run/Open] r4EMDpassed14:53:16UTC,Chamfer14:55:21,PointNet++14:59:47, each
withdiskmarker+physicalDriveprogressreceiptchecks. Cell8PVCNN/nativeGPUchecks
submitted15:00:39UTC via5314. Dataset/checkpoints/setup10 andfreshCPUproofs
remainpending; no newresearchaccuracyrun.


## Accepted r4 recovery; registered GPU smoke launches — 2026-10-28

[Run/Code/Open] All10canonicalsetupcellspassed (onlyknowncell2fastrlock
deferred). ActualA10080GB,PyTorch2.1.2cu121/CUDA12.1/NumPy1.21.2/nativeGPU
operations,ModelNetall15andcheckpointsverify. Setup56157byteDrive/localZIP
SHA`924076c28b64af0c1b121703cacbf55fa8400a92e6c8deb0925d4015fcb2a517`,
637filedeployment1421391bytesSHA`ee84885876c9008dc6b9a66ddc072f3fe92b6d1b1a185141832fa089b85f7c57`,
8-headCPU24937bytesSHA`3058021bb9b91f7d517eece7899a11dcf244cf60f16ac42f12d207901032bd50`,
16-loadCPU11716bytesSHA`d90e6308a985e4a25b85ff9c99d15b82ff11c76db7e94be2e5ced5c898172e9f`
allactualDrive/localSHA,CRC,source/stateverify. Freshnativebyteswerepreserved
beforeexactaudited4binaryrestore; nohiddenfresh-buildparityclaim.

Recovery11845364bytesSHA`03c86fa0bfc15a84abe7b0e7d845b96d9f9f004816262f54655372b3b3bd954d`
passedindependentlocal32membermanifest/CRC/plan/statechecks. Oldcalibration
reportbytes/sessionretained,30actualdevelopmentNPZsrestoredfromDrive;
post-seal155.866606843sspent/historycarried. Newownershipplan14033563…c4d42,
consumer8169271/source73d9fbe1…b37b8/manifest599b8dcb…8eef unchanged.
No newGPUapprovalneededforunchangedscopeand19800scap.

Registered14jobGPUtechnicalsmoke now submittedthroughsolemonitor5314 in
`tta-guidance-components-a100-20261028-r4`:7conditions×2datasets,Gaussian/
Background,70fixedIDs/dataset,4heads,seed0; freshdistinctsmokecachenamespace.
WrapperSHA`539b14b2fb540f0de44b73eb4d14f53cb84787090e8f16f8019f06eee52fed30`.
Actualsuccess/accuracy/rawarchivepending. Completionneedsexactdirectmarkers,
physicalDrive/localevidence+cachebytes, independentanalysis andmeasured
wholecampaignprojectionbeforedevelopment. Localbounded21600sawakeprocess
64591supportsCLI supervision; noVMlifetimeguarantee/teardownauthorization.


## Sensitivity smoke independently accepted; development running — 2026-10-28

[Run/Code/Open] All14registeredtechnicaljobs completed in916.655641s;
post-sealwholecampaignspent1105.891987s includingoldacceptedcalibration.
Bothdatasets/Gaussian+Background/70developmentIDs/fourheads/seed0,7conditions
(C/CS/Sbase,calibratedCSL2/Huber/power,actualoriginal3DD) yield56rawZIPs.
Rawphase627301980bytesSHA`523c2e634d6af682157b4e1e3e597e3173523c067b777a77d1d2e3243128fad3`
and4physicalcacheNPZcollection17198671bytesSHA
`7bdd9ba956c742fc8b57795cb14768a69f9ffd38c9069069ab581d16db5857a3`
matchactualDrive/localbytes. Independentlocalanalyzeracceptsall56rawsource/
config/checkpoint/state/ID/label/trajectory/pairing/receiptguards,all4physical
newcachesand30oldcalibrationcaches; rootNP1reconstructsall4newRNGhashes.
Technicaltwo-corruptionresultsarenotall15ranking/finalaccuracyproof.

Localacceptance37355bytesSHA
`f285c4e5e32c5d5b4e910a0cdbbdc1d1c9c1d85e18272bb03e85d0eb6041c74e`
physicallyDrive/localroundtripverified; ROOT/accepted_sensitivity_smoke.json
passedcurrentplan/Drive/cumulativeledgergates15:48:13UTC. Conservative
post-smokeprojectionusesmaxmeasurednew/oldjobratio1.025455,20%margin,1200s
reserveandincreasedoriginalfutureallowances200s/devdataset,300s/confirmation
datasetseed. Upper19743.614653s=5.48434h fitsunchanged19800scap; thisis
anestimate,notruntimeguarantee. Recheckafterdevelopment/freeze.

Registered32-jobdevelopment submitted15:48:34UTC viaownr4/solemonitor5314.
30newGSDdatasetjobs(5newsettingsperfamily×2datasets),2actualoriginalcontrols,
all15/s570IDs/dataset/4heads/seed0;3baselinesreusedonlywithdeclaredparity.
FirstC-step-lowModelNetjobhasproducedseveralcorruptionreceiptsusingoldpaired
preparations. Actualdevelopmentacceptance/ranking/freezeand140-IDthree-seed
confirmationremainpending. NoGPUscope/trial/readout/source/ID/capexpansion.


[Code/CPU/Open] Futureconfirmation180NPZcollector preparedbyadaptingexisting
artifactworkflow, sourceSHA`694f55a0e138c3d6af34be4f92ef5e44c8b3ac88537ef22aa90efb9e11d15c4f`.
Itrequirescompletedconfirmation/inactiveledger/exactfreezeand180unique
source+Drivecachepaths, neverGPUrecalculation. ThreeCPUfixturespass0.105s,
Python3.8syntaxchecked. Actualcollectionunexecuted; actualconfirmationoutputs
do notexist yet. Source/test/handoff underrecovery_20261028_r4.


### Development acceptance preparation — 2026-10-28 16:51 UTC

[Code/CPU/Open] The CPU acceptance/freeze template is prepared and independently
reviewed (SHA8366ab2e…158ff6); root reran its three synthetic fixture tests, all
passed in0.004s. It cannot execute until bound to a genuine accepted development
package. Gates retain32new jobs/152raw ZIPs/19trial rows/30physical caches,
source/history separation, exact freeze binding, immutable Drive evidence and
the conservative maximum24-job confirmation budget under19800s. Independent
read-only review also accepted24 genuine old ZIPs/30physical caches and checked
all72 possible freeze pairs using synthetic scores (12three-condition,60four).
Evidence: recovery_20261028_r4/development_acceptance_preparation.json plus
source/tests/handoff and development_review_check_development.py/stdout.json.
The GPU development phase is still running; no new ranking, winner or accuracy
claim is established. Next: genuine completed archive acceptance, frozen choices
and measured budget gate before the existing confirmation wrapper.


### Bounded-memory artifact transport prepared — 2026-10-28 17:17 UTC

[Code/CPU/Open] Localhost has16GiB RAM; installed ColabCLI0.7.4 download loads
the entire base64 JSON response. Genuine smoke archive sizes project about4.7GiB
of development raw ZIPs, so direct whole-archive retrieval risks excess memory.
Prepared a CPU phase to stream the completed immutable Drive ZIP into<=256MiB
transport parts and a local joiner requiring exact original receipt/plan/session,
part SHA/order/offset/coverage and aggregate original SHA. Originals stay intact.
Source SHA d3550929…62723 (split),667deec2…8773 (join). Root reviewed source,
reran three synthetic fixtures (0.013s), and checked Python3.8 AST; independent
review found no material blocker. Genuine transport remains unexecuted. See
recovery_20261028_r4/chunk_transfer_preparation.json and chunk_transfer_HANDOFF.md.
Scientific source, trial registry, frozen-ID plan and19800s cap are unchanged.


## Sensitivity development accepted; frozen confirmation running — 2026-10-28 17:49 UTC

[Run/Code/Decision/Open] All32new development jobs completed in6584.800419s;
post-seal cumulative campaign spent7782.756118s. Raw phase1614733520bytes SHA
`2c4424e3cf017b8c1da99e77eb233fddb6c1d472efeb5df9552fd7b3c74fdea8`
was physically checked from Drive through7bounded parts and reconstructed with
identical local SHA. Independent NumPy1 analysis accepted152raw ZIPs (128new,
24historical),19registered trial rows,30physical dev/calibration caches and all
source/state/ID/label/trajectory/policy guards. Raw and derived data stay separate.

Development balanced all15/s5/70IDs per dataset/four heads/seed0 probability-mean
scores: best tuned C(`c-step-high`,eta=gamma=.03)56.785714%; best spectral-containing
CS(`cs-l2-r010`,calibratedL2rho=.1,eta=gamma=.01)55.345238%; actual original3DD
terminal55.238095%. These are development selection scores, not confirmatory
accuracy evidence or proof that original3DD is superior. Selected CS versus C
adds the spectral term at matched settings; tunedC and original are distinct
comparators. Original host/readout policy differs from GSD.

The exact accepted JSON SHA f94afc83…54ed and frozen4condition JSON SHA
ea245f8a…c360 bind spectral-candidate,matched-chamfer,tuned-chamfer,original3dd.
Compact90496byte acceptance SHA37f528f6…61b8d passed physical Drive/local
roundtrip and remote source/cache/freeze checks17:46:53UTC. Timing review
includes doubled four-head cost and maximum24futurejobs: remaining7741.187194s;
wholecampaign upper18272.180750s including20%futuremargin+1200reserve, below
unchanged approved19800s. Actualdevmaxslowdown1.001292 is below retained1.025455.

Registered confirmation submitted17:47:55UTC through solemonitor5314 in owned
`tta-guidance-components-a100-20261028-r4`; wrapper SHAb507da40…ebe8. All15/four
heads/new140IDs per dataset/seeds0,1,2,4frozenconditions/24jobs. First fresh-cache
ModelNet batch is observed; actual confirmation results remain pending. No new
GPU scope/ID/readout/trial/cap expansion, so existing Oct26 approval applies.
No runtime teardown authorized. Next: retain all180physical new NPZs and raw
confirmation Drive/local bytes, then object-cluster paired analysis across all
three seeds (280objects, not840), all15/macro14 and qualified policy costs.
Evidence under recovery_20261028_r4/local_development_analysis_v1 and
development_local_acceptance_verification.json; actual source remains8169271
plus sealed73d9fbe1…b37b8/manifest599b8dcb…8eef, separate from local branch HEAD.


[Run/Open] 2026-10-28 18:28UTC: frozen confirmation seed0 completed all8jobs
(fourconditions×two datasets); seed1 spectral-candidate ModelNet is now active.
No partial accuracy ranking has been selected or used to modify the freeze.
Ledger retained locally as recovery_20261028_r4/confirmation_live_ledger_seed0_end.json;
all per-corruption/final worker receipts remain on owned Drive. Solemonitor5314
and bounded host-awake support remain active. Seeds1/2 and independent final
96ZIP/180physical-cache acceptance are pending; no new superiority claim.


[Code/CPU/Open] 2026-10-28 18:49UTC: final confirmation acceptance template
prepared (SHAc6a4456a…3312), using actual analyzer/collector metadata schema.
Root read source, reran three synthetic guard fixtures (0.025s), checkedPy3.8
syntax; independent review found no blocker and confirmed the final exclusive-write
delta by reversing it to reproduce the previously reviewed source hash. The CPU-only phase
requires genuine accepted24-job/96-ZIP/180-cache/280-object results, exact frozen
development/calibration/source bindings, original Drive raw/cache bytes and an
inactive under-cap ledger. No estimator rerun, tuning, result selection or GPU
operation; package identity is unbound until actual final local analysis passes.
Source/tests/handoff and final_acceptance_preparation.json are inrecovery_20261028_r4.
Actual confirmation remains running; final binding/acceptance is unexecuted.


[Run/Open] 2026-10-28 19:09UTC: confirmation seeds0and1 completed all16jobs;
third/final seed2 is now running, starting spectral-candidate ModelNet. Actual
cumulative campaign spent12571.930780s at this boundary, below19800s cap; no
configuration/readout/trial change or partial-score-based decision. Local ledger:
recovery_20261028_r4/confirmation_live_ledger_seed1_end.json. Allremaining8jobs,
96rawZIP/180physicalNPZ final acceptance and object-cluster analysis remain
pending. Same ownedA100/solemonitor5314/host-awake support are preserved.


## Confirmation numeric failure; reviewed recovery preparation — 2026-10-28 19:43 UTC

[Run/Code/Open] Registeredslot20 (tunedC`c-step-high`,ModelNet,seed2,eta=gamma=.03)
failed19:32:22UTC with`ValueError: Classifier input contains nonfinite XYZ coordinates`.
Uniform/Gaussian both70-batches and Backgroundbatch0 completed; the failure is
in Backgroundbatch1 (selectedpositions70–139), during a clean trajectory decode
probe before classification. ModelNet/DGCNN preprocessing usesFPS with no
normalization. Existing logs do not identify the exact first invalid tensor or
original object; no unsupported detailed causal claim. Other source/state/data/
native/RNG mismatch is not reported. No numerical clipping/fallback/parameter
change or rerun was made. The finite-input guard correctly stopped the worker.

20registeredjobs complete,slot20partial(status`running` retained in immutable
producer state, overallattempt`failed`),slots21–23unrun. Raw failed phase
1159246521bytes SHA`f586870206961f88d38daa7ed9da632fddfa51356075e114c5f3b98f020ebe5e`
sealed on Drive19:33:34UTC; local raw roundtrip pending. Exact failedreceipt
SHA5ab88805…9754,post-sealfailedledger60c8ba55…736b retains14114.660198s spent.
No complete wrapper marker or confirmation validation exists; previous running
headlines are superseded by this failure. Runtime andsolemonitor5314remain live.

Independent policy review permits a separately reviewed new-output continuation
of onlyUNRUN21(tunedC/Scan/seed2),22–23(originalMN/Scan/seed2), keeping failed20
failed, immutable archives/freeze/source and one cumulative19800s cap. Conservative
upper16384.444877s includes891.487232s futurework,20%margin and1200reserve.
No continuation GPU has started: first preserve physical raw failedattempt+all180
cachebytes; source/native/data/state/RNG/receipt mismatch remains a stop condition.
The original complete-only controller/analyzer/templates stay unchanged and may
not accept this as complete four-condition confirmation. Prepare separate
failure-aware analysis: candidate vs matchedC already has all3seeds; candidate
vsoriginal requires the two unrun original jobs. TunedC's three-seed balanced
endpoint remains unavailable; no dropping the failedcase, two-seed primary
average, setting substitution or hidden failed-slot replacement.
Exact local evidence: recovery_20261028_r4/confirmation_failed_receipt.json,
confirmation_failed_ledger.json,confirmation_failed_job020.log and
confirmation_numeric_failure_diagnosis.json. The numerical failure is research
evidence, not proof of either method's universal superiority.


## Failure preserved; reviewed unrun-only continuation active — 2026-10-28 20:12 UTC

[Run/Code/Open] Failedraw1159246521B/f5868702…be5e physicallydownloaded through
5boundedparts and recombined with identicalSHA. Failure/cacheproof774792352B
SHA2a003500c74feafbd6aa6ac03363ec57e6330a67707fc22c803865081d15b898 matches
actualDrive/localbytes,190memberSHA/CRC and180physicalNPZ extraction. Remote
CPU verification checked all180input/latent/noise/post-RNG hashes underPy3.8/
NumPy1.21.2/Torch2.1.2 withCUDAuninitialized before/after. Scoped to20completed
workers plus180preparations; failedslot20 remains unvalidated for accuracy.
Allfourfailedrawconfigs also matchknownnumericstack and unchangedclassifier/
LIONstates, without audit-error flags. No source or scientificparameter changed.

Reviewedremaining-onlyplan2362B SHA13ff25249aec97eafd6c1fb6db33cd5e3d8462b79331a7cfdfba0e4a06540f6c
binds actual2900B preservationreceipt866135f4…486a and sourcewrapperac5bb60d…9931/
runner eb44e15a…0b09d. Onlyslots21–23; failed20excluded. Native no-build
bootstrap omission was found by review beforelaunch, fixed with targeted
RED→GREEN regression; root8fixturespassed0.196s and independentdelta review
accepted. Originalscientificcontroller/plan/freeze/failedarchive stayunchanged.
NewCPUpreflight actuallyloaded12strictselectedheadconfigs withoutforward/CUDA
andcheckedsource/data/checkpoint/nativeidentities; downloadedproofSHAd64cc5af…4ef8.

Operatorwrapper submitted20:05:33UTC via5314; freshCPUproof passed and first
remainingGPUworker began20:06:42UTC in newimmutableROOT/Driveoutput
`sensitivity_confirmation_remaining_20261028T200610144036Z`. Slot21(tunedC/Scan/
seed2)completed; slot22(originalMN/seed2)nowruns, then23(originalScan/seed2).
Nofailed-slotretry, resultreplacement orwholefour-condition-complete claim.
Conservativewholecampaignupper16384.444877s retains existing19800scap; original
failedledger/history and postsealspent14114.660198s formthepreservedprefix.

[Code/Open] Separatefailure-awareanalysis is beingvalidated. A rawZIPprefix
I/Obug was found before scoring and confined to newadapter Bundle normalization.
Failedraws omit onlydynamicexecutedsourceinventory entryshared_trajectory.py;
allotherrequiredentriesmatch. Rootverifiedall4 embeddedwhole sourceZIPs exactly
73d9fbe1…b37b8 and member6524B/dce0e8b2…f2fcda plusknowntracepaths. Explicit
failed-provenance-only recovery may retainthisone missingentry fromexactarchived
bytes, withmissingoriginalkey/recoveryproof recorded; anywrongbytes orother
missingentry stops. Rawbytes/status andcomplete-onlyguards stayunchanged. No
failedprefixaccuracy accepted, no estimatormath/readout change.
Localproofs: failure_preservation_receipt.json,failure_preservation_local_validation.json,
failed_worker_partial_metadata_local_validation.json and
failed_shared_trajectory_source_inventory_proof.json underrecovery_20261028_r4.
Finalremainingarchive/postsealledger/failure-aware independentanalysis and
Drive/localpartialacceptance remainpending.


## Sensitivity campaign accepted with explicit numerical failure — 2026-10-28 20:35 UTC

[Run/Decision/Inference] All24registeredconfirmation slotsare recorded:23complete,
failed20retained; reviewed21–23allpassed. Independentfailure-awareanalysisaccepts
92full+4failedZIPs,180physicalNPZs and280objectclusters. Originalterminal53.763889%,
matchedCprobmean53.013889%,CS-L2rho.1probmean52.962302%. Original−CS+.801587pp,
conditional95%CI[+.148760,+1.557589]; wholepolicy/host/readoutcomparison,5/8cases.
MatchedC−CS+.051587pp,CI[-.125,+.234127]crosses0; noisolatedCDsuperiority/equivalence.
TunedCthree-seedendpointnullbecauseoneModelNetseed2Backgroundprobe numerical
failure; no2seedmean/sampledrop/replacement. No universalwinnerclaim.

Actualpartialacceptancebinder722266B/dc5b854e…68df storedonfreshDrive and
physicallydownloaded withsameSHA/CRC/analysisbytes. Statusaccepted_partial_confirmation_with_numerical_failure,
notfullfour-conditioncomplete. Finalpostsealspent14836.554263s<19800s. Original
failedrawf5868702…be5e,remaining7b676a7b…ccd6d,cacheproof2a003500…b898 remainimmutable.
AllplannedGPUworkrecorded; runtime+5314preservedwithoutteardownauthorization.
Cleanresults,percasevalues,source/coverage/failure/CIlimits andexactproofpaths:
knowledge/guidance_component_sensitivity_results_20261028.md and
recovery_20261028_r4/final_local_verification.json.


## Agent B runtime closed after accepted campaign — 2026-10-29 local / 2026-10-28 22:04 UTC

[User report/Run/Decision] The user authorized closing the completed campaign and
recording its results: “Colab oturumu kapatıp sonuçları knowledge dosyalarına
ekleyebilirsin”. Monitor5314 exited0 at22:02:52.511932UTC, then the explicit CLI
stop targeted `tta-guidance-components-a100-20261028-r4` (A100 High RAM,
endpoint `gpu-a100-hm-euw4a0-3s9zrjduwd03k`). A fresh server inventory by22:04:19UTC
returned `No active sessions found on server.` The exact server release timestamp
is not available. Four existing Drive-roundtrip archives were rehashed locally
before teardown; all bytes/SHA-256 matched `final_local_verification.json`.

Accepted scientific status remains `accepted_partial_confirmation_with_numerical_failure`:
23 successful jobs plus preserved numerical failure20. No retry, replacement,
new GPU work or changed metric/inference occurred during closure. Campaign time
remains14836.554263s under the19800s approved cap. Original whole-policy mean
53.763889% versus C+S52.962302% does not establish universal or isolated-loss
Chamfer superiority; the matched C−CS interval still crosses zero. No scheduled
GPU work remains. This entry supersedes prior live-runtime/monitor statements;
future generalization or failure diagnosis remains separately scoped.

[Accepted results](guidance_component_sensitivity_results_20261028.md) ·
[Closure evidence](../result/preparation/guidance_component_sensitivity_20261025/recovery_20261028_r4/runtime_closure_20261029.json). Scientific source remains
`8169271c9058995e8dc128062848a253baa13f10` plus the unchanged sealed snapshot;
closure documentation starts from operator HEAD `03416e8`.


## Agent B executed guidance/math audit — 2026-10-30

[User report/Code/Run/Inference/Open] Before the user's method decision, audited
sealed fixed/sensitivity sources,32fixed+120newGSD head configs/576source bindings;
29CPUregression/property tests pass. Beta2 smoothing is active, but uses restored
raw-eigenvalue/hardM800 legacy fidelity, not September normalized full-spectrum
smooth or full GSDTTA. No detached-gradient/transpose/missing-IGFT explanation found.
Known self-only isolation defect persists; six actual cached-object CPU graph
replays find one missed node in Scan/Gaussian, not CUDA prevalence or accuracy
causality. Prior full offdiag control did not improve mean accuracy.
S−U probabilitymean=-.190476pp,CI[-.535714,+.143155],single-seed development;
best calibrated S52.880952% slightly exceeds U52.809524% on that same cohort.
Final confirmation has no standaloneS/U arms. Historical normalized S>U+.1576pp
is preserved with its build/draw confounds; broad combined gains include SCD.
Latest grid fixes beta/M/graph and cannot reject all spectral formulations;
earlier beta/M studies also retain their null/negative findings. Existing
23pass/1numericfailure acceptance and all raw scores remain unchanged.
No production edit/newGPU/runtime allocation. User method decision is next;
no new experiment scheduled. [Full audit and evidence](guidance_mathematics_execution_audit_20261030.md).


## Next-agent literature handoff prepared — 2026-10-30

[User report/Decision/Open] User will open a separate session/agent for current
3Dpoint-cloudTTA literature and forward citations of3DD-TTA, seeking improved
loss/guidance/readout or accuracy/cost tradeoffs. Prepared
[copyable prompt](diffusion_guidance_literature_handoff_20261030.md) with current
AgentBworktree/source references, accepted results, attribution and no-new-GPU
scope. This is handoff preparation, not a completed search or new method result.


## Shared thesis integration and Agent B selected outcome — 2026-10-30

[User report/Code/Run/Decision] User authorizes necessary completed agent work
on origin/thesis-integration, preserving main/upstream and peer/user edits.
Selective Agent B import retains code/tests, accepted reports, compact evidence,
negative/null outcomes and the tuned-C numerical failure. Operational dumps
remain on its source branch. Integrated345CPUtests and7extrafixtures pass;
no GPU/model rerun. See [scope/manifest/limits](thesis_integration_agent_b_20261030.md)
and [standing publication prompt](thesis_integration_workflow_20261030.md).


### 2026-10-30 — Agent A selective integration and raw-artifact reanalysis

[Code/Run/Decision] Source`gsd-modelnet-trajectory@11a89c63be80e3f58940cbf9a55643f6520f1b37`
(clean initial worktree); implementation665ed07, accepted results9d0d170.
Target`origin/thesis-integration@2778a66`. Shared Agent B code already implements
ModelNet40 support; retain all component/selection/seed extensions. Import only
five missing behavior tests plus last-batch assertion, accepted study sections
and compact CSV/provenance/acceptance/failure/lifecycle evidence. Original peer
knowledge and dated planning are retained, not replaced by stale source copies.

Agent A complete all15/severity5/seed0/2468 IDs, three frozen heads,540 shared
batches and444240 candidate predictions: terminal/entropy/mean (%):
DGCNN63.814155/64.219341/64.548892;
CurveNet65.170178/65.829281/66.083198;
PointNeXt66.329011/66.820637/67.215019. Own-terminal mean gains are
+0.734738/+0.913020/+0.886008pp. All3 means remain below historical separate
original3DD; PointNeXt Background mean loses3.606159pp (entropy4.740681pp).
All135 corruption rows retain harms, gains and ties. No seed-stable benefit,
isolated spectral effect or speedup is inferred. Full job86.943923min;
smoke+full87.885149min; peak35.383849GiB. Setup/prelaunch failures and the
stopped duration gate are preserved in compact execution outcomes, not erased.

Fresh shared-analyzer CPU reanalysis of raw3 ZIPs reproduces all9 macro/135
corruption rows within1e-10; raw3 and final report/binder local SHA+CRC pass.
Historical physical Drive receipts remain valid evidence; Drive was not queried
again. Raw/analysis roots remain`result/modelnet40_c/gsd_inspired_latent_spectral_guidance/`
and`result/preparation/modelnet_trajectory_study_20261025/`, own Drive root
`MyDrive/thesis/result/modelnet_trajectory_study_20261025/`. Git-visible compact
copy:`knowledge/evidence/modelnet_trajectory_20261025/`.

Integrated350CPU tests pass; first attempts with system/minimal Python failed
imports (NumPy/Torch missing), then existing cached dependency environment
passed. No production algorithm was changed or new GPU run/runtime operation
performed. Large archives, caches, operational wrappers and repetitive live
histories remain at source. Agent A closed with permissionOct25; peer presence
in its closure record is dated, superseded by Agent B's own later closure.
See[selection/verification](thesis_integration_agent_a_20261030.md). Future
replication could overturn generalization; changed source/asset/ID/hash evidence
would invalidate affected acceptance. No requested Agent A row remains pending.


## Point-MAE / ModelNet comparison rechecked from raw heads — 2026-10-30

[User report/Run/Code/Inference] Independent17ZIP SHA/member/CRC/protocol/paired
initial-state check and direct readout recount reproduce three phase tables.
Development terminal CS−C+.857143pp becomes probability-mean tie; this earlier
positive observation must not be omitted. First confirmation seed1 terminal
CS−C+1.238095pp but three-seed mean−.063492pp. Latest calibrated confirmation
terminal−.222222pp,probabilitymean+.047619pp; latestCSmean−originalterminal
+1.142857pp is a distinct whole-policy/readout comparison. No count/arm/source
mismatch found; no new GPU or universal no-bug claim. See
[phase-by-phase correction and evidence](pointmae_guidance_comparison_recheck_20261030.md).


## 2026-10-30 — Original Chamfer depth/parameter study prepared

[User report/Code/Run/Open] User requests probability-mean denoising depths1–10
and bounded lambda(p), eta/style, gamma/local retuning. The isolated branch
experiment/chamfer-depth-tuning-20261030 is based on4da29b3.
The [registered design](chamfer_depth_tuning_study_20261030.md) uses
ModelNet40-C/s5/all15/frozenPoint-MAE/originalB32 host, fixedBackground35,
128newdevelopment+256reservedconfirmation objects and fixed0/1/2confirmation
seeds. At most32sequential development settings, then3unique conditions×3seeds;
no global optimum/unseen-benchmark claim. Parent independently passed363CPU
tests; sealed source/asset identities and actual recoverable code are retained
under result/preparation/chamfer_depth_tuning_20261030/.

[Run/Open] New owned A100HighRAM session
tta-chamfer-depth-tuning-a100-20261030-r1, endpoint
gpu-a100-hm-euw4a0-22m9t1i56rxn3; monitor59557, bounded host-awake2535.
Cell1 installed Conda, restarted and same-VM reconnect verified; canonical
cell2 environment installation remains active. No research GPU accuracy run
has started. Whole research estimate1.5–3h; final plan/source binding and one
explicit >60min duration approval remain pending. No runtime teardown allowed.


## 2026-10-30 — Depth runtime setup accepted; scientific preflight pending

[Run/Code/Open] 2026-10-30T12:36:24.571007+00:00: fresh ownedA100SXM4-80GB ten-cell replay passes
with nativeCUDA/FPS/KNN/Chamfer/EMD checks. Parent independently matches17
ModelNet file hashes and exactPointMAE/LION checkpoints to sealed plan.
Python3.8.20/Torch2.1.2+cu121/CUDA12.1/NumPy1.21.2; original dev preparation
checkout a458cd4 is distinguished from separately sealed scientificsource.
[Precise source/CLI failures/receipts/nextgate](chamfer_depth_tuning_study_20261030.md).
CPU strict/source/native/Drive deployment now runs; no researchaccuracy or
duration approval yet. Same owned session/monitor59557 remains live.


## 2026-10-30 — Depth study ready; duration approval requested

[Run/Code/Open] 2026-10-30T12:43:16.795190+00:00: actual strictPointMAE
CPU/source/native/Drive preflight and parent physical VM/Drive roundtrip agree
(SHA5422f43f…f44e,1450667bytes,17verifiedmembers). All10setupcells,363repo
CPUtests,31campaignfixtures and13actualCLI previews pass. No researchforward
or GPUaccuracy yet. [Reviewable whole-phase scope](chamfer_depth_tuning_approval_20261030.md):
plan3d6e42db…1e8a6,source166df379…b3636,ModelNet/PointMAE,32maxdevelopment
settings and3maxconditions×3seed confirmation. User was asked to approve
approx9360s/10800s measured totalresearchbudget; approval remains pending.
Same owned A100/monitor59557 retained; no main/upstream/integration push.


[User report/Run/Open] 2026-10-30T13:23:37.775684+00:00: user approves whole9360s-
estimated/10800s-budget phase ("Tamam devam et"). Beforelaunch, monitor59557
and freshserverinventory identify r1 unexpectedly lost since13:04:29UTC. No
teardown issued and no researchGPU launched/spent; setup/source/CPU proofs
remain Drive/local verified. New same-hardware r2 recovery is authorized within
this task; scientific plan/source/IDs/cap remain unchanged, explicit recovery
metadata will distinguish actualsession from originalplannedr1.

[Run/User report/Open] 2026-10-30T13:28:52.287656+00:00: r2 allocated on second
A100HighRAM attempt after503/noassignment. Actualsession tta-chamfer-depth-tuning-a100-20261030-r2,
endpoint gpu-a100-hm-ass1c0-79r779o7n5fk, solemonitor39617, boundedhostawake43955.
Frozenplan still labels the originalplannedr1; explicit recoveryassignment
records actualr2 and approvedplan/source identities without changing science
or cap. Canonical fresh10cell setup precedes redeployment; no researchGPU yet.

[User report/Code/Run/Open] 2026-10-30T13:47:43.878754+00:00:
user requires active background supervision always. Parent acknowledges
r1/r2 prior monitors ran with liveness_after86400, so automatic kernel probes
were disabled; r1loss cause remains unknown (do not assert idle causality).
New monitor31219 reuses canonical ownership/busy/identity guards and runs
useful read-only Drive/disk/native/checkpoint/GPU status probes after540idle
seconds, inventories every60s; boundedhostawake43955 remains. Two CPU tests
pass, covering busy/peer rejection and actual health-report content.
Oldr2monitor39617 exited0 with runtime_teardown=False after current work
ended; currentA100 remains assigned. Scientific source/plan/cap unchanged.

[User report/Run/Open] 2026-10-30T14:01:14.194391+00:00: user explicitly reaffirms the already
approved longGPU phase; no repeated permission request for the unchanged
10800s scientific scope. R2 DriveCLI reports Mounted at /content/drive exit0;
independent CLI contents listing sees thesis/dataset, weights and KNNwheel.
Two read-only verifyDrive clients failed at execution.py217 prelude before
phase submission; only own local clients72539/72761 terminated, no kernel/VM
restart or teardown. Read-only API inventory sees the recorded kernel idle
and both recorded/fresh WSclient handshakes ready; cause of intermittent
transport failure remains unknown. Monitor31219 and hostawake43955 retained;
research spent0s. Actual mounted-path assertion retry precedes setupcell3.

[Run/Open] 2026-10-30T14:04:03.429692+00:00: R2 realDrive assertion
passed14:01:01UTC; canonicalcell3 copiedKNNwheel and exactmarker passed
14:03:29UTC, after the expected120s precheck. Cell4 now installs pinned
CUDA/PyTorch/toolchain. No CLI/global auth change, kernel restart or repeated
Google consent was needed. Earlier read-only verification failures remain
transport failures, not setup/data failures. ResearchGPU remains0s; unchanged
10800s approval and monitor31219 remain active.

[Code/Run/Open] 2026-10-30T14:10:06.363502+00:00: recoveryaudit confirmed
Drive phase-evidence/depth_phase_v1.zip already exists fromR1. Unchanged
deploymentwrapper would hit FileExistsError after otherwise successful fresh
CPUdeployment. One operational guard now verifies/reuses identical archive
bytes, creates only when absent and rejects mismatches. Real temporary-file
regression failed on duplicatecopy before change and passes after, including
unchangedmtime and mismatch/nooverwrite. RevisedwrapperSHA256
9042757fb36412bc748bde074be32926583fc1e3658ad6acfb48554d348456ef.
Scientific payload/controller/plan/source hashes unchanged; no researchGPU.

[Run/Open] 2026-10-30T14:14:12.685490+00:00: R2 canonicalcell4
exactmarker and prepare.complete phase passed14:13:51UTC. CUDA12.1/GCC11.4
source/toolchain verification passed; logaudit finds only known dask versus
importlib-metadata and scikit-image versus networkx resolver warnings, no
new failed install/traceback. Requirements installed the deferredfastrlock0.8.
EMDcell5 now running; native/data/checkpoint finalverification still pending.

[Run/Open] 2026-10-30T14:22:49.316917+00:00: R2 EMD14:15:47UTC,
Chamfer14:18:14UTC and PointNet++14:22:25UTC pass exactwrapper +physicalphase
markers (EMD independently listed; cells6/7 assert marker in kernel). Native
compiler warnings retained in primaryrawlog; no failed phase. Cell8 PVCNN
and actual nativeGPU checks now running. No researchaccuracy job started.

[Run/Open] 2026-10-30T14:32:52.961387+00:00: R2 cell8 nativeGPU
passed14:29:51UTC, including actualA10080GB FPS/gather forward+backward and
physicalpvcnn-smoke.complete. Cell9 CRC/path/extraction clean+corrupted
ModelNet40-C passes14:31:48UTC. Cell10 weights/native/data finalverification
now running. Monitor31219/hostawake43955 remain; scientificGPU spent0s.

[Run/Open] 2026-10-30T14:35:28.725831+00:00: R2 all10canonical
setup cells pass14:34:26UTC. DownloadedactualJSON status=passed, Python3.8.20/
Torch2.1.2+cu121/CUDA12.1/NumPy1.21.2, A10080GB, dev@a458cd46. All native/
dataset/checkpoint checks pass. Scientificdeploy wrapper9042757f now running;
fresh native binaries backed up/readbackverified onDrive (707573bytes,
SHA3952c24083d5b17f7b98a78aea5a975e15851a6b81328416e65751f8ccd18cd4)
before restoring registered pinned binaries. CPUstrictload remains pending;
researchGPU0s, approvedscope/cap unchanged, monitor31219 active.

[Run/Code/Open] 2026-10-30T14:45:31.040203+00:00: fresh R2 CPUproof accepted locally:
1450663bytes SHA b46f4aed2e686b0cb89e2b2fef10a8daf2648570f9a550cdb7da8b60dbdc4719;
actualVM/Drive downloads, CRC/paths/every member/report agree. Strict frozen
PointMAEstate7b212d65…0b875e and scientificsource166df379…b3636 unchanged.
R2 executionmapping uploaded/readback-identical as registered_execution_recovery.json.
TechnicalN1/N5/N10 smoke complete14:38:09UTC: 3accepted,0unavailable;
Gaussian+Background,32sameIDs,2physicalpairedcacheNPZs. Independentremote
and localNumPy1 analyses agree; portable11,156,426byte ZIP SHA
eefbfeed47e5100b39d9e2147dd8afb67138b0013150517e40f8b4f255216c48
verified actualVM/Drive/local, CRC/paths and82member identities. Local raw:
result/preparation/chamfer_depth_tuning_20261030/recovery_r2/smoke_export/campaign; derived:result/preparation/chamfer_depth_tuning_20261030/recovery_r2/smoke_local_analysis.
Smoke phase104.939852s measured; controller charges164.939852s including
60s finalcopyreserve, notGPUbilling. Smoke scores never enter selection.
CPUarchive call first failed at CLIprelude beforecellsubmission; ownlocal
PID77686 stopped, files/state audited, CPU-only retry passed, noGPUrepeat.
Registeredremaining phases started14:44:16UTC in sameR2/monitor31219,
CLIchild78065. Reviewedoperationalwrapper f393cfd0…f3f3df invokes unchanged
controller/analyzer for depth→rates→fraction→frozenconfirmation; source is
SHA/readback-preserved onDrive beforeGPU. RealCPUsubprocess regression
verifies firstfailure prevents laterwork;11command schedule has4GPUphases,
4analyses,3registeredstage selections. No newparameters/science/cap.
Each worker preservesraw/cache/controller receipts onDrive. Final analyses
andcommandjournal are copied to freshDrive paths if allphases succeed.
ExternalCPUanalysis wall is separate from conservative controllercharges;
10800s stop-before-next-worker budget persists across all4phases.
Current next action: poll31219, never queue another controller whileactive.
After fullmarker/failure retrieve and independently validate finalraw/caches/
analysis, record incomplete outcomes, then necessaryintegration. Runtime
teardown remains unauthorized; no repeatedGPUapproval question.

## Development depth stage accepted — 2026-10-30T15:21:02.903277+00:00

[Run] All10depth/default jobs accepted15:13:19UTC, all15corruptions/s5,
Point-MAE,128development originalIDs, seed0, p=.95/eta=gamma=.01.
Independentremoteanalysis accepts13reports including3smokes,0unavailable;
master proceeds to registered16newrate jobs at depths8 and9 at15:13:56UTC.
Downloaded scores/aggregate/analysis/stage to result/preparation/chamfer_depth_tuning_20261030/recovery_r2/stage_a. Exact nextstage
selection reproduced locally by the unchanged campaign.stage; inputscoreSHA
d2cb70b7605331cc36c16c133b594a0450c0b026bba90da3ac010df62fa2cfde.
Full developmentraw/cache local roundtrip remains pending; these downloaded
derived artifacts supplement controller/Drive raw validation, not replace it.

| Normal reverse steps | Development all15 probability-mean accuracy (%) |
| --- | --- |
| 1 | 55.885417 |
| 2 | 58.645833 |
| 3 | 61.614583 |
| 4 | 63.020833 |
| 5 | 64.166667 |
| 6 | 64.375000 |
| 7 | 64.218750 |
| 8 | 65.000000 |
| 9 | 64.531250 |
| 10 | 64.322917 |

[Run/Inference/Open] N8 versusN5 PM +0.833333pp; N10 versusN5 PM
+0.156250pp. TerminalN5=62.604167%, N10=63.906250% (+1.302083pp).
Do not mix terminal andPM gains or claim heldout significance/globaloptimum.
Three-seed256object confirmation is still pending. Macro14 PM N8=65.736607%,
N9=65.234375%, N5=64.787946%; same top2 survive Background exclusion.
Chargedbudget aftersmoke+depth=1967.970237s, including2x60scopyreserves;
depth phase measured1743.030386s +60sreserve. No GPUbilling claim.

[Run/Code/Inference/Open] Negativecontrol repeatability audit: Background
remains35steps/defaultparams in everydepth arm, yet PM varies52.343750–
57.812500% (7/128correct events; sampleSD1.638764pp across10arms). This is
observedvariation, not an assumed bug. Actual N5/N8 Backgroundbatch0
diagnostics match scheduler [340…0], [9,18,27,35] candidates, physicalcache,
all initialtensor hashes, reconstruction/terminal RNGbefore+after; final
local latent and decodedgeometry hashes differ. No cache/config/RNG mismatch
was observed. Native originalChamfer CUDAbackward has atomicAdd at
third_party/ChamferDistancePytorch/chamfer3D/chamfer3D.cu:166–171; floating
point/native accumulation variability is plausible but operation-specific
causality has not been isolated. No code repair or extraGPU test is invented.
The10arms are a negativecontrol with identicalBackground settings, not
identical full-process execution histories (priorUniform horizons differ).
Continue registeredstudy; report conditional seeded/object intervals,
macro14 and native repeatability limit without claiming bitwise repeatability.
Audit JSON and actualtwo diagnostics retained in result/preparation/chamfer_depth_tuning_20261030/recovery_r2/stage_a.

[Open] Monitor31219 remains sole owner of sameR2; masterf393cfd0…f3f3df
runs rate→fraction→confirmation. Do not launch anothercontroller or retry
any existing slot. Next material gate: complete all16newrate endpoints,
independentCPU analysis, then6newfraction jobs. Approval unchanged10800s;
no teardown authorization or integrationpublication yet.

## Numerical endpoint failure and explicitly approved continuation — 2026-10-30T16:04:57.392066+00:00

[Run] Originalwholephase stopped15:31:27UTC as registered, after5accepted
ratejobs. Sixth rates-n8-e0.03-g0.003-p0.95-s0 failed inBackground35,
firstbatch, during predicted-clean classification beforePoint-MAEforward:
ValueError: Classifier input contains nonfinite XYZ coordinates. Uniform/
Gaussian completed8batches; exact failingloop/intermediate tensors were not
saved. Failedprefix terminal71.875% is NOT an all15/grid accuracy.

[Run/Code/Inference/Open] Independentrawaudit verifies failedsealedZIP SHA
0d4263a35afae664d9b79987f803da3e48bc3b9a1c2939faab3fae5d1c9f209d,
28members/all27declaredidentities, exact9requiredsource members andfrozen
scientific/checkpointbindings. Classifierbefore/after7b212d65…875e andLION
VAE/prior states match, genuinely audited inworkerfinally. Relevant finite
Backgroundcache1972336bytes SHA32fd41efac7849fcc42607a6fdb500511a7b31631f9f5169dd1b25764417c01a
and serializedRNG/tensor identities match acceptedreference. No observed
source/cache/model corruption. Guardreceives decoded→rotateback→bbox
normalization→FPS input; no failingdecodedtensor wasretained, so rawdecoder/
normalization/latent rootcause and exactloop remain unisolated. Do not infer
high-eta causality asproved. See rawconsole/failure andpartialarchive.

[Run] PortablepartialZIP296572461bytes SHA
0b1e5fcaaded1f55846e6051e92e2e34ae9edc706e993b7ff06d58bb04413d36
actualVM+Drive+local agree;2459memberSHA/CRC/path checks pass. Full62physical
caches andall19attemptedslots extracted at result/preparation/chamfer_depth_tuning_20261030/recovery_r2/rates_failure/partial_export/campaign.
IndependentlocalNumPy1 reanalysis returns18accepted/1unavailable,0confirmation
comparisons. Drive: phase-evidence/partial_rates_20261030T153853003034Z.zip.
Allcompleteddepth/rate andfailed evidence retained; no overwrite/reset/retry.
FiveacceptedN8 eta/gamma all15PM: .003/.003=63.177083%, .003/.01=64.270833%,
.003/.03=65.468750%, .01/.003=63.281250%, .01/.03=65.260417%. Theseare
incomplete-grid exploratory results; no winnerselected orCIclaim.

[User report/Decision/Code] Userexplicitly approves “Bu protokol değişikliğiyle
devam et (önerilen)” for numerical-infeasible/nullaccuracy, no failedrepeat,
remaining10rates→6fractions→atmost9frozenconfirmationjobs, same10800scap/
math/IDs/seeds/grid. Ackrecorded15:46:23UTC, sourcebyteSHA5d6e8d29…a12453c,
approvedproposalSHA db27ad98fe3c322491148bf05c1672e8a16c4b3a7396e3eb50fdec893c19a737.
This is a post-failure exploratory amendment, not unchangedpreregistration.
Other/unknown/source/RNG/ID/archive/transport/OOMerrors stillstop; every
registeredpoint must beattempted beforeselection. Missingfirst-baseline
confirmationreferenceproof intentionally stops forreview; failedseeds never
get replaced or converted to complete successful-seed endpoints.

[Code/Run] New continue_campaign.py34069bytes SHA
c0be698df8bdec50c14beeea5edceb701e941a7bec80096af8f7f980e5ad424a;
tests22665bytes SHAe76dd8cd4bee398127b558c36735576f295ed8bb92317fe240403f6101055681.
69combinedCPU tests pass independently inparent,implementer,reviewer. Review
fixed actualack/sourceapproval bindings, staleconfirmationreferences andfinal
CPUcap guards. OriginalsourceapprovalSHA32eab373…983a2 andcanonicalROOT
approvalSHAb94bf53b…ac125f are576bytes withidenticalparsedJSON; bothactual
byteidentities preserved instead of rewritingtheack. No frozenmath/controller/
oldplan file changed. Newsourcepayload19188bytes SHA
e0bc00941f4a5d0ad9d9873c8d0b3ab88ad917318257bdf8c1e8de7274c93687
isDrivepreserved under phase-evidence/continuation_control_v1/sources.zip.

[Run] SameVM CPUamendment/preflight/realfailedclassification passes16:01:27UTC,
zeroGPUforward. CPUevidence22758bytes SHA
33b80439234e00f469c17caf0be4a3cf00260eacf03fc0ece70f82413b66e386
actualVM/Drive/local CRC/member/source/amendment identity agrees. Sealed
amendmentSHA aea46735f13fe561159efc47c457debf62693438dd78d38e169856b679dc0330.
Oldcharged3079.138495s plus explicitconservative420s CPU/IOrecoveryallowance
reduces remainingbudget to7300.861505s beforecontinuationphase costs;
allowance is notmeasuredGPUbilling. FinalCPU240sreserve andstop-before-next
worker limits preserve original10800scap; no newdurationapproval requested.

[Run/Open] Reviewedcontinuation CLIchild85450 through solemonitor31219 started
16:02:34UTC; firstremaining rates-n8-e0.03-g0.01-p0.95-s0 GPUworker starts
16:03:33UTC after oldslot classification/newregistration Drive snapshot000065.
Failed .03/.003 slot ispreserved andnotrerun. RuntimeR2 remainsassigned/live;
monitor realhealth passed16:00:40UTC, hostawake43955 through19:24UTC.
Next: poll31219, inspect numeric-infeasibility handling, waitfor allremaining
registeredrate endpoints, fractionselection andfixedconfirmation. Retrieve
finalraw/caches/analysis; never launch anothercontroller whileactive.

[Run/Open] 2026-10-30T16:06:58.179318+00:00: livecontinuationfirstremaining
N8eta.03/gamma.01 fails throughsameclassifier-input nonfinite guard16:04:27UTC.
Newcontroller preservesfailedrawDrive snapshot000067, verifiesnumericproof/
nullaccuracy andcopiesreceipt000068, thenadvances to the nextunattempted
N8eta.03/gamma.03 at16:04:30UTC. Downloadedactualnumerical_infeasibility.json
confirmsstatus=infeasible, accuracy_pct=null, failedloop/purityunknownexplicit;
no duplicatefailedslot, no clipped/fallbackcandidate or partial-prefixscore.
This is actualGPU/Drivepath evidence for the amendedhandler, beyondCPUtests.
Remaininggrid/confirmation stillinprogress; no finaloptimum/CIclaim.

[Run/Open] 2026-10-30T16:10:30.202116+00:00: secondremainingN8eta.03/gamma.03
also matches narrow nonfiniteguard16:05:26UTC; failedraw andinfeasibility
areDriveverified snapshots000071/000072. EntireN8rates group is now
attempted: baseline reuse plus5newaccepted endpoints and3numerically
infeasibleeta.03 points, no failedreplacement. N9firstnewrate (.003/.003)
started16:05:30UTC andremainsrunning atlatestpoll. N9grid, fractionsand
confirmationpending; no selection fromincompleteN9points. Nextpostcompletion
action mustarchive continuation_analysis_final pluslatestledger/registered
freeze/rawZIPs/physicalcaches; finalderivedanalysis needs itsownretrieval
beyondper-jobDrive preservation. Runtime/monitor/hostawake retained.

## Rate grid complete; fraction stage active — 2026-10-30T16:42:07.533173+00:00

[Run/Code/Open] All16newrate settings atN8/N9 haveattemptedendpoints:11
acceptedfinite,5explicitnumericinfeasible/nullaccuracy. With10originaldepth
settings, amendedscoremap has26unique developmentconfigs:21accepted+5
infeasible. Downloadedactual continuation_analysis_fraction/amended_scores.json
SHA8739659229bbea5947b1022e6ec0ee9061bc1af14e272e0731b849900b0902be
andregistered_fraction.json; parentunchangedamended_stage reproducesexact
6newfractionjobselection andscoresSHA locally. Stored at
result/preparation/chamfer_depth_tuning_20261030/recovery_r2/rates_complete/.
Fullnewrate raw/cache localroundtrip remainspendingfinalretrieval; perjob
controller/Drivevalidation anddownloadedselectionreproduction aredistinct.

Bothdepthsselecteta=.003(conditioningstyle),gamma=.03(local),p=.95 for
rate-stagebest: N8PM65.468750%,N9PM65.364583% on128devobjects/seed0/all15.
N8eta.03all3gamma values fail;N9eta.03gamma.003/.01fail butgamma.03passes.
Do notclaimdeterministicglobaleta-threshold orisolatedmathrootcause; the
Background35/native-repeatability limitation andnativehistorydifferences
remainimportant. Noneofthesefailedpoints getszero/prefixaccuracy orrepeat.

Fractionp=.90/.96/.99 atbothselecteddepth/rates began16:29:43UTC. All3N8
fractionjobs completed by16:39:44UTC; N9p=.90isrunning. Threeof6new
fractionjobs arecomplete, nofractionstagewinnerfrozenyet. Exactremaining
N9p=.96/.99 thenindependentCPUanalysis/freeze, followedbyatmost9confirm
jobs atseeds0/1/2 and256objects. N10remainsa developmentarm; itisnot an
extraheldoutconfirmationcondition inthisregistered3conditiondesign.
RuntimeR2/solemonitor31219/hostawake43955 remain; original10800scap
andapprovedpostfailurepolicy unchanged. Currentnextaction: pollprimary31219,
never duplicatecontroller; retrievefinalanalyses/ledger/raw/cache before
concluding oruser-authorizedteardown. No finaloptimum/significanceclaim.

[User report/Decision/Run/Open] 2026-10-30T16:55:23.468878+00:00: userleavesbutdirects
autonomouscompletion; explicitly authorizes closing onlyownedr2 without
furtherapproval AFTERnecessaryresearch/finalvalidation+retrieval complete.
This conditionalcurrenttask authorization supersedes older no-teardown status.
Protect peer tta-chamfer-guidance-variants-a100-20261030-r1 endpoint
gpu-a100-hm-ass1c0-3nh8smksm50de; ownedr2endpoint79r779o7n5fk only.
All32development endpoints finalized27finite/5infeasible;9confirmjobs at
N5default,N8default,N8eta.003gamma.03p.95 seeds0/1/2 reserved256objects
run since16:51:54UTC. No finalsuperiority yet. Extra localprogressrecord
preparedforDrive viaContentAPIupload while primaryGPUcellcontinues; no
concurrentnotebookcell. Keep sole31219/hostawake43955 throughfinalarchive.

## Final depth study accepted — 2026-10-30

[Run/Code] All 32 development settings were attempted: 27 finite and five numerical infeasibilities. All nine frozen confirmation jobs passed. The full Drive/local ZIP is 1,345,860,484 bytes, SHA256 c2a4e46885f4b8ba8e4e5930418170c9126c2c1b576df4d3751b8593dae1a82c. Safe extraction, CRC and all 7,267 declared member hashes pass, including 422 physical caches. Unchanged local NumPy1 analysis reproduces 39 accepted reports, five infeasibility receipts, 78 comparisons and the frozen stage with its actual score-input hash. CPU checks passed: 363 tests plus 274 subtests, and 69 controller tests.

[Run/Inference] All15 Probability Mean means on 256 reserved objects and three fixed seeds are N5/default 66.510417%, N8/default 67.699653%, N8/eta=.003/gamma=.03/p=.95 68.741319%. Tuned N8 minus N5 is +2.230903pp, conditional95% CI [1.623047,2.864583]; default N8 minus N5 +1.189236pp [.512153,1.866319]; N8 retuning +1.041667pp [.685764,1.40625]. Tuned N8 minus N5 remains +1.832217pp [1.218378,2.474191] on macro14. Bootstrap resamples 256 object clusters jointly over corruptions and fixed seeds. Tuned N8 PM minus N5 terminal is a separate whole-policy comparison: +2.951389pp.

[Run/Inference/Open] Final root ledger is 10,073.248667657/10,800 seconds; embedded controller analysis predates its final phase finish. These charges are not GPU billing. Matched development cache replay gives tuned N8 reconstruction +22.336% versus N5; no fresh end-to-end speedup claim. N10 was development-only and the selected development winner beat N9/p=.96 by one event. Historical p=.95 is distinct from paper p=.96. Native Background repeatability and the numerical failure root cause remain unresolved. No global optimum, full benchmark gain or GSD superiority claim. The local validation harness initially omitted registration-wrapper metadata; adding its existing score digest resolved the comparison without changing research code, configuration, data or GPU execution.

[Decision] The registered candidate-validation gate is complete. Read the [accepted results](chamfer_depth_tuning_results_20261030.md); compact evidence is under result/preparation/chamfer_depth_tuning_20261030/recovery_r2/final/. Earlier pending entries are preserved history, superseded by this acceptance.

## Owned runtime closed after verified completion — 2026-10-30T18:06:04.631230+00:00

[Run/User report/Decision] The user explicitly authorized closing only our r2 after necessary work and evidence verification, without another prompt. Final derived analysis/knowledge ZIP (4,244,184 bytes; SHA256 da3653f7b0d386d1e8b84002013d6c14eb8ea87e4ef7cbb7d72c953f9bee7731) was uploaded to Drive phase-evidence/final_local_analysis_20261030T1806Z.zip and downloaded back with matching bytes/SHA at18:05:23UTC. Full raw evidence had already passed Drive/local validation.

[Run] Monitor31219 stopped at18:05:55UTC without teardown. Official command `colab stop -s tta-chamfer-depth-tuning-a100-20261030-r2` returned0 and Session terminated. Fresh server inventory at18:06:04UTC showed owned endpoint79r779o7n5fk absent and protected guidance-variants peer3nh8smksm50de still present unchanged. No peer runtime/process/monitor operation was performed. Closure/precondition/CLI output and before/after inventories are under the compact final evidence directory. No GPU work remains. Earlier live/pending statements are dated history.

## 2026-10-30 — Chamfer-only isolated variants prepared, no research GPU evidence

[User report/Code/Run/Open] Scope: sparse guidance backward, fixed-X semantic
KL versus marginal entropy separately, density-confidence weighted SCD.
Existing probability mean retained; zero spectral/graph execution is enforced.
CPU mathematical/observer/archive acceptance tests are present; native
CUDA/backward and actual accuracy/time effects remain pending. New
benchmark-internal70/140object partitions are fixed without label selection.
A100 tta-chamfer-guidance-variants-a100-20261030-r1 setup is active; peer
runtime protected. User-approved local monitor handoff for Drive consent
finished, monitor36160 restarted; no research GPU run or >60min approval yet.
Next: calibrated gradient-scale freeze, exact source/command/asset receipts,
setup completion, explicit approval for the concrete whole >60min GPU phase.
Falsifier: matched heldout probability-mean accuracy or actual fresh runtime
fails to benefit; retain harms/nulls/failures and do not combine such arms.
See [full design/status](chamfer_guidance_variants_20261030.md).




## Diffusion-guidance literature review and bounded experiment proposals — 2026-10-30

[User report/Paper/Code/Inference/Open] Executed the handoff's literature/code
review scope on isolated research branch derived from
`gsd-guidance-components@17dd87c355fd779460297fb23f3dabbb40902d2c`. Original-root
user edits and AgentB branch stayed unchanged. Read current knowledge/math audit,
accepted fixed/sensitivity results and actual11source files; source SHA manifest
preserved. Prior numerical results were read from accepted notes, not recomputed
from raw inference archives in this turn. Executed scientific source remains
8169271/sealed73d9fbe1…b37b8, distinct from this documentation base.

[Paper] Deduplicated2411.14495/WACV DOI. Fresh OpenAlex target/cites returns4;
SemanticScholar429 and Scholar403 remain explicit limits. Six relevant citing
PDF bibliographies independently inspected: SATOR[5]p9, MAMVI[5]p14,
TTAD[33]p15, LoTT-PC[5]p9, GSDTTA[33]p10 and Uni-Adapter author-yearp8.
GDSD publisher-indexed text is additional qualified evidence; its full HTTP
read429 means no new PDF audit. Prior15publication inventory remains a dated
bounded source, not a new exhaustive count. Primary abstracts distinguish
first preprint, updates and venue/accepted status, including SATOR WACV2027
acceptance and TTAD's CAD2027 journal reference. SteeringTTA is ICML PUT
Workshop2025, not an ICML main-track paper.

[Code] SATOR e65983b's default BN_reset clears running statistics; frozen
weights do not imply our frozen inference state. MAMVI0b55397 aggregates
losses into one backward but still pays multi-view forward/activation cost;
paper confidence mode increases LR for low confidence. CloudFixer f043e24
uses detached denoiser targets for geometric parameters; detaching our whole
clean latent would remove guidance. Author-code pin/excerpt receipt stored.

[Inference/Decision] Shortlist A same-schedule sparse real guidance backward
and B sparse semantic input guidance (frozen Point-MAE, two views/two times).
Controls distinguish style schedule, semantic update, readout, host, extra
compute and conditional spectral effects. Reliability-weighted SCD and causal
early exit are secondary. Existing mean/entropy/H+JS ideas retain attribution.
Proposed new70development/140confirmation IDs per dataset and seeds0/1/2,
all15 primary/macro14 secondary, object-cluster CIs and fresh-input B1/B70
timing are prospective, with no manifest/run created. Falsifiers: unacceptable
matched accuracy loss or no real net speedup for A; no semantic terminal gain,
confident-wrong collapse or excessive complete-flow cost for B. Numerical
failure/incomplete endpoints must remain visible as in the accepted campaign.

No production code, model forward/backward, Colab query/allocation or GPU run;
only documentation and literature evidence. No improvement, exact reproduction
or methodological novelty claim. See [full review](diffusion_guidance_literature_review_20261030.md)
and `knowledge/evidence/diffusion_guidance_literature_20261030/`; raw literature
is under `result/preparation/diffusion_guidance_literature_20261030/` in this
research worktree, distinct from historical inference result paths. No Drive
upload. A newly accessible primary work, a matched result, or a different
measured cost profile can revise this priority order.


## 2026-10-30 — Author-code gate and integrated CPU verification

[User report/Code/Test/Inference/Open] User requested a pre-GPU author-code
audit. CloudFixer/MAMVI/GDA source pins are checked; no official Adaptive
Guidance sampler implementation found, with search scope preserved. Intentional
input-guidance deviations are explicit; no static core-loss defect found.
Acceptance bugs in runtime calibration formula checking and repeated timing
analysis were fixed with regressions.436CPUtests/331subtests pass on local
Torch2.15; remote Torch2.1.2/native gradients remain untested. Cell4 setup
transport timeout was diagnosed, source preserved and exact replay is ongoing.
Research GPU phase remains unstarted and >60min duration approval is pending.
[Audit](chamfer_author_code_consistency_audit_20261030.md) ·
[Scope, source verification and setup](chamfer_guidance_variants_20261030.md).


## 2026-10-30 — Revision2 source and exact86job scope frozen, no GPU research

[Code/Test/Run/Open] Actual-run-name boundary regression corrected decimal/
scientific semantic tags without changing coefficients/math.437CPUtests/339
subtests pass;86worker/338head argument previews pass. Sourcea1d298a, manifest
a9f01778…, sourceZIPd638c2e4…, exactplan e4bf0104… and commands9825e3d5…
are frozen in the compact prepared-scope receipt. Reviewable5happroval question
is pending, no approvalfile or researchGPUjob exists. EMD/Chamfer/PointNet++
setup passes, PVCNN active in ownedA100/monitor36160; setup/native/assets and
strict8head proof remain distinct mandatory gates.
[Current scope and hashes](chamfer_guidance_variants_20261030.md).


## 2026-10-30 — Fresh ten-cell setup and complete preparation accepted

[Run/Test/Open] Same ownedA100 ten-cell split verified (sole authorized
cell2fastrlock deferral),656taskassets,8strictCPUhead loads/CUDAuninitialized,
and restored pinned-native synthetic GPUforward/backward checks pass. Local/
Drive raw archives and setup roundtrip matchSHA/CRC/memberhashes. Sourcea1d298a,
plan e4bf0104… and86jobs remain fixed; no researchworker,coefficients,accuracy
or time result exists. Explicitwhole5happroval pending; monitor36160/VMlive.
Freshsplitnot-replayed status is superseded in colab_cli_setup_20261017.md.
[Accepted readiness](evidence/chamfer_author_code_audit_20261030/launch_readiness_20261030.json) ·
[Scientific scope and limits](chamfer_guidance_variants_20261030.md).


## 2026-10-30 13:23:44 UTC — Exact five-hour campaign approved

[User report/Decision/Run/Open] “5 saat üst sınırla onaylıyorum” approves
sourcea1d298a/plane4bf0104…/86jobs/18000scontinuous research cap. Approval
SHAa041f13d…207f is retained and uploaded to ownedVM/Drive. All preparation
gates pass; initial8technical jobs launch via36160 next. No result claimed.
[Approval](evidence/chamfer_author_code_audit_20261030/gpu_approval_20261030.json).


## Initial native smoke stopped at exact sham parity — 2026-10-30 13:39 UTC

[Run/Open] All8 initial technical workers completed their declared2IDs×Gaussian/
Background×4heads;32raw head archives are independently readable and match
actual Drive SHA. The stage failed its final semantic-weight0/C exact geometry/
logit comparison at13:31UTC. Calibration, positive-weight semantic/weighted,
development, confirmation and timing stages have not started. No accuracy or
speed benefit is established by these technical outputs.

[Run] Failed phase archive97160bytes SHA
2354d2cda1113a086bc2216da9d7e69ee5d85d80429a3130a5819f89002c4e68;
local `result/preparation/chamfer_guidance_variants_20261030/gpu_smoke_initial_failed_evidence.zip`,
Drive `thesis/result/chamfer_guidance_variants_20261030/phase-evidence/gpu_smoke_initial/evidence.zip`.
Read-only CPUfield audit archive6426bytes SHA
e6b845bb89b3e6ff77123cf352626e8229443c90e2796ef555a4667e90b344ea,
local `initial_failure_audit.zip` in the same preparation directory; actual
Drive roundtrip size/SHA/CRC passed. Original failed files are preserved.

[Run/Code/Inference] Initial input/encoded states/noise/style/initialRNG and final
RNG match; frozen weights/native/config identities match. The first clean
probe already differs before semantic activation; all terminal local/style
hashes differ. Logit maximum absolute differences reach11.57 and some candidate
argmaxes change. Native voxelization/devoxelization uses floating atomicAdd,
but this is only a candidate cause, not yet demonstrated. A baseline-vs-baseline
native replay with numeric intermediate arrays is needed before any acceptance
rule or implementation change. Do not weaken exact parity speculatively.

[Decision/Open] Original research clock started13:25:16.894181UTC; unchanged
18000s continuous cap ends18:25:16.894181UTC, including debugging/waits. Monitor
36160 and owned A100 remain live; no teardown authorization. Short bounded
recovery diagnostics are within the authorized work; no failed directory may
be overwritten or silently resumed. Reassess remaining whole-phase projection
before launch. Source remains a1d298a; no algorithm fix has been made.


## Native self-repeat and metadata repair — 2026-10-30 13:55 UTC

[Run] Frozena1 source C1/C2/KL0 diagnostic completed140.5913s, all cached
replays on identical2ModelNet IDs/Gaussian+Background. Raw47memberZIP
47507841bytes SHA17314883a99194c5fb6ce17be9893e58e3323bf70852c89144a1d3927b25473d
matches actual Drive/local size/SHA/CRC. Numeric audit retains actual perstep
prior inputs/outputs, scheduler outputs, leaf gradients and decoded points;
[compact evidence](evidence/chamfer_author_code_audit_20261030/native_repeat_diagnostic_20261030.json).

[Run/Inference] C1/C2 initial tensors and first prior input/style are byte-exact,
but first prior output maxabs differences are7.7614e-4 Gaussian and5.2428e-4
Background. Differences precede every semantic callback and amplify through
C-only gradients; terminal decoded relativeL2 differs.004808/.040121 and some
predictions change. Thus exact whole-trajectory parity fails even for C/C in
the observed execution policy. This does not establish zero semantic effect:
no arbitrary epsilon or trajectory-equivalence acceptance is inferred. Next
is exact native autograd(0*S) local/style-zero verification on live probes.

[Code/Test/Run] Found independent artifact-schema bug: when REPO lies within
assets/source_snapshot, an elif prevented canonical repo/* entries and perfile
source copies. Commit0fd258110abf48dc92d739b288010ebfbee475b2 changes that elif
to independent if after retained asset declaration/hash verification.438CPUtests/
339subtests pass24.86s,6pre-existingwarnings. New regression rejects undeclared
and tampered nested sources. No sampler/semantic/math code changed.

[Run] New immutable prepared_v2 deployment verifies656files; exactly the helper
and source ZIP asset hashes differ. All296runtime sources match except the
one-word helper patch. Newmanifestef0412d3…19b777, sourceZIPfd8c163f…b1a69;
CPUcanonical-source probe passes, CUDA stays uninitialized. Existing verified
8strict head loads are explicitly reused, not claimed as rerun. DeploymentZIP
5500079bytes SHA1dda3c561376238cbcec4d39a9c0bef32eac848e1cd3ef50409f0e87c131b17e
matches Drive/local size/SHA/CRC. Original deployment/failedstage/approval remain
immutable. Same originalcontinuous5h clock/deadline; recovery may consume the
registered1800s packing/retry reserve, never extend18000s. Accuracy stages remain
gated on pointwise zero-effect proof and reviewed metadata-only recovery.


## Exact zero effect accepted; calibration running — 2026-10-30 14:04 UTC

[Run] Native KL0/H0×Gaussian/Background live autograd(0*S) checks complete:
8probe rows (normal5/8,Background15/23), B2; every local/style gradient is
finite and has exactly zero count/max/norm. RNG and existing leaf .grad fields
are unchanged. Default runner frozen-model and declared-ID checks pass.
Raw91382byteZIP SHA0bb7b512421b9a20e123491cd614ea860df010050ee2c2535756ccafdfa07be1
matches actual Drive/local SHA/CRC; receipt1db3130a…388bf8 retained. A CLI
prelude Connection-was-lost attempt never submitted user code (history0matches,
same owned endpoint verified); only its local CLI child was stopped and same
reviewed phase retried. The persistent monitor and VM stayed live.

[Decision/Inference] Initial exact whole-trajectory equality remains a failed
historical outcome. C/C native drift establishes why that gate cannot pass
under the observed policy; exact-zero contribution proves the semantic
zero-weight scalar contributes no local/style update at the tested probes.
This is not a trajectory-equivalence claim or arbitrary tolerance. Exact
initial tensor/RNG/source/asset/frozen checks remain required for comparisons;
three-seed uncertainty is conditional on native nondeterminism.

[Run/Decision] Metadata-only recovery binding46318318…0b466 and controller
9cfd4769…b00772 verify all296actual source files, the exact elif→if patch,
unchanged bulk/checkpoints/IDs, original approval/plan/commands,32initialrawZIPs,
CPUrepair and both native diagnostic receipts. Original failed stage/approval
are immutable. Six CPU recovery tests pass including9bad-zero subcases.
The original1800s packing/retry reserve is now consumed by actual recovery;
pinned accounting fd8c08c7…aefa0e9 records0remaining without changing nominal
compute estimates,10%margin or absolute18:25:16.894181UTC deadline.

[Run/Open] Both label-free calibration jobs launched14:04:11UTC through sole
monitor36160 on the same owned A100. Exactdev70/B70/seed0/all15,Point-MAE-only;
coefficients use the predeclared gradient-ratio rule, not accuracy. ModelNet
completed its15declared corruptions; Scan follows. No coefficient/report or
new accuracy/speed benefit is accepted yet. Next: independently validate both
raw calibration bundles and frozen report, then positive-weight technical
smokes before independent development/confirmation/timing. Spectral/graph
calls remain forbidden; no combination or early exit is enabled.


## Calibration independently accepted; active smoke complete — 2026-10-30 14:18 UTC

[Run/Test] Both70-object/all15/B70/seed0 calibration raw ZIPs match actualDrive/
local SHA/CRC and strict selection/frozen/source checks. Independent CPU
summarize_bundles recomputes the exact report after normalizing only local
versus remote provenance paths. All12candidate×dataset×local/style groups
contain2100finite strictly positive norms; graph/spectral calls0 in30batches.
All4physically downloaded smoke cache NPZs pass actual tensor/RNG/byte checks.
Report72065bytes SHA6c03ad4990197cc8f8a17d6ad4f8c5eaad88d359800b557dd55d1597fb8e5a25.

[Run/Decision] Frozen coefficients: KL0.6285361973358488,
H1.4715424107401223, weightedscale0.9171509895707142. Per-candidate4200ratios
have medians .15909982658734056/.06795590753630018/1.0903330109997096;
predeclared .1/median,.1/median,1/median reproduced. No accuracy-based choice.
Calibration controls the pooled median, not every object's update: scaled
maximum ratios can reach approximately7.01/3.72/2.24 respectively. Do not
reinterpret .1 as a per-object cap or retune from future accuracy.

[Run] Calibration took360.9799s (estimate900s); phaseZIP144129bytes SHA
dceec26aa53ca5bda6e725c33fb244f999a738d0fd6fa9488dc3ee983f6b0b10
matchesDrive/localSHA/CRC. Positive-weight KL/H/weighted6technical jobs
completed281.0998s at14:17:41UTC; phaseZIP144117bytes SHA
dc46ce76c330390ebfb169b99ed51447696f7c8ac77e1ed76b832090187cab5c
also matchesDrive/localSHA/CRC. Its24rawhead ZIPs are downloading/awaiting
independent acceptance before development. No small-smoke accuracy claim.
SameA100/monitor36160, original18:25:16.894181UTC deadline, no teardown.


## Technical acceptance passed; development running — 2026-10-30 14:23 UTC

[Run/Test] All24positive-weight rawheads/48batches independently accepted with
actualDrive/localSHA,size,CRC,2IDs×Gaussian+Background×4heads×bothdatasets.
Frozen KL/H weights and W eta/gamma match the actual frozen calibration report;
all graph/spectral calls0. Four-candidate probability mean/source preprocessing,
semantic10/30callbacks+2losses+1Xforward and W1density+10/30backwards pass.
Actualinitial tensors/RNG/IDs/labels exactly match oldC in every batch; only
asset-source ZIP/helper identities differ by the exact reviewed metadata
repair. Initial8sparse heads also verify4/11backwards and10/30prior forwards.
Geometry finiteness was checked by the producing runtime; raw evidence retains
shape/hash and finite logits, not geometry coordinates. No tiny-smoke accuracy
conclusion. See active_smoke_acceptance_20261030.json.

[Code/Open] Independent raw loading exposed an offline analyzer integration
bug: Point-MAE-only calibration reports4native modules, while all4head runs
add PointNeXt pointnet2_batch_cuda. Shared native bytes and LION/source match;
the extra module exactly matches oldC. Runtime already validates the complete
calibration-native subset correctly. Offline analyzer whole-map equality must
be repaired/tested to allow additional run-only modules while still rejecting
missing/tampered calibration modules. Full C/treatment native-map equality
for paired accuracy remains strict. No GPU source/coefficient rerun is needed.

[Run/Open] Development launched14:22:52UTC through36160: exact10jobs,
5independent arms×2datasets×4heads,dev70/B70/seed0/all15. Actual same-source
C caches initialize each stage; no coefficient or hyperparameter selection
from scores. Then frozen heldout140×3seeds and3fresh timing repeats, unchanged
original18:25:16.894181UTC deadline. Runtime/monitor remain live; no teardown.


## Offline analysis repairs and first partial development result — 2026-10-30 14:36 UTC

[Code/Test/Run] Offline analyzer commit83dbe21 fixes the observed4-native
Point-MAE calibration→5-native four-head inventory mismatch: every calibration
module must match run bytes/SHA, while extra run-only modules are allowed.
Full baseline/treatment native equality remains strict.55targeted tests pass;
all24actual positive smoke ZIPs now load. No GPU source/report/coefficient
changed; the executing source remains sealed0fd2581.

[Run/Code] Existing sameModelNetdev70/B70/seed0/all15 calibration and baseline
fresh encodes show15/15exact input/noise/timesteps/alpha/RNG but15/15different
z0/h0/style/noisy-local hashes. All4baseline heads agree internally. This is
observed encode drift in existing runs with different calibration/readout
workloads, not a claim about future timing data or performance. Configured
encoders use floating CUDA atomic reductions; no bitwise guarantee is valid.

[Code/Test] Offline commit75cec0a gives only fresh timing an explicit pairing
mode: exact raw input/noise/scheduler/RNG plus unchanged provenance/IDs/config;
encoded differences are reported with actual reference/compared hashes.
Cached-accuracy and shared-geometry head checks retain full initial equality.
69targeted tests pass including control-tamper rejection. All30fresh timing
jobs and GPUsource0fd2581 remain unchanged. Timing supplies costs only, never
accuracy inference. Actual timing artifacts remain pending.

[Run/Inference/Open] First partial ModelNet C/sparse development comparison:
70objects/seed0/all15/fourheads probability mean62.738095% C versus61.238095%
sparse, delta−1.500000pp, conditional object-bootstrap95%interval
[−2.261905,−.761310]pp (2000replicates,seed0). Strict complete initial-state/RNG
pairing passes on all8raw heads. This is one dataset/one seed development
only, not a full-study/heldout conclusion. Do not change interval/coefficient
from this score. Other arms, Scan and140-object×3seed confirmation are pending.
Derived local `result/preparation/chamfer_guidance_variants_20261030/development_modelnet_C_sparse_partial_analysis.json`;
analysis83dbe21, GPUsource0fd2581. No speed percentage from fresh-C/cache-arm
development timings; the3fresh repeats remain the speed endpoint.


## Development complete; heldout confirmation executing — 2026-10-30 15:03 UTC

[Run/Test] Exact10developmentjobs/40rawhead ZIPs/600head-batches and34physical
caches are locally size/SHA/CRCverified. Root fullanalyze_campaign validates
all40paired initial states/RNG/IDs/labels/source/native/frozen conditions;
independent32-head/480-batch+all34cache proof plus root last8/120-batch guards
cover the complete stage. Independent final numeric recheck remains pending.
Phase1849.8476s,160829byteZIP SHA
cca33a5a08c9866b3e12d95e4c8bff6aad7cffc04eec66244038ce1f7aa7b4c8
matchesDrive/local. Full local CPU suite455tests/339subtests passes23.48s,
6pre-existingwarnings after offline fixes; GPUsource remains0fd2581.

[Run/Inference] Development probability mean (fourheadall15means,seed0,70IDs):
ModelNetC62.738095%, ScanC40.595238%. Deltas pp (MN/Scan): sparse−1.500000/
−1.119048; KL+.261905/−.452381; H+.047619/−.309524; weighted−.309524/−.928571.
CIs and exactfractions are retained in development_results_20261030.json.
No robust accuracy benefit is established. This is fixed development evidence,
not heldout confirmation; no interval/weight/arm is retuned or dropped.
Cached treatment timings cannot supply deployment speed against fresh C.

[Run/Open] Submitted confirmation15:00:36UTC encountered only CLI prelude
Connection-was-lost; history0matching user-code executions and sameownedVM
proved no GPUworker launched. Only ownedlocalCLIchild79187 was terminated;
monitor36160/VM stayedlive. Same reviewedwrapper retried15:02:00UTC; actual
fourhead ModelNetC/seed0 runbundles began15:02:04UTC. Exact30jobs: bothdatasets,
all5arms, reserved140IDs/B70/all15/seeds0,1,2. No score-based choices, spectral,
combination or earlyexit. User says“Tamamdır devam et” after status; this keeps
the original approval/cap, not a new five-hour clock. Absolute deadline remains
18:25:16.894181UTC. Reassess measured140-object timings and remaining fullphase
cost before further stages. SameA100 and solemonitor36160 remain live.


## Final development recheck and first heldout structure accepted — 2026-10-30 15:24 UTC

[Run/Test] Independent final40-head/600-batch development report exactly
matches Root's2000bootstrap/seed0 report, including corrected/harmedIDs and
CIs, excluding only Root-added analysis_provenance. All34cache proofs remain
accepted. Earlier“independent final recheck pending” is superseded here.
See development_acceptance_20261030.json.

[Run/Test] First3heldout workers (ModelNetC/sparse/KL,seed0),12rawheads and
360batches independently pass structural acceptance with no accuracy/argmax
calculation. Actual140IDs match the frozen heldout manifest and are disjoint
from dev70. Both70-object batches/all15 match30physical confirmation caches:
input/z0/h0/noise and producer postprepare→samplerinitial→postreconstruction
RNG are exact. Native/source/frozen/labels, sparse4/11backwards10/30forwards,
KL2loss/1Xforward/3decodes/12probeheadforwards and graph/spectral0 pass.
Raw audit c81ca85d…cc6228,22375bytes; producing NumPy1 protocol4 hash spelling
conversion is explicit. First C/sparse/KL worker times305.5412/259.1948/318.3081s
are whole-worker durations, not deployment inference speed measurements.

[Run/Open] At15:23UTC4/30confirmationjobs complete; ModelNetseed0weighted
runs. Job order is all5arms×bothdatasets for seed0, then seed1, then seed2;
a conversational“seed1”progress label was corrected against the frozen argv.
The source/coefficients/IDs/order remain unchanged; no clock reset or scope
extension. SameVM/36160 remains live. Full3seed accuracy and30fresh timing jobs
are pending; no gain/adoption conclusion yet.


## Additional source-model control authorized after the current campaign — 2026-10-30

[User report/Decision] The user requests a follow-up because Point-MAE source-only
accuracy on ScanObjectNN-C is low: test only the accuracy-positive method
(current candidate entropy guidance) on Scan with a different source-model and
record results. Explicit instruction: no additional GPU approval question is
needed; perform this after the existing phases finish and their data are
collected. Verbatim authorization is retained in
post_campaign_source_model_authorization_20261030.json.

[Decision/Open] The added experiment changes the frozen classifier producing
semantic guidance, not merely the classifier reading the existing Point-MAE-
guided points. Select an alternate model using validated source-only evidence;
retain matched C versus C+semantic accuracy and runtime controls, frozen model
parameters, existing probability mean, no spectral/combined methods. Prepare
and verify any required gradient-head/calibration/source changes before
launch. Do not infer a new five-hour clock for the existing campaign: its
original18:25:16.894181UTC deadline remains. The explicitly authorized follow-up
is a separate bounded phase after current data collection, with its actual
source/scope/duration recorded. It has not been implemented or launched yet.

## 2026-10-30 — completion-conditioned owned runtime closure authorized

[User report/Decision] The user leaves and directs autonomous continuation,
a progress backup to Drive, and closing our own Colab runtime without another
question ONLY AFTER all required original and alternate-model studies and
verified evidence collection finish. This supersedes the previous keep-live
closure state; no early teardown is authorized. Exact owned session/endpoint,
protected peer and verbatim authorization are in
`knowledge/evidence/chamfer_author_code_audit_20261030/completion_teardown_authorization_20261030.json`.
No peer or unknown runtime/monitor may be stopped.

## 2026-10-30 17:38UTC — heldout confirmation accepted; fresh timing active

[Run/Code/Inference]30/30workers complete in9086.4653s. Phase archive232946bytes,
SHA28e1e16a05b0b0fc9babc26b284010b80b790c59bc58edbdbdb0aa877a0ec9f5;
Drive/local120raw and214physical cache bytes/CRC verified. Independent proof
SHA9484d1f1011af898889bb2ae2f142677a00a83449d6c30087e95e3643743c15b
accepts3600batches and exactly reproduces Root analysis. Four-head all15 H
MN+.3254pp CI[+.0794,+.5714], Scan+.0833pp CI[-.1071,+.2778]; S/W negative
on both/allfourheads. Per-head and limits are in the consolidated results note.
No HPO or method combinations. Three fresh timing repeats launched17:35:16UTC
through solemonitor36160, source0fd unchanged; no remote transfers during
measurement. Later CurveNet/H remains pending until original data collection.

## 2026-10-30 18:16UTC — original timing and complete collection accepted

[Run/Code]30timingworkers/120heads/240batches complete in1918.9431s; phase
ZIP207451bytes SHA81302e31025b7b639f02876863d8c6e7f467e65fd06827aced632a5aafbf4838
passes Drive/local checks.240confirmation+timing raw ZIPs and214physical
caches rehashed into454-record original_combined_physical_manifest. Independent
timing proof finalSHAd5a623ba9bc176309a7378ba0228f14935b25b100d5f9e83172077269432c303
matches Root costs/drift modulo record order. Median paired pipelinecostchange:
S−21.153/−21.069%, H+7.426/+8.155%, KL+7.491/+8.165%, W+.670/+.447% (MN/Scan).
Startup/data loading/archival excluded; G+B B70/all4heads, no full15 or
singlehead deployment claim. Originalcontinuouswall4h42m under5h; ledger
active14093.35s differs. New CurveNet/H-only deployment prepared, no new
research GPU yet. Details in consolidated results note.

## 2026-10-30 18:33UTC — alternate teacher native gate passed; C/H running

[Run/Code] New95a4997/CurveNetH-only164s calibration,2100rows/30native
zero/nonzero XYZ/local/style proofs independently accepted. Fixedlambda
3.153885581354952; frozenreportSHA8e8dd33e15edc17487bbcc1636064bf3de1b4a1fdad5714d6dd777f62e2e5d07.
CPU deploy archivefdd668b3...c789 verified; actual newplan297badb3...f9d46
after original454physicaldata collection. Six new matched C/H workers now
run on reused140Scan IDs/seed0,1,2, fourreadouts; no newaccuracyclaim yet.
One0-usercode CLIprelude retry preserved sameVM/source/cap. Newdeadline
19:33:23.664750UTC; old5hclock not reset. Details/evidence in CurveNet note.

## 2026-10-30 19:08UTC — alternate CurveNet heldout accepted

[Run/Inference]6newC/Hworkers complete in1897.8977s; phase188788bytes
SHAb7268477715a285237812358097df3d56002657eb9ea26822b9762cd5c89074f
passes Drive/local.24raw/720batches/90physicalcaches independently accepted,
proofSHA2a31bba3fbce637ba2b98ca91c6b3799b6a967522248da8de696d3e23b0e2ed7.
PrimaryCurveNet55.6667→55.9048%,+.2381pp CI[−.1587,+.6349]; all3seeds
positive butCIcontains0. Secondaryfour-head+.1944pp; PointNext+.4127pp
doesnotreplaceprimary. Sameheld140posthoc, noHPO/noGSL/noBNupdates.
NewthreefreshC/Htimingrepeats run19:07:55UTC; no remote transferduring
measurement. Newdeadline19:33:23.664750UTCunchanged. Finalcost and
Drive/localsummary thenonlyownedruntimeclosurearepending.

## 2026-10-30 — tüm deneyler ve fresh süre ölçümleri tamamlandı

[Run] CurveNet takip aşamasının 13 worker/49 head ZIP ve90 fiziksel cache'i
kabul edildi. Üç döndürülmüş fresh tekrar: dev70/B70/seed0,
Gaussian+Background, ortak rekonstrüksiyon bir kez ve dört terminal classifier.
C medyanı20.955446s, H medyanı22.759866s; birincil eşlenmiş H/C oranları
1.08557173,1.08981485,1.08468403; medyan ek maliyet **%8.5572**.
Gaussian ek maliyet medyanı%13.0753, Background%6.0390.
Model/native kurulum, toplu veri yükleme, paketleme ve Drive aktarımı bu
batch ölçümüne dahil değildir; tek classifier veya all15 deploy süresi değildir.

[Run/Code]24 timing head/48 batch bağımsız kabul edildi. Input/noise/scheduler/
RNG, kaynak95a4997,658asset, donmuş checkpoint/state ve katsayı tam eşleşir.
40 head-batch encoded-state farkı açıkça kayıtlıdır; fresh encode bitwise
paritesi iddia edilmez ve bu koşulardan accuracy çıkarılmaz. Root ve bağımsız
tam JSON, yalnız encoded-difference satırlarının sırası normalize edilince
birebir aynıdır. Guidance spectral/graph hesap sayıları sıfırdır; classifier
mimarisinin kendi KNN/Curve işlemleri aynen korunur.
[Süre kabulü](evidence/chamfer_author_code_audit_20261030/scan_curvenet_timing_acceptance_20261030.json).
Timing phase ZIP183436bytes SHA1e106a454c0df905ba444355f431ecd8ac9b0164bb2b14f9c6a368e0fb2e2cd9.

[Run] Yeni sürekli GPU saati18:23:23.664750→19:14:23.569UTC,
yaklaşık3059.90s/51dakika;4200s sınırının altında. Ledger active_seconds
2448.191s bekleme/aktarım aralarını içermez; bütçede sürekli süre kullanılır.
Orijinal4saat42dakika/5saat bütçesi değiştirilmedi.

[Inference/Decision] CurveNet kendi accuracy'sindeki +.2381pp farkın95%CI'si
[−.1587,+.6349] olduğundan, %8.56 batch maliyetine karşı güçlü bir fayda
kanıtlanmadı. PointNeXt/ortalama ikincil olumlu işaretleri birincil belirsizliği
kaldırmaz. Şimdilik hiçbir varyant varsayılan yapılmadı veya birleştirilmedi.
Tüm sonuçlar Chamfer-only ve mevcut dört-zamanlı probability mean üzerindedir.
Kullanıcının talimatıyla kalan iş yalnız nihai Drive özeti, dosya doğrulaması
ve sadece sahip olduğumuz runtime'ın kapatılmasıdır; yeni GPU işi yoktur.

## 2026-10-30 — nihai Drive kabulü ve yalnız sahipli runtime kapanışı

[Run/Artifact]407ham head ZIP+304NPZ'nin711yerel dosyası SHA/CRC/güvenli yol
kontrolünden geçti; eksik/çakışma yok.304physicalcache ayrıca Drive'da
`scan_curvenet_h_postcampaign_20261030/phase-evidence/paired_physical_caches_final_remote_20261030T1926Z.zip`:
1290931819bytes SHAea98e68d50330bd4b988594089564c35010a4e86e674c4920c65e510e85bbebd.
Geri indirilen ZIP'nin tam SHA/CRC'si ve304member SHA'sı ayrı doğrulandı.
Nihai260member bilimsel özet aynı Drive klasöründe
`final_research_summary_20261030T1930Z_verified.zip`:78981869bytes,
SHA19e7c6735f0b60438c3347d68d87183b1ee6d886aaca084cb1605746742077f5.
Geri indirme ve259member SHA/güvenli yol/CRC kabul edildi. Dört kurulum
history üyesi paylaşılan özet kopyasından çıkarıldı; orijinal kaynak ZIP'leri
ve ham araştırma kanıtları değiştirilmedi. Özet, kapanış öncesi bilimsel
snapshot'tır; gerçek kapanış makbuzu aşağıdaki yerel/Git kaydıdır.
Son roundtrip kabul makbuzları da Drive'a ayrıca başarıyla yüklendi.

[Run] CLI'nin büyük doğrudan upload'ları400/brokenpipe verdi; başarı olarak
raporlanmadı.304cache VM üzerinde CPU ile paketlenip SHA/CRC doğrulandı;
özet5×16MiBparça ile yüklenip aynı byte'lara birleştirildi. Bir CPU archive
CLI prelude bağlantı kaybı kullanıcı kodu çalışmadan önce kanıtlandı;
yalnız sahipli lokal CLI5577 sonlandırılıp aynı script yeniden çalıştı.
Bu arşiv işleri yeni GPU deneyi veya araştırma bütçesi uzatımı değildir.
Private URL/token içeren ham CLI history paylaşılmadı.

[User report/Run/Decision] Kullanıcının tamamlanınca yalnız kendi session'ımızı
onaysız kapatma talimatı uygulandı. `tta-chamfer-guidance-variants-a100-20261030-r1`,
endpoint`gpu-a100-hm-ass1c0-3nh8smksm50de`; izleyici36160/PID59645
19:34:38.530UTC'de stop protokolüyle exit0 kapandı. Ardından yalnız tam bu
adla `colab stop -s tta-chamfer-guidance-variants-a100-20261030-r1` exit0;
19:34:46UTC itibarıyla sunucu envanteri aktif assignment göstermiyor.
Peer zaten önceki envanterde yoktu; diğer agent'ın runtime/izleyicisine veya
bilinmeyen süreçlere stop/exec/reconnect işlemi yapılmadı. Yeni GPU işi yoktur.
[Cache yedeği](evidence/chamfer_author_code_audit_20261030/final_cache_backup_acceptance_20261030.json) ·
[Özet yedeği](evidence/chamfer_author_code_audit_20261030/final_summary_backup_acceptance_20261030.json) ·
[Kapanış kanıtı](evidence/chamfer_author_code_audit_20261030/owned_runtime_closure_20261030.json).

## 2026-10-31 — paper/implementation/result archive and next-agent handoff

[User report/Code/Run/Open] User requests all reviewed methods with references,
results and actual implementation scripts on origin/thesis-integration, followed
by a short current-branch prompt for code-error audit and another literature
pass. Base shared target8dca857; original source branchfe8a777 is preserved.
The new [methods/results index](chamfer_guidance_methods_results_20261031.md)
maps AG, CloudFixer, MAMVI and GDA to independent sparse/KL/H/weighted and
CurveNet-H outcomes; reviewed-but-untested papers remain distinct. Fixed the
stale running headline, preserving dated historical gates.43Python+3JSON
historical payload/controller/launcher/acceptance/plan copies match original
bytes and a SHA manifest; source ZIP member copies are checked against sealed
asset manifests. Full payload/raw407ZIP/cache304NPZ/native/weights remain in
previously accepted Drive/local archives. No new mathematical claim, source
bug finding, algorithm change, GPU/Colab operation or agent execution occurred.
The [prompt](chamfer_guidance_audit_literature_handoff_20261031.md) requires
file:line/effected-source evidence, separates intentional adaptation from bug
and true negative outcome, and asks for at most3new literature-backed candidates.
Decision: publish this documentation/audit-source supplement by normal FF only;
verification is static syntax/SHA/JSON/link/privacy/diff checking, not fresh
inference. Research correctness and novel candidates remain the next task.

### 2026-10-31 — starter prompt binds the actual worktree and local branch

[User report/Code] User requests the exact worktree location in the handoff.
The [starter prompt](chamfer_guidance_audit_literature_handoff_20261031.md)
now names `/Users/batuhan/.codex/worktrees/7bf0/3DD-TTA` and local branch
`integration/chamfer-guidance-variants-20261030`, separately from publication
target `origin/thesis-integration`. Both were verified with Git before editing;
the next agent must verify them before work. No branch switch or research run.

## 2026-10-31 — Frozen N8 transfer prepared; new GPU results pending

[User report/Code/Run/Open] User requests promoting necessary accepted depth code/knowledge and testing only N8/eta=.003/gamma=.03/p=.95 on other source models and ScanObjectNN-C. daaa709 is already retained by latest origin/thesis-integration8dca857, so previous integration is a confirmed no-op. New isolated branch experiment/chamfer-depth-transfer-20261031 prepares original-Chamfer8/35, fixed probability mean clean2/4/6+terminal and9/18/27+35, both datasets/four independent heads, no parameter search or global baseline-default change.

[Code/Run] Entry point, immutable eight-job controller, CPU raw validator and source/native/eight-head preflight operators are prepared. General CPU suite491passed/61explicit skips/399subtests; pinned NumPy1 physical/campaign suite134passed; independent post-fix review60tests passes and clears two acceptance-gate regressions. Original sampler/archive math is unchanged. No real native/model transfer result yet. Full-data historical comparisons mostly cover only seed0 and different protocols; candidate-only transfer cannot establish global optimality.

[Run/Open] Owned A100 HighRAM tta-depth-transfer-a100-20261031-r1 / endpoint3ttqahttkpsyl completed canonicalcell1 restart/reconnect andcell2 Python3.8.20 check (only known deferredfastrlock failure). Real Drive account consent is pending in the user browser/CLI78954. Auth-aware monitor48454 andhostawake13547 remain live, no parallel kernel probes during authorization. Proposed full2468/581objects/all15/three-seed phase is estimated5–6h with8h conservative cap; scope/duration decision and actual setup/CPUproof remain pending. Previous10800s GPU approval is not reused. [Current study](chamfer_depth_transfer_study_20261031.md).


## 2026-10-31T10:04UTC — Drive verified; bounded cohort transfer selected

[User report/Run/Decision/Open] Actual Drive consent completed; independent mount/required-asset marker and CLIexit0 accepted10:02:57UTC on owned depth-transferr1. User challenged the5–6h provisional full-data scope; first phase narrowed to existing140IDs/dataset,all15/four heads/three seeds, exact frozen8/.003/.03/.95, estimated30–50min/3300s cap. No automatic full benchmark or new parameter sweep. Latest approval is recorded as Google account permission, not8h GPU or teardown approval. Actual setup3–10, CPU/source/native proof and real plan remain pending. No new accuracy result; sourceZIPb229 unchanged, cohorts physically pinned. [Current scope and gates](chamfer_depth_transfer_study_20261031.md).


## 2026-10-31T10:39UTC — New transfer runtime setup accepted

[Run/Code/Open] Allten canonicalcells passonowneddepth-transferr1; onlyknowncell2fastrlockbuildfailuredeferred,fastrlock0.8laterinstalled. RealA100-SXM4-80GB/Python3.8.20/Torch2.1.2+cu121/NumPy1.21.2/nativeCUDAFPS-KNN-Chamfer-EMD/dataandcheckpointchecks pass; actualdownloadedsetupreceiptSHA c844f08672a84af4330e1d76cb2984ffc7397a6361a2f792c3fe62d7f452f059. Originalsetupdev@a458cd46 withrecordednativepatchesisdistinctfromfrozenresearch4a5c137/b229. Actualasset/native/eight-headCPUdeploymentnowrunning, no accuracyinferenceyet. Currentreduced140×3seed/four-head/3300sphaseandhistoricalcomparisonlimitsremainfixed. [Executionrecord](chamfer_depth_transfer_study_20261031.md).


## 2026-10-31T10:44UTC — Frozen140-cohort transfer campaign running

[Run/Code/Decision/Open] Realstrict8headCPUproof/source/native/data/setupandactualDrive/localarchive91cba850…49ea6pass. Actualplan9154038b…93554freezes2smokes+6research,140exactIDs/dataset/all15/fourheads/seeds0/1/2,8/35/.003/.03/.95PM/B32. Under60minrequestedtaskauthorization45ba8935…15bbb grants3300sphaseonly,noold3h/new8happrovalclaimorautomaticfullbenchmark. Solemonitor48454/CLI44281startsownedr1campaign10:44UTC; noacceptedaccuracyendpointyet. [Exactrecordandlimits](chamfer_depth_transfer_study_20261031.md).


## 2026-10-31 — Frozen N8 transfer accepted on both datasets/all four heads

[Run/Code/Inference/Decision] All8jobs (2technical +6research),all15/s5/140IDsperdataset/3fixedseeds/4heads pass without numerical failure or retry. Fixed8/35/.003/.03/.95PM gives ModelNet Point-MAE/DGCNN/CurveNet/PointNeXt66.000000/69.571429/71.761905/70.920635%, Scan41.857143/40.317460/57.888889/50.698413%. All8main-C all15 deltas+1.000000…+3.761905pp have conditional95%object intervals above0. MainH differences allpositive but MNPoint-MAE interval includes0; MNPoint-MAE macro14C also includes0. ScanPointNeXt PM-ownterminal CIcrosses0, one seedregresses; its originalseed0 endpoint51%ties. Corruptionregressions/whole-policy confounds and unavailable Point-MAE originals preserved. No global optimality/default change/full-data claim.

[Run] Independent acceptance32headZIP/454physicalcache/7540snapshotfiles, plus secondreview1800researchshards and76jointCIs. Actual2412.154642s under3300scap. Researchsource4a5c137/b229;actualplan9154038b; fullraw1368701809bytesSHAeb9386ee10694c56674bff745c26ba1bd6cc6887f6577146cc0cc6db705a6a8d;derived22398314bytesSHA32d7ce6964c9db5939d0b000f37daa6bf80712333f8409df13c3da10b3d1596b. BothrealDrive/localroundtripspass. Selectedcombinedcode8666db8basedona82200a passes491CPU+399subtests,134separateNumPy1checks;newlocalanalysis11checks pass. Ownruntime remainslive; no newGPUphase orcleanupgrantinferred. [Acceptedresults](chamfer_depth_transfer_results_20261031.md) and[artifactindex](../result/preparation/chamfer_depth_transfer_20261031/accepted_evidence.json).


## 2026-10-31 — User promotes N8 Chamfer + Probability Mean operational baseline

[User report/Decision/Code] Following accepted transfer integration d96617f,
the user explicitly selects the complete N8/Background35, eta=.003, gamma=.03,
p=.95, B32/original-style/final-alpha1/raw-eval/EMA-off policy as the baseline
for future thesis work. New isolated branch baseline/chamfer-pm-n8-20261031
adds scripts/eval_chamfer_baseline.py, profile chamfer_pm_n8_v1 and artifact
method3dd_chamfer_pm_baseline. Equal T1 PM uses clean2/4/6+terminal8 and
clean9/18/27+terminal35. Standard CSV/NPZ predictions now report PM for this
entrypoint; terminal_prediction and terminal logits remain diagnostics.
Original reproduction/depth/variant defaults and frozen archives remain intact.

[Code/Run] Independent review identified a saved-worker replay guard gap
and two example asset path errors; regression tests first reproduced both
incompatible payload routes, then passed with baseline identity enforcement
and legacy PM-metadata rejection. Final general CPU suite495passed/61skipped/
412subtests,6existing warnings; the separate pinned Py3.12/NumPy1 raw/controller/
operator/oldcampaign suite78passed covers the60conditional skips (one optional
historical fixture remains unavailable). No sampler/model/preprocessing edits.

[Inference/Open] This is operational promotion, not new accuracy evidence:
140previously exposed IDs/dataset, all15/s5/seeds0/1/2/four heads, with all
negative/null/subgroup and original-comparison limits retained. No global
optimality, isolated N8 effect, full benchmark or new calibrated-variant claim.
No new GPU inference was launched. The user additionally authorizes closing
only owned tta-depth-transfer-a100-20261031-r1 after publication; closure
is pending and peer/unknown runtimes stay protected.
[Current contract and commands](current_baseline.md).

## 2026-10-31 12:04 UTC — Baseline published; user-authorized owned runtime closed

[User report/Run/Decision] Normal FF publication to origin/thesis-integration
f89944285cf4a18878185689538fc51822c32252 verified by independent ls-remote.
User then explicitly permits closure after this work, protecting other agents.
Before teardown, both accepted raw/derived ZIPs were rehashed locally and
on Drive; all sizes/SHA values match. Drive baseline_f899442_closure_ready.json
was downloaded (895bytes, SHAed2a276517bdf2f5404cfaf8091353fe1285bd541975783dd5c67c98ca02c9bf).
Sole owned monitor48454 stopped cleanly; exact stop command targeted only
tta-depth-transfer-a100-20261031-r1 / gpu-a100-hm-ass1c0-3ttqahttkpsyl,
exit0/Session terminated. Fresh server inventory is empty. The exact owned
hostawake13547 was interrupted; no peer monitor/session was targeted.
Current task is complete, no GPU work remains pending. Dated live/default
statuses above are superseded; evidence and scientific limits are unchanged.
[Final closure receipt](../result/preparation/chamfer_depth_transfer_20261031/runtime_closure_20261031/runtime_closure.json).

### 2026-10-31 — executed Chamfer audit and new-method report

[User report/Code/Run/Paper/Inference/Open] User requests report first, no
production edits or Colab/GPU, in `integration/chamfer-guidance-variants-20261030`
at `/Users/batuhan/.codex/worktrees/7bf0/3DD-TTA`. Git verifies clean start
`a82200adbe117ce56a134dc3c22601cb73dc2654`; fetched shared target is identical.
Original GPU revisions0fd2581/95a4997 remain distinct from current integration.
[Full report](chamfer_guidance_implementation_literature_audit_20261031.md)
and [new evidence](evidence/chamfer_guidance_audit_20261031/validation.json).
46historical files and9+11members of two actual sealed ZIPs match;144head ZIPs,
4320batches and304physical caches reverify from the preserved experiment
worktree's result manifests. Independent raw probability-mean/object-cluster
recount reproduces main sparse/KL/H/weighted and CurveNet tables. Still140
objects/dataset and three fixed seeds; four-head mean is not an ensemble;
CurveNet primary+.2381pp CI[-.1587,+.6349] remains posthoc/inconclusive.

[Code/CPU/Inference] No result-invalidating sign/reduction/detach/weighted-NN/
trim/timestep/cache-ID/metric defect was established in inspected paths.
101targeted CPU tests and91subtests pass;1historical-path fixture skip is
covered by an explicit separate preview parity check on the real frozen path.
Toy/finite-difference proofs retain native-CUDA limits. New quantified
calibration tail after weighting: KL/C median.1,p90.74136,max7.00926;
H/C median.1,p90.50575,max3.72395 on C calibration states. Fixed-X H can
increase confidence in the wrong class in a CPU counterexample; neither
observation establishes real-run harm causality. Pre-update votes and sparse
reduced total correction are deliberate. Existing negative/null outcomes stand.

[Paper/Decision/Open] Six primary direct-citing PDF references refreshed;
OpenAlex4/SemanticScholar12 HTTP200, no newly verified direct citation beyond
the prior inventory. Per-object semantic update capping (EmbedOpt/Trust-inspired)
and gradient forecasting between sparse exact backwards (RACER-inspired) are
two prospective adaptations, with integration/cost/controls/falsifiers in the
report. They are not predecessor reproductions, prior variants renamed or
measured gains. New inference, native CUDA, fresh timing, Drive transfer,
production changes and commit/push were not performed. Decision: present this
report first; new experiments need separately concrete scope and ID-pool review.

### 2026-10-31 — bounded global shape-latent research, no GPU

[User report/Decision] User wants to revisit shape diffusion after reporting
an older slower/lower-accuracy trial, and suggests guiding the denoiser near
the initial shape latent. They expect older knowledge may identify the run,
but acknowledge missing records. Existing worktree/branch and prior audit
edits are preserved; report-only restriction remains.
[Full Turkish report](shape_latent_tta_research_20261031.md).

[Code/Paper] LION q(h|X,z) and p(h|z) both depend on global z. Official
train_2prior conditions local training on clean global samples. Config z128,
h2048×4, global2style identity; h carries XYZ geometry. Global prior is a
separate residual MLP/SE model. LION App.C.1 denoises global before local;
its noisy/voxel reconstruction also fine-tunes encoders on clean targets
(App.C.2), unlike our frozen source-free host. Original 3DD decoder uses
initial z but earlier style updates influence later local steps; no author
rationale proving harmful global updates was found in inspected sources.

[Code/Open] Reachable knowledge history249 commits begins12Sept2026; seven
dual-code commits are9Aug, latest a458cd46bba1288a3f41302548bc777700cbc7d4.
No deleted Markdown path or dual notebook output was recovered. Legacy sync
passes noisy next z as clean local condition and detaches global Jacobian;
seq is unanchored and retains old h. Launcher ignores lambdaa, passes p=.5,
and omits LION eval; RNG/global horizon/static semantics also confound a
simple switch. None is tied to the user's exact negative run without its
command/artifact receipt. This is not a finding against today's eval runner.

[Run] Three original all15 decoder-control ZIPs rehash/recount to63.748424%
original vs63.716910% updated, −.031514pp;18 improved/25 worse/2 tied rows.
This is not a global-prior test.180 physical confirmation caches (140IDs per
dataset/15corruptions/3seeds) reverify; inter-corruption global drift and seed
scatter are comparable in scale. No clean z or posterior µ/logσ is available,
so a corruption-specific latent-error ranking is unsupported. Eight CPU
algebra/RNG/static checks pass. Global30 on the existing100-grid begins at
t290, forward noise std.762631; global3 at t20 has std.079149. These are
analytic forward-process numbers, not denoiser errors.

[Paper/Inference/Open] SDEdit/DPS/PSLD/DAPS and2026L-DPS/CLAMP provide
faithfulness, clean-estimate guidance, consistency and conditioning ideas.
First diagnose clean-z headroom with oracle-only and conditional-h controls;
then compare C/anchor-only/anchor+single low-noise global proposal. Bound all
subsequent style updates too. Radius0 freezes style and does not recover C.
Only if prior adds value consider short global denoising with anchor loss on
predicted clean z and gradient to noisy z; never noisy-z local conditioning.
No new pretrained inference, CUDA test, timing, production edit, Colab/GPU,
commit/push or Drive operation. Evidence stored under
`evidence/shape_latent_research_20261031/`.

### 2026-10-31 — shape pilot implementation and own A100 setup

[User report/Code/Run/Open] User approves proceeding with one-query global
proposal then3-step guided DDIM, relative to selected local8/Background35.
Existing worktree/branch and prior research edits preserved; fetched remote
d96617f's accepted N8 transfer reconciled without changing this branch.
[Registered five-arm initial study](shape_latent_tta_study_20261031.md).
Adds updated-style control to separate accepted N8 original decoder from the
anchor/global intervention. No parameter grid or confirmation silently added.

[Code/Run] New opt-in shape adapter/module/runner and test-first contracts:
502repository CPU tests/373subtests pass,1historical-path fixture skip and six
pre-existing warnings. Independent review found no demonstrated sampler bug;
its important full-transition/cap test gap is resolved with two exact oracles
and an omission mutation that fails both. Operator3selfchecks pass, including
timeout on non-newline stdout. Bare vendor collection remains unsupported.
Global1/3 calls, clean-z Jacobian, separate RNG, current-style clean/final
decode and per-object bounds are CPU-tested; native quality/time unmeasured.

[Run/Open] New own tta-shape-latent-a100-20261031-r1, endpoint
gpu-a100-hm-ass1c0-1ulu15s7e5w42, actual A100-SXM4-80GB. Canonical Cell1 and
sameVM reconnect passed. Prelude-only connection failures required disconnect
audit and own setup-kernel restart, then Cell2 was submitted after no-project/
no-env/no-child proof. Conda Python3.8 setup currently running; Drive and native
gates remain. Source/IDs/operator v2 sealed; exact SHA in study note.
Five GB32 technical arms then five dev64/all15 arms seed0 planned under shared
55min research cap (15–30min expected from historical194.115s/dev128 N8).
No GPU accuracy/research job, commit/push or teardown occurred yet.

### 2026-10-31 — bounded shape pilot: no general accuracy gain

[Run/Inference] [Accepted results](shape_latent_tta_results_20261031.md):
Point-MAE/ModelNet64exposed objects/all15/seed0, N8/B35 PM. Baseline60.9375%,
updated60.729167%, anchor60.3125%, proposal60.3125%, guided3 60.416667%.
Proposal adds0pp over anchor (15corrected/15harmed); guided3 adds+.104167pp
(12/11), conditional object-bootstrap95%[-.729167,+.937500]. No winner/default
promotion. All intervals include0; one diffusion seed, fixed corruptions,
no independent confirmation. Background proposal beats baseline by one event;
no corruption routing selected. Global guidance Jacobian/calls/noise matching
and finite gradients are verified; no broken-gradient explanation established.

[Run] Background unbounded style relative drift median6.7474%,max18.8361%;
anchor caps at5% without accuracy gain. Gaussian native-style median.1206%
versus global first-clean9.8530% and finalbounded~5%: radius is not uniformly
a small intervention. Cause and h-z compatibility remain unseparated.
150batch/30physical cache source/state/RNG/PM local recount equals remote;
raw ZIP and Drive hashes verified. Preserved initial controller status error
and explicit baseline reuse.22.295min research elapsed under55mincap;
no extra grid/seeds/Scan/fullbenchmark. Own r1live, no teardown authorization.

### 2026-10-31 — clean-z diagnosis prioritized and small pilot authorized

[User report/Decision/Inference/Open] Following the completed null global-prior
pilot, user first requests determining whether clean global information can
help at all, while controlling the changed h−z pair. Four-arm diagnostic
[design/status](shape_latent_oracle_pilot_20261031.md) recorded before execution.
Same exposed64/all15/seed0/Point-MAE, no full sweep. Clean z is encoder output
from paired clean object; C reencodes corrupt X under clean z, D uses clean
X for both. Shared posterior draws/local diffusion noise, dirty Chamfer target
and matched re-run A. Global diffusion stays off; second compatibility guidance
is deferred, no implementation/result/causal mismatch claim yet. Existing own
r1 assigned to this follow-up pending verification; no teardown authorization.

### 2026-10-31 — clean-z oracle accepted: useful global information exists

[Run/Inference] [Accepted four-arm result](shape_latent_oracle_results_20261031.md):
64exposed original ModelNet objects/all15/seed0/Point-MAE/N8-B35 PM. FreshA
584/960=60.833333%; B clean-z/exactA-h623/960=64.895833%; C clean-z/conditional
h from corrupted X605/960=63.020833%; D clean pair746/960=77.708333%.
B−A+4.0625pp conditional object95%[1.979167,6.354167]; mainC−A+2.1875pp
[.625000,3.854167]. C−B−1.875pp[-3.958333,0], no added reencoding gain.
D−A+16.875pp but changes canonical local input/normalization/interpolation
and remains under corrupted A-h anchor, not a formal upper bound.

[Code/Run] Explicit eps_z/eps_h avoid aliased Normal.sample rho return. Existing
TTA uses initial hXYZ rather than rawX as SCD target; new opt-in fixed reference
keeps A-hXYZ common across arms without changing default host. Independent
normalization kept after review; ModelNet output renormalizes, unlike Scan.
120rawbatch/30common/30posterior/120selected-cache physical/source/state/RNG/
posterior-equation/PM acceptance equals remote. Shared research907.6917s;
raw621835687byte SHA52bffe3f220bc76c3e9cdd486f033f954148b240515d3f33ad659795aa9ce033
verified Drive/local/CRC. Actual source338-file dirtya82200ad capsule, manifest
85057eeba260c7f2608f8ee38b3f9df7948af0754c444ba211654cf851a5e3bb.

[Inference/Decision/Open] All960 clean-z samples lie outside the prior5%ball;
these are paired encoder/preprocessing differences, not pure corruption errors
or proof increasing radius helps. Clean global information can improve this
host; current global-denoiser null does not justify abandoning shape-latent
research. Operational prior remains off; compatibility guidance necessity is
unproven, no extra seed/fullbenchmark/new solver auto-launch. Prior own r1
unexpectedly absent; user accepted new oracle r1, canonical10cell setup passed,
all evidence retrieved; new r1 preserved with no teardown authorization.

[Run/Failure/Open] Oracle follow-up final archival observation15:20UTC: second
owned runtime absent in server inventory after completed/raw-accepted pilot;
no agent stop/release. Cause/time unknown. Extra derived ZIP2311574bytes SHA
70eb6a04c9a18011129cf993ffcc68dd8fa399083b130a44c1fb8ebd2f5dc926 validated
locally; additional Drive roundtrip pending. Browser fallback denied user
permission, not retried. Raw phase Drive/local backups and scientific result
acceptance remain complete. No extra GPU allocation solely for transport.

[User report/Decision] User says local results are sufficient and no further
Drive connection is needed. Extra derived-copy recovery is user-deferred;
stop browser/Drive work. Completed raw/local acceptance remains authoritative.

## 2026-10-31 — oracle sonrası clean-data-free z araştırması ve posterior ayrıştırması

[User report/Decision] User asks to start research toward useful global
information without clean input. Existing worktree/branch/dirty changes
preserved; fetch confirms shared target a002315. No new GPU/runtime/Drive action.
[Report](shape_latent_clean_free_research_20261031.md).

[Run] Read-only analysis of accepted oracle30proof/30A caches verifies all
stored tensor hashes and sample equations. Diagonal-Gaussian W2² mean-shift
energy share sum||delta_mu||²/sum(||delta_mu||²+||delta_sigma||²) is97.8677%.
All15 median realized clean-z displacement33.9909%;960/960 outside old5%ball.
Actual common-eps sample displacement also has a cross term; this share is
not explained accuracy/variance or calibrated corruption error.64objects×15,
seed0, same exposed dev cohort. No new inference/accuracy/parameter selection.

[Paper/Inference] Fixed primary PSLD/RED-Diff/DMPlug/SILO/REED-VAE/MCLC/DiLO
sources inspected and SHA-receipted. Recommend first testing one global
posterior-mean refresh from baseline local-denoised decoder output in LION
frame, retaining original sigma*eps and h. AE-only roundtrip is necessary
mechanism control; cycle consistency is not correctness. Local conditional
noise-prediction energy can supply a second candidate z direction; global
seed optimization through DDIM is a costlier third candidate. None built.
No exact posterior, full-method reproduction or novelty claim. Learned
operators/decoder retraining deferred under frozen training-free protocol.

[Run/Open] Synthetic algebra, all physical posterior/cache equations/hashes,
exact independent derived recount and no-overwrite guard pass. New direction
vectors cannot be inferred from logits/hash-only old output; new forward work
would be needed. GPU source/phase/coefficient design not fixed; operational
global prior off. User continuation supersedes earlier await-user-decision
status only for this literature/diagnostic scope, not a full benchmark.

## 2026-10-31 — matched mean/full posterior refresh pilot accepted

[Run/Inference/Decision] [Accepted result](shape_latent_refresh_results_20261031.md).
Same64exposed/all15/seed0/Point-MAE: baseline585/960=60.9375%, mean refresh
593/960=61.770833%(+.833333pp, conditional95%[-.520833,2.1875]), full posterior
588/960=61.25%(+.3125pp,[-1.041667,1.666667]). Full−mean−.520833pp
[-1.354167,.3125]. All intervals include0; mean is a small uncertain positive
signal, no default promotion or reliable sigma-harm claim. Global diffusion0.

[Code/Run] One common baseline-denoised LION-frame observation per batch;
newmean+oldsigma*sameeps versus newmean+newsigma*sameeps. Original h0/noise/
Chamfer anchor and actual reconstruction RNG before/after common.90shards/
30common/30posterior/90selected caches, Gaussian equations, own-z clean/final
styles, weights/buffers/sources/PM and allrawmanifest checks pass exact independent
NumPy1 recount. Pilot410634711bytesSHAd828536a…7c6e Drive+local. Research
631.3478s under3300s cap; canonical10setup/strictCPU proof accepted. Source
342filesmanifest035eb71e…61d3b/sourceZIP998a7918…1bc659, a822dirty.

[Run/Inference/Open] Posthoc same-ID oldcleanmean target has960input/epsmatches.
Median squaredmeanerrorratio .9535 versus AE-only1.0076, but mean per-event
ratio1.0454 versus1.1105; no uniformly recovered clean-global information.
Median direction cosine .3475; sigma-specific z delta1.7866%||z0||. Clean targets
never generated proposals. Replay timings omit first pass for candidates;
nominal local calls double, no end-to-end speedup. Native old/new technical
encoder differences persist despite sameinput/eps/weights; own freshbaseline
used. All exploratory/one-seed limits remain; no auto expansion.

[Run/Artifact] First local smoke CLI recount ignored third output argument and
wrote inside extraction1; immutable ZIP intact. Fresh manifest-verified v2 with
separate derived output accepted. No failed/partial GPU arm. Own named runtime
kept, explicit task-complete+close authorization absent.

# 2026-10-31 — Proximal shape pilot: yeni Codex oturumuna devir

[User report/Decision/Code/Run/Open] Kullanıcı bağımsız başlangıç promptu ve
mevcut durumun knowledge'a kaydını istedi. [Tam devir promptu](shape_latent_proximal_handoff_20261031.md)
worktree/branch/HEAD, önceki1bacabf yayınını, kaynak/asset kimliklerini,
beşkol hipotezi ve setup→CPUgate→GBsmoke→4koşulpilot→bağımsız analiz→yayın
sırasını içerir. Önceki sonuçlar güvenilir gain göstermedi; yeni GPU sonucu yok.

[Run] Son18:06UTC kontrolde yeni `tta-shape-proximal-a100-20261031-r1`
A100/High-RAM/`gpu-a100-hm-ass1c0-zwl345mh6780` canlı. CanonicalCell1/2 ve
ikiZIPupload bitti; Cell2 yalnız kullanıcı tarafından ertelenmiş fastrlock
hatası verdi. VerifyPython/Drive/Cell3–10/strictCPU/GPUscientificphase bekler.
Eski refresh VM17:50UTC'de kayboldu; biz kapatmadık, neden bilinmiyor.

[Code/Open] Devir sırasında dış install wrapper'ın eski session assertion'ı
bulundu; sealedv2registration/run_phase doğru yeni adı kullanır. Dış assertion
çalıştırmadan önce düzeltilmeli ve gerçek ZIP'e karşı doğrulanmalı. Önceden
geçen19new/69relatedCPUtest+16subtest/4operatorcheck bunu kapsamaz; yeni
GPU/deployment başarısı iddia edilmez. Distance/bootstrap4×32/fivearm analizi
de kalan iştir. Yerel source/hamlar ve dirtybranch korunur; runtime teardown yok.

## 2026-10-31 — Global proximal pilot accepted: distance improves, baseline gain unproven

[Run/Inference/Decision] [Completed result](shape_latent_proximal_results_20261031.md).
32 exposed ModelNet40-C objects × four fixed corruptions/seed0/Point-MAE:
original58/128=45.3125%, mean60=46.875%, prior3 54=42.1875%,
proxy3 59=46.09375%, oracle3 64=50%. Proxy3−original+.78125pp,
conditional object-cluster95%CI[−3.125,+4.6875]; proxy3−prior3+3.90625pp,
CI[0,+7.8125]. All six intervals include/touch0. Proxy3 aggregate clean-z
MSE ratio .895787 vs original; .852213 vs prior3. Weak exploratory mechanism
support, no reliable baseline gain or promotion; mean has one more correct event.
Oracle ratio .016414 is clean-information diagnosis, not deployable TTA/upper bound.

[Run/Code/Open] Pilot20shards/617-filemanifest and smoke10shards/567files accepted
Drive+local SHA/CRC and exact independent NumPy1 acceptance/outcome recount.
Physical global vectors/half-target/DDIM, imported lineage/h0/noise/anchor,
private Gaussian/RNG, own-z probes/final, source and frozen models pass.
Same source/state/RNG smoke/pilot still change some predictions; paired
bootstrap excludes that numerical repeat variance and seed/unseen transfer.
No extra GPU repeat, grid or full-data run. Scientific ledger478.451071s
including smoke, local transition, pilot and remote raw archive;2400s cap.
Raw pilot SHA f00225f0e404d8d7eb410030e5cb2abc2718122e9ee5d794168efccb64336293.
Source a822dirty346files; manifest690caa62…e15f5/sourceZIP1b2fa5b4…23c82;
actual executed98148d90…542b9. Own proximalr1 preserved; no teardown.

[Decision/Open] Operational global diffusion remains off. End-to-end method
requires baseline firstpass/proxy encoder plus second local trajectory; replay
worker timing does not establish deployment speed. Final source/operator/derived
archival and selective integration publication are being completed.

## Final archival acceptance — 2026-10-31

[Run] Source/assets/operator/derived copies were verified on Drive at
`MyDrive/thesis/result/shape_latent_proximal_pilot_20261031/final-archive-20261031T190545Z/`.
The 2,045,023-byte derived/source/operator capsule has SHA256
`322f3ff3ba16ed2f412b4b1e425be1d62cdd0d9fef62c00acceeec9dcc099094`;
Drive download roundtrip, all68 member identities and raw extraction recheck pass.
Both raw phases remain unchanged after analysis. The sealed capsule intentionally
retains its then-pending publication notes; these final receipts supersede them.
See compact `final_archive_receipt.json` and `derived_roundtrip_receipt.json`.
No GPU work remains and no runtime teardown was issued.

## 2026-10-31 — Conditional denoising gradient: literature/code audit, unrun

[User report/Paper/Code/Inference/Open] [Focused research](shape_latent_gradient_research_20261031.md)
reviews10 primary full texts, ICML metadata and pinned official Diffusion-TTA
code. The earlier clean-free B candidate is reprioritized after weak
mean/proxy pilots: fixed detached h* plus actual local noise-prediction
energy gradient through condition z, with frozen weights. CWGF§3.2/Eq.21
provides a score-matching condition-gradient connection; arbitrary few-t
MSE is still a surrogate, not exact conditional likelihood. Diffusion-TTA/
Classifier support continuous conditioning and paired-noise variance control.
P2L condition C maps to LION z; its diffusion latent maps to local h.

[Inference/Proposal] Diagnose held-out energy specificity, direction versus
paired clean z, corrupted-h/self-confirmation controls and actual CUDA
finite differences first; only then transport via global clean-estimate
Jacobian to noisy global z in a DPS-inspired sampler. Clean targets/labels
remain posthoc diagnostics, never inference objectives or per-example step
selection. Original h0/noise/anchor/own-z decoder/frozen state and whole
pipeline cost must remain explicit. The old proximal no_grad half-target
experiment did not test this gradient. No method implementation, GPU run,
accuracy gain, convergence or novelty claim; operational default unchanged.

[Run/Open] New CLI19:47:53UTC server inventory has no active sessions, after
last confirmed owned proximalr1 live19:11–19:13UTC. No teardown/allocation
issued; exact disappearance time/cause unknown. Earlier live-runtime notes
are superseded operationally, while all accepted raw/source/derived archives
and scientific results remain preserved.

## 2026-10-31 UTC / 2026-11-01 local — Two-start conditional-gradient pilot accepted

[Run/Code/Inference/Decision] [Results](shape_latent_conditional_results_20261031.md)
test encoder original_style versus final SCD updated_style, same detached
firstpass h*, original h0/noise/anchor/own-z PM decoder.32exposed objects ×
four corruptions/seed0/Point-MAE. Encoder off42.1875%, prior43.75%,
guided42.96875%; SCD off/prior42.96875%, guided41.40625%. Guided−own-off
+.78125pp CI[−2.34375,4.6875] /−1.5625pp CI[−4.6875,1.5625]. All seven
conditional object-cluster intervals include0; no reliable gain or default
promotion. Encoder guided ties firstpass42.96875%; numerical repeat limits
matter for one-event differences.

[Run/Inference] Actual small CUDA condition/global-chain derivative gate
passes both starts, relative finite-difference errors3.16–6.49% under10%
tolerance. Conditional clean-gradient first-step cosine medians .141/.126
are weakly positive and decay across steps. Final clean-z MSE .134194536/
.133730226 vs starting .128359380/.127878650: +4.546%/+4.576%. Guidance
reduces drift vs matched prior by .994%/.916%, and held-out energy by about
.13%, but does not converge closer than the initial latent. SCD start itself
reduces encoder MSE only .375%. Clean targets are posthoc only; no selector,
coefficient or step tuning with oracle/labels. Surrogate is not likelihood.

[Run/Code/Open] Canonical10/native/data/checkpoint/strictCPU gates,807-file
technical and874-file pilot Drive/local SHA/CRC, physical state/RNG/global
DDIM/correction/own-z decoder and independent exact PM/outcomes/latents
recount pass. Two operator API errors preserved; completed firstpass reused
rather than rerun. Native repeat predictions vary even for exact input/z/
h0/noise/source/model/RNG; bootstrap excludes this variance. Seven prior
production identities unchanged; new code is an exploratory source audit.
Scientific ledger970.088193s; whole registered-to-research-end3239.514669s,
under prospective59min/1165s caps; timing amendment preceded full pilot and
did not change science. Own conditionalr1/monitor85488 preserved, no teardown.
More seeds/unseen confirmation or a pure conditional-energy step without
global prior remain unrun choices, not automatic scope expansion.

## 2026-10-31 21:34 UTC / 2026-11-01 local — Conditional study closed; knowledge-only handoff

[User report/Run/Code/Inference/Decision] User requested closing the completed
Colab task, recording observations and integrating only knowledge. Exact own
session `tta-shape-conditional-a100-20261031-r1` / endpoint
`gpu-a100-hm-euw4a0-2jl6gm4ux3xzj` stopped via CLI;21:34:18UTC inventory has
no active sessions, owned monitor85488 stopped. No peer teardown or GPU rerun.
Raw/source/operator/derived and publication Drive roundtrips were verified
before closure; immutable artifacts remain local and Drive.

[Results and scope audit](shape_latent_conditional_results_20261031.md): two
z starts tested; no reliable accuracy/clean recovery gain, default unchanged.
Old60.9375% baseline becomes42.96875% on the exact current32×4 by reaggregation
alone; current firstpass55/128 also42.96875%. Do not report this subset value
as full ModelNet40-C accuracy or interpret equal totals as identical predictions.
Source branch `integration/chamfer-guidance-variants-20261030`, HEAD
`a82200adbe117ce56a134dc3c22601cb73dc2654` and existing code edits preserved.
Previous accepted research integration is `8c1d544f65fc56a0360967234bbbf6c933d81d72`.
Select only necessary knowledge Markdown and two compact JSON proofs for this
follow-up; no implementation/test/config/raw/weight files. Final SHA is recorded
in the local operator knowledge-closure publication receipt after normal push.


## 2026-11-01 — Two-pass LION posterior reencoding pilot authorized

[User report/Decision/Code/Open] User keeps the full first operational N8/Background35 trajectory and delegates second horizon3or5; choose3, with no tuning. Reencode decoder LION2048 output into both z and conditional h; use explicit common posterior Gaussians/local noise and new h1XYZ second SCD reference. Global diffusion stays off; first/second/pooled PM and cycle-only classifier diagnostics are separate.64 exposed ModelNet/all15/severity5 IDs/seed0/Point-MAE,32-ID Gaussian/Background technical gate first. Implementation12contracts and tests/640pass+412subtests/one historical skip; reviewer source-seal and nonfinite-cycle findings fixed RED→GREEN. Canonical setup active on owned tta-lion-reencode-a100-20261101-r1; scientific GPU estimate10–20min/conservative55min whole-phase cap; no scientific inference yet. Raw/Drive identities pending. [Scope and continuation](lion_reencode_pilot_20261101.md).


## 2026-11-01 — N8/B35 → full z+h reencode → N3 accepted; no accuracy gain

[Run/Code/Inference/Decision] Same-run ModelNet40-C/all15/s5/64 exposed objects/seed0/frozen Point-MAE: first PM60.520833%, second PM58.020833% (−2.5pp; object-cluster95%CI[−5.416667,+.106771]), equal pooled PM59.583333% (−.9375pp;[−2.708333,+.833333]). First terminal59.791667%, cycle-only59.270833% (−.520833pp;[−1.979167,+.9375]), second terminal57.291667%. Cycle corrected25/harmed30; second PM corrected31/harmed55. Global z MSE to30exact-input/eps/state-matched archived clean oracle batches improves5.140506%, while accuracy does not; clean targets are posthoc only/cross-runtime. This does not isolate h refresh, anchor or noise/denoising as the cause. Baseline unchanged, prototype opt-in; no N5/entropy/seed/grid/unseen expansion.

Smoke2batch and pilot30batch full source/physical posterior/cache/Gaussian/RNG/scheduler/own-z/new-h-anchor/frozen-state/ID/label/PM acceptance pass remote and independent NumPy1 exact local recount; all121/246outer members and canonical raw ZIPs verified. Pilot335216850bytes SHA31309af96daa6a19286756599dc3d76203e10d7ac995e92c675786b15b4229af, smoke25178429bytes SHA78c6748a1318a7edd673c151f959ad26e418ba0d2b22593e9fccdd0126d30223; result/preparation/lion_reencode_20261101/operator and Drive thesis/result/lion_reencode_20261101/phase-evidence. Scientific ledger535.326741s (includes original prelude attempt/recovery/remote archives; setup and later local CPU work separate), below55mincap. Source05e599d/executedc1984914…d9abf2;12CPU contracts, tests/640pass+412subtests/one historical skip. Owned A100r1/monitor54998 stays live; teardown not authorized. [Results, complete tables and limitations](lion_reencode_results_20261101.md).


## 2026-11-01 — N5/N8 second-pass follow-up authorized and CPU-ready

[User report/Code/Open] User requests both5/8 second depths using archived first output/z1/h1/local Gaussian/RNG/first logits, same64exposed/all15/s5/seed0/Point-MAE/B32. Four-candidate PM checkpoints5:[2,3,4,5],8:[2,4,6,8]; pooled equal-phase. No new encoder draw or first-pass rerun.7new contracts, tests/647pass+412subtests/1historical skip; independent reviewer noisy-state and shared-source/resolved-config gaps fixed RED→GREEN. Source c2a8eb8; own existing A100r1 read-only audit passed; sealed deployment next. Whole scientific estimate10–20min/cap55min; no N5/N8 GPU result yet. [Scope and continuation](lion_reencode_depth_20261101.md).


## 2026-11-01 — N5/N8 accepted; longer second pass increases observed loss

[Run/Code/Inference/Decision]64exposed/all15/s5/seed0/Point-MAE/B32, exact archived first/z1/h1/Gaussian/RNG: first PM60.520833%; fresh N3 second PM57.916667, N5 56.562500, N8 55.312500; pooled59.895833/59.375000/59.479167. N5−first−3.958333pp,95%cluster[−7.291667,−.833333]; N8−first−5.208333pp,[−8.958333,−1.770833]. N5−fresh3−1.354167pp interval includes0; N8−fresh3−2.604167pp,[−4.895833,−.520833]. Pooled intervals include0. Native repeat/seed variability and multiplicity omitted; no benchmark/causal operator claim. Second terminal also falls57.1875→56.041667→54.375%. Baseline unchanged, no further horizon/entropy/seed expansion.

Strict first technical replay failed despite exact inputs; repeated identical prior forwards confirm nonrepeatability with fixed weights/RNG. Failure preserved; v2 keeps exact physical/host guards, reports disagreements and adds fresh full N3. All3technical+3pilot archives Drive/local SHA/CRC/path/member accepted; remote/local NumPy1 JSON exact.8new contracts/tests648+412subtests/1skip. Source c2a8eb8, executed e7ef8a49…9c571d, operator31417d83…4e2a309. Scientific ledger911.685022s including failed attempt/tanısı;55mincap unchanged. Source/raw/cache preserved, own A100r1 live without teardown permission. [Full results and artifact identities](lion_reencode_depth_results_20261101.md).

## 2026-11-01 — Spectral style guidance versus guided global diffusion

[Code/Run/Inference/Open] [Audit and separate-loss assessment](shape_latent_spectral_guidance_audit_20261101.md)
reconciles old GSD routing with recent shape pilots. Frozen local prediction
spectral loss has a real conditioning-z gradient by chain rule; it is not a
copy of the8192-D h gradient into128-D z. R_SG(local SCD/style spectral)
167/256=65.234375% vs R_S0(style off)164/256=64.0625%, +1.171875pp,
64examples/corruption/Gaussian-Impulse-Background-Shear/seed0; global prior
unused. No matched standard-SCD superiority claim; cross-phase controls have
different input/native identities. Later style projection replication gives
+.8464pp vs matched C_SCD on256/fourcorruptions/three seeds, still no global prior.
Later all15 component confirmation shows no general C+S advantage; Point-MAE
MN C64.3492→CS64.3968%, Scan34.3810→33.9048%.

[Code/Open] Legacy a458cd4 dual_seq global phase is unguided; dual_sync does
update global next_noisy_z from local spectral/SCD loss, but detaches the
global-step output and feeds its noisy state as clean conditioning. This
cuts the global denoiser Jacobian, not all subsequent local-condition gradient.
No file-bound old dual accuracy/runtime was recovered in the documented
history/result search. Do not invent a negative score or call it never coded.
Recent actual conditional guidance uses epsilon-MSE, not Graph Spectral Loss.

[Inference/Decision] Separate block objectives may be useful, but local
low-frequency fidelity does not guarantee a semantic z direction, and both
SCD/spectral may preserve the same corrupted anchor. Different h/z objectives
need not be one scalar-gradient system. Prefer an isolated z-objective
comparison with unchanged local SCD and matched style-off/standard-SCD/norm
controls before jointly changing global DDIM. Pure conditional-energy steps
without global prior remain unrun. No implementation, GPU, model/default or
peer-runtime action. Current source7bf0/a82200a dirty preserved; audit based
on latest shared6ff2e49 plus recoverable legacy Git sources and old accepted
analysis files. New note/compact audit only; raw archives untouched.

## 2026-11-01 — Graph spectral history, primary transforms and transfer audit

[User report/Paper/Code/Run/Inference/Open] Worktree51fb on
research/graph-spectral-audit-20261101 from latest6ff2e49. Reconciled the old
checkout-only summary with integrated matched component/ModelNet results.
Point-MAE development terminal CS−C+.857143pp is preserved; fixed/calibrated
confirmation CS−C PM deltas−.412698/+.047619pp and balanced intervals crossing0 do not
show universal spectral harm or benefit. Current N8 Chamfer+PM baseline stays.

[Paper/Code] Venue PDF equations/figures and supplement checked. GFT direction,
latent layout, common-basis quadratic and chain-rule gradient are consistent.
Legacy graph threshold/self-neighbor/operator differ from paper; real isolate
mask defect and hard tied-mode cutoff issue persist, with old offdiag all15
null retained. Learned low-frequency shifts in GSDTTA and fidelity to corruptQ
are distinct objectives; accuracy causality remains unmeasured.

[Run] New assert-based CPU witnesses: roundtrip4.44e-15/gradient2.78e-17,
finite differences/batch/sign checks; permutation/translation and tied-cutoff
counterexamples.29existing focused tests pass.34graph replays use only two
original cached development objects (MN38/Scan14),15corruptions each plus
4scale cases. Baseline mean weight masses442.7556/170.1105;7missed real self-only
nodes in5Scan cells,0MN. CPU Euclidean kNN is explicit; no CUDA/tie/prevalence
or accuracy-causal inference. Existing accepted CSV byte hashes match Git;
prior17ZIP raw recount is reused, not repeated. No new model/GPU/Colab/runtime
operation, source/default/data/checkpoint change or peer write.

[Evidence/Decision] [graph_spectral_retrospective_audit_20261101.md](graph_spectral_retrospective_audit_20261101.md) and
knowledge/evidence/graph_spectral_retrospective_20261101 contain compact source,
asserted results, primary PDF hashes and verification. Raw caches/PDFs/renders
and old results remain immutable/unpublished here. Falsifiers are a consistent
matched spectral increment, demonstrated native defect, or contrary actual
clean-reference/margin evidence. Future N8 spectral attribution needs its own
same-host/readout controls; no new run is scheduled.

## 2026-11-01 — New-agent smooth spectral style-routing search handoff

[User report/Proposal/Code/Open] User requests another agent to allocate a new
Colab and retest local-SCD/style-spectral with smoothing, independent rates
and M search; current agent prepares docs/prompt only. [Plan](scdh_spectralz_search_plan_20261101.md)
and [complete startup prompt](scdh_spectralz_agent_handoff_20261101.md).
No implementation, numerical model experiment, runtime query/allocation or
peer intervention. Source7bf0/a82200a dirty preserved; current shared7cec870
and newer baseline/retrospective evidence reconciled rather than overwriting.

[Code/Proposal] eta/gamma names reverse between baseline/composition and
legacy v2. Use semantic local alpha_h and effective spectral-style kappa_z.
Modern all-active degree-normalized smooth does not use M as a heat cutoff;
primary proposed profile explicitly reuses truncated raw-lambda legacy_l2
beta2 with fixed minimal offdiag-corrected graph. This is declared, not a
claim that isolate correction/smoothing guarantees accuracy improvement.
Spectral lambda and style step are redundant as separate search dimensions.

[Proposal/Open] Label-free style-only gradient norm calibration freezes b_M;
5M ×4rho at alpha_h.03, then2selected pairs at alpha_h.01/.03/.05 with
completed .03 reuse and matched SCD/style-off controls: at most30dev64/all15/
seed0 conditions. Positive-dev winner freeze → disjoint128/all15/three-seed,
3–4arms/max12conditions; no confirmation retuning. Up to51,840core events,
plus technical/calibration and384fresh timing events. Draft2–4h whole GPU
estimate requires the Colab skill's explicit >60min approval before scientific
GPU phase, after concrete code/source/assets/commands are reviewable. Exact
budget/source/ID manifests and numeric calibration are not yet produced.
Global prior/refresh/default changes/full benchmark excluded. First next step:
implementer Batch1 audit/CPU contracts, not launching historical experiments.


## 2026-11-01 12:10UTC — SCD-h/spectral-z implementation and fresh setup

[Code/Run/Open] User invoked the complete handoff. New cb07 worktree/branch
from origin/thesis-integration6c193bf preserves the original/peer dirty work.
Opt-in offdiag/truncated raw-lambda L2 style route, unchanged local-SCD host,
label-free M-specific calibration, finite A/B/C and independent raw acceptance
are under CPU verification.64/128stage-disjoint IDs exclude812 prior subset
IDs; historical full-benchmark exposure is explicit. Own A100 session
`tta-scdh-spectralz-a100-20261101-r1` setup: canonical1/3/4 passed, known cell2
fastrlock exception deferred and Python3.8 verified, cell5 running. Drive consent
received; no scientific GPU approval/run, result ZIP or accuracy exists yet.
[Execution record](scdh_spectralz_execution_20261101.md) owns the technical-zero
FD rationale, exact paths, pending native/seal/review/approval gates and limits.


## 2026-11-01 13:20UTC — sealed SCD-h/spectral-z science launch approved

[Code/Run/User report/Open] Source6a1b264 sealed clean;90CPU and37NumPy1
acceptance tests pass. Fresh canonical setup and actual same-VM CPU strict
checkpoint/no-forward/no-CUDA deployment pass, Drive→local evidence CRC/SHA
accepted. IDs64development/128stage-disjoint exclude812prior subsets; historical
full-benchmark exposure remains. User explicitly approved the displayed2–4h
whole technical/calibration/A/B/conditional-C/timing phase with4h cumulative
cap at13:19UTC. Planbd253d00d1eee7429446267a98e5a15853d468b3ec6addb250c09a3eccba76a7;
owned A100r1 starts technical C repeats/off/zero-spectral FD first. No scientific
result/accuracy has been accepted yet. [Execution](scdh_spectralz_execution_20261101.md)
records review fixes, source/asset/evidence identities and exact pending gates.


## 2026-11-01 14:39UTC — SCD-h / spectral-z native gate repair

[Code/Run/Open] Three technical scd/off controls accepted. Initial6a1b264 spectral
failed unordered native eigentail; c450d3f paired sorting fixed order but the native
FD gate failed1/4. Same-live-forward diagnostic still failed1/4. Declared
normalized-gradient-direction diagnostic passed4/4 at unchanged(.001,.01) scales
and(.1 relative OR1e−5 absolute) tolerances; errors0.63–1.49%.
Source1f631d4 seals forward-mode/direction fixes with exact audit-only source reuse
proof for old graph-free controls.118CPU/42NumPy1 checks pass. Fresh strict CPU
no-forward/no-CUDA deployment and actual Drive→local archive SHA/CRC accepted:
1,426,936bytes SHA1032754f8f72328f717a46e0535db639b2a6497af79936565e024b0a08e5cba8.
Full native Gaussian/Background gate retry launched14:39:28UTC; no calibration or
A/B/C accuracy yet. Plan231bb89e91815cfb0a2e93658c519fa7a30c2c9f02af28faaa7d4d0e679875b2.
Original4h clock13:20:57–17:20:57UTC remains. Recovery evidence Drive-verified
258,719,782bytes/SHA5a8b00f1b73a4d6e42f90ada636783c32aaad5fe23fd070fdca6f3288c1732a8;
local download pending at this timestamp. [Full record](scdh_spectralz_execution_20261101.md).


## 2026-11-01 14:52UTC — native checks accepted, scientific budget stop

[Run/Open] Repaired source1f631d4 passes all8Gaussian/Background FD checks with
original tolerances; exact physical guards and raw acceptance pass. Native C repeat
PM disagreements1/32Gaussian,5/32Background; zero-step vs off1/32,4/32. No bitwise
prediction equivalence or accuracy benefit claimed. Worker finished14:40:53;
controller stopped14:41:04 BEFORE calibration because10.854h conservative remaining
forecast exceeds original4h allowance. No calibration/A/B/C. Bounded cost-only
operator probes preserve their observer/RNG faults; no accepted combined timing.
13h cumulative continuation approval requested14:52, pending, original start
retained; runtime/monitor live. Original+r2 full recovery Drive→local CRC/member
hash acceptance passed; R3 aggregate acceptance pending. See execution record and
knowledge/evidence/scdh_spectralz_native_20261101.json.


[Run] 2026-11-01 14:54UTC addendum: R3 recovery Drive→local safe ZIP/CRC/all101
member hashes accepted (180753996bytes; SHA c428fbb4a530d66bd36da8d69c76117df33cb6c4de6aa44650f1c8690dd89eea).
All3sealed source ZIPs/operator phases/late failed budget probes also sealed
and Drive-verified; source roundtrip being finalized. No science resumed and
13h-extension answer pending. Native evidence JSON separates accepted physical
checks from whole-phase budget failure.


[Run] 2026-11-01 14:55UTC: all3sealed-source/operator/budget-failure archive
Drive→local acceptance passed:16924185bytes/SHA
d4acd60844da1eab5c0d660ebe0bc98fae8eeebdf9cb49365599979e408ce0c3;
18member hashes, outer and nested ZIP safe paths/CRC verified. All material
completed/failed technical/source evidence now preserved locally and on Drive.
Scientific continuation still awaits explicit duration-extension approval.


## User duration authorization supersedes pending gate — 2026-11-01 15:06UTC

[User report] Exact instruction: “Devam et, GPU testlerine geçerken benden süre ile ilgili onay almana gerek yok, ben dışarda olacağım, bu sebeple bana sormadan bu testleri başlat”.
This explicitly authorizes continuation of the registered study without further
duration questions; the pending13h request is superseded. Use the proposed13h
cumulative operational watchdog from original13:20:57UTC (not a reset). No new
scientific grid/dataset/default change. Preserve runtime; teardown unauthorized.

[Code] Minimal standalone controller continuation: immutable duration amendment
binds original plan/approval/started-file hash and original start plus actual
operator-file identity. Original sealed assets/source and four accepted raw slots
stay byte-identical. External controller imports the frozen1f631d4 worker tree;
its own changed bytes are separately recorded, not attributed to the old source
snapshot. Every new phase archives the amendment. CPU regression rejects restart,
missing/false approval, changed start/source/operator and expired amendment.
No new CPU/native setup or completed technical job is needed.


[Run/Open] 2026-11-01 15:26UTC: first calibrated spectral candidate accepted,
M200/rho.1/alpha_h.03:663/960 PM=69.0625%. C_base661/960=68.854167%,
Z0_base666/960=69.375%. Spectral−C +.208333pp (7corrected/5harmed);
spectral−Z0 −.3125pp (4corrected/7harmed). Native nonzero actual application,
physical/source/frozen-state/CSV checks passed in independent raw acceptance.
This is a single exploratory development condition; no heldout claim, stop,
method selection or default change follows. Remaining finite A/B grid continues;
positive frozen winner will receive the registered three-seed confirmation.


## 2026-11-01 19:38UTC — A/B complete; confirmation timeout and runtime loss

[Run] All30registered development conditions finished:29accepted and1numerically
unavailable. Frozen winnerM400/rho1/alpha_h.03=667/960 PM69.4791667%,
versus C_base661/96068.8541667% (+.625pp), Z0_base666/96069.375% (+.1041667pp).
Top2 second pairM800/rho1; neither alternate alpha.01/.05 improved the winner.
All A/B raw ZIPs and accepted phase/freeze records downloaded with Drive proofs,
local SHA/CRC checks. These remain exploratory; no heldout claim.

[Run/Failure] First128-object seed0 confirmation timed out at900seconds at
18:33:56UTC after58/60batches (14corruptions complete, LiDAR2/4). This was an
operator timeout, not an accuracy or gradient failure. The per-job watchdog
was not scaled for128objects; it must be1800s with the cumulative watchdog
preserved. Whole failed slot and operator failure were Drive-archived; source
and all accepted A/B must remain unmodified. No accepted condition is rerun.

[Run/Failure] At19:32UTC server inventory still listed own r1, but the read-only
recovery cell failed404/401 at19:35:18; server inventory then showed no active
sessions. No stop/release/teardown command was issued. Kernel liveness cannot
prevent Colab-managed runtime loss. Local monitor29297 recorded LOST; old
read-only artifact collector39126 was stopped after the loss, preserving all
verified files. A100 r2 was allocated under the user's existing continue/no-
duration-question instruction; endpoint gpu-a100-hm-ass1c0-qm6ybz0lxlin.
Canonical ten-cell setup/reconnect/Drive/strict data/native/source checks must
pass before any confirmation retry. Original start and registered finite scope
remain. Fresh setup is not a new accuracy result. Teardown remains unauthorized.


## User fixes local SCD coefficient and authorizes final teardown — 2026-11-01 20:08UTC

[User report/Decision] User clarifies that SCD's previously selected baseline
coefficient should remain fixed, with an independent spectral-gradient step.
Current frozen winner already uses alpha_h.03; no new local-step search will run.
Completed.01/.05 B ablations remain historical evidence. The matched C_base
and style-off references stay unchanged; spectral-z kappa=rho*b_M remains separate.

[User report/Authorization] User explicitly instructs: “GPU üzerindeki sonraki adımlarda benden onay almana gerek yok, GPU testlerin bitince sonuçları knowledge dosyalarına kaydedip integration branche pushladıktan sonra Colab oturumunu kapatabilirsin”.
Remaining current-study GPU work needs no additional approval. This grants
conditional teardown only AFTER experiments finish, artifacts are validated,
knowledge is updated and necessary changes are pushed to origin/thesis-integration.
Preserve own r2 until all those conditions are met; no peer runtime authorization.

[Run] User granted fresh-r2 Drive consent; first mount timed out after credential
propagation, a bounded same-VM retry mounted successfully. Cell2's sole known
fastrlock wheel failure was deferred under prior instruction; Python3.8 verification
passed. Canonical cells3–10 run sequentially with exact saved source and each-cell
checks; cells3/4/5 passed and cell6 is active at20:08UTC. No new confirmation
inference has launched yet. Existing A/B results stay intact.


### 2026-11-01 20:31UTC — r2 native rebuild boundary before frozen confirmation
[Run/Code] Canonical r2 setup passed. Generic PointNet++/Chamfer binary hashes
changed; other pinned native/model/data/source identities must remain exact.
Explicit old→new allowlist and separately named calibration transport preserve
the original coefficients and original observation binding. No byte-equivalence
or recalibration claim. All new confirmation/timing arms share this r2 build;
dev→confirmation native change remains a limitation.40CPU/9NumPy1 targeted tests
pass; fresh deployment completed, immutable old-slot restore active. Existing
30development conditions are not rerun. Source worker1f631d4 is unchanged.


### 2026-11-01 20:57UTC — descriptive filter mass, not an accuracy mechanism
[Run/Inference] Independent NumPy recount from the accepted technical M800 raw
archive's full eigenvalue vectors (32development IDs, Gaussian/Background) gives
median exp(-2lambda) filter mass retained relative to M1800: M20060.72/70.16%,
M40092.02/93.61%, M80099.37/99.43%, M120099.971/99.961%. Exact filter-weight
hashes differ; near-saturation of mass does NOT imply gradient/operator equality.
This explains why larger nominal M can add little weighted spectrum in these
two corruptions, but is not evidence of a cause of accuracy differences or of
cross-dataset behavior. Compact inputs/derivation/source archive identity:
knowledge/evidence/scdh_spectralz_filter_mass_20261101.json. No new GPU run.


### 2026-11-01 21:59UTC — smooth spectral-z frozen confirmation is null
[Run/Inference]128stage-disjoint IDs/all15/seeds0–1–2, fixed h=.03, M400/rho1:
spectral65.5729167%, C65.5902778%, Z065.4861111%. Paired delta−.0173611pp vsC
95%cluster CI[−.3993056,+.3645833]; +.0868056pp vsZ0 CI[−.3125,+.46875].
69corrected/70harmed vsC,70/65vsZ0; local counts/pairing/bootstrap exactly match
archived C comparisons. Dev +.625pp vsC did not carry into a reliable confirmation
gain. This is not proof of exact equivalence or universal spectral harm.
Macro14 is lower than both controls; BG higher descriptively. Fresh timing,
bounded native math witness and final portable physical-cache acceptance pending.


### 2026-11-01 22:35UTC — full local acceptance, cost and native math completed
[Run]51successful raw conditions and1explicit numerical-unavailable failure,
all6phase chains,232physical paired caches/source/RNG/IDs/PM outcomes/calibration
transport and10000-bootstrap recount pass local NumPy1.53slot ZIPs retain the
historical failed C0; portable archive465379670bytes/SHA256
c6babbae390eac519c9c1a4ea6e18f83586077356bdd1e0959b8dcc44570f25b is
Drive→local SHA/CRC/member validated. Derived analysis source/stdout/summary and
input receipt backed up with verified Drive roundtrip.
[Run] Native no-build B2/N32/k10 non-tie+duplicate witnesses: Euclidean-distance
maxerror8.96e-8, realized Laplacian1.30e-4, GFT roundtrip5.07e-7, analytic
coordinate-gradient1.82e-12; all physical vectors independently pass NumPy1.
This is not exhaustive CUDA tie ordering or full LION-Jacobian certification.
An initial audit import omitted the pinned bootstrap and stopped before GPU;
harness corrected, source/failure preserved; no completed accuracy run repeated.
[Run/Decision] Fresh3repeat B32 reconstruction+PM-head medians: C4.33409s vs
spectral14.46857s Gaussian (3.338×); C7.02352s vs spectral19.73503s BG (2.810×).
No reliable primary gain (−.01736pp vsC,95%CI[−.39931,+.36458]); no spectral
baseline promotion.163CPU/37NumPy1 fixture tests pass in clean publication
checkout. [Full report](scdh_spectralz_results_20261101.md). Integration/close next.


### 2026-11-01 22:42UTC — published and authorized own-runtime closure
[Run/Decision] Source branch research/scdh-spectralz-20261101 and all necessary
completed opt-in code/tests/ID registry/research records integrated from latest
6c193bf in a clean separate publication checkout. Final e11626b tree passed
163CPU/37NumPy1 fixture checks; normal push published
e11626b7befbc6eece65f1a56fd9ae9e83b2eaa7 to origin/thesis-integration, remote SHA
verified before teardown. No raw ZIP/cache/weights or temporary wrappers pushed;
actual source/evidence remain in verified local/Drive artifacts.
[User authorization/Run] AFTER this successful result publication, exact ownr2
session tta-scdh-spectralz-a100-20261101-r2 / gpu-a100-hm-ass1c0-qm6ybz0lxlin was
closed via Colab CLI. Monitor47363/51161 stopped22:42:39UTC; CLI termination and
server inventory (no active sessions) verified22:42:42UTC. Collector87508 ended
22:09:57UTC; old LOST r1 monitor had stopped20:37UTC. Peer work untouched;
agent worktree/branch and all local raw/derived evidence preserved. Only a
documentation follow-up records this observed closure; no further research run.


## 2026-11-03 — GSD guidance mathematics and efficient loss audit

[Paper/Code/Run/Inference/Open] Fresh `origin/thesis-integration@daf37a4`, isolated
`research/gsd-guidance-math-audit-20261103`; [full Turkish report](gsd_guidance_math_efficiency_20261103.md).
Eleven primary references connect GSDPS, graph filtering/stability, Wiener risk,
LION and sparse polynomial computation. Fixed shared U gives a valid inverse;
corrupted-reference fidelity differs from learning low-band shifts. New asserted
CPU witnesses establish coefficient/operator equivalence, detached-vs-full graph
Jacobian differences, a decoder mode-mixing counterexample and sparse square-root
heat-loss/gradient approximation (K16 error near machine precision on one toy graph).
None is actual-LION causal/accuracy or CUDA timing evidence.

[Code/Run] Remove redundant diagnostic spectral GFT/loss and Chamfer forward in
`tta_gsd_v2.py`, reusing each live scalar for metrics (active calls2→1). Repair
invariant raw metric's M_max-versus-applied graph.M mismatch. Pinned toy
trajectory/state/RNG parity retained. Full CPU suite465 tests:464 pass/1historical
sealed-source fixture skip. These edits are in the legacy/component sampler;
latest h:SCD/z:spectral uses separate `tta.py` routing, so its3.338×/2.810× fresh
cost is not claimed fixed. No default, scientific objective or dependency change.

[Run/Decision] Preserve latest128-ID/all15/three-seed spectral65.5729 versus
C65.5903% null result, accepted raw sources and operational N8 Chamfer+PM baseline.
No accepted accuracy condition repeated, no GPU/Colab/runtime action. Prioritize
clean-direction/decoder diagnostics before a new objective sweep; test exact-heat
versus polynomial-heat separately from accuracy. Fixed-to-dynamic operator,
reliability and low-band parameterization hypotheses have explicit falsifiers.
Real same-state directional/decoder tests and end-to-end B1/B32 GPU costs remain
open. Actual positive matched confirmation or small operator/decoder discrepancies
would change the corresponding diagnosis; no single causal failure is established.


## 2026-11-03 — Physical pre-encoder graph / decoded-PM spectral hypothesis opened

[User report/Code/CPU/Run/Open] User authorizes additional decoded physical
spectral idea and starting Colab investigations. [Plan/math/setup handoff](decoded_physical_spectral_study_20261103.md).
Same exact prepared-X graph/filter compares decoder predicted clean XYZ to X;
independent spectra need correspondence/alignment. PM observer is currently
detached, so a live decode shares forward but adds decoder/denoiser backward.
Opt-in DecodedSpectralObserver and default-off tta weight preserve original-z
contract; CPU toy proves live local/style effect and weight-zero state/RNG parity.
Driver separates no-grad control from live zero-weight diagnostic to expose
native branch/PM changes, and records slot versus set discrepancy and per-object
spectral/SCD update directions. Independent review found missing h0 capture key;
fixed before any science, regression added. Sparse-heat/anchor hypotheses from
prior report remain; no new accuracy/speed conclusion.

[Run/Open] Own A10080GB/High-RAM session
`tta-gsd-physical-spectral-a100-20261103-r1`, endpoint
gpu-a100-hm-ass1c0-i933qghuewn8. Cell1/reconnect passed; Cell2 only deferred
fastrlock0.8.4 failure, Python3.8.20 independently verified. Drive CLI70086 waits
user consent; Cell3–10 and strictCPU/native/source gates pending. No research
inference, no accepted accuracy rerun, no peer operation/teardown. First planned
technical/science phase20–45min/55min cumulative cap, fixed seed0/B2/2then≤8IDs/
Gaussian-BG-shear-LiDAR, not full benchmark. Local result/preparation/
gsd_physical_spectral_20261103 preserves logs/wrappers; Drive destination pending
mount. Runtime retained; no close authorization. Falsifiers: disconnected or
invalid native gradient, large slot/set mismatch, non-beneficial matched direction,
or no net compute advantage with correct decoder backward accounting.


## 2026-11-03 19:40UTC — physical spectral continuation: Drive and native FD gate

[User report/Run/Code/CPU/Open] User granted Drive consent and asked for background
supervision. Own session `tta-gsd-physical-spectral-a100-20261103-r1`, endpoint
`gpu-a100-hm-ass1c0-i933qghuewn8`, retained. Persistent monitor local97932 started
19:23:42UTC; sole CLI cell owner with60s observation and bounded idle probes.
Old mount timed out; same-kernel audit then canonicalCell3 retry passed19:28:34UTC.
Cell4 started19:29:02UTC; pinned CUDA/GCC preparation still running. No science
inference started; no runtime teardown authorization.

Native local-decoder FD source `3e8b9be3d9c913d6757ea09026478b925da77fe0` adds
six live forwards, two frozen relative perturbation scales, derivative-resolution
and repeat-noise gates. Independent review found premature observer backward;
fixed before GPU, with an executable failure-artifact regression. Full final
first-party suite482tests:481pass/1skip,25.928s.
`knowledge/evidence/decoded_physical_spectral_20261103/native_audit_cpu_verification.json`
records source/log/overlay identities. OperatorV2 uploaded, not deployed;
674042bytes/SHA2562a08a7604dc0c78f85f9ad23477eeb8b4ddfa895777ca996af6d78141c74716b.

Next: exact-markerCell4–10 acceptance, deployment/strictCPU, then first Gaussian/B2
paired control/diagnostic with cumulative55min science cap (estimate20–45min).
No accuracy/speed/native-gradient conclusion. Technical FD failure stops applied
physical guidance. Runtime/source/raw logs remain preserved; Drive archive roundtrip
for this continuation pending canonical setup.


## 2026-11-03 21:02UTC — physical decoder spectral pilot complete; H8 accepted, extra optimization rejected

[Run/Code/Inference/Decision] See `decoded_physical_spectral_results_20261103.md`
and `evidence/decoded_physical_spectral_20261103/final_receipt.json`. Ten immutable
runner bundles: nine V3/V4 successful selected-ID conditions plus one V5 negative
forward-equivalence gate; two unique Gaussian5 IDs44,91, seed0. Shared physical-X
heat objective and native decoder FD pass; actual skip_weight=.01 and all6H8joint
update cos>=.999839/normratio1.000146–1.001106. Fixed λ802.5000841164167 from
predeclared rho.1 gradient-norm formula, no accuracy selection. All observedPM/
terminal2/2; no accuracy gain. SingleB2live0/full/surrogate reconstruction
1.869002/2.017366/1.895920s excludes graph setup, peakall21756.4458MiB. Native
zero-repeat logitsmax2.18086 is a confound, so no reliable speed/causal gain claim.

V5detacheddecoder-input forward RMS1.24230727e-5>fixed1e-5, despite gradient/
FD gates passing. Applied V5arms did not launch. Optimization6025ed5 reverted
by07f5637; final observer bytes equal validatedb0bdbfb. FinalCPU486tests/1skip
26.222s, no default promotion. Actual pairedNPZ/five native ELF payloads and
all source/state/manifests independently validated. Recovery capsule1140498bytes/
SHA55cbe5d423453faa71d22cd708d0b1470776fbdb83fb237c034736654c4e721f is Drive backed.
Firstscience20:17:13UTC→lastphase20:55:31UTC,2298.34s/38.31min, immutable3300s cap
not reset; setup separate. No further GPU research planned. Session
`tta-gsd-physical-spectral-a100-20261103-r1`/A100 endpoint unchanged, monitor97932
stays active; no runtime-close authorization. Next: native-repeat controls,
correspondence/anchor tests, eigenfree cost and separate development/confirmation.


[Code/Run] 2026-11-03 21:07UTC publication receipt: sourceb451df5/23necessary
files integrated and pushed as e30b612c0784ad87460387e1ebd8960f616b1966 to
origin/thesis-integration from clean isolated checkout based on2177493.
Independent integratedCPU486tests/1skip29.242s; no raw/native/cache/weights or
operators promoted. Final same-VM audit21:06:06UTC confirms10raw archives, no
active research process, runtime preserved and monitor97932 open.


## 2026-11-04 00:06UTC — decoded physical spectral follow-up started

[User report/Code/Run/Open] User selected the next tests in the previous pilot.
See `decoded_physical_followup_20261104.md`: P0six controlled/legacy repeats,
P1eight stage-disjoint objects/four corruptions/96same-state H8directions,
P2CPU-only pinned clean-anchor oracle. No applied accuracy or coefficient tuning.
Whole GPUphase25–45min estimate/hard55min, new immutable clock00:06:24UTC.
Source2109a5d;492CPUtests/1skip26.868s; independent driver/analyzer review passed
after import/identity-check fixes. CPU-only deployment complete00:05:02UTC,
manifestb485ea97be7693c690e25746fdb767a01b88c08bd99b5f7e52848c6b16eb2cd7.
Assigned own A100/session and monitor97932 unchanged; no teardown permission.
Raw/derived results and local archive retrieval pending.


## 2026-11-04 00:24UTC — physical spectral follow-up P0/P1/P2 accepted

[Run/Code/Inference/Decision] `decoded_physical_followup_20261104.md` and compact
`evidence/decoded_physical_followup_20261104/` supersede the running entry.
Six repeats: legacycross-logitmax2.42439985 vscontrolled5.57899475e-5; all controlled
repeatgates pass. Legacyordinaryfull/fullRMS1.16168e-5 also fails old1e-5 gate,
so V5detachment failure did not isolate detachment; revertedoptimization staysoff.
P1same-state all96/96pass, mincos.995611972, H8/fullnormratio .999096588–1.004202485
on8stage-disjoint IDs×Gaussian/Background/Shear/LiDAR s5,seed0,B2. Controlled
diagnostic median2.961973s vslegacy2.654118s(+11.60%), peak4336.5571MiB vs21756.4458MiB;
not a deployment-speed result. Science326.766s<immutable3300s;7GPUbundlesaccepted.

CPU P2V1(source6996d50) failed reconstructed-GPUF1e-6gate; preserved60-rowpartial.
V2(source644bcfa) directlyuses2archivedGPUF conditions afterrawhash/firstlosschecks,
retainsbothfailedCPUreconstructiongates, uses30otherCPUmetricconditions withscalar
checks only. V2complete_with_reconstruction_mismatch:64/64spectraldecrease,42/64
clean-CDincrease=1/4archivedF+41/60CPUmetricrows; noovershoot. ActualGPUF Gaussian
ID459terminal ΔL−3.09883966e-4/ΔcleanCD+1.97699086e-5 independently recomputed using
brute-forceNN. Objectivebiascounterexample, notsampler/accuracyproof; eightobjects
are not64independentsamples. Bothpermutationcontrols/exactquadratic gatespassed.

Rawpackage163569211bytes SHA0f3fceb1aed50c0d23023a389439abf83955eec4174f45e11f2ba498b882e0e1
Drive/local CRC/SHA/source248/native6/cache/normalization/prediction/CSV/trajectory
acceptancepassed. Researchmarker-plusJSON causedlocalexact-markerfailure; subsequent
CPUcollectorvalidatedcompleteon-diskstate and emittedexactcompletionmarker, nojobrerun.
No applied arms, weightfit, benchmarkexpansion or defaultpromotion. Remaining: final
derivedarchive/publicationchecks; runtime+monitor97932preserved, nocloseauthorization.


[Code/Run] 2026-11-04 00:27UTC publication: necessary19-file source/evidence
diff from51d3465 integrated and normallypushed as45fad1db612f55dd9d3a488e353039bd56e7fb55
toorigin/thesis-integration. Cleanintegrated500CPUtests/1skip39.889s;whitespaceclean.
Raw/operator/native/cache/weights/unrelatedmain-worktreeedits excludedfromGitandpreserved.
Derived137396bytes/SHA256ddfb569fadf162d13db31c0e082309616861a05b74db3c278fb41c90fce6f16f
Driveverified, includingV1negativeandV2mixed-originCPUreports/source/tests/streams.
FinalsameVMA100audit00:26:41UTC noownedresearchworker;raw+derivedhashverified,
exactfinalmarkeraccepted. Runtime+monitor97932remainopen;nocloseauthorization.
Nextworkisgatedcontrolledspeed/correspondence-anchorisolation,notanewrunhere.


## 2026-11-04 — applied decoded physical accuracy phase prepared

[Code/Open] User continuation authorizes next bounded GPU tests. Frozen protocol in `decoded_physical_accuracy_20261104.md`:32 stage-disjoint development objects/all15/seed0, four arms control/live0/full/H8, lambda802.5000841164167; whole phase estimate30–45min/hard55min. Sourcecdbdfb1 expands only driver choices;10 focused CPUtests pass, independent parser review passes. Same owned A100 canonical setup/CPU deployment passed; assetmanifest05b6fcde7c6982954594bec34fd6bd7d62b8b020f86129d2d8d16fafd8c0363c, overlaya85a5c794ddf8003ba7302c153f98c9381deb18188bc75f6f255e65209f0ebdb. Local `result/preparation/gsd_physical_accuracy_20261104/`, Drive `thesis/result/gsd_physical_accuracy_20261104`. No new GPU outcome at this entry. Next gate technicalcontrol/live0 equivalence, then prebuiltpairedcaches/main; no coefficient tuning or final benchmark claim.


## 2026-11-04 08:35UTC — applied physical/H8 raw acceptance; no gain, zero-control gate failure

[Run/Code/Inference/Open] Frozen protocol/results: `decoded_physical_accuracy_20261104.md`. Sourcecdbdfb1, analyzerbd335d8; ownA100 `tta-gsd-physical-spectral-a100-20261103-r1`, sameverifiednative/checkpoints.32developmentIDs/all15/seed0/B2, full/H8lambda802.5000841164167, SCD+PM baseline. All4technical+16main complete, science2497.5627s(41.626min)<55mincap, no retry/retuning. Raw598124006bytes/SHA25848ee32f6fab40dd2b58e5b428ed61f78da3a0899f92c3038e291bb81b3111; local `result/preparation/gsd_physical_accuracy_20261104/`, Drive `thesis/result/gsd_physical_accuracy_20261104/accuracy_raw_package.zip`. All20bundles/964B2cases/241actualcaches/248source/6ELFpayloads independentlyaccepted.

PMcontrol/live0/full/H8=313/315/313/312 of480. Full−live0−.4167ppCI[-1.6667,+.8333];H8−live0−.625ppCI[-1.6667,+.4167]. H8/full PMpredictionsagree468/480, terminal448/480; equal/similaraccuracy is not equivalentpredictions. H8 reconstruction11.66%belowfull, graph+reconstruction9.30%aboveoperationalcontrol; workerwall20.10%abovecontrol. Warmcachepilotcosts, no deploymentclaim. Commonpreparation42.10s outer; graphpeakunmeasured.

All240physicalFhashtriplesmatch, but zero-control numericalgatefails45/240B2cases including16/16Background: worstlogit3.3738575,RMS1.1059471, firstdecodedRMS.07278594. TwoPMclasschanges withzero guidance produce+.4167pp. Firstcleanlatenthashesalreadydiffer240/240beforedecoderprobe, whiledecoderstylehashesmatch; magnitude/kernelcauseunresolved. Thusold2-IDGaussianP0success is not a general stabilityguarantee. Thresholds unchanged; rawintegrityaccepted separatelyfromfailedscientificgate. Keepbaseline/defaults; nextprioritysame-observerzero repeats/earliestboundarynative traces, thenanchor/correspondence. No furtherGPUrunstarted. CPU507tests/1skip; final16affectedtests pass incleanintegration. Runtime/monitor remainopen.


## 2026-11-04 — same-observer zero repeats

[Run/Inference/Open] `gsd_zero_repeat_20261104.md`:12freshprocesses,Gaussian44/91andBackground495/512,control/live0each3,seed0/B2/controlledbackend/exactoldcaches/sourcecdbdfb1. Wholephase408.1089s<15mincap. Gaussianwithin3/3each/cross9/9pass; Backgroundwithin0/3each/cross0/9pass. WorstBGcontrol/controllogit2.01245,live/live2.34964; firstdecodedRMS.03938/.01018. No PMpredictionchanges inthese selected repeats. Sameobserverfailure falsifies explanation requiring observer switch or physical guidance; kernelcauseunresolved. Native/sampling trace neededbeforeanchoraccuracytest. Raw134240759bytes/SHA6f03abf056d98bdcde817e7a800f2b150a1104ee2e5ac2bf602a71035a6c4e01 at `result/preparation/gsd_zero_repeat_20261104/`, Drive `thesis/result/gsd_zero_repeat_20261104/zero_repeat_raw.zip`; allmembers/12bundles/native/cachechecksaccepted. No production code change.


## 2026-11-04 13:09UTC — user-requested runtime closure

[User report/Run] User: “Colab oturumunu sonlandır”. Stopped owned `tta-gsd-physical-spectral-a100-20261103-r1` via CLI, confirmed terminated and absent from server inventory. Monitor34871 and stalled liveness CLI75359 stopped/absent. No research worker active; all prior raw/derived local/Drive backups already verified. This supersedes prior runtime-retained status; no science result changed.


## 2026-11-05 — Reencode test records and runtime observation reconciled

[Run/Code/Decision/Open] User requests knowledge-only publication. Existing accepted original N3 and replay N3/5/8 results remain unchanged: same64exposed/all15/s5/seed0/Point-MAE; first PM60.520833%, second replay57.916667/56.562500/55.312500%, pooled59.895833/59.375000/59.479167. Prior original N3 PM58.020833 is retained separately. Clean-z MSE−5.140506% is a bridge/posthoc diagnostic, not an accuracy gain or further z cleaning by longer second chains. No baseline promotion/new experiment. Results were already integrated at f9cfa1e; final2,480,991-byte source/report capsule and60members were Drive-roundtrip verified onNov1, local SHA rechecked now.

The previously unrecorded user-requested Nov1 kernel probe exited1/session-not-found; subsequent server inventory exited0/no-active-sessions. Expected marker absent; cause unknown, no runtime teardown command by this agent. Conversation-observed output is explicitly labelled as transcription in compact evidence, not reconstructed raw log. Earlier live-assignment statements are superseded for reencode-r1 only; unrelated later runtimes/closure records are preserved. [Results, final receipts and dated status](lion_reencode_depth_results_20261101.md). This publication selects knowledge/compact receipts only; source, tests, raw/cache/weights, user and peer edits excluded.

### 2026-11-05 17:47UTC — tamamlanmış spectral-z testlerinin knowledge envanteri

[Code/Run record] Kullanıcının knowledge yayın isteği üzerine 1 Kasım çalışmasının
kapsamı mevcut origin/thesis-integration kayıtları ve arşivlenmiş faz kabul
JSON’larıyla uzlaştırıldı. [Sonuç raporuna](scdh_spectralz_results_20261101.md)
teknik4, kalibrasyon1, A22, B8, C9 ve timing8 koşullarının içerik/kapsam/kabul
tablosu eklendi; README bağlantısı bu envanteri işaret ediyor. Toplam52 koşulda
51 kabul/1unavailable, ayrıca eski başarısız C0 ile53slot ZIP ve232paired cache
kaydı korunur. Development CSV30satır/1unavailable; confirmation CSV9satır ve
SCD3778, spectral3777, off3772 doğru/5760 toplamları mevcut JSON ile doğrulandı.
Yeni deney veya ölçüm yok; önceki null sonuç ve katsayı seçimi değişmedi.
Özgün sonuç/kapanış yayını daf37a4 güncel geçmişte mevcut. İlk denetim tabanı
9e18bc7; eşzamanlı reencode/handoff kayıtları içeren c41cbcd üzerine uzlaştırıldı.
Bu takip işi
`docs/scdh-spectralz-knowledge-sync-20261105` branch’inde yalnız knowledge
Markdown dosyalarını kapsar; sonraki agent bulguları ve kullanıcı değişiklikleri
korunur. Kontrol: faz sayıları/CSV-JSON tutarlılığı, yerel rapor bağlantıları,
knowledge-only staged diff ve whitespace doğrulaması. Normal integration push
kullanıcının mevcut talimatıyla yapılır.

[Code/Publication] Bu knowledge güncellemesi normal push ile
`d55247a845bace71282edf8f530682a85b41fdcd` olarak origin/thesis-integration
üzerinde doğrulandı; eşzamanlı c41cbcd kayıtları korundu.

## 2026-11-05 — PM hard-lowband halfmix CPU implementation; GPU allocation blocked

[Code/CPU/Open] On independent `research/gsd-lowband-halfmix-20261105` from
d5869c2, opt-in true hard M100/M200 plus clean-PM-only half-SCD mixing and
actual gamma/eta update-norm probes are implemented.514 CPUtests/1skip and
independent68focused tests pass; normal8/Background35 combined positive-weight
probe-on/off update equality and one joint backward per step pass. Every hard
batch exports selected basis/support/rank/F hashes; full eigh remains.
[Protocol, exact selection, code limits and continuation](gsd_lowband_halfmix_study_20261105.md).

[Run/Open] A100HighRAM r1 allocation503ServiceUnavailable; A100Standard r2/r3
precondition-refused. User-requested standardA100r4 also refused18:16UTC.
No owned assignment/monitor/setup/scienceGPU, alpha or
accuracy result. Three observed peer runtimes remain untouched. Local
`result/preparation/gsd_lowband_halfmix_20261105/` retains wrappers/tests/IDs;
Drive backup cannot be claimed without a runtime.16new development IDs and
4disjoint label-free calibration IDs are frozen, not a completed GPU experiment.
Previous numerical instability/negative results stand. Next: own A100 allocation,
canonical10/strictCPU, original numerical gates,24ratios/M freeze, five-arm
bounded paired pilot, independent acceptance and Drive/local archives.

[User report/Decision] User subsequently directs code preparation only until
they report a free session. All new allocation/setup/GPU attempts are now
held; no background retry queue or owned runtime/monitor exists.

## 2026-11-05 — H5 reliability and baseline native trace CPU preparation; fresh runtime Drive gate

[Code/CPU/Run/Open] H5 phase1 is frozen on8exposedmechanismIDs/fourcorruptions/3freshprocessrepeats/seed0/B2, no appliedq or new accuracy selection. Opt-in snapshots reuse4existingPMdecodes and archive actualGPU eigensystems after baseline timing; CPU analysis freezes common-basis features before clean-set oracle lookup and uses identical comparative row masks. H5 suite517tests/1skip; separate opt-in prior/SCD/update trace suite521tests/1skip, independent40focused tests. Native/actual archive validation remains unrun. [Protocol/current continuation](h5_reliability_study_20261105.md), [H1–H8 remaining matrix](gsd_comprehensive_test_matrix_20261105.md), [compact source/package/setup receipt](evidence/h5_reliability_20261105/cpu_preparation.json).

[Run/Open] H5r3 disappeared during canonicalsetup4, causeunknown, no research capture or agent teardown. Recoveryr4HighRAM/A10080GB cell1/reconnect and Python3.8proof pass; cell2 solely known deferredfastrlock fails. CorrectCLI drvemount now waits new-VM human Google account consent; setup3–10/deployment/scienceGPU remain pending. No GPU research permission is missing: latest user explicitly authorizes comprehensive sequential tests and own-runtime closure only after tests/verifiedarchives. Ownedr4 remains assigned; peers untouched. Frozenoverlay693404bytes/SHA99cd1bcf…3ee57 and operator694435bytes/SHA482cf07d…ec3f88 are localprepared evidence, not Drive/GPU completion. Preserve accepted spectral-z/physical/H8null results and peer halfmix CPU/user-hold scope.

## 2026-11-05/06 — comprehensive GSD campaign completed with negative advancement decisions

[Run/CPU/Code/Inference/Decision] Question: can GSD-inspired guidance combine useful physical/latent directions with cheaper exact loss? Ownr4 `tta-gsd-h5-reliability-a100-20261105-r4`, endpoint`gpu-a100-hm-euw4a0-2rsp767om7kzr`, actualA10080GB. User explicitly authorized whole sequential campaign and ownclosure after completed tests/verified archives. Canonical10-cellsetup/all15checks passed; only knowncell2fastrlock failure was user-deferred. Scientific sources H5b766e61/99cd1b…ee57 and supplemental72e0eb4/809573…b713, separate operator bytes pinned; native files not rebuilt between science phases.

[Run/CPU] Three H5 zero-weight8-ID/four-corruption repeats: all three native repeat pairs fail; combined frozen AUROC.271341 with2000whole8-IDcluster95%CI[.137627,.386096], both required paired-superiority gates fail. H5 NOT_ADVANCED, no score inversion/q application/tuning. H0 six fresh trace runs locate first numeric drift in loop1 prior output beforeSCD/backward/decoder. Exact-input/full-cache-RNG six-forward witness reproduces drift in sameprocess; earliest covered exact-input module output is voxelization feature, while coordinates agree. FP32 atomic averaging is a code-consistent hypothesis, not unique compiled-kernel causality or repair.

[Run/CPU] Shared-state four-ID H1/H2/H3/H6/H7 diagnostics:16B2states,128B2perturbations; H2strongoperator drift/H3decoder band mixing above sampled repeat floor. C jointFD3/15pass,12fail/unresolved,1otherstateblocked beforeFD; no epsilon/gate change.66/224 B2 clouds available. On matched three states/four original objects every nonzero arm has identical correct indicators,4/6 at both fixed fractions. Geometry/margins mixed; no conditionalaccuracyadvance. H4 fourcorruption K8/16/32 actualsamegraphs; K16/32 losses32/32pass but gradients0/32pass at1e-6; cached sparse VJP slower despite faster setup. Native U/L discrepancy dominates truncation, no wrong-backward proof. H8 prior96/96direction/null32-IDall15 evidence reused, no broad rerun.

[Code/CPU] Narrow validation repairs retain rawq/U/order/tolerances and sourceSHA enforcement. Clean isolated integration807tests pass/2skip49.60s; peer lowband implementation/guards and findings preserved. [Final result](gsd_comprehensive_results_20261106.md), [18actualDrive/localarchives,2,564,493,011bytes](evidence/gsd_comprehensive_20261106/artifacts.json), [testlogSHA](evidence/gsd_comprehensive_20261106/integration_validation.json). Falsifier for future work: object-disjoint clean-free candidate with stable numerical controls and frozen applied PMaccuracy/cost superiority. Such evidence is not supplied by these exposed4/8object diagnostics. Runtime closure pending final derived backup/publication, not inferred from idle or setup success.

[Run/Publication] 2026-11-05 22:04UTC closure: science published b8783f3, final3,240,045byte/195file Drive roundtrip verified, own monitor53240 stopped and onlyownr4 explicitly terminated; server inventory no active sessions. Scientific-results completion/closedruntime supersedes the preceding pending-closure line. [Closure](evidence/gsd_comprehensive_20261106/closure.json).


## 2026-11-07 — publication readiness and TEDM attribution review

[Paper/Code/Run/Inference/Open] Reviewed latest shared a9b807a instead of stale local5d0b89b. [Assessment](publication_readiness_20261107.md) reconciles completed component/seed/ModelNet studies, current N8 Chamfer+PM baseline and Nov6 negative spectral diagnostics. Accepted report values were reused, not newly inferred or all-raw revalidated. TEDM section4/Eqs8–9 establishes timestep-prediction aggregation precedent; independent local proposal does not establish first invention. Correct attribution and incremental scientific contribution are distinct questions. Generic PM alone is weak algorithmic novelty; current evidence does not establish spectral superiority. Recommend a thesis/empirical paper around matched trajectory readout, cost, transfer and spectral limits; no acceptance guarantee. Priority: existing-logit mechanism/baseline analysis, compute-matched controls and frozen full/unseen confirmation. Native repeat floors, historical test exposure, Background-name routing and peer halfmix still pending are explicit. No GPU/runtime/default changes. Falsifier: reproducible new same-host spectral superiority, a closer prior method, or failed frozen out-of-sample PM/cost results changes the corresponding recommendation.

## 2026-11-07 — user-requested full-session test inventory and unfinished-work accounting

[User report/Run/CPU/Code/Inference/Open] User requested that the conversation's step-by-step findings be saved and pushed. Reconciled latest `origin/thesis-integration@ecba1e4`, retaining the later publication-readiness/TEDM assessment and all peer history. [New inventory](gsd_session_test_inventory_20261107.md) connects the twelve Nov3–6 stages and source reports: GFT/code/synthetic checks; physical decoder FD; H8 and rejectedV5; backendP0;96/96P1 plus qualified mixed-originP2;32-ID/all15/seed0 full-PM pilot;12same-observer repeats;H5;H2/H3;shared directions/readouts;H4;exact-RNG voxelization localization. It explicitly separates480-per-arm trajectory results from4/6single-update readouts and H5AUROC from classifier accuracy. No evidence supports simultaneous accuracy/speed improvement; no universal impossibility or unique-kernel cause is claimed.

[Decision/Open] Added a single current register for unrun halfmix GPU/setup/calibration/pilot, appliedH5/object-disjoint validation, actual graph refresh, wideH6/H7, eigenfree end-to-end, V5threeapplied/timing arms, alternativeanchor/correspondence, feature/style perturbations, deterministicvoxelization and full/multi-seed confirmation. These are NOT_RUN/NOT_ADVANCED or open questions, not failed accuracy experiments. Existing failedV1 analysts were repaired with original scientific gates preserved; nativeF1e-6/V5 failures remain failed. Updated README/open-questions/result reading order. Reused accepted raw/metric/source/807pass2skip and closure records; did not rerun experiments or raw acceptance. Documentation-only check: local links, reported count/percentage consistency and diff whitespace; temporary wrappers/raw arrays/weights/CPUvenv remain excluded. Scientific falsifiers and published negative/null outcomes remain those in the source reports.

## 2026-11-07 — guidance/LION literature and recovered fourth-channel test

[Paper/Code/Inference/Open] [Focused report](guidance_lion_candidates_20261107.md) reviews shared ecba1e4, original LION code and ten primary-source mechanisms. Historical53ba252 `use_4d_gft` changes the XYZ-graph signal to XYZ+feature and adds live spectral feature fidelity, with changed mean reduction. [User report/Open] The user recalls failure; a uniquely matched archived numerical receipt was not recovered. Feature is already active in current prior/decoder and can receive indirect SCD gradients.

[Inference/Decision] First speed hypothesis: analytic symmetric-trimmed clean-latent Chamfer correction between occasional full backward steps; it differs from old sparse-zero but loses feature/style coupling on cheap steps. Second hypothesis: feature-assisted geometric correspondence rather than feature-value preservation; test signal versus shuffled/constant features first. A third feature-only causal-PM semantic correction is higher risk. CloudFixer/Guess & Guide/Piecewise Guidance and RPM-Net/SeaLion/Readout Guidance limit generic novelty claims. Prior cap/gradient-forecast ideas are explicitly not new here.

[Run/CPU] Synthetic200case algebra witness checks a quadratic proximal surrogate only; no LION/CUDA/native parity, accuracy or speed evidence. Exact parent/source, constraints, controls, suggested pilot/confirmation and falsifiers are in the report. No result/ inference bundle exists because no model was run. Baseline/current policy and peer halfmix hold remain unchanged. This branch integrates only necessary knowledge and compact synthetic evidence; dirty original checkout, runtime operations and all production changes are excluded. Verification: documentation links, JSON and diff hygiene; no production test suite needed. Falsifiers: no feature advantage over shuffled control, no hybrid improvement over matched sparse-zero accuracy/cost, or a closer equivalent prior method.

## 2026-11-07 — Publish standalone Nov4–5 GSD/LION mechanism evidence

[User report/Run/Code/Inference/Open] User requests knowledge integration/push after a complete test-by-test explanation. Source research/gsd-physical-followup-20261104@acf78fb; latest target before reconciliation origin/thesis-integration@ecba1e4. [Inventory/status](gsd_hypotheses_test_inventory_20261107.md), [results](gsd_hypotheses_results_20261105.md), [literature](gsd_lion_spectral_literature_20261104.md). Local H1anchor/H2surface/H3proximal/H4lift are distinct from later comprehensive H0–H8 labels. Preserve Nov6 findings and Nov7 publication-readiness assessment.

[Run] Eight exposed objects/all15/seeds0–2,360primary+32noise-probe states/group;38accepted main raw packages. H1 reconstructed−raw CD+2.711e-6,95%8-object-cluster interval[-1.458e-5,+1.904e-5]; H2 robust−raw−5.332e-5,interval[-1.704e-4,+4.685e-5]. Neither establishes superiority. H3 graph1−graph0+3.859e-5,interval[+1.002e-5,+7.011e-5], despite784converged solves/frozen-Huber descent. H4median relative lift error149.8%/61.4% at rho.001/.01; actual DDIM including terminal passes, actual decoded geometry loses benefit versus ideal physical targets. All intervals conditional on this small cohort; no heldout/accuracy/speed claim.

[Run/Code]109supplement records include field-dependent transfer, permutation and coherent-wrong-anchor controls;56component timing records distinguish dense F construction51.89ms from cached F application.095ms and PCG1~6.11ms. No whole-SCD speed ratio. CPU matrix-free/gradient/Huber/spectral/DDIM/toy-lift witnesses retained. Exact VJP FAILED in preparation eval PVCNN; central finite difference is not its completion. Some supplemental intermediate arrays and lost A-r3 unsealed state/setup-console logs are unavailable. API/launcher failures, initial analyzer and all negative/null outcomes preserved.

[Run] Raw/source/derived Drive/local receipts and source/data/native/checkpoint identities retained. A-r3 unexpected loss recovered through owned B-r8; only missing fixed conditions completed. Both owned sessions absent and own monitor stopped at Nov5 closure. This is a dated lifecycle record, not a Nov7 peer-status assertion. No new Colab/GPU work in this integration. Operational Chamfer+PM baseline unchanged. Full standalone trajectory/classifier/B1+B32 comparison and disjoint validation remain unstarted; later Nov6 small same-state readouts are separate evidence.

[Code/Decision] Publication reconciled onto incoming origin/thesis-integration@5968a86 after96e51ad full-session inventory and5968a86guidance/4D-history notes arrived. Both append-only shared findings/question sections retained; general inventory now distinguishes completed standalone frozen-anchor/robust-surface tests from still-unrun applied accuracy. No peer production/runtime edits.


## 2026-11-07 — Lowband halfmix technical gates and frozen calibration

[Run] Own standardA100 setup passed all ten split cells, except only the known
user-deferred cell2fastrlock pip failure. Source d6761c8 overlay SHA9dcf49ecb2e48d0d5e61331c70837a10978f90c9b0680d5610d9eed92acd86f8;
asset manifest SHA51847c0330191bdef2ef84b37df92d83a1b08915729dd2f0a290ff05daa93021.
126paired caches prepared and Drive verified. Full-decoder FD passed M100/200;
Gaussian repeated controls all passed; Background within-control/within-live/cross
all failed, max logit3.4207287. Numerical instability is not solved.
Actual update-norm medians frozen alpha1004433.612924010353,alpha2004321.537946627087,
24ratios/M, no label/clean-data calibration. Five-arm16-ID/all15pilot is running;
no accepted pilot accuracy claim yet. User authorizes necessary GPU tests without
further permission and requests phase-by-phase knowledge updates.
See [current study record](gsd_lowband_halfmix_study_20261105.md) for receipts,
fixed gates, timings, destinations and pending final raw/local acceptance.


## 2026-11-07 — PM hard-lowband halfmix completed; attribution failed

[Run/Inference] [Final study](gsd_lowband_halfmix_results_20261107.md):33accepted
sealedruns/632B2cases,126common+10freshcaches,504basischecks; science40.33min.
16newdevelopmentIDs/all15/s5/seed0/B2. PM operational165/240(68.75%),live0164,
half0169(70.4167%),M100171(71.25%),M200166(69.1667%). Alpha1004433.612924,
alpha2004321.537947 frozen from24label/clean-free actual-update ratios/M.
M100-vs-half0+0.8333pp,conditional16objectCI[-.8333,2.5]; M200-vs-half0-1.25pp,
CI[-2.9167,.4167]. Native zero-guidance gate fails30/120pilotB2cases across13
corruptions, including Background; thresholds unchanged, no deterministic repair.
M100/M200 graph+reconstruction+22.99%/+22.93% vs operational. No established
joint gain or default promotion. Raw2,329,149,449bytes/SHAe2f2e4c4025fc4b7a64b25b08504760432a3ffdbcfa64ee1594101c1712d1898
Drive/localverified; source/native/cache/PM-terminal recount complete. Negative
and failed numerical outcomes preserved. Own standardA100/solemonitor91825remain
live; no teardown authorization. Derived/publication receipts follow in finalnote.


[Run, Nov7 publication] Lowband halfmix accepted results and compact evidence
published as`ab56a007fad95ce806cf68c50f7067a2c1ee6bd7`; derived402,060byte/SHA61583a1d613837eb711cd51b10b759ef316ec923671cddfb8bf113ab3e4c2bc8
verified via actual Drive download. Clean integration807tests/2skip/500subtests
and identical33run recount passed. Final metadata/CSV LF normalization preserves
all75CSVrows and immutable raw bytes. Own runtime remains live.


### 2026-11-07 10:34 UTC — LION guidance pilot preparation
[User report/Code/CPU/Run/Open] User authorizes all necessary sequential GPU tests without repeat permission. New own A10080GB canonical cells1–4 verified (cell2 known fastrlock exception only), cell5 running; no scienceGPU. Independent review repairs and813pass/2skip CPU suite recorded in [pilot execution](lion_guidance_pilot_20261107.md). Peer runtime protected; native gates/A/B/C/raw acceptance remain pending.


### 2026-11-07 10:54 UTC — LION native setup recovery
[Run/Failure/Recovery/Open] New A100 runtime canonical native5–8 built successfully according to completion files; cell8 lost final CLI stream. No native rebuild or runtime restart: process inventory and independent marker verification recovered completion, with final native validation still required atcell10. Cell9 data preparation active. Exact limitation and source-v2 freeze in [pilot note](lion_guidance_pilot_20261107.md). No scientific gain measured.


### 2026-11-07 10:59 UTC — first LION guidance technical GPU phase
[Run/Open] Canonical setup verifier passed nativeGPU/data/checkpoints on own A10080GB; source-v2 deployed with strict CPU load and pinned native provenance. `20261107T105912Z_technical` launched paired sampler/semantic-zero repeats and unlabeled proximal calibration. No accuracy/contribution result yet. [Protocol and exact hashes](lion_guidance_pilot_20261107.md).


### 2026-11-07 11:03 UTC — LION technical repeat gate failed; readout gate passed
[Run/CPU/Inference/Decision]97.316s technical runner,45.3MB Drive/local raw SHA verified and independently recounted. Sampler5/8cases pass; both Background cases and one Gaussian case fail, including original self-repeat and a PM correctness change in experimental repeats. Semantic-zero frozen-readout8/8pass. tau.1 calibrated label-free. A/B continuation narrowed to Density+Occlusion with per-case full repeats; C remains conditional on first shared frozen trajectory/all4. Failed pilot cases will not be excluded to manufacture a gain; advancing candidates require own repeats. [Exact evidence and amended scope](lion_guidance_pilot_20261107.md).


### 2026-11-07 11:09 UTC — A cheap latent Chamfer pilot
[Run/CPU/Inference/Open] All6arms22/32 correct, no corrected/harmed cases versusfull.14/16numerical repeat gates pass;2Density failures retained. Lower descriptive compute cost cannot establish joint accuracy-preserving speedup. Hybrid does not improve over sparse at this pilot setting. No population equivalence from degenerate[0,0] bootstrap. Raw46.0MB Drive/local accepted; B matching pilot now running. [Full record](lion_guidance_pilot_20261107.md).


### 2026-11-07 11:15 UTC — B feature correspondence pilot
[Run/CPU/Inference] All6arms22/32; no feature advantage over geometry/shuffle. Native repeat11/16pass;5failures retained. Archived-tensor CPUfloat64 diagnostic changes≈25–28%matches, so no-accuracy-effect is not simply an inactive mechanism; no correct-correspondence proof. Raw46.0MB Drive/local accepted. C conditional readout pilot running. [Evidence and limitations](lion_guidance_pilot_20261107.md).


### 2026-11-07 11:24 UTC — LION A/B/C scoped study completed
[Run/CPU/Inference/Decision] C all6arms48/64;32/32zero-readout native gates pass. Feature191/192accepted, teacherCE155/191decreases, no final class change. All-channel0/192accepted, so no channel-superiority inference. Four raw ZIPs463.4MB plus6.47MB full-source/7native supplement accepted Drive/local; independent review confirms counts/controls.815CPUtests/2skip/500subtests. No candidate met progression gates; candidate-repeat/warmed/full256×3/cross-head NOT_ADVANCED. Existing defaults retained and own runtime remains live, peer protected. [Final report](lion_guidance_pilot_results_20261107.md), [execution](lion_guidance_pilot_20261107.md).

### 2026-11-07 16:20UTC — [Run/CPU/User report/Open] full lowband confirmation

See [study](gsd_lowband_full_study_20261107.md). New benchmark opt-in CPU suite
817passed/2skipped/533subtests. Four real technical jobs and15actual caches
accepted; source/native/model/PM/CSV/basis checks pass; repeated-control numeric
gate remains failed. Full2468/all15/s5/seed0/B2 three-arm run started in own
`tta-gsd-lowband-halfmix-a100-20261107-r1`;30–40h wholephase estimate authorized
by user's explicit all-tests continuation. Operator/source hashes and raw
technical Drive/local archive receipts in study/evidence. No full accuracy yet.
Next: finish39shards/117inference, validate all37,020pairs per arm, apply frozen
>=1pp/positive95%pairedCI gate before independent dataset/source execution.

### 2026-11-07 — [Code/CPU/Open] conditional Scan singleton boundary

[Conditional design](gsd_lowband_scan_conditional_20261107.md): opt-in Scan581/
15classes, true finalB1 and separate pinned asset receipt; ModelNet defaults and
running snapshot preserved.822CPUtests/2skip; independent review passed focused
35tests/72subtests, no concrete blocker. CalibrationIDs39,146,201,273 frozen
withoutlabels; actual calibration/Scan checkpoint strictload/nativeGPU remain
unrun until fullModelNet >=1pp and positive95%pairedCI gate. No external result.

### 2026-11-07 16:35UTC — [Run/CPU/Open] first full control accepted

[Full study](gsd_lowband_full_study_20261107.md):64IDs/all15 operationalSCD
480B2cases completed764.23s;125,858,027byteDrive/MacZIPaccepted, exactSHAin
study. Half0running/M100pending, no completepairedshard orfullcontrast.
Fullaggregator syntheticcoverage/gate/rawhash/timing checks and independent
reviewpass; actualpartial leavesgate null. Nativeinstabilityunresolved.

### 2026-11-07 17:13UTC — [Run/Inference/Open] first64-ID paired full shard

[Full study](gsd_lowband_full_study_20261107.md):629/960operational,619half0,
621M100. M100-operational-0.8333pp(CI[-1.9792,.3125]);versushalf0+.2083pp
(CI[-.9375,1.3542]). Negative interim retained;64/2468objects and1seed/native
instability do not support a full conclusion. All3rawarchives/source/native/
actualcache/RNG/PM/basis guardsaccepted; partialanalysisDrive/MacSHAverified.
All39shardscontinueunchanged, externalgate remainsnulluntilfinalcoverage.

### 2026-11-07 18:39UTC — [Run/Failed/Open] full-study runtime loss

[Study/recovery](gsd_lowband_full_study_20261107.md): ownr1assignmentlost;
3cache+8inferencearchivesaccepted/preserved,2completepairedshards. Lost
shard002_half0last93/480; partialcaseprogressisnotcompleteaccuracy.
Sameoriginal48hclock/source/e2manifest/FB12alpha; acceptedjobsnotrerun.
OwnnewStandardA10040r2allocated,canonicalcell1/Conda/Python3.8verified;
onlyknowncell2fastrlockdeferred. Driveuserconsentpending,cells3–10notpassed.
Nopeer/runtimeclosureaction. CPUverifiedrecoveryZIPandrunbookpreserved;
actualnative/model/graphidentitygatesrequiredbeforecontinuation.


## 2026-11-07 — bounded quarter-test screen replaces long B2 continuation

[User decision/CPU/Run/Open] See [protocol and evidence](gsd_lowband_quarter_fast_20261107.md).
The new screen fixes617/2468 ModelNet40-C official test IDs without labels,
all15 corruptions/severity5/seed0, operational SCD/half0/hardM100. Four hours
covers the new allocation through archiving; throughput/memory determine one
common batch, then actual local/style update norms determine frozen alpha.
Old B2 accuracy and alpha are excluded from this new comparison. Source918780b
adds opt-in batches2/4/8/16/32/64, true tails and optional dense archive export;
the full target, complete eigenspaces and numerical gates are unchanged.
826 tests plus562 subtests pass,2 skipped; independent review found no blocker.
Integrated focused29 tests plus84 subtests pass; published e1d445f. Evidence:
result/preparation/gsd_lowband_quarter_fast_20261107/batch1_cpu_verification.json.
Own runtime tta-gsd-quarter-fast-a100-20261107-r3 reports A10080GB; canonical
setup underway. This establishes CPU compatibility, not throughput or accuracy.
Falsifier: no positive M100-minus-SCD PM difference on completed617 stops further
accuracy expansion; positive CI spanning zero stays inconclusive. Native-repeat
instability remains unresolved. Old Standard r2 closure was explicitly authorized;
peer High-RAM session is untouched. Current runtime remains live.


## 2026-11-07 21:22UTC — quarter setup connection failure; WAIT_USER

[Run/Failed/User decision/Open] [Incident](gsd_lowband_quarter_fast_20261107.md).
Canonical8 native GPU smoke and9 dataset CRC/extraction passed; cell10 submission
lost CLI connection without a completion marker. Remote execution is unknown;
no claim of VM termination or successful full setup. Explicit user instruction
halts retries/recovery/new sessions and remote inspection until a new command.
Runtime not closed; peer untouched. No research deployment/profile/calibration
or617 screen yet. Exact local incident JSON and raw stream are preserved under
result/preparation/gsd_lowband_quarter_fast_20261107/. Four-hour clock stays
20:33:04UTC→00:33:04UTC; waiting does not reset it. No new accuracy evidence.


## 2026-11-08 — fresh quarter-screen allocation rejected

[User decision/Run/Failed/Open] User explicitly resumes with own stale-terminal
cleanup and one fresh runtime attempt. All exact owned stale process groups
were terminated and locally verified absent. Server inventory beforehand had
no active runtimes; no runtime teardown or peer modification occurred. New
High-RAM A100 r4 allocation failed with backend accelerator rejection; possible
quota/entitlement is the CLI diagnosis, not a verified root cause. No VM,
monitor, setup or research run. No fallback or automatic retry; WAIT_USER.
[Protocol continuity and raw paths](gsd_lowband_quarter_fast_retry_20261108.md).
No new accuracy, timing or method conclusion. Existing negative evidence kept.


## 2026-11-08 — authorized r5 retry allocated, canonical setup resumes

[User decision/Run/Open] [Current r5 record](gsd_lowband_quarter_fast_retry_r5_20261108.md).
After r4 rejection, explicit “Tekrar dene” authorized one new attempt. High-RAM
A100 r5 was allocated; cell1 and same-VM reconnect passed, actual80GB verified.
Legitimate task-owned monitor ran before setup; serial Drive consent is now
pending with no competing kernel cell. New whole-attempt clock07:08:21→11:08:21UTC.
Fixed617 and64 nonoverlapping calibration IDs, all15/s5 and three matched arms
remain unchanged. Only output namespaces/clock/controller bindings retargeted;
no new accuracy or GPU feasibility result. Scientific source918780b remains.
Old r3/r4 negative records preserved, no peer operation or new runtime teardown.


## 2026-11-08 07:37UTC — r5 recurrent CLI connection loss; WAIT_USER

[Run/Failed/User decision/Open] [Exact state](gsd_lowband_quarter_fast_retry_r5_20261108.md).
Fresh A10080GB r5 passed Drive, Conda, CUDA-toolchain and EMD; Chamfer cell6
submission lost CLI connection with no exact completion marker. No VM-loss or
actual cell-execution conclusion. New allocation did not prevent observed CLI
error recurrence; no causal diagnosis established. Explicit user boundary halts
retries/recovery/new allocation/remote inspection until another command. Runtime
not closed, peer unchanged. All CPU retarget/test/source/raw evidence retained;
no profile, alpha calibration or617 accuracy result. Clock remains unchanged.


## 2026-11-08 — same-VM recovery audited, Chamfer completes

[User decision/Run/Code/Open] User explicitly authorizes continuation on live
r5. Read-only process/native-marker/GPU/Jupyter-state audit establishes both
kernels idle, no active build, and only prepare+EMD completed. Hung local CLI
stopped without VM interruption. Installed CLI supports per-process
REQUEST_TIMEOUT=60 for WS startup and silent prelude; --timeout alone governs
the requested cell. No global code patch, account change, autoreconnect or new
runtime. With this one configuration, cell6 Chamfer completed08:52:13UTC;
PointNet++ next. One successful retry does not prove the connection root cause
or resolve native numerical-repeat instability. [Current record](gsd_lowband_quarter_fast_retry_r5_20261108.md).
Original11:08:21UTC cap remains. No scientific profile/calibration/accuracy yet.

### 2026-11-08 11:04UTC — owned r6 Drive verified, setup continues

[Run/User decision/Open] User completed new-VM Drive account consent. Read-only
console verifies fuse.drive/project wheel, two idle kernels and no active
build; own r6 A10080 remains assigned. Sole monitor23310 now runs canonical
cell2 with local REQUEST_TIMEOUT60/scoped sleep guard. Global time window was
removed by user; finite617/all15/three-arm scientific and archive gates remain.
Source918780b; raw evidence result/preparation/gsd_lowband_quarter_fast_20261108_r6/.
No alpha or617 accuracy yet; next canonical2–10 then reviewed deployment. Peer
and unknown runtimes untouched. See gsd_lowband_quarter_comparison_r6_20261108.md.

### 2026-11-08 11:12UTC — r6 CPU fork sealed, setup exception bounded

[Code/CPU/Run/Open] R6 bootstrap/controller/consumer retarget independently
reviewed after fixing five stale R5 Drive constants before deployment.16core,
4initial-bootstrap,5native-preservation,33consumer checks and40-job simulation
pass; explicit old-budget/waiver binds only removal of global time cutoff.
All10 pinned inputs uploaded by ContentsAPI; no science execution. Canonical2
fails only on authorized fastrlock0.8.4; separate Python3.8/Drive check passes.
Actual runtime setup continues through serial3–10 markers. No fresh alpha or
617 result exists. Local PREP r6/cpu_verification.json and upload_receipts.jsonl;
operator143380B/e5fd72d1 and bootstrap9853B/13e43385, source918780b unchanged.
Decision: complete canonical setup then source/native Drive+Mac acceptance,
fresh calibration, FD/repeat/tail gates, fixed comparison. Peer untouched.

### 2026-11-08 11:45UTC — R6 setup and deployment accepted, fresh calibration starts

[Run/Code/Open] All canonical10 stages completed (only authorized cell2 fastrlock
deferral); actual final GPU/data/checkpoint verification pass. Mac proof9005B/
2b5bba70, source918780b/a62a7e, assets400/e3f280. Initialalias-aware deployment
completed11:45:30. Context8218583B/882e5879 and fresh-native6455290B/260c7e98
are Drive+Mac/CRC/memberSHA accepted,124 context files and all10 fresh+pinned
native files preserved. Local study result/modelnet40_c/lowband_quarter_fast/
20261108-105629_a10080_screen617_r6/. Fresh64/384 B32 calibration now begins;
no old alpha/cache and no617 accuracy. User removed global window; per-worker/
transport/science/archive gates retained. Next accept calibration then FD/repeats/
tail, fixed617/all15/three arms. See ownedR6 note for full SHAs/current actions.

### 2026-11-08 11:49UTC — fresh B32 alpha frozen and locally accepted

[Run/Open] R6 calibration completes:64disjointIDs/384 actual weighted local+style
ratios, alpha1004398.3843101977745. No labels/clean target/accuracy selection.
Cache22.1265s, norm job103.8195s. Raw142115354B/61c948f7 Drive+Mac accepted
(146direct+132recovered); freeze178240B/6f293cc4 independently validated.
Canonical result/modelnet40_c/lowband_quarter_fast/20261108-105629_a10080_screen617_r6/.
Technical FD/repeat/41tail/timing phase now starts; no617 accuracy yet. Alpha
immutable before benchmark. Native instability remains an explicit open gate.

### 2026-11-08 12:03UTC — R6 technical gates accepted, repeat instability persists

[Run/Accepted/Open] Technical raw431604836B/8d12f798 Drive+Mac accepted
(1220direct+1140recovered,13verifiedparts). Native local FD passes unchanged
.1relative/1e-5absolute tolerances; actual41tail[32,9] passes. RepeatsFAIL29/30
B32 batchcases: control-within0/6,live0-within0/6,cross1/18 pass. Original
.05maxlogit/.01checkpointRMS/1e-4firstdecodedRMS thresholds retained. SCD itself
is unstable; no solved-numerics or causal-GSD claim. Core secondsGaussian/BG:
control5.684696/16.624911,half010.914317/21.508307,M10011.439704/21.973138;
startup/postworker reported separately. Frozenalpha4398.3843101977745 unchanged.
Now fixed617/2468/all15/s5/seed0/three-arm descriptive screen with finite40jobs
and Drive+Mac acceptance beforeACK. Full raw and compact receipts at currentR6
canonical paths; no617 accuracy yet. User standing GPU permission/time waiver;
peer and unknown runtimes preserved.

### 2026-11-08 12:31:16 UTC — R6 first64 paired objects accepted;617 continues

[Run/Partial/Inference/Open] Current R6/918780b/B32/alpha4398.3843101977745;
64/2468test IDs(2.593%)/all15/s5/seed0,960predictions perarm. PM: SCD629=65.520833%,
half0623=64.895833%,M100631=65.729167%. M100-SCD+.208333pp, conditional
64object95%CI[-1.25,+1.666667]; M100-half0+.833333pp,CI[-.104167,+1.770833].
All4archives/ACKDrive+Mac accepted; livefilters/ranks100–257 match. Native repeat
failure29/30 persists; no causal/smallgain/generalization claim. Frozen617 scope
continues, no partial-result stop. Canonical currentR6derived/partial_064.json
and compactknowledge/evidence/gsd_lowband_quarter_fast_20261108_r6/partial_064.json.

### 2026-11-08 12:35UTC — R6 hard basis-loss acceptance failure

[Run/Failed/Open] shard001_half0 worker exit0/420.2177s; sealed957625938B
archivea51c70bd Drive-verified. CPU acceptance stops at independent physical
basis-loss absolute1e-6 gate; controller exits1, CLI0withoutmarker. No runtime
loss/connectionerror/OOM evidence. First64/all15/all3 remainaccepted(629/623/631
PMcorrect over960); secondcache accepted, half0rejected, no128pairedresult or
617completion. No newinference/retuning/thresholdrelaxation. Failedraw+journal/log
beingDrive+Mac preserved, exactcase diagnosis first. OwnGPU runtime andsole
monitor remainlive; idlelocalconsumer stopped after5goodarchives/ACK.
See currentR6 note and rejected/shard001_half0/ undercanonicalcurrentR6results.

### 2026-11-08 — exact FP32 comparator root cause, explicit v2 amendment proposed

[Run/CPU/Independent review/Open] Failedrawa51c... whole957625938B/CRC now
Drive+Mac preserved, noACK. OnlyBGbatch0001 fails v1: raw8.811872482299805
vsFP64basis8.81187358757228,error1.105272474e-6. All30witness/reference/basis
hashes match. FP64perobjectenergies→FP32terms→orderedFP32sum reproducesraw
exactly;90actualcases qualify1e-6same numeric threshold (max9.536743e-7).
Independentreview agrees comparator precision-contract mismatch dominates,
notunit/rank/scaleerror. Proposedvalidator-v2 changesacceptance ruleposthoc;
v1failure retained, neverrenamedpassed. No sampling/source918/assets e3/alpha/
cohort/native threshold change, noGPUretry. Red/green/adversarialCPUtests and
full90casev1/v2 replay+sealedsource/provenance/resume review precede use. Native
29/30repeatfailures remain. Compact basis_loss_failure_diagnosis.json and
basis_loss_root_cause.md undercurrentR6knowledgeevidence; fullCPUaudit in
rejected/shard001_half0/diagnostics_cpu_20261108T124719Z/.

### 2026-11-08 — validator-v2 CPU qualification complete; resume pending

[Code/CPU/Independent review/Open] Source7f08280327478B corrects independent
referencearithmeticonly, witholdFP64errors/legacyflag retained andnewfirstwitness/
dtypeguards.21focusedtests pass;859existingtests2skip/562subtests/7warnings;
full90spectral+30control+2cachearchives qualify uniformly. NoGPU/ACK/inference
sourcechange. Portablepublished-location21tests also pass afterincludingfixed
617manifestfixture. Newcode/noteunderknowledge/evidence/gsd_lowband_quarter_fast_20261108_r6_basis_fp32_v2/
andbasis_precision_validation_v2_20261108.md. Explicitposthocacceptancerule/set
change, notv1pass orsolvednativeinstability. Separatev2resume/ACKnamespace and
oldfailedstate preservation undergoingCPUchecks beforeanyGPUcontinuation.

### 2026-11-08 13:53–13:56 UTC — actual v2 archive admission; r6 resumes

[Run/CPU/Independent review/Open] All six completed job archives uniformly
revalidated; genuine file-only installer rehashed current Drive ZIPs before
six new v2 ACKs. Receipt9923B/d2a92a53 and original-v1 metadata snapshot
10121768B/5925dd4d downloaded and wholeSHA/CRC verified; Mac finalization also
rechecked all six raw files/full sidecars. Old v1 rejection/journal/source/
receipts/ACKs/parts remain immutable. New consumer16246 and monitor23310 now
drive the same r6 VM, explicit resume13:55:51UTC; first remaining GPU job is
shard001_M100. Six retained imports +34 remaining workers, no rerun of completed
jobs. Same source918/alpha4398.3843101977745/B32/617/all15/s5/seed0/native capsule;
whole-phase start remains1794135389 and no global cutoff by user instruction.
Compact actual receipts/amendment in current v2 knowledge evidence; raw/provenance
ZIPs remain Drive+Mac. Posthoc acceptance-rule change is explicit; v1 never passed,
native29/30 instability unresolved. No new paired accuracy or617 completion yet.

### 2026-11-08 14:09 UTC — R6 first128 complete paired objects

[Run/Partial/Inference/Open] Eight v2 receipts/two full shards accepted Drive+Mac.
128/2468 official test objects5.186386%, all15/s5/seed0/B32,1920 predictions/arm:
SCD1250=65.104167%,half01236=64.375%,M1001250=65.104167%. M100-SCD0pp,
object-cluster95%CI[-.885417,+.885417],24 corrected/24 harmed. M100-half0
+.729167pp,CI[.104167,1.354167]; this is no gain over operationalSCD and does
not replicate old16-ID+2.5pp. Native29/30 failures and posthoc-v2 amendment
remain explicit. Keep fixed617/all40 protocol; no partial stopping/tuning/pooling.
Thirdshard M100 runs. Raw957624316B/f4428f15 and122979901B/ac193533 accepted;
derived partial_128_v2.json in current compact evidence retains all projection
checks, original legacy failure, coverage/metrics/CI/pairing/timing identities.

### 2026-11-08 14:32 UTC — R6 first192 paired objects

[Run/Partial/Open] SCD1861/2880=64.618056%,half01845=64.0625%,
M1001860=64.583333%; primary−.034722pp, conditional object-cluster95%CI
[-.729167,+.659722]. Three all15 shards Drive+Mac accepted; official test
coverage7.779579%, no oldB2 pooling or617 completion. One legacy v1 rejection
remains visible; native29/30 failures persist. Fixed617 continues unchanged.
Full partial_192_v2.json d379998b retained in local derived and compact evidence;
dedicated local CPU supervisor records later complete groups separately.

### 2026-11-08 14:53 UTC — R6 first256 paired objects

[Run/Partial/Open] Four all15 paired shards/16 job receipts,256/2468 objects
(10.372771% test),3840 predictions/arm: SCD2528=65.833333%,half02513=65.442708%,
M1002528=65.833333%. Primary0pp, conditional95%CI[-.572917,+.572917];
M100-half0+.390625pp,CI[-.052734,+.833333]. No operationalgain; old16-ID+2.5pp
still unreplicated. Same fixed617 protocol continues; native/posthoc-v2 caveats
unchanged. partial_256_v2.json484b0b8f retained with all basis/legacy verdicts.

### 2026-11-08 15:11 UTC — R6 first320 paired objects

[Run/Partial/Open] SCD3176/4800=66.166667%,half03158=65.791667%,
M1003173=66.104167%; primary−.0625pp,conditional95%CI[-.5625,+.4375].
Five all15 paired shards/20 accepted jobs; no operational gain. Original-v1/
native29/30 caveats persist; fixed617 continues. Full derived partial320 SHA
3588903f9739b7545422b47fc33042f50bdfd1bfe98a38f8fd143ac51711100a and CPU
progress note preserve this stage; avoid duplicating later overlapping dumps.

### 2026-11-08 15:34 UTC — R6 first384 paired objects

[Run/Partial/Open] SCD3745/5760=65.017361%,half03726=64.6875%,
M1003740=64.930556%; primary−.086806pp,conditional95%CI[-.538194,+.364583].
Six all15 shards/24 accepted jobs; no operational accuracy gain. Fixed617
continues; native29/30 and posthoc-v2 caveats remain. Full derived partial384
SHAa28831c771ff1b7c98dc19b042511f4747c01420936b342a4009f8ea5dfa7c82 and
CPU progress note preserve this stage. Source/alpha/B32/cohort unchanged.


## 2026-11-08T15:53:06.224772+00:00 — accepted full macro14 speed study and N8 terminal clarification

[Run/CPU/Inference] All 2,468 IDs/severity5/14 non-Background corruptions/seed0,
common B128/final36, three arms: 103,656 verified rows. Terminal N5 is
64.051285%, tuned N8+PM 66.137995%, cheap N8+PM 66.088794%.
Cheap saves 27.672109% pipeline time versus N8+PM; paired original-object
95% accuracy CI [−0.219958,+0.124450]pp meets the frozen −0.3pp lower margin.
Independent raw audit verifies all predictions, labels, three raw identities,
840 batch times and 42 corruption/arm totals. This is a three-runtime operational
composite, one seed and development-exposed benchmark; B128 amortized time is
not single-example latency. Cheap versus N5 is +2.037509pp but 33.4548% slower.
[Full report](lion_guidance_macro14_results_20261108.md).

[Run/CPU] User-requested N8 terminal derivation verifies 22,423/34,552 correct
(64.896388%) from the final saved readout. PM adds 1.241607pp on the same N8
traces. N8 versus N5 also changes gamma/eta (.03/.003 versus .01/.01), so the
+0.845103pp difference is not a depth-only effect. N8 terminal-only latency is
unmeasured. Exact source/CSV/summary/report supplement is Drive-roundtrip verified:
164,742 bytes, SHA256 1d8e09fafd9f24c35c0160a77974c95de010043cf80df0b2beb6398d8fe06833.
[Compact identities](evidence/lion_guidance_speed_20261107/macro14_N8_terminal_archive_receipt.json).

[Code/Run/Open] Actual macro14 scientific source is af90b34/overlay72bc0a1;
Background source5afdf0d/overlay17b49a86 changes phase/metadata only and retains
all ten nested scientific functions. User-requested Background N35/all2468/
seed0/three arms/B128 has passed source/native/model/environment and full-size
warmup gates on owned `tta-lion-guidance-speed-a100-20261108-r5`; measured run
`20261108T152511Z_background` remains active. No all15 conclusion yet. Frozen
macro14 summary/CSV are byte-sealed inputs. Actual VM loss requires waiting for
a new user command; runtime and sole monitor16794 remain protected/live.

[Code/CPU] Curated integration is based on shared84be1d6 and source5afdf0d.
Select four scientific runner/analysis/test files, plan, detailed speed history,
final report and compact receipts. Exclude temporary execution/setup wrappers,
raw ZIPs, weights/caches and redundant intermediate dumps. Preserve all peer
records by semantic appends. Clean shared baseline826 tests and selected
integration848 tests pass, both with2 skips and562 subtests; source branch's
837-test record remains its separate checkout result. No new local GPU work.

### 2026-11-08 15:55 UTC — R6 first448 paired objects

[Run/Partial/Open] SCD4438/6720=66.041667%,half04410=65.625%,
M1004426=65.863095%; primary−.178571pp,conditional95%CI[-.610119,.238095].
Seven all15 shards/28 accepted jobs; no operationalgain, fixed617 continues.
Legacy comparatorflags now2: originalrejection plus current shard006_M100 BG1,
oldFP64error1.3879207383382663e-6/neworderedFP32error0. Originalv1 history,
explicitposthoc amendment and unrelatednative29/30 failure preserved. Full
partial4482ef8a1e9 and CPU progress note retain evidence. Auxiliary finalization
wrapper staging failedHTTP500 for uncreatedparent; sourceupload/ongoingGPU and
ordinarytransfers stillpass. No reconnect/reallocation or scientificretry;
file-only staging repair deferred until40complete, sanitizedreceipt saved.

### 2026-11-08 16:11:46 UTC — R6 transfer503, WAIT_USER

[Run/Failed transport/User instruction/Open] Consumer16246 stoppedexit3 on
503 retrieving ACK shard007_M100. User's explicit recurrence boundary applies:
no new Colab CLI/retry/reconnect/allocation until a new command. Rawfailure
5566058a masked; sanitized knowledge receipt links exact local evidence.
Mac31 job receipts,30ACKed; pending M100 raw949021975B/f2690b46 retained and
rehashed. Latest complete paired coverage448 only, primary−.178571pp,
conditional95%CI[-.610119,.238095]; no512/final617 result. Existing primary
stream continued and at16:14:29UTC waits for threeACKs (007M100/control,008cache).
No runtime closure or duplicate GPU launch; monitor23310 retained, local CPU
supervisor stopped. New command must reconcile same live work before recovery.


## 2026-11-08T16:26:31.628374+00:00 — full Background and all15 extension independently accepted

[Run/CPU/Inference/Decision] Background35/all2468/seed0/B128 completed16:22:06UTC,
20cases/7404rows, exactfinalmarker/exit0 and frozen3-modelproof. Raw5,425,487bytes
SHAbf75c39c9477b3f5e292b33f45166acdbbbac2f77932dad59ea8f60faa5a7953
matches Drive/local. All15 composite111060rows/37020perarm accepted with frozen
macro14 byte seals unchanged. Terminal N5/35 63.854673%; tuned N8/35PM66.015667%;
cheap65.729335%. Cheap−PM−.286332pp, object95%CI[−.472717,−.097245],29.562521%
less time;581corrected/687harmed. Extension noninferiority FAILS because lowerCI
is below−.3pp; CI straddles that margin, so not proof loss exceeds.3pp. Macro14
primary remains PASS. Background cheap60.696921% vsPM64.303079% (−3.606159pp),
37.872281% less time;107corrected/196harmed/net−89. No corruption-specific routing,
retuning or default promotion. Cheap versus N5/35:+1.874662pp,14.587550% more time.

[Run/CPU] User-requested terminal clarification extended without GPU: tuned
N8 normal/N35 Background final readouts24028/37020=64.905457%, same-trace PMgain
+1.110211pp. Background tunedterminal65.032415% exceeds its PM by.729335pp
(1605vs1587correct). Normalmacro14N8terminal64.896388%, PMgain1.241607pp.
Gamma/eta differ from N5/35; these are not depth-only changes or terminal-only
runtime measurements. All15hostderivationchecks original14archive/CSV identities
and actualBackgroundNPZ/acceptedlabels/PMoutcomes before composition.

[Run/CPU] Independent reviewer reproduced every111060row,900batchtimes,
threephysicalruntimes/fourmeasurementgroups, all37020terminalpredictions and
bothaccuracy/timingCIs. Fullresults: [all15report](lion_guidance_all15_results_20261108.md),
`analysis/20261108T1623Z_all15_extension/` and `analysis/20261108T1623Z_policy_terminal_all15/`.
One-seed/development/nativevariation remain; B128amortized isnotB1. Unguided
attribution, additionalseeds/generalization and Background failure mechanism
remain open. Requested full-data one-seed scope complete; no new GPU phase.
Owned `tta-lion-guidance-speed-a100-20261108-r5`/monitor16794 preserved; no teardown.


[Run/CPU] 2026-11-08T16:27:46.152326+00:00: Final all15 derived bundle Drive-roundtrip verified:759,531bytes,SHAe6b5bd63c9947e310927a2f1e10d229abd4f043d9475398986a02b9e15ff3bed,34members/all member identities andCRC passed. Includes accepted all15/N8terminal CSV/summary, reports, exact host acceptance/composition/derivation sources, independent review and source/raw/sealed-macro14 receipts. Drive `MyDrive/thesis/result/lion_guidance_background_20261108_r5/all15_derived_results_20261108T162703Z.zip`. Receipt is outside its own sealed bundle; later publication metadata is separately recorded. Raw/source/native archives remain separate and unchanged.

## 2026-11-08 — primary-paper to LION integration and originality audit

[Paper/Code/Run/Inference/Open] Reviewed clean shared base
`117b7f9e807999ac8df74db79eaf74a32e5463f6` on
`research/lion-integration-originality-20261108`; dirty original checkout and
all peer source/runtime operations preserved. [Detailed Turkish audit](lion_integration_originality_audit_20261108.md)
reads core primary method sections and traces current/historical executed code.
PM's TEDM/Wang/Li precedents were identified retrospectively, not recorded as
historical direct inspiration. GSDTTA/PixelAsParam and Oct30 sparse/semantic/
density antecedents retain their documented roles. Existing methods, later
related work, unimplemented proposals and negative/null experiments remain distinct.

[Code/Inference] `lion_guidance_pilot.py` is byte-identical to actual macro14
scientific source `af90b34` (SHAce79086a…8584c7d0). The cheap correction freezes
both directed95%-trimmed NN edge sets, solves the incident-edge quadratic
pointwise with scatter-add multiplicities and transports only clean latentXYZ
through actual previous DDIM alpha with epsilon fixed. The proximal formula,
backward removal and temporal averaging themselves are prior art. Direct
latent correction without per-step decode/reencode and its LION integration
are concrete adaptations; no literature-wide first-use proof or exact Spin
posterior/convergence theorem transfer is established. GSD fidelity differs
from learned physical shift/model adaptation; PCGrad-style routing differs
from full PixelAsParam direction decomposition.

[Run] Existing accepted evidence is reused, not recomputed: speed macro14
`result/modelnet40_c/lion_guidance_speed/analysis/20261108T1501Z_full14_three_runtimes/`
and compact `knowledge/evidence/lion_guidance_speed_20261107/macro14_final_20261108.json`:
Point-MAE/2468IDs/14types/s5/seed0/B128; N5terminal64.051285%, N8terminal64.896388%,
N8PM66.137995%, cheap66.088794%;80.383/148.318/107.275ms amortized for timed arms.
PM own-terminal+1.241607pp; cheap-N8PM-.049201pp and27.672109% time reduction.
This remains distinct from Oct31 two-dataset/four-head140-ID/three-seed transfer.
User report of eight positive accuracy/speed settings is preserved as a report;
the specific eight-endpoint cheap archive binding was not found in the audited record.

[Validation] Primary URLs/versions/sections, source file SHA/symbol positions,
actual-source comparison, local Markdown links and diff hygiene checked.
No model/native inference, raw-archive reacceptance, new bootstrap, runtime
operation or production change. Primary venue403/timeouts use explicitly
identified arXiv method text; no claim of fresh visual verification for those pages.
Decision: an incremental integration/empirical contribution is defensible;
strong independent algorithmic novelty remains unproven. Falsifiers: a closer
identical prior pipeline, a failed same-protocol result, or an unguided/style-
matched control explaining the purported nonzero correction advantage.

[Run/Inference, same review later update] Before publication, reconciled new
origin/thesis-integration44af62a: completedBackground/all15 composite uses
N5terminal63.854673%, N8PM66.015667%, cheap65.729335%;104.452/169.922/119.689ms.
Cheap saves29.562521% but loses.286332pp,CI[-.472717,-.097245]pp and fails
frozen-.3pp noninferiority; Background alone loses3.606159pp. Macro14 passes
remain valid and separate. Report and readiness amendment preserve both scopes.
Read-only independent PM review also removed unsupported wording that the
user-recorded local proposal was necessarily independent of external inspiration.


## 2026-11-08T17:15:39.099364+00:00 — common-horizon Background and all15 independently accepted

[Run/CPU/Inference/Decision] User-requested BackgroundN5terminal/N8candidates
completed17:10:26UTC exactmarker/exit0,20cases/7404rows/frozen3modelproof,
actual969.276848s on sameownedr5/monitor16794. Raw5,408,313bytes
SHA2e2ffbc391372b1646567cdc9636a0fa2be2a2760b86369df7e1ebd3cf70a25b
Drive/localverified. Source345e85e/overlay5221/currentmanifest53d292.
Background:N5terminal616/2468=24.959481%; tunedN8terminal741=30.024311%;
N8PM743=30.105348%; cheap755=30.591572%. Cheap−PM+.486224pp,
95%CI[−.202593,1.175041],27.685902%less time; positive pointestimate alone
is not established superiority. PM adds2 netcorrect overitsownN8terminal.

[Run/CPU] Provenance-bound common-policy all15 composite111060rows accepted;
macro14summary/CSVremainbyte-sealed. N5terminal61.445165%; tunedN8terminal
62.571583%; N8PM63.735818%; cheap63.722312%. Cheap−PM−.013506pp,
95%CI[−.180983,.153971],27.673026%lesspipeline time,518corrected/523harmed
(net−5=old14−17+newBackground+12). Allthree same-marginchecks pass under
newpolicy. PMadds1.164236pp versusownsavedN8terminal; no terminal-onlylatency.
Cheap−N5terminal+2.277147pp but33.437234%moretime (wholepolicy comparison).
Independentactualraw/compositeauditverifiedall111060rows,900timings,
37020N8terminalpredictions andallCIs/sourcebindings. [Fullreport](lion_guidance_uniform_horizon_results_20261108.md).

[Decision/Open] Same fixedhorizons remove Background-type routing but substantially
reduce absolute Background accuracy versusN35(originalPM64.303079→30.105348%).
N35/macro14/raw/history remainunchanged; this is a separately labelled
user-directed post-N35 protocolrevision, not untouchedholdoutconfirmation,
proofN8repairsBackgroundwell or isolated reverse-count attribution. Rates/tau
unchanged, no corruptionfallback/retuning, extraGPUphase or globaldefaultpromotion.
One-seed/development/nativevariation/three-runtime limits remain. Finalderived
Drivebackup/sharedintegration next; runtime preserved, no teardown.


[Run/CPU] 2026-11-08T17:16:58.921552+00:00: Final common-horizon all15 derived bundle Drive-roundtrip verified:795,490bytes,SHA23623f382f8ec850085a6d6ab322a37127cd36b0fd03d47b7e391353624839c9,45members/allmemberidentities/CRC. Includes newall15/N8terminal summaries+CSVs, currentandhistoricalreports, source/raw/model/sealedmacro14receipts, exacthostacceptance/composition/derivation/checksources and independentreview. Drive `MyDrive/thesis/result/lion_guidance_background_uniform_20261108_r5/uniform_all15_derived_20261108T171636Z.zip`. Receipt/laterpublicationmetadata remain outside ownsealedbundle. Scientificraw and priorN35/macroseals unchanged.


## 2026-11-08T17:36:19.773973+00:00 — corruption-level documentation completed from accepted records

[User request/Run/CPU] Reconciled all15 common-horizon results into the existing
[main report](lion_guidance_uniform_horizon_results_20261108.md). Every corruption
now contains all four accuracy/count cells (N5terminal, tunedN8terminal,
N8PM,cheapN8PM), pairedcheap−PM delta/95%CI/corrected/harmed/net, PM−ownN8terminal,
three actual pipeline times plus amortizedms and time saving, and original
measurementrun/runtime. Machine-readable detail retains unrounded values,
raw/inputhashes, observedallocatedpeaks and descriptive timing intervals.

[Run/CPU] Verified111060 measuredrows and37020 terminalreadouts, all15×2468
IDgrids, original labels/sourceidentity/PMoutcomes, and acceptedinputSHA seals.
Four accuracy totals22747/23164/23595/23590 and timing totals2975.721249/
5489.957533/3970.720134s reproduced. Cheap improves8 corruptions, ties1 and
loses6 by pointestimate;518corrected/523harmed/net−5. LiDAR−1.2561pp and
Shear's PM−ownterminal−.2026pp remain visible. Per-corruption intervals are
conditional/descriptive and unadjusted for15 simultaneous comparisons.
N8 terminal timing staysnull; no GPU run/retest or productiondefault change.
Detailed JSON: `evidence/lion_guidance_speed_20261107/uniform_per_corruption_detail_20261108.json`.

[User decision] User confirms completed tests may be closed and explicitly
requests closing any other Colab session as well. Ownr5 archival is finishing;
peer r6 owner was contacted for safe preservation/shutdown handoff. No closure
is claimed until actual stop and server-inventory verification.


[User decision/Run] 2026-11-08T17:38:49.464323+00:00: User authorized closing completed speed runtime and any other session. All speed tests/analysis and final detailed-doc Drive backup verified before teardown. Own monitor16794 stopped17:37:43UTC/exit0, then `colab stop -s tta-lion-guidance-speed-a100-20261108-r5` returned Sessionterminated/exit0. Independentserverinventory confirms r5absent; onlyr6 remains. Peerowner accepted archival/shutdown handoff and is salvaging two archives without new inference; its shutdown not yetclaimed. Receipt: `evidence/lion_guidance_speed_20261107/colab_shutdown_20261108.json`.


[User decision/Run] 2026-11-08T17:41:45.587910+00:00: Independent `colab sessions` now reports Noactive sessionsfound onserver. Ownr5 and separately owner-managedr6 both absent. Peerowner reports both pendingrawarchives and finalclosurepackage copied toMac/Drive; its final stop/receipt report is being collected. No new runtime/inference or deletion of local/Drive research evidence.


[User decision/Run] 2026-11-08T17:42:59.179621+00:00: Peerowner confirms r6stop rc0/Sessionterminated, monitor23310 stopped17:40:59UTC/rc0 and emptyserverinventory17:41:30UTC. Two pendingrawarchives and118-member shutdownarchive5,732,301bytes/SHA14471f1341d80eb443673b4c798d503b959f6cef2b7599a9bc818f79dbd90e18 were preserved/verified onMacandDrive. Its lastacceptedpaired448/617 remains partial; no researchresume or claimedcompletion. BothR5/R6nowclosed; main independently verified emptyserverinventory. Finalreceipt `evidence/lion_guidance_speed_20261107/colab_shutdown_20261108.json`.

### 2026-11-08 17:41 UTC — R6 archived and closed under explicit user direction

[User decision/Run/Closed/Partial] Coordinated main-thread instruction authorized
archival/shutdown of other sessions, only ownr6 handled here. Prior controller
had failed17:13 on ACK deadline; no research resume/GPU/ACK emission. Pending
007control122840940B/5ccadb5e and008cache59224783B/f0b21ddf salvaged to Mac,
wholeSHA/CRC pass. Shutdown metadata5732301B/14471f13/118members Drive-roundtrip
wholeSHA/memberSHA/CRC pass; all33 raw Mac archives16789346159B rehash against
index. Monitor23310 exited0, ownr6 stop0, serverabsence17:41:30UTC verified.
Peer closure delegated to its owner. Latest accepted448 result−.178571pp remains
partial;617/finaldecision/external replication incomplete. Closure proofs in v2
compact evidence; raw/source/logs in shutdown_20261108T173539Z on Drive+Mac.

### 2026-11-08 — PM lowband halfmix: FAIL / candidate closed by user decision

[User decision/Run/Inference] User requests recording the method as failed and
publishing the knowledge update. The tested PM M100 SCD/GSD halfmix candidate
failed to demonstrate accuracy improvement over operational SCD: latest accepted
448 objects/all15/s5/seed0/B32 give SCD4438/6720=66.041667%, M1004426/6720=
65.863095%, half04410/6720=65.625%. Primary−.178571pp, conditional95%CI
[−.610119,+.238095]; M100−half0+.238095pp,CI[−.133929,+.610119]. Pilot+2.50pp
on16 objects was not replicated. Decision: FAIL as an accuracy-improvement
candidate, closed without baseline promotion or conditional external replication.
No new GPU/code/default change. Planned617 screen remains incomplete; native
29/30 failures and explicit posthoc-v2 acceptance amendment remain unresolved
limits. This disposition is not a completed benchmark or universal harm claim.
Evidence: [R6 record](gsd_lowband_quarter_comparison_r6_20261108.md),
[accepted progress](gsd_lowband_r6_progress_cpu_20261108.md), local full
partial_448_v2.json SHA2ef8a1e9b79298c080fcb80c6c528dce9b3d8b7e645c8bf1394c315ce662b5fb,
and [closure proof](evidence/gsd_lowband_quarter_fast_20261108_r6_basis_fp32_v2/runtime_closure_20261108.json).
The33 raw archives/source/logs and positive/negative/failed history stay preserved.


[Code/CPU/Open] 2026-11-10 — terminal/logit pilot prepared in isolated branch/worktree from bb1526d. N5 cheap true terminal-only path, five-arm runner and same-logit float64 LM/PM reducer added; no default change or GPU result.13 targeted tests and887 broad project tests/2skip/564subtests pass; current registration and next gates in [study](terminal_logit_pilot_study_20261108.md).


[Code/CPU/Run/Open] 2026-11-10 — Completed CPU preparation: source c76d6b9,888tests/2skip/564subtests,13new pilot tests and independent code/temporary-deployment review. Preparation receipt records exact log/source/registration hashes. Owned `tta-terminal-logit-pilot-a100-20261110-r1` / `gpu-a100-hm-ass1c0-vcmn4mvmkhfd` A10080High-RAM: cell1/reconnect pass, only deferred cell2 fastrlock wheel error; independent Python3.8 pass. Await user Drive consent, cells3–10 and all scientific phases pending. No accuracy/latency/native-repeat claim. [Precise next action and scope](terminal_logit_pilot_study_20261108.md).


## 2026-11-10 — terminal/logit pilot connection loss, WAIT_USER

[User report/Run/Failure/Open] Drive consent reportedly completed; actual Drive
verification not executed. CLI failed in working-directory prelude at
execution.py217 with `Connection was lost`, before file submission. Same owned
A100High-RAM endpoint remains in server inventory; kernel state unknown. No
cell3–10/deploy/smoke/pilot, new cell/retry/replacement/restart/teardown. Local
1,659,233byte raw failure/source/setup archive SHA10ff7f87…b0d963/CRC verified;
Drive backup pending. [Incident, exact paths and next gated action](terminal_logit_pilot_study_20261108.md#2026-11-10--connection-loss-after-user-drive-authorization).
Wait for explicit user command. No scientific result or failure cause inferred.


[User decision/Run/Open] 2026-11-10T18:21:24.478254+00:00 — Explicit reconnect request succeeded on same kernel896/endpoint/A10080; required Drive files readable and canonicalcell3 marker passes. Old loss remains preserved, only stale own local CLI stopped. Resume ordered setup; no research inference yet. [Execution](terminal_logit_pilot_study_20261108.md).


## 2026-11-10 — bounded terminal/logit pilot complete

[Run/CPU/Inference] [Accepted results](terminal_logit_pilot_results_20261110.md),
[execution/provenance](terminal_logit_pilot_study_20261108.md).
Fixed32objects/all15/s5/seed0/B32,three fresh operational repeats; repeat0 primary.
T5329/480=68.5417%; P5324/480=67.5000%; T8334/480=69.5833%; P8325/480=67.7083%; P8-PM344/480=71.6667%; P8-LM345/480=71.8750%.
T5→P5 -1.0417pp,95%CI[-3.5417,+1.2500],32.1167%less time; T8→P8 -1.8750pp,95%CI[-4.3750,+0.6250],35.3848%less time; P8-PM→P8-LM +0.2083pp,95%CI[+0.0000,+0.6250]; P8→P8-PM +3.9583pp,95%CI[+2.0833,+6.0417],-42.0284%less time.
Native same-state floor fails55/80: descriptive results only, no isolated causal
attribution or noninferiority claim. LM/PM use identical saved four logits.
Raw/source/native/model/label/Drive→Mac SHA/CRC and independent recount/bootstrap
verified; all corruption/count/paired/time/memory tables preserved. No full-data
expansion, tuning or baseline change. Owned session
`tta-terminal-logit-pilot-a100-20261110-r1` retained; teardown not authorized.
Earlier pending/WAIT_USER/consent headlines below are preserved dated history,
superseded by completed same-session recovery and this accepted bounded result.


## 2026-11-10 — terminal/logit pilot archived, published and runtime closed

[User decision/Run/Closed] User accepted completion and authorized closure. Owned
`tta-terminal-logit-pilot-a100-20261110-r1` stopped successfully; independent
server inventory confirms absence. Peer CloudFixer session preserved.
Pilot findings already published at `2eaa8e8`; raw/derived archives remain on
Drive and Mac, SHA/CRC reverified before closure. No new inference or expansion.
[Results](terminal_logit_pilot_results_20261110.md),
[closure proof](evidence/terminal_logit_pilot_20261110/runtime_closure_20261110.json).
Earlier retained/no-teardown statements below are historical and superseded.

## 2026-11-13 — GPU task authorization replaces the duration gate

[User decision/Code] User removes separate GPU-run approval and requests
Colab recreation/test launch. Three policy entrypoints and regression check
updated; eight checks pass on latest shared base45b7aaf. Only scoped policy
files/test/compact knowledge integrated from f043b4c; unfinished experiments
and raw artifacts excluded. No accuracy/teardown claim.
[Authoritative policy](colab_gpu_task_authorization_20261113.md).

## 2026-11-14 — full-data uniform N5 versus proximal N8+PM completed

[Run/Code] All60groups/240raw head archives/365880final predictions pass
independent host SHA/CRC/ID/label/logit/PM recount; all8overall rows and120paired
corruption rows agree. ModelNet40-C/all2468IDs/all15/s5: PointMAE N5/PM
61.5235/63.6764%,DGCNN63.2442/63.9411%,CurveNet64.5030/65.6780%,
PointNeXt68.4684/70.6267%. Accepted ScanObjectNN-Cmain_split/all581/all15:
35.7085/37.9231%,36.0528/38.3477%,54.2628/56.2937%,48.5714/50.0861%,
respectively. B32 includes tails4/5, fresh seed0 per corruption, frozen source
heads, common BackgroundN5/N8. No tuning or claim of statistical reliability,
component attribution or exact paper reproduction. Checkpoints are published
alternatives; native determinism/Scan corruption seed parity remain unproven.

Scientific sourceb651e259, contractf2721cd29a1cfdc0937d552a63e4d6f34e0950c528625c3370e5d506d2210f43;
source/native snapshot and all actual hashes in
[results/proof](fulltest_n5_proximal_n8_results_20261114.md). Explicit opt-in
uniformN5 and full-ID proximal corruption-shard options preserve legacy paths;
23CPU regression tests +21subtests pass, backup/registry checks21pass. No local
real model inference. Canonical fresh r9setup/actualGPU/data/checkpoint/strict
8headCPU admission passed. Two prior host-safe r7uniform groups imported only
after identical CID;58fresh r9groups. Earlier Drivequota0 cached-readback
misinterpretation and smoke/full cache collision are preserved in
[recovery](fulltest_n5_proximal_n8_20261112.md); missing old raw groups were
recomputed, no metrics inferred from prose. Host ACK gates subsequent workers;
all60copies and final host proof uploaded. Final official DriveFS cloud flush
succeeded18:09UTC. Campaign14613.754s (~4h04) within6hcap (~36.05CU estimate
at observed8.88CU/h; exact session billing unavailable, setupadditional).
Owned r9remains live; Drive unmounted after flush, no VM teardown authority.
Shared publication curates necessary code/tests/completed proof only, preserves
peer CloudFixer/policy records and source branch/raws; no whole-branch merge.

## 2026-11-18 — CloudFixer forward citations and publication assessment

[Paper/Code] Research branch `research/cloudfixer-citation-review-20261118` from
`9538768`. [Search coverage and exclusions](evidence/cloudfixer_citation_review_20261118/search.md)
record 23 distinct forward-index candidates and additional full-text checks.
Google Scholar did not expose its citing list in this session. GSDTTA exceeds
the comparator labelled CloudFixer in both datasets. Uni-Adapter and the authors’
Point-Cache implementation exceed input-only CloudFixer on Uni3D-Large. Its
ShapeNet-C printed mean and per-corruption arithmetic disagree. SMART-PC online
beats standard CF but falls below CF online. [Primary tables and methods](cloudfixer_citation_review_20261118.md).

[Run/Inference/Open] CPU recount of `result/<dataset>/<method>/<run>.zip`
listed in the [full-test manifest](evidence/fulltest_n5_proximal_n8_20261112/complete_results_20261114.json)
and the three committed-branch XYZ archives documented in the [recount](evidence/cloudfixer_citation_review_20261118/local_recount.json).
Same-trace N8 PM minus terminal is +0.45 to +1.59 pp across eight all15/s5/seed0
cells. Scan PointNeXt’s conditional object interval includes zero. On the same
128 development IDs, ModelNet/Point-MAE LION N8+PM 58.6458%, native CloudFixer
63.5938% (three operational repeats), strongest grid-selected XYZ terminal
67.4479%. The source classifier weights match, preprocessing differs. No new
GPU inference. A matched frozen control at equal cost or failure on unseen
data would narrow the contribution. [Interpretation and decision gates](cloudfixer_thesis_readiness_20261118.md).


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

[Code/Published] 2026-11-21: selected tested XYZ code and complete A/B numerical
families published as `ab88723bb74a376572097822191cd4f5e8486c02` to origin/thesis-integration by normal
fast-forward push; remote readback matches.146 CPU tests and both actual
package CRC/overlaySHA checks pass; original shared evidence retained.
[Scope and exclusions](cloudfixer_baseline_integration_20261121.md). No new GPU.

## 2026-11-21 — Source of a gradient-free global rotation

[Paper/Code/Run/Inference] The [rotation review](cloudfixer_gradient_free_rotation_20261121.md)
uses base `576e97c` and the archived Point2Vec seed-2 A results. Recounting the
other 13 corruptions gives N8 24,950 versus plain CF 25,003 correct. A small
CPU geometry check found a 25° rotation recovered with known correspondences,
but only 0.61° recovered by one trimmed nearest-neighbor step on the same shape.
This motivates measuring the direction of the real denoiser residual before
choosing a pose loss. Kabsch on posed anchors and low-budget classifier queries
remain proposals. No ModelNet accuracy has been measured for either update.

## 2026-11-21 — Progressive rotation and collateral accuracy changes

[User report/Decision/Run] Research source `6f9deeb`, integration base
`576e97c`. On the existing synthetic seed-93 cloud with a *fixed* ideal target,
the residual of a 25° rotation was 24.3876°, 22.7932° and 7.1371° after
1, 3 and 8 re-matched fits. The changing-denoiser-target comparison remains
open. The [research note](cloudfixer_gradient_free_rotation_20261121.md)
now records mandatory attribution per component, compute-matched controls,
and paired harm analysis across clean inputs and all 15 corruptions. The
working N8 policy and its measured results remain the reference.

## 2026-11-21 — CloudFixer gradient-free rotation implementation

[Code/Run/Open] At base `6e812b400d7f27451256a1d2ae680344e8b7f604` the isolated
pilot implements the single/fixed/progressive Kabsch and output/feedback comparisons,
common random draws and same-query controls. CPU geometry validates direction and
shows local correspondence error with ideal targets. A100 standard r9 is in setup.
Learned-model direction, repaired and harmed labels, timings and continuation
remain unmeasured. [Registration and evidence paths](cloudfixer_rotation_pilot_20261121.md).

## 2026-11-21 — CloudFixer rotation validation and negative continuation

[Run/Decision] Source `1367d39`, A10040 r9, 3,072 paired inputs and 24,576 policies. Fixed and progressive Kabsch gained +3.65 and +3.13 pp on Rotation. Progressive gained +0.17 pp all15. Output and feedback gained +3.13 pp Rotation and lost −9.90 pp Background plus ~49% wall latency. None passed the registered confidence/harm/cost gates. All GPU blocks completed and local replay repaired one JSON serialization flaw. The evidence would favor expansion only if an independent test clears the preregistered tolerances. [Record](cloudfixer_rotation_pilot_20261121.md).

## 2026-11-21 — Spectral correspondence pilot for CloudFixer rotation

[Run/Decision] Source `78850f5`, same A10040 r9, 12 reserved IDs ×16 conditions ×3 seeds, 4,032 benchmark policy evaluations. The three-sweep mutual-kNN filter improved the compound synthetic Background angle by an extra 0.305° in the fixed-target schedule. All filtered schedules and their matched controls scored 18/36 on Background. Fixed filtered gained +2.78 pp Rotation and lost −2.78 pp clean. Wall increases were 1.31–2.39%, with no extra network calls. None passed the registered screen. A repeatable Background gain on a separate cohort with acceptable clean, rotation and timing effects would change that result. [Full record](cloudfixer_spectral_rotation_pilot_20261121.md).

## 2026-11-21 — Background ceiling for reweighting the three Point2Vec probes

[Run/Inference/Open] On the accepted full seed-2 Point2Vec archive, 779/856 N8 PM Background errors have a strict common rival above truth at all three probes. Even example-specific convex reweighting is bounded above by 1,689/2,468 (68.44%), below matched plain CF 1,878. Equal PM repairs 41 and harms 27 relative to N8 terminal. The proposal prioritizes density-weighted observed anchors, a fixed-cost noise schedule control and one support-filtered classifier view. New variant accuracy and latency remain open. [Diagnosis, raw identity, method and falsifiers](cloudfixer_background_guidance_pm_20261121.md)

## 2026-11-21 — Direct derivative-free SCD search at t80

[Run/Decision] Source `ba13d81`, A10040 r9, 12 disjoint IDs × clean and 15
severity-5 corruptions × seeds 0/1/2. All 48 blocks and 1,728 benchmark
policies verified. SCD tied N8 in every paired correctness outcome, including
21/36 Rotation, 26/36 Background, and 441/540 all15. Compared with three
fixed-target Kabsch fits, SCD repaired one Background prediction and gained
0.56 pp all15. The compound synthetic pose improved 1.41° clean and 1.50°
on Background, with 8/36 real Rotation poses updated and zero net label repairs.
Mean A100 B1 latency was 253.47 ms (N8 245.95, Kabsch 259.46), with 802.41
MiB peak allocation. The ROT-over-N8 expansion gate failed. Independent
real Rotation gains while preserving Background would change the decision.
[Run, scope, citations and sealed evidence](cloudfixer_scd_rotation_pilot_20261121.md).

## 2026-11-22 — Background pilot registered with incremental recovery

[User report/Code/Open] The requested Point2Vec pilot includes soft density anchors, the scalar control, high and geometry-gated eight-step grids, filtered and random t10 views and the paired progressive pose interaction. The user requests recovery after credit loss. Blocks of four objects with all arms are published individually to Drive with checksums and mirrored to the host in groups. New-worker smoke and CPU interruption checks precede interpretation. [Registration, budget and recovery](cloudfixer_background_pilot_20261122.md)

[User report/Code/Open] The higher-starting-noise PM interaction is now primary. Before model outcomes, register 128 additional disjoint IDs × Background/Rotation/clean × three seeds × K80/K120/K160 and a first-index-only K160 control, prioritized before the all15 study. All arms use 9/3 model calls. Cross-grid smoke verifies identical initial Gaussian draw and actual logSNR grid. All subset readouts and paired object-clustered differences in PM-minus-terminal are calculated from the same three logits. [Registration](cloudfixer_background_pilot_20261122.md)


## 2026-11-22 — ScanNet, ScanObjectNN-C and source-specific diffusion

[Paper/Code/Artifact/Inference/Open] [Provenance audit](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md)
confirms CloudFixer PointDA-10 ScanNet is a10class natural-shift domain,
not our15class ScanObjectNN-C. Source-specific PointDA priors and40class
ModelNet40 weights are separate; ScanNet as target does not select a ScanNet
prior. Fresh public Drive inventory25checkpoints/8diffusion includesScanNet,
notScanObjectNN; no evidence of a released dedicatedScanObjectNN denoiser.
Our acceptedScan pipeline pins ShapeNet-all55 LION SHA807f6732…a86c2 and
Scan-specific classifier53f6c2e4…35dac for Point-MAE. No model replacement,
training or GPU test. Dataset ancestry may overlap; disjointness is not proven.
Availability is a dated filename inventory, not weight/training-log validation.


## 2026-11-22 — Paired Background PM interaction and SCD pilot complete

[Run/Inference] Frozen Point2Vec and XYZ prior, N8 and fixed t20/t10/t0 probes. Background on 128 paired objects × 3 seeds: PM K80/K120/K160 255/268/265 of 384, own terminal 253/270/268. K160-versus-K80 PM interaction −1.30 pp (nominal 95% [−3.91,+1.30]). Higher starting noise also lowered clean and Rotation PM in this cohort. On 32 separate objects × 16 conditions × 3 seeds none of ten alternatives passed all gates. The filtered t10 view gained 2.08 pp Background and 0.49 pp all15, unchanged clean/Rotation, synchronized p95 ratio 1.028. Weighted SCD gained one Background event over the scalar control. The k=5 reliability mask flagged 163/816 diffuse and 28/816 clustered added points in a separate 8-object diagnostic. Four verified Drive archives, 678 matching block mirrors, 21,702 scores and a 288-block recovery rehearsal with no inference. [Study, evidence and recommendations](cloudfixer_background_pilot_20261122.md).


## 2026-11-22 — Disjoint Background confirmation

[Run] Source 40b6fd1, frozen Point2Vec, severity 5, N8/K80 late PM. In 256 new objects × 3 fixed seeds, filtered t10 PM scored 529/768 on Background versus 513 base and 517 equal-count random. Simultaneous 95% effect intervals [0.26,3.91] pp vs baseline and [−0.26,3.39] pp vs random. Seed-0 all15 2852 vs 2851/3840, p95 1.028×. The +3 pp adoption gate failed. Independent 64-object multiscale SCD scored 127/192 vs 129 K80 and 125 scalar. Single filtered t10 readout, explored after observing focus, gained 6.77 pp Background and 0.10 pp all15 vs baseline PM. A fixed new comparison and one-read timing are needed. Verified 19,212 scores and 1,554 recoverable blocks. [Evidence and protocol](cloudfixer_background_followup_20261122.md).

[Run, 2026-11-22] Recount of the frozen 40b6fd1 predictions, seed 0, 256 objects × 15 corruptions. Single filtered t10 versus baseline three-read PM gained on five corruptions, tied on one and fell on nine. Background supplied 23 net correct and the remaining 14 lost 19. Overall +0.10 pp, nominal object-bootstrap 95% interval [−0.47, +0.65]. [Per-corruption counts and source archives](cloudfixer_background_followup_20261122.md#tek-filtreli-t10-için-bozulma-bazında-doğruluk).

## 2026-11-22 — Rotation priority and geometry diagnostics

[Run/Inference] The full seed-2 record bounds unchanged N8 late-vector reweighting at 1285/2468 on Rotation. From the archived 1367d39 validation run the 7 t20 poses contain a correct option in 110/192 Rotation events, identity gives 73 and penalized-confidence choice 76. New 0abb521-frozen CPU geometry check on the 16 earlier development objects reduces compound tilt from 24.74° to 10.43° and increases 60° to 83.75°. Classifier gain and latency remain unknown. [Rotation refocus and CPU diagnostics](cloudfixer_rotation_refocus_20261122.md).

[Run/Inference, 2026-11-22] Whole-cloud PCA on the same 16 development objects, rule fixed at 07342a9, reduced mean compound and off-grid angular residuals to 11.72° and 11.56°. Two clean objects moved and the 60° stress mean rose to 69.16°. This input-geometry check motivates a matched single update on the denoiser output before late PM. [Results and proposed causal comparison](cloudfixer_rotation_refocus_20261122.md#denoiser-çıktısından-pca-ile-yön-kestirimi).


## 2026-11-22 23:06 UTC — Original CloudFixer multibackbone all15 complete

[Run/Complete] Frozen matched DGCNN/CurveNet/PointNeXt, ModelNet40-C2468×15/s5,
seed0/B64/585blocks, original plainCF30updates/vote1/ModelNet40XYZprior. Scientific
source228555f/v5 campaign3596befa489b; actualworker+supervisor0/fullflag15,
independent rawID/label/logit/RNG/CSV recount135cells and9overall cells passed.
All15 CF accuracy%71.277688/%75.931929/%75.018909; oldLIONproximalN8PM
%63.941113/%65.678012/%70.626688, gaps+7.336575/+10.253917/+4.392220pp.
Netcorrect+2716/+3796/+1626, not object-levelCF-only/LION-only counts.

[Inference] Different priors/preprocessing/batch/RNG, one seed, same accepted heads:
whole pipelines. CurveNet15/15CF>LION, DGCNN12/15, PointNeXt12/15. DGCNN
Density−15.64pp/Cutout−6.44pp/Occlusion−1object; PointNeXt Density/Increase/
Occlusion loses. BackgroundPointNeXt rawsource85.25%>CF75.61%; Shearframe
source>CFallthree. RotationCF−LION+22.04/+16.86/+21.19pp; sameframecontrol
CF adds324/195/504netcorrect. Preserve these negative controls, no test tuning.
This does not evaluate the newer CF-XYZ N8/K80/latePM baseline on these heads
or isolate PM. No new ScanObjectNN GPU test. Prior checkpoint is available.

[Run] Full elapsed10826.007684s/3.007224h, rate-estimate26.704152CU at8.88/h,
setup/finalization additional and not exact billing. Original15ZIPs+derivedfull
report+exactsource+actualexit finalbundle65528957B/SHA bcb64ea0...e38cfe07,
Drive→freshhost size/SHA/CRC confirmed23:05:56UTC. Rawlocalroot
`result/modelnet40_c/cloudfixer_multibackbone/3596befa489b/`, Drive taskroot
`MyDrive/thesis/result/cloudfixer_multibackbone_20261122/a100_highram_b64/`.
[Detailed result/limits/evidence](cloudfixer_multibackbone_results_20261122.md),
[execution](cloudfixer_multibackbone_preparation_20261122.md). Publication/cloudflush/
user-authorized ownedr16close pending; no separate GPU approval needed.

## 2026-11-22 23:13 UTC — CloudFixer multibackbone lifecycle complete

[Run/Complete] All15/585blocks/135cells and matched oldLIONcomparison accepted;
necessarycode/knowledge published thesis-integration@ad18e42 after133CPUchecks
and independent15nestedZIPrecount. Finalraw/sourcebundle65528957B/SHA
bcb64ea0...e38cfe07 andknowledge/source126278B/SHAad71fa63...bd2c37be
independently Drive→hostsize/SHA/CRC verified. OfficialDriveflush/unmount passed
23:12:03.609930UTC; exactsourcehash2fbae302...bb588cc6 archivedbeforeflush.
User explicitly requestedcloseafterfinishedwork: onlyownedr16 stopped, CLIexit0/
Sessionterminated, serverabsent23:12:50UTC, usage0CUh/0assignments. No peer or
old-account runtime intervention. [Closure proof](evidence/cloudfixer_multibackbone_20261122/a100_runtime_closed_receipt.json).
Allocationelapsedthroughobservedclose16222.901086s/
4.506361h; rateestimate40.016489CU
at8.88/h includespreparation/retries/full/finalization, notexactbilling. Reported
balance500→460.52maylag. Fullphasealone10826.007684s/26.704152CUestimate.
OldL4time8805.354s and55CUreservedallowance retained; no accounting reset.
AllrequestedModelNetwork complete. DedicatednewCF-priorN8threehead and
ScanObjectNNbenchmarks remain futurework; noPM-only claim or fulltest tuning.

[Code/Run, 2026-11-23] New High-RAM A100 allocated for the paired denoiser-output pose study. Sealed N8 identities, 128 disjoint focus IDs, SCD/PCA × single/every-step controls, Drive block recovery, CPU verification and conditional all15 criteria are recorded. [Experiment and execution record](cloudfixer_rotation_feedback_20261123.md).

[Run/Decision, 2026-11-23] Completed 7304679 matched N8 output-pose pilot, 128 IDs × 3 seeds, 3,840 method-events. Rotation late PM was 208/384 baseline, 206/184 for t50/all-step SCD, 251/256 for t50/all-step PCA (all counts out of 384). Both PCA policies met the latency limit. They lost 16/17 clean events, with no clean repairs, so neither advanced. Post hoc t50 minimum 15° recovered six clean events and still missed the clean margin. The 15-corruption expansion remains unrun. [Counts, uncertainty, archives and decision](cloudfixer_rotation_feedback_20261123.md#odak-pilotu-sonucu).

[User report/Code, 2026-11-23] Separate all15 PCA pilot requested after the focus clean gate failed. Frozen 128 reserved objects, seed 0, two original PCA policies and identity, 15 corrupted conditions. [Execution and evidence](cloudfixer_pca_all15_20261123.md).

[Run/Decision, 2026-11-23] All-15 completed on the 128 reserved IDs with subject-paired seed 0 data, frozen Point2Vec. PM correct counts per 1,920 were 1,454 baseline, 1,410 single-t50 PCA and 1,413 eight-step PCA. Rotation gained 26 and 25 net correct; every other corruption lost accuracy with both arms. Actual pooled p95 increases were 0.67% and 2.82%. Baseline kept. [Complete table, intervals, threshold replay and verified archive](cloudfixer_pca_all15_20261123.md#all-15-pilot-sonucu).

## 2026-11-23 — Yüzey onaylı t50 PCA

[Run/Code/Inference] T50 PCA’yı sadece gözlenen yüzey normalleri her iki sabit yarıda da eksen uyumunu artırdığında uygula. Arşivde 128×15 seed0 diğer14 +4 düzeltme/1 kayıp, Rotation +26/0; ayrı 128×3 temiz panelinde 0 müdahale. CPU mikro ölçümü ve üç kilitli kontrol kaydedildi. Genel baseline sürüyor. [Tekrar sayım, kanıt ve yeni ölçütler](cloudfixer_selective_rotation_20261123.md).

## 2026-11-23 — Requested CF-XYZ N8 paired-readout multibackbone benchmark

[User report/Code/Open] User explicitly requests newColab and completeModelNet40-C
CF-denoiser baseline across different heads, PM andnoPM accuracy andoriginalCF
comparison. LockedcurrentbaselineN8/K80/tau.1/retained.95, equalfloat64PM20/10/
true0; noPM is SAME N8 terminal, not oldN32 policy. DGCNN/CurveNet/PointNeXt,
full2468×15/s5/seed0/B64. ExistingoriginalCFraws are available and mustnotrerun.
InitialnoownedVM/460.52CU; requestsA100HM r1/r2/r4/r5 andstandardr3/r6returned503.
Peer `tta-rotation-feedback-a100-20261123-r4` appeared andremainsprotected.
Scopedimplementation8b53eecplan usesexactproximal_policy andbackwardcompatible
opt-inmultibackboneprofile; no sampler math/defaultCF change, no newGPUaccuracy.
Codeandruntime/cost/teardown/recoveryboundaries: [task](cloudfixer_baseline_multibackbone_20261123.md).
No separateGPUpermission gate. OnlyinteractiveDriveconsent user-operated.

## 2026-11-23 — CF-XYZ multibackbone code ready; allocation externalblocker

[Code/CPU/Open] FixedN8/K80/tau.1/.95 equalPM20/10/true0 vs SAME N8terminal,
DGCNN/CurveNet/PointNeXt all2468×15/s5/seed0/B64. Codeccd0a7c,61focused/
249impactedCPUtests andindependentreviewPass. RawPM recomputedfrom3F64softmax
readouts; strictunit/profile/RNGstate/campaign/timing andacceptedCFrawIDpairs.
OriginalCFdefaultpathretained. NoGPUaccuracyyet; nativeadmissionstillmandatory.
UserrequestedfreshfewCLIretriesr12HM/r13standard/r14HM90sapart:all503, noownedVM.
Otherpeerrotation-feedbackr4preserved. Browserruntimeoptionpendinguser; installed
CLIhasno builtinattach, samaccountassignmentregistration/connectionunverified.
[Exactscope/nextgate](cloudfixer_baseline_multibackbone_20261123.md). No extra
GPUpermission required, interactiveconsentuser-operated, closeonlyownedruntime
aftercompletedwork understandinguserinstruction.

## 2026-11-23 06:43 UTC — A100standard andL4 also503, baseline GPU phase blocked

[User report/Run/Open] Explicitlatestuserauthorization A100normalRAM/L4. Four
spaced90s requests (2A100standard/2L4) all503, noownedVM/activeallocator. Only
protectedpeerrotation-feedbackr4observed, nointervention. Codeccd0a7c clean
review/249CPUchecks; preparedsourcepackagesv2 SHA/CRC passed, exactmanifests
recorded in [task evidence](evidence/cloudfixer_baseline_multibackbone_20261123/reviewed_packages_v2.json).
NoGPUaccuracy/smokeclaim. [Scope, resourcebounds andnextaction](cloudfixer_baseline_multibackbone_20261123.md).

## 2026-11-23 07:41 UTC — A100 r25 allocated, canonical setup active

[Run/Open] Three-minute standard-RAM A100 polling stopped automatically after
attempt9 succeeded at07:32:15UTC. Owned session
`tta-cloudfixer-baseline-heads-a100-20261123-r25`, endpoint
`gpu-a100-s-ass1c0-2al4sshtzsyaj`, root task/branch/worktree unchanged.
Actual NVIDIA A100-SXM4-40GB/40960MiB,12CPUs,87528500kB physical RAM verified.
Server peer rotation-feedbackr4 remains protected and untouched. Allocation
receipt is `result/preparation/cloudfixer_baseline_multibackbone_20261123/allocation_success.json`.
First read-only Jupyter probe lost its localWebSocket before writing its
receipt; sameVM console and transport60 reconnect verified the runtime. No
duplicate allocation. Canonical cell1 exact DONE marker observed after Conda
restart; cell2 sameVM condacolab.check passed and environment creation is active.
Drive mount user consent pending on localTTY30053; no inference yet.
New task Drive root `MyDrive/thesis/result/cloudfixer_baseline_heads_20261123`.
Prepared A100v2 reviewedcodeccd0a7c/source snapshotd15a3c5, canonical campaign
810bb93f4037450d47254ba54f8722cce6d4aa4770fb0d253c630402476bc915.
Whole-phase8h/80CU caps count from07:32:11UTC allocation request, reserve5CU
and180s; fresh balance446.69CU/total15.61CUh (twoassignments), owned rate
approximately6.73CUh if peer rate unchanged. Actual all15 ETA remains unknown
until measured B64/maxpoints smoke/capacity; no full run before that gate.
Setup MAX_JOBS=4 chosen for measured12CPU/83.47GiBRAM. Each B64 unit and complete
corruption will be persisted to Drive and independently retrieved/validated.
User authorizes closing this owned runtime after completed tests, archived
results and knowledge; account consent remains user-operated.

## 2026-11-23T07:50:21.629806+00:00 — exact remote package and canonical2 environment verified

[Run/Open] All seven A100v2 package members match reviewed receipt SHA
0e745c7598c6317ba8cf0cc7892d3732f90faad2c2c24a39fa8ea5a7acb18413
on ownedr25; both ZIP CRCs pass and remote receipt was downloaded to host.
98MB single-file upload failed BrokenPipe before a usable target appeared;
12pieces of8MiB(orfinalshortpiece) were joined without replacing existing
files and exact originalheadZIP SHA16cca72d...cb8e6 verified. Immutable source
package/manifest/campaign unchanged. Canonical2 finished only at known
fastrlock wheel error (calmsize/clip built); actual conda Python3.8.20 and
preparationcheckouta458cd46bba1288a3f41302548bc777700cbc7d4 independently
verified. Only this user-authorized error is deferred; canonical3–10 and
GPU/native/data/checkpoint admission remain required.
Sharedtarget fetched to d93d9c4; peerrotation changes must survive latercurated
integration. Latestserverinventory contains onlyownedr25; root neverintervened
inpeer lifetime. Freshaccount444.43CU/6.73CUh/1assignment.
No newaccuracy; nextcanonical3 requires freshphysicalDrive mount after
user-operated Googleconsent alreadyrequested (TTY30053). Ownedr25 preserved.
Proof `knowledge/evidence/cloudfixer_baseline_multibackbone_20261123/r25_package_cell2_verified.json`;
fullcanonical/upload logs and exactsources remainunder taskpreparation.

## 2026-11-23T08:01:18.847809+00:00 — operational preparation reviewed; blocked on Drive consent

[Code/CPU/Open] Seven local operator scripts prepared from accepted earlier
workflow and bound to exact newN8 profile/registeredseed0/frozenstates. First
independent review found3Important recovery gaps: alternate-label bootstrap
concurrency, Drive-only old fullclaim reconciliation, and expiredwindow or
transient terminaldownloads. Round1 fixes all3; four targeted regression
cases and Python3.8 AST/compile pass. Scoped independentre-review SpecPass/
QualityApproved, zeroopenfindings. Root readback verifies six uploadedremote
script SHA256s against final reviewedlocalbytes; nooperator/native/GPUrun
entrypoint invoked. Canonical3–10 stillnotstarted.
Local source/log/receipt preparation ZIP `result/preparation/cloudfixer_baseline_multibackbone_20261123/operational_preparation_r25_v2.zip`
(196647B/SHA195f0ab976cde4436ef25751a8457acb009f55bdd26b96b23b9527df1b8668cc) passesCRC; Drivebackup
pending mount. NewCF-XYZ threehead accuracy remains unmeasured.
Actual user-only blocker: freshDriveGoogleconsent requested via question;
localTTY30053 waits foruserconfirmation, rootmusthandleEnter, thenphysical
mount/knownsharedasset checks andtaskwrite-readback. Next execute canonical3–10
MAX_JOBS4; backupphase1/2 receipts andoperationalZIP, copyonlySHA-verified old
diffusioncache ifavailable, thenreviewedbootstrap→technical→measuredresource
gate→all15→hostrecount/Drivearchive/knowledge/publication→authorizedclose.
Ownedr25 remainslive; nofurtherallocationpoller.8h/80CU countsfrom07:32:11UTC,
includingallwait/setup; reassesstime/balance beforeinference,neverresetspent.

[Run/Open] 2026-11-23T08:15:07.685468+00:00: user requested renewed Drive link and live-status proof.
Freshserverinventory lists exact ownedr25 endpointgpu-a100-s-ass1c0-2al4sshtzsyaj;
sameVMconsole confirms own setupreceipt and physicalDrive is notmounted.
Stale localmountCLI PID31935 retired onlyafter exactargumentidentity check;
VM/kernel notterminated. Fresh `colab drivemount -s` consent waitsTTY33601;
oldTTY30053 isobsolete. User mustcomplete newGoogleconsent, root handlesEnter,
thenphysicalDriveverification beforecanonical3. No newinference or accuracy.
OAuthlink/challenge deliberatelyexcludedfromknowledge. Setup/costclocknotreset.

## 2026-11-23T08:17:22.399057+00:00 — user requires measured batch efficiency

[User report/Decision/Open] User explicitly asks to use memory efficiently
when choosing batch_size. B64 is the current verified-code registration, not
a measured hardware optimum. Current ownedVM has40GiB GPU memory and
83.47GiB systemRAM; GPU working-set and end-to-end examples/sec determine
batch choice, with hostRSS/availableRAM also checked.
After user-operatedDriveconsent and canonical/native setup, first measure
the registered B64 Gaussian and worst-cardinality Upsampling2048 path.
If measured headroom allows, compare boundedB96/B128 resource-only probes
using the exact fixedN8/threehead computation (warmup then timed repetitions).
Record allocated/reserved peak VRAM, actual free/total VRAM, hostRSS/availableRAM,
wallseconds andexamples/sec. Choose by throughput withmemoryheadroom; no
accuracy/label-based selection andnochange toN8/K80/tau/.95/PMprobes.
A higher batch is admitted only after real native/capacity measurements and
reviewed batch-aware manifest/runner/analyzer/recovery support; currentB64
checks cannot just be bypassed. If largerbatch is chosen, newimmutable
manifest/campaign and full all15 atone commonbatch are mandatory; keepB64
technical artifacts separate and disclose originalCFreference usedB64.
No fullbenchmark has started; noRAM-efficiency or optimum claim is established.
DriveconsentTTY33601 remains the currentuser-operated blocker.

[Run/Open] 2026-11-23T08:37:29.955614+00:00: user saidcontinue. Enter on oldmountTTY33601 produced
TimeoutError, no successmarker; sameVMconsole physicalDriveFalse/MyDriveFalse.
Sameownedr25 serverassignment live. FreshmountTTY68525 asksrenewedGoogleconsent;
asyncquestion delivered, no accountapproval inferredfromcontinue. PriorMountCLI
exited1; no research/nativephase started or duplicated. Newprotectedpeer
`tta-pca-all15-a100-20261123-r4` endpointgpu-a100-s-usc1b0-21ic5pfeiqb4w
observedread-only, untouched. Shared436.65CU/13.46CUh/twoassignments; ownlast
confirmed6.73CUh. Allocationanchor07:32:11UTC and8h/80CU unchanged.
Resource-onlyprobe preparation nowassignedbaseline_batch_probe from ignored
batch-probe-brief.md; existingreviewedproductionB64package untouched until
real measurements justify separately reviewednewregistration. Noaccuracy.

## 2026-11-23T08:56:56.721134+00:00 — Drive consent resolved and canonical setup proceeds

[Run] User confirmed newGoogleconsent. Credentials propagated, first mount
reportedmountfailed; sameVM inspectedphysicalFalse/noactiveDriveFS research
work, renewedmountreusedcompletedconsent withoutnewprompt andreturnedMounted.
Independentphysicalmount/taskwrite-readback/sharedassetchecks pass. SavedCF
65528957BarchiveSHA bcb64ea0...cfe07 verified; noresultsrerun.
Initial40member196647B operational/source/logZIP persistedDrive, downloaded
freshhost, SHA195f0ab9...68cc/CRC pass. ThisisDriveFSreadback, notindependent
cloudsyncproof. Exact159801477B priorb64841d0...5a5a copied fromownedoldcache
tonewtaskDrive withhashchecks. Canonical3 exactDONE/exit0/phasebackup pass;
4running onprimarydriver15316, MAX_JOBS4. The firsthostdriverfailed onlyat
metadatakey lookup beforesubmittinganyremotephase; preservedfailedsource/log,
v2schemafix afterall10sources/wrappers byteexactcheck. No duplicatecell3.
NoGPUaccuracyyet. Next4–10/native/smoke/replay/B64capacity, independently
reviewedresourceprobes, measuredbatchdecision/newcampaignifneeded, fulltest.
Source/currentcontinuation andDriveevidence recordedinr25_drive_and_canonical3.json.

## 2026-11-23T09:12:47.261474+00:00 — native setup and resource probe preparation

[Run/Code/CPU] Canonical4 prepare,5 EMD,6 Chamfer passed exactwrappermarkers
andphysicalcompletionfiles; sources/stdout/receiptsbackedDrive. Canonical7
firstCLI lostWS inCWDprelude(execution.py217), beforephasebody. Registered
kernel independentlyidle viaJupyterGET, noactivecompiler/PointNetmarker;
retiredonlyownlocalfailedCLI44247, preservedfailurelog/exit−15. SameVM
retry01 ofexact7SOURCE passedpointnet2.complete andDONE;8PVCNNactive.
NoVMreset/peerintervention orduplicatedPointNetbuild.
Resourceprobe initially3reviewissues, round1addressedall3 butnewpre-spawn
no-launchreconciliationgap; round2fixedandindependentreviewSpec/QualityPass,
zeroopenfindings.14CPUchecks. AcceptedprobeSHA
a62fb66fc2c4c0777a102d3a913e05fb1758e00c5f1efce9b438a1c7394a6a25.
7-member25449B source/test/reviewZIP SHA
6404f00f1bb1c5e897da6d3b699cc26d742c8579da0f75476a4de143b6ff2f0d
passesDrive→freshhost SHA/CRC. Actualresourceprobes requirecanonical10/native/
B64technicalfirst; no newGPUaccuracyorbatchoptimalityclaim.
At09:05–09:06 freshaccount429.94CU/13.46CUh/twoassignments; own6.73CUh
lastconfirmed. NativebuildMAX_JOBS4.8h/80CUallocationanchor unchanged.

## 2026-11-23T09:23:34.913347+00:00 — canonical10 verified, extra native bootstrap active

[Run] All10 exactnotebook SOURCE bodies completed inrequiredorder, sameVM
aftercell1 Condarestart; onlycell2knownfastrlockfail deferred afteractual
Python3.8.20 proof. EMD/Chamfer/PointNet++/PVCNN/FPS-gatherforward/backward
physicalmarkersandchecks pass.15severity5 arrays+labels (16registeredfiles)
allSHA-matchA100v2; Torch2.1.2+cu121,NumPy1.21.2,CUDA12.1,A10040GB.
Canonical9firstpreludelostWS beforebody; noactiveunzip/datafile, registered
kernelidle. Oldlocalhardwareprobe31642and9CLI44767 wereleftaliveaftertheir
exceptions; retiredonlytheseLOCALclients, preservedfailurelogs. SameVM9–10
retry02 passed. ExtraorphanWSclientinterference ispossible, notproven.
Canonical53member133133Bsource/log/receiptZIP SHA
2d13ececafe750a447c6a1d1787fd65279ee77a74782762bc10f4c6297661729
passesDrive→freshhostSHA/CRC; noglobalpipconsistencyclaim. Generalnotebook
LION/PointMAE assetchecks do notmakeLION partofCF-XYZ experiments.
Source-bound shortstarterlaunchedbootstrap01 PID64845, detachedConda3ddenv;
log `/content/cf_baseline_bootstrap01_driver.log`. ExactA100v2package/ownsession
checks precedecompile; pinnedPyTorch3D2f11ddc andChamferf86f6f7 build/actualGPU
checks precedesetupreceipt/deployment. CurrentPyTorch3Dcompileactive.
Nextactualnativecompletion/exit thenstart_technical01.py → B64smoke/replay/
profile/maxpointscapacity → resource-onlybatchchoice → fullgate/all15.
Noaccuracyoroptimalbatch claim. Global8h/80CUanchor unchanged.

## 2026-11-23T09:35:31.175845+00:00 — real B64 technical admission and resource screen

[Run] Extraofficialnativebackward/KNNGPUprobe passed; actualbootstrapchild
exit0. Detachedtechnical01 PID74494 passed sixsmokeunits (Background/Rotation/
Gaussian,4objectblocks), freshprocesscache replay withidenticalpayloads and
zeronewreservations, thenGaussianB64 andUpsampling2048×B64 validation.
Allprior/headstates,seed0boundaries,candidate20/10/true0,9denoisercalls,
float64PM andtrue-terminal checks passed inrawunits. Runtime signatureSHA
7d35f4704bee15fa149069de47c18522773ae371c8cb60ea0f404991dcadf250.
Gaussian64 operation7.628720s,allocatedpeak5102.585MiB; Upsampling64
operation15.624514s,allocatedpeak18173.398MiB. These are initialtechnical
capacity observations, notall15 throughputoraccuracy.
Resource-onlysteadyB64Gaussianpassedactualexit/settlement/sourcebindings;
timedwall7.053s/7.073s,peakreserved9.16GiB. B64Upsamplingprobe active.
Eachcandidateusesfreshsharedaccountsnapshot; currenttestedsourceunchanged.
No fulltestlaunch oraccuracy-basedselection; 96/128stillunmeasured.

## 2026-11-23T09:58:56.570089+00:00 — Ölçüme dayalı B96 seçimi ve yeni kayıt

[Run/Code/CPU] Gaussian ve en büyük Upsampling girdisinde her aday için bir
ısınma ve iki zamanlı tekrar kullanıldı. Süre; veri aktarımı, üç donmuş model,
N8 proximal akış, ham doğrulama ve Drive kaydını kapsıyor. Seçim yalnızca
süre ve bellek değerlerinden yapıldı.

| Batch | Gaussian örnek/s | Upsampling örnek/s | En düşük GPU bellek payı | Karar |
| --- | ---: | ---: | ---: | --- |
| 64 | 9.061610 | 4.258317 | %48.3006 | Uygun referans |
| 96 | 9.853039 | 4.358689 | %23.7565 | Seçildi |
| 128 | Gaussian tamamlandı | CUDA OOM | Ölçülemedi | Uygun değil |

B96 için geometrik ortalama hız6.553345 örnek/s, B64 için6.211861 örnek/s;
artış yaklaşık%5.50. Önceden kaydedilen%15GPU/%10sistemRAM payı ve%5B64
yakınlık kuralı kullanıldı. B96 sistemRAM payı en az%95.17. B128Upsampling
ısınmasında16.02GiB tahsis isteği CUDAOOM verdi; gerçekçocuk çıkışı1, zaman
aşımıFalse, rezervasyon/settlement/hata kaydı korundu. Aynı başarısız etiket
yeniden çalıştırılmadı. Bu karar test edilen üç aday ve bu ortam içindir.

Yeni üretim kodu `a979bce`: B64/B96/B128 profil kapsamı, manifestten türetilen
blok/arşiv sayısı, eskiB32/B64 uyumluluğu ve yanlışbatchcache reddi.
BağımsızSPEC/QUALITYPASS;0bulgu.272ilgili ve1110CPUtesti geçti,2skip.
N8/K80/tau.1/.95, PM20/10/true0, üçhead, checkpointler ve matematik sabit.
B96 tamtest26blok/corruption,390blok/15corruption,sonblok68örnek.
Seçili manifest kampanyası `e8df74eb3976517f74452c49363df953ac5d103e4ff0cc6fb265d327769b0427`,
sourcea979bce ve taşıma makbuzuSHA`48f93eab2f5891eafca6e985c18a7a51fc17fea7ab1a5884a1d3f1293dcae988`.
98MBheadZIP'in tüm üye baytları yeni paketle karşılaştırılıp aynı olduğu
doğrulandı; mevcut VM kopyası yeni taşıma makbuzunda kullanıldı. Manifest
kimliği bu taşıma tercihinden etkilenmedi. YeniROOT/Drive `selected_b96`
alanları eskiB64 teknik ve kaynak ölçümlerinden ayrı. Nativekaynak/ELF/ortam
kimlikleri kontrol edilerek aynıVM kurulum fazı yeniden kullanılacak;
paketin gerçeknativeGPU kontrolü ve yeniB96smoke/replay/profil/kapasite
kontrolleri tamtestten önce zorunlu.

OriginalCF referansıB64; yeniB96 blokları geometri RNG seed'ini değiştirir.
Kıyas, aynınesne/etiket/başlık/checkpoint üzerinden farklıyöntem akışlarını
karşılaştırır; ortaknoise iddiası yoktur. AynıB96 koşusunun PM/terminal
okumaları tek geometri/noise akışını paylaşır. Tamtest henüz başlamadı.

## 2026-11-23T10:13:52.885463+00:00 — B96 tam test başladı

[Run] SeçilenB96 kampanyasıe8df74eb...b0427, sourcea979bce, sameownedr25.
Yeni nativeGPU kontrolü/gerçekchildexit0, altıB4smoke, ayrıprocessaynıcache
tekrarı,Gaussian96 veUpsampling2048×96 geçerli. YeniGaussian96profil ile
öncekiB96kaynakölçümünün source/candidate/terminal logits, PMve adayprob,
input/mask/cloudhash ve geometryseed alanları birebir aynı; manifest/unit
kimliği ayrı tutuldu. RuntimeSHA7d35f470...f250aynı.
Sonkapasite:Gaussian10.331127s/96,peak7542.946MiB;Upsampling22.555571s/96,
peak27149.165MiB. Kaynakbellekölçümü75üye/8287577B arşiviSHA
0682646cf50fdb82a99526da411e0a4b4a4dfefc208c079c4f21721574d380a5
Drive→hostSHA/CRC ve15hamunit/1344tekrar+ısınma gözlemiCPUdoğrulamasını geçti.

Tamworker10:10:53.725143UTC başladı. GerçekworkerPID106919, supervisory
CondaPID105783; yerellog `/content/cf_baseline_heads_a100_b96/full01_worker.log`.
Tam2468×15/s5/seed0, üçhead,390blok,sonblok68. Her96girdi/RNGDrivecommit,
hercorruption26bloktamamlanıncaSHAZIP/3headreceipt/cursorlast; hostcollector
aktif (tool4699), `result/modelnet40_c/cloudfixer_baseline_heads/e8df74eb3976/retrieval_20261123T101143Z`.
Başlangıçkapısı:417.03CU,6.73CUh/tekassignment,temkinliETA11430.84s≈3.18h;
fundeddeadline13:20:32UTC.8h/80CU/reserve5CU+180s başlangıç07:32:11UTC
korunuyor; önceki aşamalar bütçeye dahildir. Öncekimeslektaşruntime'ına
müdahale edilmedi; güncelaggregate6.73CUh gözlendi.

İlkUniformblokları kaydedildi; henüz tamcorruption/all15 accuracy yok.
Asıl çıkışdosyası full01_worker_exit.json, DriveI/O'danönceyazılır.
CLI kopması yenidenbaşlatma nedeni değildir; aynıPID/log/receipt incelenir.
Tamtest/recount/kıyas/arşiv/knowledge/publication tamamlanınca kullanıcının
mevcut talimatıyla yalnızownedr25 cloudflush ve kapatma yapılacak.

## 2026-11-23T10:33:08.155034+00:00 — ilk dört corruption güvence altında

[Run/Partial] Aynı owned A100r25/full01 devam ediyor. Uniform, Gaussian,
Background ve Impulse: her biri 26 blok, 2468 özgün ID ve üç donmuş head;
Drive ZIP/cursor/head receipt, SHA/CRC, logit/probability/etiket/ID/RNG/frozen
kontrolleri host collector tarafından bağımsız doğrulandı. Toplam 104 blok,
9872 corruption gözlemi/head güvence altında; bu all15 sonucu değildir.
Upsampling aktif; yeni inference veya tekrar koşusu başlatılmadı.

[Code/CPU] Latest shared target 24be2e9 üzerinde yeni task-owned integration
checkout hazırlandı; yalnız beş gerekli runner/packager/analyzer/setup/test
dosyası seçildi. Ortak cloudfixer_diffusion.py ve peer çalışmaları korundu.
159 ilgili CPU testi geçti; eski deney sampler'ı ile shared default-path
arasında sekiz synthetic CPU durumda cloud/metadata/RNG birebir eşit.
Bu gerçek CUDA/checkpoint replay değildir; production GPU source a979bce
değiştirilmedi. Evidence: integration_default_sampler_parity.json.
Tam test/recount/arşiv/knowledge/publication ve yalnız ownedr25 kapatma bekliyor.

## 2026-11-23T11:02:29.007306+00:00 — 10/15 tam corruption ve son kanıt betikleri

[Run/Partial] Aynı full01/A100r25 devam ediyor. Uniform, Gaussian, Background,
Impulse, Upsampling, Distortion RBF, RBF inverse, Density, Density increase
ve Shear: her biri 26 blok/2468 ID/üç head; toplam 260 blok ve 24680
corruption gözlemi/head Drive→host bağımsız SHA/CRC/ham logit/etiket/ID/RNG
doğrulamasını geçti. Rotation aktif; all15 ortalaması henüz yok.

[Code/CPU] Son arşiv/rapor betiklerinde ilk bağımsız incelemenin beş önemli
bulgusu tek düzeltme turunda giderildi; kapsamlı yeniden sayımın sealed ZIP
ve tabloya bağlanması, sabit source/probe kimlikleri, güvenli allowlist ve
kesintiye dayanıklı değişmez yayın kontrolleri eklendi. Sekiz CPU regresyon
kontrolü, Python3.8 AST ve gerçek Uniform ham-arşiv kontrolü geçti. Yeniden
inceleme Spec/Quality PASS, açık bulgu0. Betikler henüz tam-test sonrası
çalıştırılmadı. VM'ye yüklenen capture source SHA
99e265f55746fb8e7213ccc1a538065f4af4690f26e51f49a7931f13d85a5b58
yerel kaynakla eşleşiyor. Full worker/collector ve bilimsel yöntem değişmedi.

[Run/CPU] Ortak branch hazırlığında 159 ilgili +15 rotation CPU kontrolü
geçti; peer diffusion/pose dosyaları korundu. Yalnız beş gerekli kod/test
dosyasının integration hazırlık commit'i6ae0338; yayın henüz yapılmadı.
Kanıtlar: partial10_validation.json, final_evidence_helpers_acceptance.json.
Sonraki adım: kalan beş corruption ve actual exit0, terminal kaynak/receipt
arşivi, tekrar ham sayım/final arşiv, Drive→freshhost doğrulaması, ayrıntılı
knowledge, son bağımsız review/yayın, official cloudflush ve yetkili ownedr25 kapatma.

## 2026-11-23T11:31:46.284956+00:00 — all15 bilimsel sonuç kabulü, son Drive taşıması bekliyor

[Run/Validated] Full01 gerçek exit0;15/15 corruption,390blok,37020gözlem/head,
135accuracy+135pairedsatır hostcollector ve ikinci ZIP'ten ham yeniden sayım
ile doğrulandı. Denetimli tam tur4500.207551s≈75.0dk. Kaynaka979bce,
B96/seed0/s5, önceki bütün GPU hazırlık süreleri allocation07:32:11'e dahildir.
DGCNN source58.835764/terminal70.680713/PM71.139924/CF71.277688%;
CurveNet64.011345/73.841167/74.243652/75.931929%;
PointNeXt65.837385/73.987034/74.278768/75.018909%.
PM kendi N8 terminalini üçünde de yükseltir; CF toplamda üçünde de öndedir.
Diğer13'te PM net+689/+120/+451; Background+Rotation CF avantajı740/745/725.
Ayrıntılar: cloudfixer_baseline_multibackbone_results_20261123.md.

Son bundle406927870B SHA c392dce804c213a21e97769590e3a036ee80deefb9b0d6379689958530646265,
`result/modelnet40_c/cloudfixer_baseline_heads/e8df74eb3976/final_20261123T112717Z.zip`;
7zorunludosya,15değişmez ZIP,exactsource/head/native/komparator/probe/OOM
kanıtları içeriyor.154üyelik terminalops1920976B ZIP SHA
03731758a98355a7233863f756d02f8ab76efc25b5c06da23b9bd5f7ccec7dbc
Drive→hostSHA/CRCveactualcaptureexit0 geçti. Nihai bundle tekparçaCLIupload
HTTP500 döndü; aynıVMls ohedefinoluşmadığını doğruladı. Bilimsel hamlar
vehostfinal güvenli.8MiBparçalı immutabletaşıma hazırlığı sürüyor; sonbundle
Drive→freshhostSHA/CRC,knowledgepublication,officialcloudflushveyalnızownedr25
kapatma henüz bekliyor. Yeniinference/tuningyok.

## 2026-11-23T11:59:34.084239+00:00 — nihai Drive→host arşiv ve bütün-branch review geçti

[Run/Validated]49parça+manifest+receipt+publisher,52CLIinvocationactualexit0.
VMherparçayı ve406927870B birleşimSHA'sını kontrol etti; stagedimmutable
Drivepublishactualexit0. Freshhostilk90sGETsınırınatakıldı; aynıimmutable
Drivekaynağından600sboundileikincideneme137.494s'deCLIexit0 döndü.
SonhostZIP406927870B/SHA c392dce804c213a21e97769590e3a036ee80deefb9b0d6379689958530646265,
141safeuniqueüyedeCRC geçti. Yerelsonkopya:
`result/modelnet40_c/cloudfixer_baseline_heads/e8df74eb3976/drive_download_20261123T1155Z/final_20261123T112717Z.zip`.
Drive `MyDrive/thesis/result/cloudfixer_baseline_heads_20261123/selected_b96/`
altındaaynısonZIP+originalreceipt+DriveFSreadbackproof mevcut.
Bu fizikselDriveFSreadbackvefreshhostdoğrulamasıdır; officialcloudflush henüzbekliyor.

[Code/Review] Bütüncuratedbranch6f4abdd..ebe787f bağımsızreview:
0Critical/0Important/1Minor. Seed_for yorumununprofilegöreifadesi
koddan doğrulanıp yalnızyorumdüzeltildi(root4d89c14/sharedprep464f547);
ASTparentilebirebir, scopedrereview0Critical/Important/Minor,ReadyToMerge.
Bilimsel sonuç/kod davranışı değişmedi. Kaynak/Gitbilimselkayıtlarhazır;
yayın, knowledge/sourcepacketDrivefreshproof,officialflushveyetkiliownedr25
kapatma sıradadır. Kanıtlar: final_drive_verification.json,whole_branch_acceptance.json.

## 2026-11-23T12:03:56.501150+00:00 — seçili kod/knowledge normal yayın doğrulandı

[Code/Run] `origin/thesis-integration` normalfast-forward6f4abdd→7b438d9
başarılı(exit0); bağımsız `git ls-remote` tamcommit
`7b438d9b3faefa08662130494f661525155f8eea` döndürdü.28gerekli dosya, beşproduction/testdeğişikliği
vebilimselnot/compactevidence; peerPCA/rotation/background dosyalarıvekabul
edilmişhistorykorundu. Ortakdiffusiondosyası eskiwholefileiledeğiştirilmedi.
Kaynakworktree/branch veana/diğercheckout'lar korundu; main/upstreampush yok.
Soncode/knowledgebütün-branchvecommentrereview0Critical/Important/Minor.

Sourcepacket yedeği/officialcloudflush/yalnızownedr25 kapatma henüzbekliyor.
Bunlar tamamlanınca ekclosuremetadata aynıtarget'a normalpushilekaydedilecek.
Raw/sourcebundleDrive→freshhostverified; bilimselsonuçdeğişikliği/yeniGPU
koşusu yok. Kanıt: primary_publication.json.

## 2026-11-23 — Görev tamamlandı: cloud flush ve r25 kapatma

[Run/Complete] Tam 2468×15/s5/seed0, üç donmuş head ve390blok sonuçları kabul edildi.
Kod ve bilimsel knowledge primary `7b438d9b3faefa08662130494f661525155f8eea`
ile normal fast-forward yayımlandı ve remote HEAD bağımsız doğrulandı.

Raw/source: `final_20261123T112717Z.zip`,406927870B,
SHA `c392dce804c213a21e97769590e3a036ee80deefb9b0d6379689958530646265`;
Drive→freshhost141safeüyedeCRC ve tamkimlik geçti. Knowledge/source:
`knowledge_source_publication_20261123T121611Z.zip`,757552B,
SHA `7f95c4d776018ace4c4b1356644adbd5e1b3065e4065c297eadc4432c4c86fd3`;
207safeüyedeCRC ve bağımsızhostreceiptSHA doğrulandı. İkisi de Drive
`MyDrive/thesis/result/cloudfixer_baseline_heads_20261123/selected_b96/` altında.
Son yerel packet: `result/preparation/cloudfixer_baseline_multibackbone_20261123/publication_drive_download_20261123T1218Z/`.

[Run/Code] İlk notebookCLI çağrısı execution.py217 CWDprelude'de bağlantıyı
kaybetti;240s outerbound sonlandı. Kernel idle, flushstart/result yoktu:
betik gövdesi çalışmamıştı. Defaultshell python3 readonlyprobe'da Google
modülü yoktu; sistem `/usr/bin/python3.real` resmi modül, Drivebinary ve
mount önkoşullarını geçti. Aynı reviewed/packetSHA bağlı betik (58107c1d…)
ColabCLI console'da sistem Python ile yalnız bir kez çalıştırıldı, actualexit0.
Bu bir model/GPU yeniden koşusu değildir. Tam CLI hata kaydı ve uyarlama
`runtime_closure.json` içinde korunur; bilimsel kaynak ve sonuçlar değişmedi.

Resmi `google.colab.drive.flush_and_unmount(timeout_ms=120000)`
12:27:17.959406→12:27:19.622918UTC geçti; fizikselDrive unmounted.
OfficialfunctionSHA `3bce624dc76a5b1f3c59690368d1d47c2a41e023023ad7fa07149b3ecf18433b`.
Flushreceipt VM'den host'a indirildi ve doğrulandı. Kullanıcının sonuç ve
knowledge tamamlandıktan sonra kapatma yetkisiyle SADECEowned
`tta-cloudfixer-baseline-heads-a100-20261123-r25` 12:28:49→12:28:50UTC,
`colab stop -s` exit0 ile kapatıldı. Bağımsız poststop serverenvanteri0aktif,
hesap0.00CU/h ve401.33CU gösterdi. Peer/unknownruntime'larına müdahale edilmedi.

Toplam tahsis 4.944230saat (17799.227s), bütünsetup/consent/
probe/transfer dahil;6.73CU/h gözlenen hızla tahmini 33.274666CU.
Bu ayrı çekilmiş vendor faturası değildir.8h/80CU sınırları aşılmadı.
Tam denetimli GPUtur4500.207551s≈75.0dk. Yeni GPUişi veya consent engeli yok.
Kapanış metadata'sı host'ta kaydedilip aynı sharedbranch'e normalpush ile eklenir.

## 2026-11-23 — Üç source model sonucunun corruption bazında ayrıntılı kaydı

[User report/Run/Derived] Kullanıcı corruption özelindeki sonuçları ayrıntılarıyla knowledge’a kaydedip thesis-integration’a pushlamayı istedi. Kaynak branch research/cloudfixer-transfer-20261114, başlangıç HEAD8d5c058; güncel shared hedef7399c17 doğrulandı. Yeni deney/Colab çağrısı, model/politika/parametre değişikliği veya test etiketiyle seçim yapılmadı.

[Run] Mühürlü406927870B ZIP SHA c392dce804c213a21e97769590e3a036ee80deefb9b0d6379689958530646265 ve içindeki recount.json SHA4abebb4d7d6b58c2d97f6fbf1d6d6f659e7b292deaa8bd1a36e2f2fa5f460fed doğrulandı. 15corruption×3model, her hücre2468ID/s5/seed0;135accuracy kaydı,135paired kayıt ve9toplam tutarlı. Mevcut45accuracy satırındaki270alan ayrıca eşleşti. Yeni45doğru/net ve45eşleşmeli satırdaki540tamsayı kaynakla karşılaştırıldı.

DGCNN/Impulse PM ve terminal aynı2194doğruya rağmen22/22yalnız-doğru, CurveNet/DensityIncrease aynı2114doğruya rağmen33/33yalnız-doğru içerir. En azbir düzeltme/readout’un source-only’den düşük olduğu9hücre ayrı tabloya alındı. Kazanç, kayıp ve negatif sonuçlar korunur; farklı CF B64/native RNG ile bizim B96/unitfork farkı ve tek-seed sınırı açık tutulur.

Kayıt: [corruption ayrıntıları](cloudfixer_baseline_corruption_diagnostics_20261123.md). Kaynak/derivasyon doğrulaması: evidence/cloudfixer_corruption_record_20261123/verification.json. Bilimsel GPU kaynağıa979bce; eski arşiv ve önceki sonuçlar değiştirilmedi. Bu güncelleme yalnız knowledge ve kompakt doğrulama kaydıdır. Bağımsız seed/CI ve ayrı terminal-only süre hâlâ ölçülmedi.

## 2026-11-23 — Yüzey normali kaynağı ve 512 nesnelik GPU doğrulaması

[Paper/Code/Open] [Straub vd. CVPR 2014](papers/straub2014_manhattan_frames.md) ve [512 nesne protokolü](cloudfixer_surface512_gpu_20261123.md) kaydedildi. Sabit SHA/doğrulanmış dört eski örnek, iki-yol karşılaştırması ve koşullu tek aday tam test hazırlandı.


## 2026-11-24 — Rotation kazancı ayrı panelde doğrulandı, dokuz bozulmada küçük kayıp görüldü

[Run/Decision] Point2Vec/s5/B1, 512 nesne × 16 koşul × üç ortak seed. Yüzey onaylı t50 PCA, Rotation PM %46,09 → %64,58 (+18,49 puan, 284 düzelen, 0 bozulan) ve all-15 PM %73,90 → %75,14 (+1,24, nominal nesne-kümeli %95 aralık [+0,95, +1,52]) verdi. Clean %91,34. Diğer 14 türde +0,01 puan, ancak dokuz satırda kayıp. Eşli all-15 p50/p95 +%2,16/+%1,10. Her türü koruma ölçütü geçilmedi, tam tarama açılmadı. Ham ZIP ve Drive kopyası f44dc30 kaynağıyla doğrulandı, r8 21:41 UTC’de kapatıldı. [Satır tablosu, süre, kaynak ve arşiv](cloudfixer_surface512_gpu_20261123.md#512-nesnede-doğrulama-sonucu).

[User report/Code, 2026-11-24] Kullanıcı isteğiyle sabit yüzey onaylı t50 PCA için seed 2 tam Point2Vec taraması açıldı. Pilot kararı korunuyor. 37.020 nesne-bozulmanın 7.680'inde arşiv eşleşmesi doğrulandı, 29.340 yeni aday ölçümü planlandı. [Protokol ve yürütme](cloudfixer_surfacefull_gpu_20261124.md)

[Run/Open, 2026-11-24] Tam tarama için High-RAM A100 r34 atandı. Standart A100 ve L4 kapatıldı. r34 üzerinde Drive ve önceki 512 nesnelik pilot ZIP’inin SHA-256 değeri doğrulandı. [Oturum, donanım ve kalibrasyon kapsamı](cloudfixer_surfacefull_gpu_20261124.md)

[Run, 2026-11-24 16:35 UTC] r34 High-RAM A100 üzerinde on kurulum hücresi, beş sayısal GPU kontrolü ve 15 ModelNet40-C dizisi doğrulandı. [Kurulum kaydı](evidence/surfacefull_20261124/r34_setup.json)

[Run/Open, 2026-11-24 16:58 UTC] Point2Vec tam tarama kontrolleri geçti, düzeltilmiş yürütücüyle ilk dört nesnelik Drive blokları kaydedildi. Background’da B2–B8 daha yüksek throughput verdi, logit eşdeğerliği için B1 seçildi. [Ölçüm ve kimlik kayıtları](evidence/surfacefull_20261124/r34_first_blocks.json)

[Run, 2026-11-24T19:38:35.053613+00:00] Rotation PM %48,06 → %64,95 (+16,90 puan). All-15 PM %74,95 → %76,34 (+1,39 puan). CloudFixer all-15 %77,24. Diğer 14 bozulmanın 3 tanesinde adayın PM doğru sayısı tarihsel baseline’ın altında kaldı. [Tam test ve oturum kapanışı](cloudfixer_surfacefull_gpu_20261124.md#tam-test-sonucu)


## 2026-11-28 — t50 seçiminden PM kararına

[Code/Run] 25 noktalı levhada aynı PCA önerisi iki farklı geometride denetlendi. XZ eğimi için iki yüzey grubunda skor 0,88302 → 1 oldu ve 20° kabul edildi. XY düzlemi içinde dönüşte skor 1 → 1 kaldı ve öneri reddedildi. Eşli pilotun iki gerçek Rotation kaydı, ID 1450 için düzelen PM tahminini ve ID 633 için yüzey vetosundan sonraki eşit çıktıları gösteriyor. A100 B1 all-15 medyan ek süresi 5,29 ms, Rotation medyan ek süresi 4,67 ms. [Sayısal örnek, kod ve ham kayıtlar](cloudfixer_surface_walkthrough_20261128.md)

[Run/Open, 2026-11-28 13:42 UTC] Dört-model B1 kalibrasyonu ve ilk Drive bloklarının bağımsız okuması geçti. Uniform ID 0–159 için dört modelde 640 kararın PM ve t0 değerleri logitlerden doğrulandı. Tarihsel Point-MAE CF envanteri bir tam Background ve 128 nesnelik eşli panel verdi. [Deney ve bilimsel kaynak](cloudfixer_surface_four_models_20261128.md)

[Run/Open, 2026-11-28 14:16 UTC] r3 artık sunucu envanterinde yer almıyor. Son 29 Uniform bloğundaki 3.712 kararın yerel SHA ve logit yeniden sayımı doğrulandı. Aynı bilimsel kaynaktan A100 kurtarma fazı açıldı. [Son blok ve arşiv parmak izi](evidence/cloudfixer_surface_four_20261128/r3_interruption.json)

[Paper/Code/Inference, 2026-11-28] 24 sağ-elli global PCA çerçevesi ve kimliğe yakınlık için Li vd. (ICCV 2021, §6.1 Eş. 5), yerel PCA normali için Hoppe vd. (1992, §3.2), düzlemsellik ağırlığının tam formülü için Weinmann vd. (2014, Tablo 1) kaynaklandırıldı. Git tarihinde açık ilham kaydı olan Straub vd. korunuyor. Katkı iddiası t50 önerisi, bozuk girdiden yüzey onayı ve sonraki SCD zincirine koşullu aktarımın birleşimine daraltıldı. Kaynak dalı research/surface-attribution-20261128, taban b9261c4. [Karşılaştırma, kanıt ve atıf metni](cloudfixer_surface_attribution_20261128.md)

[Run, 2026-11-28 17.24 UTC] r24 üzerinden yapılan bağımsız Drive okumasıyla r3 kurtarma sınırı 928’den 1.024 Uniform nesnesine çıktı. Toplam 4.096 PM/t0 kaydı doğrulandı. [Kurtarılan bloklar ve SHA değerleri](evidence/cloudfixer_surface_four_20261128/r24_drive_recovery.json)

### 2026-11-28 — ScanObjectNN-C için CloudFixer transferi

[Code/Artifact/Open] Beş Scan sınıflandırıcısı ve temiz ModelNet40 XYZ prior dosyaları yerelde SHA-256 ile doğrulandı. Point2Vec resmî kaydı 15 sınıf, main_split/perturbed=True, son katman 15×256. Kabul edilmiş 581 nesnelik 17 Scan dosyası r9 manifestine eşlendi. Yeni GPU ölçümü tahsis ve yürütmeye bağlı. [Deney ve dosya kimlikleri](cloudfixer_scan_20261128.md).

## 2026-11-28 — Scan CloudFixer kesinti ve kurtarma kontrolü

[Code/Run/CPU] Sabit çıktı kimliğiyle her geometri ve her dondurulmuş model bloğu için Drive kaydı ve bağımsız host geri okuması eklendi. Kesinti, kayıp Drive kopyası ve bozuk içerik senaryoları sınandı. 154 test ile 11 alt test geçti. GPU doğruluk ölçümü hâlen bekliyor. [Yazma sırası, tekrar sayımı ve kurtarma komutu](cloudfixer_scan_20261128.md#drive-üzerinde-blok-bazında-devam).

## 2026-11-29 — ScanObjectNN-C beş model için tamamlandı

[Run] Şiddet 5 taramasında dört modelin genel doğruluğu arttı. En büyük artış DGCNN’de 739 ek doğru tahminle +8,48 puandı. Point2Vec 59 daha az doğru tahminle −0,68 puan değişti. Temiz kontrolde beş model de geriledi. 11.680 blok bağımsız olarak yeniden sayıldı. [Genel ve koşul bazında sonuçlar](cloudfixer_scan_20261128.md#beş-modelin-tam-test-sonucu).

[Run, 2026-11-29 04:44 UTC] Dört modelde 148.080 PM/t0 kaydı ve 1.170 kapalı blok doğrulandı. All-15 aday PM doğrulukları DGCNN %71,92, CurveNet %74,68, PointNeXt %75,56, Point-MAE %71,76. [Tam deney ve tablolar](cloudfixer_surface_four_models_20261128.md#tam-test-sonucu)

[Run] 2026-11-29T04:46:41.321401+00:00 tarihinde r24 Drive yazmaları tamamlandı ve bu işe ait tta-surface-four-models-a100-20261128-r24 sunucu envanterinden kaldırıldı. Dört modelin doğrulanmış sonuçları daha önce 8bc5b395c7ba ile yayımlandı. [Kapanış kaydı](evidence/cloudfixer_surface_four_20261128/closure.json).

## 2026-11-29 — Yüzey onaylı t50 PCA + geç PM tez baseline’ı seçildi

[User report/Decision] Kullanıcının sonuç tesliminden sonraki kararıyla yeni çalışmaların referansı `pose_pca_surface_t50` + geç PM oldu. 21 Kasım’da seçilen XYZ proximal N8/K80 SCD + PM ve orijinal plain CloudFixer ayrı karşılaştırma yöntemleridir. Dört modelin tam testi `experiment/surface-four-models-20261128` dalından yayımlandı. Deney, Drive ve kapanış kayıtlarını içeren ortak dal sürümü `0ddc0fa` idi. [Güncel yöntem ve komutlar](current_baseline.md)

[Run/Inference] Dört modelin 60 hücresinde PM ve gerçek t0 sayımları yeniden doğrulandı. ModelNet40-C şiddet 5’te önceki SCD + PM’ye karşı Rotation kazanımı DGCNN’de +11,95, CurveNet’te +5,15, PointNeXt’te +17,87 puan. Point2Vec’in ayrı seed-2 tam koşusunda +16,90 puan. Bu dört modelde plain CF Rotation’da öndedir. Dört yeni modelde yüzey dönüşü 916/2.468 Rotation geometrisinde kabul edildi. Point-MAE’nin genel PM doğruluğu %71,76. Tarihsel CF ile eşleşen 1.920 karardaki fark +4,58 puan, tam Background farkı −15,11 puan. Tarihsel tam Point-MAE referansı ve ek bağımsız seed sonuçları açık kalır. [Tam deney ve alt kümeler](cloudfixer_surface_four_models_20261128.md#tam-test-sonucu)

[Code/Run] `run_baseline.py verify` ile Drive’dan alınan 1.170 blokluk ZIP’in SHA-256 değeri, 148.080 karar ve sekiz özet satırı doğrulandı. Point2Vec’in ayrı arşivinde 9.255 blok, 37.020 karar ve 7.680 pilot kaydı doğrulandı. Kaydedilmiş üç sınıf çıktısından PM ve t0 tekrar hesaplandı. Point2Vec’te PM 28.261, t0 28.135 doğru ve 1.433 kabul bulundu. Bu terfi için yeni GPU ölçümü yapılmadı. Point2Vec çalıştırıcısı ile analiz kodu ölçümü üreten `f45ae24` sürümünden, ilgili CPU testleri `08a46b7` sürümünden alındı. [Dört modelin arşiv kimliği](evidence/cloudfixer_surface_four_20261128/drive_delivery.json) · [Point2Vec arşivi ve sayımları](evidence/surfacefull_20261124/full_comparison.json)

[Code/Run] Yeni varsayılanı uygulayan kod sürümü `56897d22f032dc47fabe9ab62cc947788fb50b98`. Hedefli testlerde 125 test ve 34 alt test geçti. `tests/` taramasında 1.111 test geçti, 71 test atlandı, 12 test başarısız oldu ve bir test sonlandırma hatası verdi. Bu 13 sonuç değişiklikten önceki `0ddc0fa` sürümünde de görüldü. [Komutlar, ortam, başarısız test adları ve arşiv SHA değerleri](evidence/cloudfixer_surface_four_20261128/baseline_promotion_checks.json)

[Run/Code, 2026-11-29] ModelNet40-C şiddet 5, 64 önceden seçilmiş nesne, altı bozulma ve dört modelde sabit t50 geometrisiyle seed 0 geç üçlü PM 978/1.536, geç ikili PM 973/1.536, terminal ağırlığı iki olan geç üçlü PM 974/1.536 doğru. Önceki dört-model ham arşivinden bağımsız yeniden sayım yapıldı. Yeni 32 geometri ve dört okumanın geliştirme/doğrulama işçisi ve Drive blok kurtarma yolu bilimsel commit `15a5699` içinde. [Kapsam, belirsizlik, denetimler ve arşiv yolları](surface_grid_pilot_20261129.md)

[Run, 2026-11-29] PM pilotu ön kaydı `b35b1a5`. Sabit t50 geometrisinde 67 ağırlık üçlüsü arasında 0,50/0,40/0,10 seçildi. Dört model ortalamasında 64 geliştirme nesnesinde +0,52, ana deneyin her iki bölümünden de ayrık 128 nesne × 15 bozulmada −0,26 puan. 23 onarım, 43 kayıp, %95 eşli nesne bootstrap [−0,48, −0,05] puan, seed 0. Eşit geç üçlü PM korundu. [Ham arşiv kimliği, sayımlar ve karar](surface_grid_pilot_20261129.md#sabit-geometride-ek-pm-ağırlık-taraması)

[User decision/Code, 2026-11-29] r48 üstünde bilimsel yürütme başlamadan önce ortak grid `5553304` kaydedildi. N8/K80'de 27 kontrollü SCD gücü × tutulan oran × PCA zamanı hücresi ve önceki 32 geometrinin birleşimi 54 ayrı geometri eder. Her birinde 204 PM kuralı değerlendirilir. Her sekiz nesnenin ham sonuçları ve her bozulma sonunda 204 × 4 ara doğru sayısı Drive'a yazılır. [Kapsam, maliyet ve sürüm kimliği](surface_grid_pilot_20261129.md#ortak-scd-pca-ve-pm-taraması)

[Run, 2026-11-29] Ortak grid r48 A100'de başladı. Tarihsel Rotation örneklerinin kabul/veto kararları, nokta kümeleri ve logitleri bire bir eşleşti. Sekiz nesnenin 4 × 5 × 40 logiti Drive'dan geri indirildi, SHA doğrulandı. [Ham blok kimliği ve ölçülen süre](evidence/surface_grid_20261129/first_joint_gpu_block.json)

[Run/Partial, 2026-11-29] r48 kesintisinden 95 × 8 yörünge kurtarıldı. ModelNet40-C seed 0, dört modelin eşit ortalaması ve sabit geç üçlü PM ile eşli 376 nesne–bozulma örneğinde K80/t50 965, K60/t38 958 doğru verdi (1.504 karar). Background farkı −20, Rotation +6 doğru; yalnız K60 LiDAR kapsamı kısmi. [Ara sayım ve kurtarma protokolü](surface_grid_pilot_20261129.md#r48-kesintisi-ve-kaldığı-yerden-devam)

[Run, 29 Kasım 20:20 UTC] Dört kaynak modelde seed 0, altı eşit bozulma ve sabit eşit geç üçlü PM ile XYZ N8/K80/t50 978/1.536, N6/K80/t53 992 (+0,91 puan), N8/K60/t38 969 (−0,59 puan), yalnız SCD gücü 0,05 973 (−0,33 puan). r89, r48'in 102 doğrulanmış bloğunu tekrar kullanıp ilk eksik 8 nesneyi yazdı. 54 geometrilik geliştirme taraması sürüyor. [Dört modelin sayımları ve kurtarma kaydı](surface_grid_pilot_20261129.md#altı-bozulmada-tamamlanan-ilk-dört-geometri)

[Run, 29 Kasım 21:12 UTC] XYZ/PCA/PM pilotundaki 12 tek-parametre kontrolü 624 ham bloktan sayıldı. Eşit geç üçlü PM ile en büyük açı 30° → 22° olduğunda Rotation’da 185/256 → 149/256, dört model ve altı bozulma genelinde −2,28 puan bulundu. N6/K80/t53 +0,91 puan, 32 onarım ve 18 kayıp verdi. [12 karşılaştırma ve ham kanıt](surface_grid_pilot_20261129.md#on-iki-parametre-için-tek-değişkenli-kontroller)

[Run, 30 Kasım 00:30 UTC] İki A100, ModelNet40-C üzerinde 2.592 geliştirme bloğunu bitirdi. 20.736 yörüngeden 54 geometri × 204 PM sıralaması bağımsız tekrarlandı. İki geometride beş PM kuralı 997/1.536 ile eşitlendi. Kayıtlı tercihle N6/K100/t50 ve eşit geç üçlü PM önde. Baseline 978 doğru. Background +24, Rotation −5, toplam +19 doğru (+1,24 puan), 77 onarım ve 58 kayıp. [54 geometrinin ayarları ve 27 hücrelik kontrol](surface_grid_pilot_20261129.md#tam-geliştirme-taraması)

[Run/Inference, 30 Kasım 03:05 UTC] Ayrık 96 ModelNet40-C nesnesi, 15 bozulma, şiddet 5, iki seed ve dört kaynak modelde eski baseline 7.977/11.520, 11.016 ayardan seçilen N6/K100/t50 + eşit geç üçlü PM 7.933/11.520 doğru. Eşli fark −0,38 puan (%95 nesne bazlı bootstrap −1,17 ile +0,39). Background +94, Rotation −81, toplam 409 onarım ve 453 kayıp. Mevcut N8/K80/t50 baseline korundu. [Tam eşli doğrulama](surface_grid_pilot_20261129.md#ayrık-doğrulama-ve-baseline-kararı)

[Run/Delivery, 30 Kasım 03:21 UTC] Ortak grid arşivi 3.312 ham blok ve 7.409 ZIP üyesiyle Drive'dan geri okundu. 89.944.845 bayt ve tam SHA-256 yerel dosyayla eşleşti. Yaklaşık 15,44 A100-saat; teslim anındaki bakiye farkı 147,00 CU. [Arşiv teslim kaydı ve kullanım](surface_grid_pilot_20261129.md#arşiv-kurtarma-ve-ölçülen-kullanım)

[User report/Design, 30 Kasım] Kullanıcı üç adayı Point2Vec'te tam 2.468 × 15, şiddet 5 üzerinde yeni bir A100'de karşılaştırmayı istedi. Arşiv baseline seed 2 ve eşli B1 hız ölçümüyle çalışma açıldı. [Protokol](point2vec_full_candidates_20261130.md)


[Run/Decision, 1 Aralık 12:18 UTC] Point2Vec ModelNet40-C tam testinde 15 × 2.468 örneğin her üç adayda tamamlandığı doğrulandı. N6/t53, tarihsel t50’ye göre yaklaşık %15 kısa B1 çıkarımında −0,42 puan verdi. Birincil N8/t40 ve t60 sırasıyla +0,06 ve +0,11 puan verdi. Aynı logitlerde ikincil t60 eşit PM en yüksek yeni sonucu verdi (%76,53, +0,19 puan, %95 GA −0,01 ile +0,40). Arşiv plain CloudFixer %77,24. Mevcut t50 baseline’ının korunması önerildi. 3.510 imzalı bloklu Drive arşivi ve yerel tekrar sayım eşleşti. [Tam tablo ve arşiv doğrulaması](point2vec_full_candidates_20261130.md#tam-test-sonucu)


[User report/Paper/Code/Open, 1 Aralık 2026] Kullanıcı t50 baseline’ını korudu ve sıradaki hedefi PointDA-10 ScanNet olarak belirledi. CloudFixer Tablo 5 her iki ScanNet hedef yönünde kaynağa özgü iki model kullanıyor. PointDA10 test yükleyicisinin XYZ normalizasyon yolu Ek G’deki genel tariften ayrılıyor. İki yön için eşleşen deney tasarımı kaydedildi. [Kaynaklar ve doğrulama adımları](cloudfixer_scannet_scanobjectnn_lion_provenance_20261122.md#6-pointda-10-scannet-hedefi-için-t50-protokolü)

[Paper/Code/Run/Open, 2026-12-01] ModelNet40-C şiddet 5 tam plain CloudFixer
arşivleri, ECCV makalesine göre Point2Vec’te −0,99 ve PointNeXt’te −0,73 puan
veriyor. En büyük fark Rotation. Point-MAE tam CF ortalaması açık. Güncel
yüzey onaylı PM, yerel plain CF’yi tam referansı bulunan dört modelin ikisinde
geçiyor. [Kaynak commit, arşivler, protokol ve farklar](cloudfixer_paper_protocol_audit_20261115.md#2026-12-01--modelnet40-c-tam-testlerinde-makale-ve-güncel-baseline)

[Run/Artifact/Open, 2026-12-01] Point-MAE ile plain CloudFixer’ın ilk ModelNet40-C
tam tarama denemesinde Background, Cutout, Density Decrease ve Density
Increase tamamlandı. Korunan özet CSV’de dört tam kapsam var. İkinci
denemenin SHA doğrulamalı ham logitlerinden tam Background ve kısmi Cutout
yeniden sayıldı. 37.020 tahminlik tam benchmark sonucu açık.
[İki koşunun kapsamı](cloudfixer_paper_protocol_audit_20261115.md#point-maenin-kesintiye-uğrayan-iki-tam-taramasının-kapsamı)

### 2026-12-01 — ScanObjectNN-C, CloudFixer düzeltmesi ve giriş ölçeği

[Run/Code/Inference] `2ca32fc` ile üretilen 11.680 bloktan 255 satır tekrar sayıldı. Point2Vec'te ham ve dönüşüm kontrolü 8.715 sınıf kararında eşleşti. CloudFixer 943 yanlışı düzeltti, 1.002 doğruyu bozdu (−0,68 puan, nesne bazında %95 aralık −2,31 ile +0,92). Diğer dört model ham kaynağı geçti. Temiz Point-MAE kaybının 99/104'ü dönüşüm adımında görüldü. Önceki LION N8+PM dört modelde CloudFixer'ın 2,47–3,22 puan altında. Güncel t50 + geç PM için Scan tam sonucu açık. [Koşul ve model karşılaştırması, arşiv, sınırlar ve ayırt edici kontroller](cloudfixer_scan_20261128.md#1-aralık-2026--düşük-doğruluğun-nedenleri-ve-tez-baselineı)


[Run/Code, 2026-12-01] İki SHA doğrulamalı Point2Vec arşivinde ModelNet40-C
all-15/şiddet 5/seed 2/B1 için 37.020’şer kayıtlı yöntem süresi yeniden sayıldı.
Ortalama t50 + geç PM 258,54 ms ve plain CloudFixer 783,73 ms. Ayrı A100
oturumları ve yöntem zamanlayıcılarının sınırları kaydedildi.
[Tek örnek süreleri ve arşivler](point2vec_full_candidates_20261130.md#mevcut-baseline-ve-plain-cloudfixer-için-tek-örnek-süreleri)


[Run/Code, 2026-12-01] ModelNet40-C plain CF tam koşularının hazırlama günlükleri
Drive’daki hazır arşivin kopyalandığını gösteriyor. Point2Vec ve üç-head
koşusunda kullanılan 15 şiddet-5 dizisi Zenodo üyeleriyle SHA-256 düzeyinde
eşleşti. Point-MAE r2 koşu başlığı aynı 15 diziyi ve etiketi taşıyor.
[Dosya kökeni, ön işleme ve kanıtlar](cloudfixer_paper_protocol_audit_20261115.md#test-dosyalarının-kaynağı-ve-çalışma-anındaki-ön-işleme)

## 2026-12-01 18:23 UTC — PointDA-10 ScanNet tam t50 testi

[Run/Code/Inference] A100 r25, bilimsel kaynak `3edee07` ve yazarın
`f043e244` kodu ile tam 1.769 resmî ScanNet nesnesi iki yönde işlendi.
Seed 2/B1, N8/K80, t50 yüzey onayı, SCD 0,10/0,95 ve t20/t10/t0 eşit PM.
Yenilenen Drive onayı ve aynı boot’ta kanonik 10 hücre geçti. İlk smoke’un
eksik modülü sabit commit’ten geri getirildi. 112 kaynak bloğu doğrulanarak
tekrar kullanıldı ve iki CUDA smoke geçti. Tam arşiv 4 aktif A100 saatlik
sınır içinde oluştu.

ModelNet/ShapeNet yönlerinde uyarlamasız %52,97/%44,88, PM %7,46/%6,11,
gerçek t0 %7,97/%6,78. Ortalama uyarlama 196,72/195,43 ms/nesne. Aynı
girdilerde PM’nin net kaybı 805/686 doğru. 224 blok ve 7.076 nesne kaydı
Drive arşivinden iki kez sayıldı. PM tahminleri `plant` sınıfında yoğunlaştı.
Kaynağa özgü prior’a yazar yükleyicisinin XYZ’si doğrudan verildi. Ek G’deki
birim varyans işleminin etkisi bu sabit koşuda ölçülmedi. t60 aday statüsünde.
[Sınıf recall’u, yayımlanmış referanslar, süreler ve arşiv](pointda10_scannet_t50_20261201.md#tam-test-sonucu)

### 2026-12-01 21.16 UTC — Tam ScanObjectNN-C t50 karşılaştırması

[Run] 581 × 15 × 5 panelinde güncel t50 + geç PM 18.677, plain CloudFixer 21.830 doğru verdi (−7,24 puan). Beş modelde fark −2,42 ile −10,61 puan arasında. Ham skorlar, etiketler ve 285 geometri bağlantısı üzerinden yerelde tekrar sayıldı. [Model tablosu ve doğrulanmış arşiv](scan_t50_five_20261201.md#tam-test-sonucu)

[Run/Open, 2 Aralık 2026] ScanObjectNN-C tam panelinde dört ortak sınıflandırıcıda tarihsel ShapeNet LION N8+PM 15.918/34.860 (%45,66), güncel t50 + geç PM 14.663/34.860 (%42,06). ModelNet40 XYZ prior ile çalışan PCA'sız doğrudan önceki baseline'ın aynı panelde sonucu bulunamadı. [Model başına fark ve yöntem kapsamı](scan_t50_five_20261201.md#pca-öncesi-baseline-ile-karşılaştırma)

## 2026-12-02 — ScanObjectNN-C farkının PCA, gürültü ve geometri üzerinden ayrılması

[Run/Inference] A100 seed 0 arşivlerinde ortak DGCNN, CurveNet ve PointNeXt için ModelNet40-C'de PM %74,06 / CF %74,08, ScanObjectNN-C'de %45,54 / %51,14. Tam Scan poz kayıtlarının 285/285 SHA'sı doğrulandı. PCA 676/8.715 girdide devreye girdi. Beş mimaride 3.153 net kaybın 2.954'ü PCA reddindedir. Sadece etkin dönüşleri değiştirmek ortalamada en çok %46,43'e ulaşabilir (CF %50,10). Temiz, sınıf dengeli 128+128 örnekte üç zaman indeksinin her birinde sekiz sınıfın sekizinde Scan gürültü kestirimi daha zor. Eşli DGCNN pilotunda başlangıç gürültüsünü sıfırlamak iki bozulmada yarar, ikisinde kayıp verdi. 128 örnek koşulunda +7 doğru, %95 nesne aralığı sıfır içeriyor. [Sayımlar, nedensel sınır ve kayıt](scan_gap_20261202.md)

## 2026-12-02 — LION aktarımı, dört XYZ ağırlığı ve gerçek arka plan maskesi

[Run/Inference] Üç ortak sınıflandırıcının tam testinde ham modele göre LION N8 kazancı ModelNet40-C / ScanObjectNN-C'de +3,85 / +3,59 puan, güncel t50 kazancı +11,16 / +0,89. Aynı mimari ve gürültüde PointDA ShapeNet ağırlığıyla t50 temiz Scan−ModelNet gürültü MSE farkı +0,0808'den +0,0074'e indi. DGCNN'in 32 nesne × dört bozulmada doğru sayısı ModelNet40, PointDA ModelNet, ShapeNet ve ScanNet ile sırasıyla 42, 30, 33, 40. Özgün H5'te 581 nesnenin maskesi doğrulandı. Tam girdi / yalnız nesne / eşit sayıda rastgele nokta DGCNN temiz doğruluğu %69,02 / %77,80 / %61,45. Arka plan duyarlılığı, başlıklar arasında tam t50−CF açığı için ortak yön göstermedi. Analiz tabanı d56293c, asıl deney seed 0, tanı örneklemesi 20261202. [Protokol, ölçümler ve yanlışlama koşulu](scan_cause_20261202.md)

## 2026-12-02 — Tam Scan arşivinde geç ters adımların doğruluk değişimi

[Run/Inference] c1ff735 tabanında mevcut tam XYZ t50 A100 sayımları yeniden toplandı. 43.575 karar, seed 0 ve şiddet 5'te t20/t10/t0/PM doğru sayısı 18.456/18.512/18.674/18.677. Açık t20'de mevcut, geç iki adımda net +218 doğru var. İlk adımın ve gürültü düzeyinin payları bu kayıttan çözülemiyor. Yeni çıkarım yapılmadı. [Arşiv, kapsam ve sınanabilir açıklama](scan_cause_20261202.md#doğru-kararlar-yörüngenin-hangi-kısmında-kayboluyor)

## 2026-12-02 — ScanObjectNN-C CloudFixer referansı ve sınıflandırma çerçevesi

[Run/Inference] Tam arşiv yeniden sayımı f380db3. CF − ham +5,02, CF − çerçeve +4,42, CF − t50 her iki referansta +7,24 puan. Sınıflara eşit ağırlıkla CF−t50 +6,94 puan. DGCNN'in 32 nesne × 4 bozulma pilotunda fiziksel merkez ve yarıçapı geri vermek CF/t50 doğru sayılarını 52/42’den 47/46’ya getirdi. İki özgün GPU geometrisinin ilk dört nesne × 15 bozulma kontrolünde fark değişmedi. [Yöntem, ham kararlar ve sınırlamalar](scan_cloudfixer_accuracy_protocols_20261202.md)

## 2026-12-02 — ScanObjectNN-C eşli LION deneyi için ayrı A100

[User report/Code/Run] Point-MAE için eski proximal N8+PM ile güncel yüzey onaylı LION arasındaki fark aynı başlangıçla ölçülecek. Scan main_split, seed 0, şiddet 5, 15 × 581. A100-SXM4-40GB atandı ve ilk kurulum hücresi tamamlandı. Kaynak b6ff456. [Deney ve oturum kaydı](lion_scan_surface_pm_20261202.md)

[Run, 10.20 UTC] Kaynak c123b31, ayrı çalışma lion-scan-pm-20261202T101754Z. Önceki iki nesnelik smoke sınıf sayısı kontrolünde ve sıfır üretim bloğuyla durdu. Düzeltilmiş 15/40 sınıf testleri, native A100 smoke, hız/bellek kalibrasyonu ve ilk 64 nesnenin Drive → Mac logit/ID/SHA doğrulaması geçti. Eski ve yeni LION tam karşılaştırması çalışıyor. [Başlatma makbuzu](evidence/lion_scan_surface_pm_20261202/launch.json)

[Run, 2 Aralık 2026] PointDA-10 ScanNet'in 1.769 hazır girdisi BFTT3D'nin 581 temiz ve 15 bozulmalı nesne dizileriyle karşılaştırıldı. 11.305.679 eşit uzunluktaki çift arasında eş nokta kümesi yok; 76–77 BFTT nesnesinin kaynak taraması PointDA test listesinde. PointDA10 testinde birim standart sapma dönüşümü çalışmıyor. Giriş ölçeğini sabit gürültüyle düzeltmek sınıf-dengeli 40 nesnede her iki prior'la doğru sayısını artırdı. ScanObjectNN-C'de iki çalıştırıcının XYZ, etiket, maske ve indeksleri 8.715/8.715 aynı. Kopya maskesi olmayan 12 bozulmada 3.153 net açığın 3.083'ü sürüyor. A100'de gerçek FPS ve orijinal bulutlarla son giriş çerçevesi incelendi. [Kod, veri ve sayımlar](scannet_scanobjectnn_pipeline_20261202.md) · [Fiziksel çerçeve deneyi](scan_native_frame_replay_20261202.md)

[Run, 2 Aralık 2026] Aynı A100'de Scan Point-MAE, eski ve yeni LION ile 8.715 eşli girdi. N8+PM 3.278 doğru (%37,61), t50+geç PM 3.173 (%36,41); yeni kol 134 yanlış düzeltti, 239 doğru kaybetti. Ham kaynak 2.970 doğru. İki LION terminali arasında −10 doğru, her kolun kendi terminalinden PM kazancı +110 ve +15 doğru. Tam arşiv 33f42d83 Drive'dan indirildi ve bütün bloklar yeniden sayıldı. [Doğrulanmış LION sonucu](lion_scan_surface_pm_20261202.md)

## 2 Aralık 2026 — Point-MAE ile LION t50 aktarımı, tam ModelNet40-C

[Run] Şiddet 5, seed 0 ve 15 × 2.468 eşli kararda eski/yeni LION PM %63,71/%64,44, net +270 doğru (+0,73 puan, nesne bazlı eşli %95 bootstrap +0,47 ila +1,00). Yeni LION rotasyonda +574 doğru, kalan 14 bozulmada −304 doğru verdi. Yeni kolda PM'nin kendi terminaline katkısı +261 doğru (+0,71 puan). Önceki XYZ t50 sonucu aynı test dosyaları ve aynı Point-MAE ile %71,76. Deney kaynağı `b1e6d26`, tamamlanmış araştırma dalı `e0876b1`. Ham arşiv Drive'dan geri okunup yeniden sayıldı. [Sonuç ve Drive arşivi](lion_surface_pm_20261202.md) · [Doğrulama kaydı](evidence/lion_surface_pm_20261202/verification.json)

[Run, 2 Aralık 2026] 8.715 Scan nesne–bozulma çifti için orijinal CloudFixer ve t50 geometrileri bağımsız birim yarıçaplı aynı temiz Scan nesnesine karşı ölçüldü. t50 terminal karesel simetrik Chamfer ortalaması 0,01420, plain CF 0,01510. CF'nin temiz örneğe üç-aday ortalamasından daha yakın olmadığı 5.324 çiftte de CF net +1.311 top-1 doğru sağladı. Kaba geometrik yakınlık tam sınıflandırma açığını tek başına açıklamıyor. [Koşul bazında analiz](scan_native_frame_replay_20261202.md)

[Run, 2 Aralık 2026] PointDA-10 ScanNet'te 1.769 nesne × iki kaynak yönünde gerçek CUDA çekimleriyle tam ölçek deneyi. Girişin merkez ve varyansını düzeltip sınıflandırmadan önce eski koordinatlara döndürmek t50 PM doğru sayısını ModelNet yönünde 132→887, ShapeNet yönünde 108→786 taşıdı; uyarlamasız 937 ve 794. İki yönde de kaynak skorlarının ve orijinal üç t50 logit setinin tamamı 1 Aralık arşiviyle bit düzeyinde eşleşti. ScanObjectNN-C Point2Vec'te son giriş ölçeği değiştiğinde 17.430 yöntem kararının hiçbiri değişmedi, CF–t50 +925 doğru kaldı. [Tam sonuç](scannet_scanobjectnn_pipeline_20261202.md) · [Point2Vec tam eşleme](evidence/scan_native_frame_replay_20261202/point2vec_complete.json)

[Run, 2 Aralık 2026] ScanObjectNN-C, 43.575 ham/CF/t50 kararının eşli doğrulaması. CF’nin t50’ye göre 3.153 doğru farkının 1.604’ü başlangıçta yanlış kararların daha çok düzelmesinden, 1.549’u başlangıçta doğru kararların daha çok korunmasından geliyor. [Beş başlıkta doğru→yanlış ve yanlış→doğru sayımları](evidence/scan_pipeline_audit_20261202/source_transitions.json)

[Run, 2 Aralık 2026] [PointDA ScanNet doğrudan plain CloudFixer karşılaştırması](pointda_plain_cf_20261202.md) mevcut A100’de başladı. İki kaynak modelin özgün ve birim std kolları aynı 1.769 ID ve düzeltilmiş t50 arşiviyle karşılaştırılacak. İlk 32 ID/yön doğrulandı.

[Run, 14.11 UTC] PointDA-10 ScanNet plain CloudFixer, 112 hash doğrulanmış blok, iki yönde 1.769 nesne, tek seed, 5.378 s ortak GPU. Hem baseline hem CF standartlaştırılmışken t50−CF ModelNet’te −37 doğru (−2,09 puan), ShapeNet’te +28 doğru (+1,58 puan). İki yöntemde de uyarlamasız DGCNN nokta tahmini daha yüksek. Arşiv d8d9dffa, özet paketi ff0a4238. [Kapsam, süre, sınıf etkisi ve güven aralıkları](pointda_plain_cf_20261202.md)

[Run, 15.10 UTC] ScanObjectNN-C tam çerçeve deneyi, beş model ve 15 bozulmada 43.575 karar. Aynı A100 tekrarında birim yarıçap CF/t50 %50,11/%42,86, özgün yarıçap ve merkez %49,03/%42,22. CF−t50 etkisi −0,43 puan (nesne düzeyinde %95 aralık −0,77 ile −0,09). Özgün çerçevede kalan fark 6,81 puan. 73 mühürlü hücre korunup zaman kontrolünden sonra son iki hücre tamamlandı. Paket 48efb5b9, yerel ve Drive SHA eşleşti. [Bağımsız yeniden sayım](evidence/scan_native_frame_replay_20261202/full_results.md)

[Decision, 4 Aralık 2026] PointDA merkez/standart sapma düzeltmesi yazarın tarif ettiği giriş hazırlığı olarak kaydedildi. ModelNet40-C ortak üç mimarideki yakınlık ve PointDA yönlerine göre değişen sıralama ile BFTT3D ScanObjectNN-C’deki sistematik düşüş ayrı tutuluyor. [Baseline tanımı ve ölçümler](current_baseline.md)

[Code/Run/Inference, 4 Aralık 2026] ScanObjectNN-C dosyaları CloudFixer ve BFTT3D test okuyucularından geçirildi. 8.715 bozuk ve 581 temiz XYZ ile etiketler birebir aynı. Yazarın adapt.py dosyasında özel ScanObjectNN-C yolu bulunmuyor. Beş başlığın 43.575 kararında gözlem + t50 %46,65, gözlem + CF %50,27 verdi. Bu sabit 1:1 çıktı kontrolünde eşli fark −3,61 puan (%95 aralık −4,04 ile −3,18). 32 başka nesne × 15 bozulmada DGCNN geç ortalaması standart girdiyle 144, taramanın özgün eksenlerinde 123, doğrudan XYZ ile 47 doğru verdi. Standart yörüngede ilk temiz t80'den geç okumaya +7,50 puan. Altpanelde arşiv plain CF de 144 doğru. İlk kayıt 08128ac, önceden sabitlenen protokoller 6b325e9/c3b1346/afac486. [Tam sonuçlar, tekrar komutları ve kapsam](scan_axis_20261204.md)

## 2026-12-15 — yayın değerlendirmesi ve eşli arşiv analizi

[Paper/Code/Run/Inference/Open] research/publication-review-20261215, taban origin/thesis-integration@e4107b8. [Rapor, arşiv yolları ve yeniden üretim](publication_readiness_20261215.md) · [Betik](evidence/publication_review_20261215/recount.py) · [Sayımlar](evidence/publication_review_20261215/paired.json). ModelNet40-C s5 dört tam referanslı model (üçü seed 0, Point2Vec seed 2) all15 t50 − SCD PM +0,973 [+0,812, +1,137], t50 − CF −0,241 [−0,513, +0,029] puan. Ayrı Point2Vec 512 nesne × üç seed’de Rotation 284 düzelen, sıfır bozulan karar. ScanObjectNN-C s5 seed 0 beş modelde t50 − CF −7,236 [−7,959, −6,527] puan. Nominal nesne bootstrap aralıkları, 10.000 çekim. Güncel yöntem korunuyor. Bağımsız doğrulamada yüzey onayı ve zincir içi dönüş basit kontrollere ek fayda vermezse yöntem iddiasını daralt. Yeni GPU işlemi yok.

## 2026-12-16 23.09 UTC / 17 Aralık TRT — Dört pilotun sayımı tamamlandı

[Run/Inference] [Hakem sorularına yanıtlar ve yeniden üretim](publication_pilots_20261217.md). A100 r6 kesintisinden 382 blok kurtarıldı. r120 iki eksik bloğu, ShapeNet ve iki ModelNet40-C panelini bitirdi. 4 ZIP, 1.824 blok ve 14.592 eşli girdi kaydı doğrulandı. 71 yerel test geçti. D−A tüm 15 +0,97, D−B diğer 14 +3,16 puan. 60° kabul ve 60° hareket, D’ye göre çapraz 45°’de +31,25, z 60°’de −6,77 puan. Scan XYZ önsel etkileşimi −0,94 [−5,56, +3,65]. Sabit 5–30° korundu. Sonraki doğrulama ayrık nesneler ve ikinci mimari gerektiriyor. Dört pilot tam veri seti veya yeni LION testi sayılmaz.

## 2026-12-17 16.48 UTC — Beş L4 paneli ve Scan kontrolü

[Run/Inference] [Adım adım sonuçlar](publication_confirm_20261217.md) · [Kaynak ve arşiv özetleri](evidence/publication_confirm_20261217/archive_index.json). 1.320 blok, 10.560 değerlendirme, pilottan ayrık 64 ModelNet40 nesnesi, tohumlar 0/1/2. ModelNet40-C Point2Vec D/CF30 %78,06/%78,33, DGCNN %76,18/%75,24. Yüzey kontrolünün yararı tekrarlandı. D−F küçük. D−CF30 Rotation farkları −10,94 ve −14,58 puan. Çift işarette eksen kuralı çapraz 45°'de +29,69/+32,03, z 60°'de −2,08/−0,26. 5–30° korunuyor. Eski Scan Point-MAE arşivinde LION t50−XYZ son adım +4,69. Farkı tek başına önsele bağlamak için ortak ön işleme ve yeni tohumlar gerekli. İlk Drive kökü ve kurulum makbuzu hataları 0 blokta durdu. Ayrı r2/r3 onarımından sonra beş arşivin de Drive kopyası bire bir doğrulandı.

## 2026-12-18 — A100 dönüş kontrolü ve eşli Scan P3

[Run/Inference] [Protokoller ve arşivler](submit_controls_20261217.md). Tek geçişte arşiv kararları ve ham skorlar 2.304 girdi için ayrı ayrı eşleşti. İki eğik ±45° panelinde +29,69 ile +33,07 puan. X ve z ±60° kayıp gözlenmedi. Gerçek Rotation s5 değişimi 0 ve +0,52 puan. Önceki z kaybı ve ±60° eğik eksende kalan açı artışı nedeniyle D 5–30° korunuyor.

[Run/Inference] Aynı Point-MAE ile Scan'de LION t50 %38,72, XYZ t50 %35,38, CF30 %43,92, eski LION %39,93. 64 nesnede üç tohumluk panelde aktarım uygulanabildi. Difüzyon ağırlıklarının tek başına belirleyici olduğu gösterilmedi. Her iki deneyin tekrar sayımları ve Drive kopyaları doğrulandı.

## 2026-12-18 10.13 UTC — Eşli Scan P3 farkının kaynağı

[Run/Inference] [Doğruyu koruma ve hatayı düzeltme](submit_controls_20261217.md#scan-p3te-doğruyu-koruma-ve-hatayı-düzeltme). 64 nesnede 2.880 kararın önceki ham sayımı doğrulandı. LION t50’nin XYZ’ye göre +96 net doğrusunun +86’sı kaynak doğrularını korumada. CF30’a göre +11 koruma ve −161 hata düzeltme var. Nesne bazında 10.000 tekrarlı ikincil analiz, yeni GPU deneyi yok. Genelleme için kalan 517 nesne açık.

## 2026-12-18 12.03 UTC — Tam ModelNet40-C, Point-MAE ve iki eşli kontrol

[Code/Run] [Protokol, doğrulama ve deney kaydı](submit_controls_20261217.md#tam-modelnet40-c-sonuçları) · [Arşiv](evidence/submit_controls_20261217/full_s0_receipt.json) · [Grafik](evidence/submit_controls_20261217/full_s0.png). Dal experiment/submit-controls-20261217, kilit 808e4a6, yürütücü ce4e1a2. 20261217T215645Z_full_s0, B96, 2.468 × 15 şiddet 5. İlk makineden 127 blok değişmeden korundu, 263 yeni blok, toplam 390/390. Yerel ZIP ile Drive kopyası birebir. İki sayım, sınıflandırma çekimleri ve 27/153 CSV satırı doğrulandı. A100 devamı ve aktarım 4 saat 22 dk 51 sn.

[Run/Inference/Open] D − CF30 farkı Point-MAE +3,53, Point2Vec −0,91, DGCNN +0,64 puan. Ortalama +1,09 [0,78, 1,40], Point-MAE hariç −0,13 [−0,45, 0,18]. CF30/D süre oranı 2,71–2,96. CF10’a göre D daha doğru ve biraz daha yavaş. D − F +0,015 [−0,027, 0,058] puan. Öneri kaynağının üstünlüğü açık. Yeni bütçede aynı protokolle tohum 1 ve 2, ayrıca Background ve kalan 517 Scan nesnesi öncelikli. Bu tek tohum, farklı modellerle yapılan tarihsel ortalamanın yerine geçmez.

[Code] Sonuçlar ve yeniden sayım kodu `experiment/submit-controls-20261217@5adf6ad57119618de8f8838bac4ec174a167876f` üzerinden alındı. Hazırlık günlükleri ve oturuma özgü başlatma betikleri deney dalında, ham arşivler yerelde ve Drive’da korundu. Ağırlıklar ve ham bloklar Git’e eklenmedi.

## 2026-12-18 — Dönüş kararına göre Rotation ve Background

[Run/Inference] [Eşli hata ayrımı](submit_controls_20261217.md#dönüş-uygulanan-ve-uygulanmayan-örnekler). B96 tohum 0, yeni GPU kullanımı yok. Rotation’da 916 girdiye dönüş uygulandı. D − CF30 net doğruları sırasıyla Point-MAE, Point2Vec ve DGCNN’de +365 / +217 / +106. Kalan 1.552 girdide −261 / −324 / −260. Background’da yalnız 15 dönüş ve kaybın ağırlığı diğer 2.453 girdide. Bu gruplardan nedensellik çıkarılamaz. Geniş açı deneyinde ret nedenleri ve aynı örnekte karşılaştırma gerekli.

## 2026-12-18 — Gönderim incelemesi ve küçük panellerin yeniden sayımı

[Run/Inference/Open] [12 deney ve yeniden sayım](submission_review_20261218.md) · [Karar ölçütleri](plans/submission_20261218.md). İncelenen `origin/thesis-integration@52c7da2`, kaynak `research/submission-review-20261218`. On iki yerel arşivde 4.590 bloğun imzası doğrulandı. ModelNet40-C B1, tohumlar 0/1/2, 64 nesne, Rotation s5 için Point2Vec pilotu ve ayrık Point2Vec / DGCNN doğrulamasında yalnız kabulü 60°’ye açmak D’ye karşı 4 / 16 / 6 ek doğru getirdi. CF30 doğru, D yanlış alt kümesinde 1/36, 7/30, 4/36 düzeldi. Background’da D − CF30 doğruyu koruma farkı −4 / −4 / 0, kaynak hatasını düzeltme farkı −14 / −20 / −16. Ayrıntılar, çalışma yolları ve kod özette. Bu sayımlar sonradan yapılmış küçük örneklem tanısı. B96 için kaynak kontrolü ve ayrı bir dönüş doğrulaması gerekli. Yeni GPU çalıştırılmadı ve varsayılan değişmedi.

## 2026-12-19 10.30 UTC · ScanObjectNN-C tanısı

[User report/Plan] [A100 test kaydı ve durma sınırları](scan_fps_20261219.md). Kullanıcı ek kredi sağladı. PointDA-10’un görülmemiş dört yönü sürüm sabitlenene kadar bekleyecek. 17 Aralık’ın 64 nesnelik panelinde 3.072 karar/yöntem için son örneklemenin etkisini karşılaştır. A100, tek oturum, 150 dk veya 30 CU etkin iş sınırı. Hazırlık öncesi 527,92 CU ve sıfır tahsis. Henüz yeni GPU sonucu yok.

## 2026-12-19 11.02 UTC · A100 kurulumu ve karşılaştırma protokolü

[Run/Code/Plan] CLI r1 kapasite alamadı. Kullanıcının açtığı tek A100 High-RAM `tta-scan-fps-a100-20261219-r2`, 13,10 CU/saat, 12.34.50 UTC veya 30 CU toplam etkin iş sınırı. [FPS kaydında](scan_fps_20261219.md) r2 kimlik, hata kurtarma ve `aa09573` paket özetleri bulunuyor. Drive kullanıcı onayıyla doğrulandı, kurulumun dördüncü hücresi sürüyor. Ham sonuç ve arşiv özeti bekleniyor.

[Paper/Run] 1 Aralık tarihli GSDTTA sürümü, Ekim’de açık kalan ağırlık sorusunu yeniden sınama olanağı verdi. [Yazar ve yerel ağırlıkları](gsd_scan_20261219.md) eşleştirdik. DGCNN ve CurveNet durum şekilleri aynı ama tüm tensörler farklı. PointNeXt mimarisi de değişiyor. Önce B1 Point-MAE’de dış FPS, ardından dondurulmuş sınıflandırıcılarla B32 ve 581 nesne. DGCNN kaynak düzelse bile yöntemin aynı girdide CF30’u geçmesi ayrıca sınanacak.

## 2026-12-19 11.17 UTC · Bloklar ve mekanizma denetimi

[Run] [Girişten karara beş sınıflandırıcı](scan_mechanisms_20261219.md). Eski yerel CurveNet D − çerçeveli kaynak +99, D − CF30 −491 doğru. Beşinde PM − t0 net +3, PCA önerisini değiştirmekle erişilemeyen ortak retlerde net −2.939. İki PointDA-10 ve iki tam Scan arşivinden yedi eski rapor, yeni eşli sayım, 64 nesne ve 8.715 öneri karşılaştırması dosyalarla eşleşti. [Aktarım incelemesi](transfer_validity_20261219.md).

[Run/Plan] r2’de 7. hücre gönderiminden önce kalan CLI bağlantı hatası aynı VM’de giderildi. Sekizinci kurulum aşaması devam ediyor. [GSD okuma](gsd_scan_20261219.md) `c673605` ve [zincir müdahalesi](scan_steps_20261219.md) `28d34b2` için kaynak özetleri, durma ve devam sınırları ilgili notlarda. Beş bozulmada 32 nesnelik pilot GPU’da 5–15 dk tahmin. İlk iki aşama ile ortak üst sınır 12.34.50 UTC veya 30 CU. Ham arşivler henüz yok.

## 2026-12-19 11.23 UTC · Kurulum doğrulandı

[Run] [On hücre tamam](colab_cli_setup_20261017.md), kurulum makbuzu `8e89794b…`, tek A100 r2, 517,44 CU. [Point-MAE FPS](scan_fps_20261219.md) paketi `0a7764a1…` çalıştırıldı. Ayrı Scan girdi makbuzu ve 384 blok doğrulaması bekleniyor. Süre sınırı 12.34.50 UTC.

## 2026-12-19 11.37 UTC · Son örnekleme sonucu

[Run/Inference] [Point-MAE B1 FPS](scan_fps_20261219.md) `20261219T103000Z_scan_fps`, A100 r2, SHA-256 `782525fbe4ba80699df6e4a6c79b7864ed4d1bb3c7648bf59c006aa694328c7f`. 384/384 Drive bloğu, [iki arşiv yolu ve imzalar](evidence/scan_fps_20261219/receipt.json), yerel sayım geçti. 563,55 sn hesap, tepe 168,04 MiB. 2.880 bozuk kararda XYZ sabit − yeni FPS −0,07 [−0,42, +0,31] puan. Rotation’da XYZ 68, CF30 96 doğru, aynı kaldı. Sabitleme önerilmiyor. [GSDTTA ağırlıklarının](gsd_scan_20261219.md) DGCNN aşaması başladı. Toplam sınır 12.34.50 UTC veya 30 CU.

## 2026-12-19 11.42 UTC · Kaynak DGCNN ile uyarlama ayrıldı

[Run] [GSDTTA kaynak denetimi](gsd_scan_20261219.md) 304/304, A100 r2, 149,12 sn ölçüm, tepe 4.605,20 MiB. [İki arşiv ve kimlikler](evidence/gsd_scan_20261219/dgcnn/receipt.json), SHA-256 `18670661ba0461c5eb32e7a86a05c867d82e5e123f0c63c983cbd169bd475558`. Aynı işlemede yerel %34,30, yazar %55,07. D − kaynak yerel +5,07, yazar −3,13 puan. CF30 yazar %58,38. Dosya ve ön işleme eşliği hâlâ açık. İlk CurveNet çağrısı ölçümden önce kilit hatası aldı. Boş VM denetiminden sonra sarmalayıcı düzeltildi ve aynı plan sürdü.

## 2026-12-19 11.54 UTC · CurveNet

[Run/Inference] [Yazar ve yerel CurveNet karşılaştırması](gsd_scan_20261219.md) `20261219T105400Z_scan_gsd_source_curvenet` · A100 r2 304/304, 675,68 sn, 1.854,90 MiB. [Arşivler ve SHA](evidence/gsd_scan_20261219/curvenet/receipt.json). Yazar kaynağı %53,07, D %51,03, CF30 %57,97. 13/15 kaynak hücresi makaleye tam uydu. D − kaynak −2,04 [−3,55, −0,65]. Dört gürültü türü +265, diğer 11 tür −443 doğru. Ağırlık veya son oylama tek açıklama olamaz. PointNeXt başladı.

## 2026-12-19 11.57 UTC · Gürültü ve diğer bozulmalar

[Run/Plan] [Yazar PointNeXt](gsd_scan_20261219.md) 304/304, 34,79 sn, 1.653,66 MiB, [arşiv yolları](evidence/gsd_scan_20261219/pointnext/receipt.json), SHA-256 `1491278e30266d0e766168f78bb1e4d45ec3e9db428418c6c7f21326ef8d84b9`. Kaynak %51,89, D %45,23, CF30 %55,66. Üç yazar modelinde D − kaynak dört gürültü türünde +6,81 puan, diğerlerinde −7,85. [Zincir pilotu](scan_steps_20261219.md) iki blok yazdı. Ortak 32 nesnede geri kalan 10 türü ayrı kapsamla ekle. A100 r2 toplam sınırları aynı.

## 2026-12-19 11.59 UTC · İlk gürültü, PCA ve SCD

[Run/Inference] [İlk pilot](scan_steps_20261219.md) A100 r2, 5/5 blok 160 giriş, tepe 2.619,51 MiB, 178,88 sn. [Makbuz](evidence/scan_steps_20261219/receipt.json) `f30c947cb5841d79e999f22ec038db7dd497e69ef1ecad8884cd78f1c0fcc28e`. 128 kararda CurveNet yazar, PCA kapalı ilk gürültüyü sıfırlama +5,47 [−0,78, +11,72] puan. Birincil ölçüt geçmedi. DGCNN yazar +10,94 [+1,56, +21,09]. Ek on tür `20261219T115700Z_scan_steps_extra` SHA `e6d395783361a1cf83abe3b3d10184eb38d86ec822d8a49fa5d1cc56dcea0975` başladı. Bu alt kümede eşik veya yöntem seçimi yapılmayacak.

## 2026-12-19 12.06 UTC · 15 türde adım kontrolü

[Run/Inference] [Ek 320 giriş](scan_steps_20261219.md) tamamlandı. [Yerel ve Drive makbuzu](evidence/scan_steps_20261219/extra/receipt.json) `e0d6b5b0bcdf8bd206d21f3c2ededacdf25030a2829b021365e45930f6f55434`. 10/10 blok, 367,00 sn, tepe 4.790,85 MiB. 480/480 geç geometri eşleşti. Ana 32 nesnede yazar CurveNet için ilk çekimi kaldırma +1,67 [−3,75, +7,50], SCD’yi kaldırma −6,46 [−11,25, −2,08]. İlk çekimin dört gürültü türünde etkisi belirgin, diğer 11 türde tek başına açıklayıcı değil. Eski ve yeni ağırlıklar ayrıldı. Ana yöntemi değiştirmedik. Son GPU işi 12.05.37, arşiv yedeği ve yerel doğrulama 12.05.51 itibarıyla tamam. r2 A100 hâlâ tahsisli, 508,69 CU gözlendi. İlk 527,92’ye göre fark 19,23 CU. Saatlik ücret 13,10. Kesin hesap faturası ayrı.

## 2026-12-19 12.09 UTC · Eksik gürültü kontrolü

[User report/Plan] Ana zincirde PCA açıkken ilk gürültünün ayrıştırılması henüz eksikti. [Aynı 32 nesnede son kontrol](scan_steps_20261219.md) için kullanıcının aynı makineyle devam ve açıklama tamamlanınca kapatma talebi alındı. r2, 4–9 dk, aynı 12.34.50 UTC ve 30 CU sınırları. GPU görevi son kayıt doğrulanınca tamamlanacak.

## 2026-12-19 12.17 UTC · Başlangıç çekimi kontrolü ve oturum sonu

[Run] [Son kontrol](scan_steps_20261219.md) `20261219T120900Z_scan_steps_zero`, sürüm `a18d6cd8bc7b662c762f0706471195398165f6e8`. [İki konum, ölçüm paketi, cihaz ve doğrulama](evidence/scan_steps_20261219/zero/receipt.json). SHA-256 `7e1e0c4fab7692a56a0de4476f866bededc1045200e8e33cedf755d26793b57b`. B1 üretim, B32 okuma, 32 kimlik × 15 bozulma. 15/15 blok, 334,10 sn, 4.786,33 MiB. Drive ve yerel doğrulama, önceki üç okuma ile ortak sınıf kararları ve 30.720 vektörden yeniden sayım geçti. PCA açıkken ilk çekimi sıfırlamak bütün panelde yazar CurveNet’inde +2,50, DGCNN’inde +5,00 puan. Her iki aralık da sıfırı içeriyor. Diğer 11 türde ilk temiz kestirim sıfır çekimle de kaynaktan −9,94 ve −9,38 puan aşağıda. Başlangıç gürültüsünü tek neden sayma.

[User report/Run] Kullanıcının koşulu, tanı tamamlanınca yalnız atanmış A100’ü kapatmaktı. Yedi arşiv Drive ve yerelde doğrulandı. İki çekirdek boşta, atama kimliği eşleşti. `colab stop -s tta-scan-fps-a100-20261219-r2` başarılı. 12.17.53 UTC sunucuda sıfır etkin tahsis, bakiye 506,50 CU, 0,00 CU/saat. Gözlenen bakiye farkı 21,42 CU. Yeni bir makine açılmadı.

## 2026-12-19 12.20 UTC · Kaynak açığı ve PCA

[Run/Inference] [Üç yazar modelinin ayrı hesabı](gsd_scan_20261219.md#pca-önerisinin-değişebileceği-kararlar). 8.715 girişte kabul kayıtlarını ve üç makbuzla bağlı kararları yeniden saydık. [İki ret grubunda](evidence/gsd_scan_20261219/reach.csv) 993/1.031 net kaynak kaybı ve 1.928/2.076 net CF30 açığı var. Olası 892 hatanın tümünü düzeltmek bile üç model ortalamasını %52,81’e taşır. Bu sınır diğer ayarlar ve ortak retlerde kararlar aynıysa geçerlidir. [Hakem değerlendirmesi](scan_mechanisms_20261219.md) ve [plan](plans/submission_20261218.md) güncellendi. Teste göre D veya F seçilmedi. Sıradaki doğrulama, ayrı nesnelerde ilk kestirimin düzeltme ve zarar etkisini eşlemek. Yeni dört PointDA yönü ve P1 bekliyor.

## 19 Aralık 2026 · ScanObjectNN-C kapsam ve yayın denetimi

[Run/Code/Inference/Open] `research/scan-publication-audit-20261219`, taban `91e277e`, incelenen son deney `research/scan-development-20261219@4064e36`. [Dosya yolları, sürümler ve tekrar komutları](scan_publication_audit_20261219.md#7-kanıtlar-ve-yeniden-üretim) · [CSV ve kod](evidence/scan_publication_audit_20261219/). Tam Scan s5, geometri 0, yeniden okuma 1, üç yazar sınıflandırıcısı, 581 nesne. D kaynağın 2.184 yanlışını düzeltti ve 3.215 doğrusunu bozdu. 2.538 kayıpta üç geç tahmin de yanlış. Pilotun dışında kalan beş bozulmada −665, bunların üç deformasyonunda −581 net doğru. Ayrı 32 nesnede kalan 11 türde iki yazar modelinin 88 son kaybının 70’i t80’de de yanlış. İlk hataların 57’si geri geldi. Cutout ve Density temiz nokta örtüşmesi, testte ve eğitim pilotunda farklı.

[Run/Inference] Tam ModelNet40-C s5, B96, tohum 0. D − CF30 üç modelde özel panel birleşimi ve dışı arasında +0,07 [−0,54, +0,68] puan ayrılıyor. İki grup geçmiş tam taramalara dahil. Bağımsız başarı iddiası yok. Sıradaki sınama ayrı nesnelerde deformasyon ve örnekleme kontrolü. Erken koruma son zararı azaltmıyorsa tek adım açıklaması yetersiz. Yedi sonuç ZIP’i ve dört veri dosyasının kimliği denetlendi. Yeni GPU işlemi, pilot sonucu veya yöntem değişikliği yok.

## 2026-12-19 13.05 UTC · Yeni geliştirme oturumu

[User report/Plan] [ScanObjectNN geliştirme bölmesi](scan_development_20261219.md). Kullanıcının isteğiyle ayrı A100, öncelik üçüncü hücrede Drive onayı. Kaynak `91e277e`, önceki VM kapalı. Kurulum ve envanter 45–80 dk. Sonuçlar henüz yok.

[User report/Run] 13.06 UTC. A100 reddedildi. Kullanıcı `tta-scan-development-l4-20261219-r1` L4 oturumunu atadı. 2,73 CU/saat, 17.06.02 UTC veya 12 CU sınırı. [Kurulum kaydı](scan_development_20261219.md).

[Run] 13.16 UTC. [L4 hazırlığı](scan_development_20261219.md) aynı VM’de ilk iki hücreyi doğruladı. 3. hücrede Drive kullanıcı onayı istendi. Yeni çıkarım başlatılmadı.

[Run/Open] 13.21 UTC, L4 açık. İlk Drive istemi `mount failed` ile sonlandı. Önceki hata ve yeniden başlatma adımları [ayrı kayıtta](scan_development_20261219.md). Yeni 10 dakikalık Google onayı Terminal’de, yalnız kullanıcı izin verebilir. Sunucuda başlangıç işareti doğrulandı.

[User report/Run] 13.41 UTC [L4 Drive](scan_development_20261219.md) yeni istekle doğrulandı. İlk iki başarısız denemeden sonra `03_a11c34e6a877.done` ve çıkış 0. Hücre 4 başladı. Ana bölmede özgün H5 eğitim ve test dosyaları görüldü.

[Code/Run] 13.48 UTC [geliştirme girdisi](scan_development_20261219.md) iki kez aynı üretildi. 60 eğitim nesnesi, 120 ayrı kontrol kimliği. 660 girdi, SHA-256 `5e1e6e63ab9667a9180e64a92500b7a41436a222a2d0b7a33350835f82cd7612`. Sahne bazında ayrıklık doğrulanamadı. Kullanım yalnız geliştirme.

[Code/Run] 13.59 UTC. [Pilot kayıtları](scan_development_20261219.md) ve `57559ca`. EMD ve Chamfer aşamaları geçti. Yerelde 660 girişin koordinat doğrulaması, dört eşli t80 uygulaması ve bir CloudFixer CPU şekil denetimi geçti. [Önceki LION](lion_scan_surface_pm_20261202.md) karşılaştırması nedeniyle t0 ile PM ayrı sayılacak. L4 henüz kurulumda. Yeni skor yok.

[Run/Inference] 14.03 UTC · [LION ve GSDTTA CurveNet ayrımı](scan_development_20261219.md). Point-MAE'de 15 türde ham %34,08, XYZ %31,62, LION t50 %36,41, eski LION %37,61, CF30 %40,39. LION t50'nin XYZ'ye göre 417 ek doğrusunun 407'si gürültü dışı. Eski LION'un t50 karşısında 105 ek doğrusunun 97'si gürültüde. Background'da ikisi de hamın altında. Yazar CurveNet'inde 605 net CF30 farkının 300'ü dört gürültü, 305'i kalan 11 türde. Üç mimari ortalamasını tek mimariyle karıştırma. Bunlar yeni L4 skoru değil.

[Run] 14.12 UTC [L4 kurulumu](scan_development_20261219.md). 10. hücrenin A100'a sabitlenmiş cihaz kontrolü durdu. Yalnız donanım kontrolü tek NVIDIA L4'e uyarlanarak aynı makinede 10. hücre başarıyla tamamlandı. Varlık kimliklerinin tamamı A100 r2 ile eşleşti. Tek oturum, 2,73 CU/saat. Eğitim pilotunun başlatma paketi `3917b4f0`.

[Run] 14.17 UTC · [L4 Scan geliştirme pilotu çalışıyor](scan_development_20261219.md). Kimlik `20261219T134500Z_scan_dev`, 1/66 blok doğru geri okundu. Tam ZIP ve SHA bekliyor. Öncesinde 60 satır × 11 koşul, B32/B28, 3 tohum sabitlendi. Karar vermeden 66/66 doğrulama ve yeniden sayım gereklidir.

[Run/Inference] 15.12 UTC · [ScanObjectNN eğitim pilotu](scan_development_20261219.md), [doğrulama](evidence/scan_development_20261219/receipt.json). 66/66, 60 nesne, üç tohum. CurveNet kaynak %74,17, D %72,56, ilk hareketi yarıya indirme %79,78, sıfır çekim %84,83, CF30 %85,22. Yarım hareket farkı +7,22 [+3,06, +11,72]. Koruma arttı, düzeltme sayısı artmadı. Üç terminal kontrolü +1,44 [−0,22, +3,11]. Temiz kaynağın üç mimaride %100 olması dış geçerliliği sınırlar. Aynı ayarlar ikinci geliştirme paneline taşınıyor.

[Run/Plan] 15.20 UTC · [Sıfır çekim](scan_development_20261219.md) ilk pilotta CF30 karşısında CurveNet −0,39, DGCNN +3,67, PointNeXt +3,83 puan. İkinci geliştirme paneli `20261219T151400Z_scan_repeat`, `ddcd4a7`, 120 nesne, aynı protokol, çalışıyor. Arşiv bekleniyor. Yeterli süre kalırsa ilk 60 satırla sınırlı, iki müdahalenin etkileşimi için bir ek kol önceden tanımlandı.

[Run/Plan] 15.25 UTC · `2363643` incelemesindeki 581 net deformasyon kaybı nedeniyle [L4 ek sıra](scan_development_20261219.md) değişti. 120 satırlık kilitli tekrarın ardından öncelik daha önce pilotta kullanılmayan 60 eğitim satırında FFD, RBF ve ters RBF. Süre kalırsa yalnız pilot için birlikte müdahale. Bütçe artışı yok.

[User report/Run] 15.41 UTC · [Sıfır çekimin yorumu](scan_development_20261219.md). Aynı önsel ve t80'de rastgele ekleme kaldırıldığında ağ ilk adımda 60/60 temiz taramayı hareket ettirdi. Eşleşen Gaussian noktalarında 25/60 nesne yaklaştı. İlk RMS ortalaması 0,269 → 0,283. Sınıflandırma kazancını sensör gürültüsünün doğru tahminiyle eşitleme. CPU'da aynı 240 girdinin son geometrisi ayrıca inceleniyor.

[Run/Inference] 15.58 UTC · [Sıfır çekim son kontrolü](scan_development_20261219.md#1558-utc--son-geometri-ile-sınıf-kararı). Üç bozulmada son t0 RMS ortalama değişim aralıkları sıfırı içeriyor. CurveNet'te düzeltilen 59 kararın 51'inde temiz taramaya noktadan noktaya hata azaldı. CPU ile GPU dönüş kabulleri 240/240 eşleşti. Gaussian'da kaynak 35, t0 51, PM 52 doğru. Sınıflandırma kazancı ile yüzeyin geri kazanımı ayrı iddialar.

[Run/Inference] 17.09 UTC · [120 nesnelik tekrar](scan_development_20261219.md#1709-utc--120-nesnede-tekrar-tamamlandı), [arşiv](evidence/scan_development_20261219/repeat/receipt.json). `ddcd4a7`, 132/132 blok. CurveNet kaynak %74,25, D %72,81, yarım %81,50, sıfır %84,83, CF30 %85,33. Yarım − D +8,69 [+6,06, +11,47], 313 ek doğrunun 270'i daha az kayıp. Sıfır − CF30 −0,50 [−2,11, +1,11], Rotation'da −8,89. D ve 5–30° değişmedi. 17.12 UTC'de ayrı 60 eğitim satırında FFD ve iki RBF başladı. İki müdahalenin birleşimi süre sınırı nedeniyle bu tahsiste çalıştırılmayacak.

[Run/Inference] 17.15 UTC · [Sıfır başlangıçta ilk hareketin yönü](scan_development_20261219.md#1715-utc--tahmin-edilen-hareket-gerçek-bozulmayı-geri-alıyor-mu). 60 eğitim taraması × 3 bozulma. Gözleme sonradan Gauss gürültüsü eklemeden de ağın t80 düzeltmesi 179/180 çiftte bozulmamış referansa doğru bir bileşen taşıyor. Hareketin tümüyle 76/180 çift yaklaşıyor. 120 nesnelik ayrı panelde CurveNet için sıfır başlangıcın kaynağa göre +127 net doğrusu, dört gürültüde +145 ve altı diğer türde −18. Tüm türlerde aktarım veya doğru gürültü kestirimi iddiası yok.

[Run/Decision] 17.19 UTC · [Üç deformasyon, ayrı 60 eğitim satırı](scan_development_20261219.md#1719-utc--ayrı-deformasyon-deneyi-tamamlandı) · [Arşiv](evidence/scan_development_20261219/deformation/receipt.json) · [Üç deney](evidence/scan_development_20261219/effects.png). `d3bcb5c`, tohum 0, 8/8 blok. CurveNet kaynak %98,33, D %86,67, yarım %97,78, sıfır ve CF30 %93,89. Yarım − D +11,11 [+5,00, +18,33], temiz %90 → %100. 23 kaynak kaybı 4'e indi. İki ikincil modelde de kaynak açığı sürüyor. Üç arşiv Drive ve yerelde aynı, 206 blok. Birleşim 12 dk kalmadığı için ölçülmedi. D ve 5–30° korundu. Yeni PointDA yönleri, P1 ve yeni adaylarla 581 nesne değerlendirmesi yapılmadı. Kapatma izni ayrıca istendi.

[Run/Code] 2026-12-19 17.21 UTC · [ScanObjectNN geliştirme deneylerinin entegrasyonu](scan_development_20261219.md). Kaynak `research/scan-development-20261219@52eb72b8b92d52b386e4fee8f072d605450f96ba`. Temiz `integrate/scan-development-20261219` çalışma ağacında `2363643` tabanından tek değişiklik olarak birleştirildi. `origin/thesis-integration@00e393ecc04cbc4f56282117cd840096bb9dc3ff` normal ilerletme ile gönderildi. Uzak dal kimliği ve kaynak ağaç eşitliği doğrulandı. 38 dosya. Girdi üretimi, etkin deney ve analiz kaynakları, birleşik koşulun sınanmış hazırlığı, testler, sayım tabloları, şekil, çalışma kanıtları ve ilgili knowledge belgeleri dahil. Büyük ham arşivler Drive ve yerelde tutuldu. H5, ağırlıklar, PyGeM checkout, geçici oturum betikleri ve günlükler Git kapsamı dışında. D, F ve nihai değerlendirme ayarları değişmedi.

[Run] İlk tahminin 240 geometrik satırı CPU'da bayt düzeyinde yeniden üretildi. Bütünleşme ağacında 16 + 3 test geçti. Yazarın veri üretici kodu 208. satırdaki eski düzenli ifadeden iki kaçış uyarısı verdi. Özgün dosyayı değiştirmedik. Üç eğitim girdisi ve 206 bloğun ZIP bütünlüğü, paket, ayar, her kimlik, özet ve karar geçişleri yeniden doğrulandı. 95 yerel bağlantı ve çizim doğrulandı. 17.21.46 UTC itibarıyla `tta-scan-development-l4-20261219-r1` sunucuda açık, çalışan deney yok, 2,73 CU/saat. Kapatma yetkisi henüz gelmedi. Birleşik koşul bu tahsiste çalışmadı.

[User report/Plan] 2026-12-19 17.27 UTC · [Bozulma türleri ve temiz taramalar](scan_corruptions_20261219.md). Kullanıcı devam istedi. Önceki iş sınırı sona erdi. Aynı L4 üzerinde yeni faz, ek en çok 3,5 CU ve 18.42 UTC. Birleşik koşul, deformasyon tohumları ve başlangıç alt kümesi kontrolleri. İlk arşivlerle eşli doğrulama. Nihai test hedefleri değişmedi.

[Run/Plan] 2026-12-19 17.32 UTC · [Birleşik deney](scan_corruptions_20261219.md). İlk CLI kopması sonrasında uzak işin hiç başlamadığı doğrulandı. Aynı L4 üzerinde tekrar başladı. [Ayrı deformasyon deneyine](scan_development_20261219.md#1719-utc--ayrı-deformasyon-deneyi-tamamlandı) yalnız eksik iki tohum eklenecek.

[Run/Decision] 2026-12-19 17.35 UTC · [Birleşim deneyi](scan_corruptions_20261219.md#1735-utc--birleşim-sonucu-ve-ikinci-iş) tamamlandı. 22 blok Drive ve yerelde aynı. CurveNet sıfır %84,83, birleşim %82,33, etkileşim −9,72 [−14,44, −5,06]. Dört gürültüde −23 net doğru. İki müdahaleyi birlikte seçme. 17.35 UTC'de iki ek deformasyon tohumu başladı. 17.37 UTC'de aynı pilotta 15 türü tamamlayacak yüzeyler ve ayrı nokta örneklemesi önceden tanımlandı.

[Code/Run] 2026-12-19 17.42 UTC · [15 türü aynı satırlarda ölçme hazırlığı](scan_corruptions_20261219.md#1742-utc--15-tür-için-girdi-ve-yürütme-denetimi). `5adb05d`, üç üretim aynı. Eğitim satırı 1606'da Poisson uyarısı kayıtlı. 22 test ve sentetik 48 blok doğrulandı. Deformasyonların ilk ek tohumu 8/8, ikinci tohum sürüyor.

[Run/Inference] 2026-12-19 17.46 UTC · [Ek iki tohum ve temiz panel](scan_corruptions_20261219.md#1746-utc--deformasyon-tohumları-ve-240-özgün-tarama). 16/16 blok ve iki konumda aynı SHA. Üç tohumda CurveNet yarım − D +9,26 [+4,63, +14,63] puan. Yarım kaynağın 1,85 puan altında. 240 ayrı özgün eğitim taramasında sıfır başlangıç CurveNet, DGCNN ve PointNeXt için 3, 3 ve 7 doğruyu kaybetti. Aynı 60 satırda beş türü ekleyen ve ayrı örneklemeyi kontrol eden iş başladı. Birleşik 15 tür henüz doğrulanmadı.

[Plan] 2026-12-19 17.50 UTC · [Dönüş ve Background](scan_corruptions_20261219.md#1750-utc--koşullu-dönüş-ve-background-kontrolü) için sabit eşleştirme. 15 tür sonrasında bütçe ve 13 dakika kalması koşuluyla aynı 60 eğitim satırında t50 ve gözlem PCA kıyası. Geniş kabul deneyi ayrı, hareket en çok 30°. Nihai hedeflere erişim yok.

[Code/Plan, 19 Aralık 2026 17.56 UTC] [Scan dönüş deneyi](scan_corruptions_20261219.md#1750-utc--koşullu-dönüş-ve-background-kontrolü). Pilotun aynı 60 nesnesinde gözlemden PCA ve 60°'ye kadar öneriyi 30° hareketle kabul etme ayrı karşılaştırılacak. Mevcut ve sıfır başlangıç için aynı müdahaleler, etiket kullanmadan. 15 tür denetiminin ve yedeklemenin ardından en az 13 dk çalışma payı kalırsa aynı oturumda. Henüz sonuç yok.

[Run/Inference, 19 Aralık 2026 17.59 UTC] [Uyarlama öncesi ve sonrası](scan_corruptions_20261219.md#1759-utc--dönüşsüz-temiz-zarar-ve-ayrı-tekrar). 120 ayrı eğitim satırının on türünde üç model de sıfır başlangıçla D'yi geçti. Kaynakla karşılaştırmada artış 5, 6 ve 5 türde kaldı. 240 özgün nesnede sıfır başlangıçta PCA kapalı/açık hatalar 2/3, 3/3, 6/7. Temiz zarar çoğunlukla PCA kapalıyken de var. Kod ve aşama sayımları kaydedildi.

[User report/Run/Plan, 19 Aralık 2026 18.12 UTC] [Rotation'da 108 → 94](scan_corruptions_20261219.md#1812-utc--rotationda-kaç-doğru-bozuldu). 18 kayıp ve dört düzeltme. 13 kayıp üç geç adımda da aynı yanlışa gidiyor. PCA dört hata düzeltti ve kaynak kayıpları kapalıyken de sürdü. 11 kayıp yastık tahmini. Yeniden sınıflandırmadan, arşivdeki kaynak ve sıfır başlangıç olasılığını eşit ağırlıkla birleştirecek tek kontrol kayda alındı.

[Run/Decision, 19 Aralık 2026 18.14 UTC] [Sabit kaynak ve sıfır başlangıç ortalaması](scan_corruptions_20261219.md#1814-utc--kaynak-kontrolü-ve-örnekleme). CurveNet Rotation'da 94 → 107, 18 kaynak kaybının 12'si geri geldi. Dört gürültüde CurveNet −2,50 ve PointNeXt −12,71 puan. Sabit ağırlığı seçme. Sonradan sorulan bu kontrol için ek GPU veya test verisi kullanılmadı.

[Run/Decision, 19 Aralık 2026 18.25 UTC] [15 türü aynı 60 satırda tamamladık](scan_corruptions_20261219.md#1825-utc--aynı-nesnelerde-on-beş-tür). 48/48, 1.440 girdi, Drive ve yerel `eea32887`. Kaynak / D / sıfır / CF30 ortalamaları CurveNet %70,67 / %67,30 / %76,89 / %77,00. Sıfır − kaynak artış/eşit/düşüş 5/3/7, DGCNN 7/1/7, PointNeXt 8/0/7. Dört gürültü hariç tamamında ortalama kaynak kaybı var. İkinci örneklemede CurveNet Cutout ve Density kaynağın 5'er puan altında. Kaynak oyunun eklenmesi 900 kararda net +2, +12 ve +3. Dondurma yok.

[Run, 19 Aralık 2026 18.27 UTC] [Son karşılaştırma](scan_corruptions_20261219.md#1827-utc--dönüş-deneyi-çalışıyor). İlk bağlantının uzakta başlamadığı doğrulandı. Aynı L4 ve yeni kayıtla başlandı. Özgün taramaların ilk iki bloğu saklandı.

[Run/Decision, 19 Aralık 2026 18.33 UTC] [PCA girdisi ve kabul aralığı](scan_corruptions_20261219.md#1833-utc--pca-girdisi-ve-dönüş-aralığı). Arşiv `6e84805f`, 18/18, pilotun D ve sıfır kararları aynen tekrarlandı. CurveNet Rotation F − D +1,11 [0,00, +2,78] ve geniş kabul − D +3,89 [−0,56, +8,89]. Sıfır başlangıçta üçü de %85,00. 18 ek dönüş ve özgünde iki ek kayıp. t50 5–30° referansını koru. Dört çalışma, toplam 104 blok çift konumda doğrulandı. Test ve nihai seçim kilidi devam ediyor.

[Run/Code] 2026-12-19 18.36 UTC · [ScanObjectNN'de 15 tür, temiz zarar ve dönüş](scan_corruptions_20261219.md). Kaynak `research/scan-development-20261219@af954120e40995ec49039afc49ee13312207c6ea`, ayrı `integrate/scan-development-20261219` ağacında `origin/thesis-integration` tabanı `00e393ecc04cbc4f56282117cd840096bb9dc3ff`. Önceki bütünleştirme tek commit olduğu için yedi dosyada geçmiş çakışması oluştu. Taban ile önceki `52eb72b` kaynak ağacı aynı Git ağacına (`c82aa898`) sahipti. Bu yedi dosya incelenmiş kaynak sürümle eşlendi. Çalışma, sahne ve kaynak dosyalarındaki son içerikler denetlendi. 36 dosyada deney kodu, testi, makbuzlar, eşli sonuçlar, grafik ve plan aktarıldı. Büyük ve özel ham ZIP, veri, ağırlık, kişisel hazırlama ve aktarım dosyaları dışarıda kaldı. Ana yöntem değişmedi. Normal ileri gönderim yapıldı ve sunucuda `32e63798526fdd3255d3ce1846a0d40ac596ae44` doğrulandı.

[Run] Bütünleştirme ağacında 23 + 4 test geçti. Yazar kodundaki eski düzenli ifadeye ilişkin beş kaçış uyarısı var. 60 nesnenin ek girdileri ve manifesti bayt düzeyinde yeniden üretildi. Yedi arşiv (310 blok), eşli CSV'ler, hata izleri, kaynak kontrolü ve grafik eşleşti. 82 yerel bağlantı, dosya kapsamı ve boşluk kontrolleri geçti. 18.35.54 UTC'de `tta-scan-development-l4-20261219-r1` hâlâ atanmış, çalışan görev yok. 490,54 CU bakiye, ücretlenebilir hız 2,73 CU/saat. 18.32 UTC'deki tamamlanma ve kapatma onayı isteği henüz yanıtlanmadığından oturum korundu. Bu bütünleştirme makbuzu araştırma dalında saklanıyor.

[User report/Run, 19 Aralık 2026 19.28 UTC] Önceki L4 devir kaydı 18.35'teki durumu anlatıyor. Kullanıcının yeni tahsis bildiriminden sonra Colab CLI 0.8.1 sunucu listesinde tek atama var. `gpu-a100-s-usc1f0-c4d0wi8sx26v` A100 Standard, yerel oturum adı yok. Önceki L4 artık listede görünmüyor. Bitiş nedeni ve anı bilinmiyor. CLI bağlantısında salt okunur kaynak ölçümü 19.28.22–24 UTC. NVIDIA A100-SXM4-40GB, GPU belleği 0/40 GiB kullanım, %0 yük, sistem belleği 83,47 GiB (81,54 boş), yerel disk 235,68 GiB (0,08 kullanım), bir Python çekirdeği boş. 487,88 CU, 9,59 CU/saat. Oturumun özellikleri incelendi. Yeni tahsis, uzaktan hücre, kurulum, model çalıştırma, Drive onayı, izleyici ve kapatma işlemi yok. Önceki L4 hazırlık makbuzu yeni VM için geçerli değil.

[Run/Inference, 19 Aralık 2026 19.35 UTC] [Kaynak doğrularının korunması](scan_retention_20261219.md). `research/scan-development-20261219@a6a37ba`, temel `origin/thesis-integration@32e6379`. Dört yeni GPU çalışması tekrarlanmadı. Yerel arşivlerden 15 tür ve temiz tablolar aynı baytlarla üretildi. CF30 45 model ve tür hücresinin tamamında en az bir doğruyu bozdu, 25'inde net geriledi. Sıfır başlangıcın CF30'a farkı 240 özgün taramada +0,28 [−0,97, +1,44], aynı 60 nesnenin 15 türünde üç model ortalamasında +2,26 [+0,88, +3,65] puan. CurveNet birincil farkı −0,11. Eğitim paneline ait bu analizde kayıpların yalnız bir bölümü iki yöntemde ortak. Makbuzlar, kapsam ve tohumlar notta.

[User report/Code/Run/Plan, 19 Aralık 2026] [PCA girdisi](scan_retention_20261219.md#pca-için-neyi-seçtik). İlk durum t80, uygulama t50. Önceki D ve F karşılaştırmasında değişen yalnızca önerinin hesaplandığı bulut. ModelNet40-C'de 45 tür ve model hücresinde F için 12 artış, 16 eşitlik ve 17 düşüş. 60 + 120 Scan eğitim satırında özgün bulut ile Rotation arasında ölçek ve katı dönüş sonrası en büyük artık 5,31 × 10⁻⁸. Yeni gürültü ve ilk kestirim ayrı sınanmalı. [İki başlangıç ve dört PCA girdisi](plans/submission_20261218.md#ilk-deneyde-pca-girdisini-başlangıç-gürültüsünden-ayır) sonraki aşamaya kaydedildi. Ana sürüm değişmedi.

[Run/Code, 19 Aralık 2026 19.37 UTC] [Kaynak kararları ve PCA sorgusu](scan_retention_20261219.md) için araştırma kaynağı `research/scan-development-20261219@b6b51099700784b37913091c7e128ddacedbb611`. Ayrı `integrate/scan-development-20261219` ağacında yalnız yedi knowledge dosyasının değişimi seçildi. Ham veri, kişisel CLI durumu ve ağırlıklar Git dışında korundu. Dönüş çiftleri ve iki eşli aralık yeniden hesaplandı. Temiz, 15 tür ve PCA tabloları bayt düzeyinde aynı. 12 test ve 43 bağlantı geçti. Uzak `thesis-integration` ucu `32e63798526fdd3255d3ce1846a0d40ac596ae44` üzerinden normal ileri gönderimle `0c1bebb9c8fe9c973611b75dfc597742ff4563ae` oldu ve sunucu özetiyle doğrulandı. Saat 19.36.54 UTC'de tek atama hâlâ kullanıcının tarayıcıdan açtığı A100, CLI etiketi `[?]`, GPU yükü %0, 9,59 CU/saat, bakiye 487,09 CU. Bu turda yalnız kaynak bilgisi okundu. Yeni VM'de deney açılmadı.

[User report/Run/Plan, 19 Aralık 2026 19.44 UTC] [Yeni sohbet için devir](scan_handoff_20261219.md). Kullanıcı bundan sonraki araştırmayı ayrı oturumda sürdürmek ve A100'ü açık tutmak istedi. Yerel ad görünmeyen `gpu-a100-s-usc1f0-c4d0wi8sx26v` saat 19.39 UTC'de tek tahsis, 40 GiB A100 Standard, 486,26 CU ve 9,59 CU/saat. Uzaktan hücre, kurulum, Drive bağlantısı, izleyici veya yeni deney başlatılmadı. Önceki çalışmaya ait 310 blok tamamlandı. Devam noktası tekrar panelinin 120 satırında anahtar ve karar eşlemesi, ardından gözlem, t80 SCD öncesi/sonrası ve t50 önerilerinin karşılaştırılması. Uygulama t50'de kalır. Yeni çalışma kimliği ve bütçesi o fazdan önce belirlenecek.

[Code/Run] `research/scan-development-20261219@86b1229`, ortak taban `0c1bebb`. [Çevrimdışı doğrulayıcı](evidence/scan_development_20261219/replay.py) `result/scanobjectnn_c/scan_development_20261219/` altında yedi arşivi ve dokuz türetilmiş tabloyu kontrol etti. `SCAN_REPLAY_VERIFIED`. Eksik dosya durumunda yedi yerel hedef ve Drive kaynağı listelendi. Ayrı geçici dizindeki bozuk kopya ve hatalı CSV reddedildi. Yeni model çıktısı yok. Önceki bulgular, tohumlar, belirsizlik, yanlışlama koşulları ve kalan sınırlar devir kaydında.

[User report/Run/Plan] 2026-12-19 19.50 UTC · [Yeni A100 ve PCA fazı](scan_pca_20261219.md). Kullanıcı devriyle yedi arşiv ve dokuz CSV doğrulandı. Mevcut A100 tek görev adıyla kaydedildi. Sırada kurulum, tekrar paneliyle eşleme ve başlangıç × PCA girdisi var. Etkin iş sınırı 23.50 UTC veya 40 CU. Testler kapalı.

[Code/Run/Inference, 19 Aralık 2026 20.02 UTC] [120 Rotation nesnesinde CPU geometri kontrolü](scan_pca_20261219.md). Sıfır başlangıçta ilk tahminin ortalama açı hatası gözlenen girdiden 0,319° daha yüksek. Kabul 24 → 23. İlk SCD sonrası fark yaklaşık −0,010°. Yalnız geometri, yeni sınıflandırıcı kararı yok. Eski 72 blok için karşılaştırma girdileri çıktı. Drive izni bekleniyor, GPU ölçümü başlamadı.

[Run/Plan] 2026-12-19 20.09 UTC · [A100 kurulumuna devam](scan_pca_20261219.md). İlk Terminal istemi kullanıcı yanıtından sonra beklemede kaldı. Yalnız kendi Drive çağrısı kesildi, uzaktan hata ve günlüğü saklandı. Aynı VM'de ikinci istek ve gerçek bağlantı denetimi başarılı. Kaynak 5a20552, değişmez bilim paketi c4ad9ba3. Yeni ölçüm için 4–10. hücreler bekleniyor.

[Run] 2026-12-19 20.36 UTC · [A100 kurulumu ve duman testi](scan_pca_20261219.md). Aynı boot üzerinden 10 hücre tamamlandı. 9. hücre çıktısında kopma oldu, uzak başarı işareti ve 10. hücrede bağımsız varlık kontrolü doğrulandı. 477,49 CU. CLI 80120 eşleme işine başladı.

[Run/Plan] 20.41 UTC · [A100 duman testi](scan_pca_20261219.md) başarılı. Üç başlık, 56 nesne, 840 kontrol kararı ve 112 kabul L4 ile aynı. 6.888 vektör. İki ZIP kopyasının d15d6766 özeti eşit. Tek süreç, B1 ve B32/24 ile 70 yeni blok sırada.

[Run/Plan, 20.43 UTC] [Ana faz](scan_pca_20261219.md). A100 80505/38311, gerçek ağır blokta tepe 4.808 MiB, 54–61 sn. İlk Upsampling grubunda altı L4 uyuşmazlığı, kaynak ve PCA kabulleri aynı. Çapraz cihaz farklarını yöntem etkisi sayma. Aynı cihazda eski zincirle ek denetim planlandı.

[Run/Plan, 19 Aralık 2026 20.54 UTC] [Rotation ilk hata sayımı](scan_pca_20261219.md). 120 eğitim nesnesinde CurveNet sıfır çekimle 108 → 94 doğru. 18 kaybın 14'ünde ilk ağ kestirimi yanlış. İlk tahminde kaybolan 27 doğrunun 13'ü geri döndü. t20'deki L4/A100 farkı 282 numaralı satır. A100'de duman bloklarının tüm ortak skorları iki işlem sırasında aynı. Diğer koşullar sürüyor. 4123b6c tabanlı 20261219T204600Z_scan_pca_check aynı cihazda yalnız fark saptanan blokları önceden tanımlı seçimle tekrarlayacak.

[User report/Run/Plan, 19 Aralık 2026 21.05 UTC] [A100 ile L4 doğruluk farkı](scan_pca_20261219.md). Kullanıcının kod eşliği sorusu üzerine eski arşivde saklanan pilotla 23.760 karar ve 2.880 kabul yeniden kontrol edildi, okuyucu farkı yok. fac9333 ile aynı blok seçiminde özgün materialize, CF30 ve yarım hareket sırası dahil edilecek. A100 karşılaştırması için önce ana arşiv doğrulanmalı. Üst bütçe değişmiyor.

[Run/Inference, 19 Aralık 2026 21.07 UTC] [72 blok, cihaz etkisi ve ilk hata](scan_pca_20261219.md). Ana ZIP 48cf7bfc Drive ve yerelde doğrulandı. 179.280 skor vektörü, azami 4.808,22 MiB. L4'ten 51/23.760 sınıf kararı farklı. 17 düzelme, 19 kayıp, 15 yanlışlar arası geçiş. 2.880 kabul aynı. Beş türde CurveNet sıfır %87,50 her ikisinde de, DGCNN +0,167 puan, PointNeXt −0,167. Eski hesaplama koduyla 22 blok tekrar ediliyor.

[Run/Inference, 19 Aralık 2026 21.10 UTC] [İlk tahminin sınırı](scan_pca_20261219.md). İlk ağ tahmini eksi F açı hatası olağan +0,350°, sıfır +0,319°. CurveNet Rotation kaybı olağan 68 → 70, sıfır 18 → 18. Hipotez desteklenmedi. Sıfır D ile kaynak farkı gürültüde +30,21, Rotation’da −11,67 puan. 14/18 son kayıpta ilk tahmin yanlış. Temizde erken 13 yanlış sonda tamamen düzeldi. D varsayılanı değişmedi. Tek koruma kuralını geliştirme panelinde önceden belirt.

[Run/Inference, 19 Aralık 2026 21.25 UTC] [Aynı A100'de arşivdeki kodla eşleme](scan_pca_20261219.md). fac9333, 20261219T204600Z_scan_pca_check. 22/22 blok, 7.752 karar, 960 kabul, 19.272 ortak kaynak ve geç adım vektörü ile ilk adımın 3.984 ek vektöründe sıfır fark. Eski kodun A100 aktarımında karar farkı açıklaması desteklenmedi. 4c9910b6 iki kopyada eşit. Seçim sırası JSON'dan özgün sıraya çevrilince denetim CSV'leri de eşleşti. 13 çıktı doğrulandı. Ana ve kontrol ölçümleri bitti. A100 kapatılmadı. Sonraki işlem tek etiketsiz koruma kuralını sabitlemek.

[Code/Run, 19 Aralık 2026 21.27 UTC] [A100 PCA çalışmasının bütünleştirme makbuzu](scan_pca_20261219.md). Kaynak research/scan-pca-20261219@945d4e2906fef6f9901c4d024d5750646a23333b. Ayrı ve temiz integrate/scan-pca-20261219 ağacında 52f756e üzerinden doğrudan ilerletildi. Gerekli çalışma ve doğrulama kodu, testler, makbuzlar, sayım tabloları ve araştırma notları seçildi. Büyük ham arşivler, ağırlıklar ve VM'ye özel hazırlık araçları kapsam ve tekrar nedeniyle dışarıda. 35 dosya ve 66 yeni yerel bağlantı kontrol edildi. 33 test geçti, önceki üretecin beş kaçış dizisi uyarısı var. Dört arşivden 13 çıktı tekrar sayıldı. SCAN_PCA_REPLAY_VERIFIED, git diff --check başarılı. origin/thesis-integration uzak ucu git ls-remote ile 945d4e2906fef6f9901c4d024d5750646a23333b doğrulandı. Tek A100 açık, 21.27 UTC'de çekirdekler boş. Yerel makbuz ana araştırma sonucunu değiştirmiyor.

[User report/Plan, 19 Aralık 2026 21.37 UTC] [İlk adım sınırı](scan_guard_20261220.md). Aynı canlı A100, aynı boot ve doğrulanmış ortam. Kullanıcı devam etmek istedi. 20261219T213700Z_scan_guard, sıfır çekim ve ilk SCD sonrasında en yakın geçerli komşu aralığı. 60 nesnede 15 tür ve temiz, 120 ayrı satırda altı koşul. Eski 3 tohumlu kontroller ayrı. Üst sınır 23.45 UTC veya 21 CU.

[Code/Run, 19 Aralık 2026 21.41 UTC] [Sınırlama ön denetimi](scan_guard_20261220.md). 12 birim testi geçti. Gerçek CPU önseliyle 16 ana gözlem ve bir ek Rotation yürütüldü. Maskeler ve nokta sınırı geçerli. Önceki örnekleyiciyle sıfır kolu, 3 geç bulut ve kabul aynı. İlk yerel komut geçici inspect.py adı yüzünden standart kitaplık importunda durdu. Geçici dosya adı değiştirildikten sonra geçti. GPU henüz ölçülmedi.

[Code/Plan, 19 Aralık 2026 21.43 UTC] [A100 ilk hareket sınırı](scan_guard_20261220.md). fdd8e1f, paket 7dd988c4, 56 blok. İlk 32 ve son 24 Rotation örneğinde önceki A100 skorlarıyla tam eşleşme gerekiyor. 2.048 noktayla bellek kontrolü. Kurulum ve ilk karşılaştırma aynı VM'de.

[Run/Code, 19 Aralık 2026 21.46 UTC] [İlk A100 denemesi ve aynı cihazda görünüm boyutu](scan_guard_20261220.md). İlk blokta ham skor eşliği sağlanmayınca durdu. Sınıf kararları aynı. İlk arşiv febe9bf6 saklandı. Aynı t80 bulutlarında 9 görünümle hatalı, 40 ile eski skorlar birebir üretildi. Yeni çalışma kimliği r2, yalnız normalizasyon grubu değişiyor. Eşitlik koşulu ve yöntem aynı.

[Run, 19 Aralık 2026 21.48 UTC] [İkinci deneme](scan_guard_20261220.md). 9d23be3 ve 84e2e16b. İlk 32 + son 24 eski A100 Rotation nesnesinde ortak 1.008 skor vektörü aynı. En ağır blokta tepe 4.784,91 MiB. 56 blok planı sürüyor. Üç tohumlu L4 karşılaştırmaları arşivden ayrıca sayıldı.

[Run/Decision, 19 Aralık 2026 22.02 UTC] [İlk yerel sınır tamamlandı](scan_guard_20261220.md). A100 tta-scan-pca-a100-20261219-r1, kaynak 9d23be3, r2 56/56, 874,35 sn blok süresi, 4.784,91 MiB. 21.34–22.02 yaklaşık 4,48 CU. [Makbuz](evidence/scan_guard_20261220/receipt.json), yerel `result/scanobjectnn_c/scan_guard_20261220/20261219T213700Z_scan_guard_r2.zip`, Drive ve yerel SHA-256 c5a3fe82. 12.960 ortak skor ve 720 kabul eşit. Beş arşiv, altı CSV tekrar sayıldı. 39 test geçti. OBJ_BG eğitim satırları, tek sıfır çekim, şiddet 5. CurveNet 60 × 15 sıfır %76,89 → sınırlı %77,67, +0,78 [−0,89, +2,44] puan. Diğer 11 tür +15, dört gürültü −8 doğru. Ayrı 120 Rotation'da 18 kaybın 10'u geri geldi, bir yeni kayıp var. Dört gürültüyü koruma koşulu karşılanmadı. Üç tohumlu ek iş açılmadı. Resmî testler kapalı. Önce sahne ve nesne çakışması, sonra ortak gözlemle XYZ ve LION. A100 açık ve boş, 9,59 CU/saat.

[Code/Run, 19 Aralık 2026 22.04 UTC] [İlk hareket sınırı için bütünleştirme kaydı](scan_guard_20261220.md). research/scan-pca-20261219@33c8957ff280390fa2ba75b5875dc0cc9e4d16d5, ayrı ve temiz integrate/scan-pca-20261219 ağacında 945d4e2 üzerinden ileri taşındı. Yalnız deney, sayım ve kontrol kodu, testler, başarılı ve başarısız kayıtlar, küçük kanıt tabloları ve notlar dahil. Kurulum ve oturuma bağlı araçlar, ikili arşivler, ağırlıklar ve geçici çıktılar yerelde veya Drive'da kaldı. Ana çalışma ağacına dokunulmadı. 20 dosyanın kapsamı ve 44 bağlantı kontrol edildi. git diff --check geçti, 15 tablo satırı ve altı çıktı özeti doğrulandı. 39 test geçti, önceki üretecin beş uyarısı sürüyor. Beş arşivden altı tablo yeniden doğrulandı, SCAN_GUARD_REPLAY_VERIFIED. origin/thesis-integration ucu git ls-remote ile 33c8957ff280390fa2ba75b5875dc0cc9e4d16d5 olarak doğrulandı. 22.04 UTC'de tta-scan-pca-a100-20261219-r1 açık ve boş, 463,11 CU ve 9,59 CU/saat. Bu yerel makbuz bilimsel sonucu değiştirmiyor.

[Run, 19 Aralık 2026 22.45 UTC] [A100 oturumu](scan_guard_20261220.md). tta-scan-pca-a100-20261219-r1 için beklenmeyen tahsis kaybı. İki Colab sunucu sorgusunda etkin oturum yok. 0 etkin tahsis, 0,00 CU/saat ve 460,70 CU. Son canlı kontrol 22.04 UTC. Kapatma komutu verilmedi. Bitiş nedeni ve saati bilinmiyor. Tamamlanan 56 blokluk r2 arşivinin yerel özeti tekrar doğrulandı.

[User report/Plan, 19 Aralık 2026 22.50 UTC] [Nokta başına hareket kontrolü](scan_adapt_20261220.md). Yeni tek A100 tta-scan-adapt-a100-20261219-r1. Kurulum 1–10, aynı eğitim örneklerinde dört eşli yol, eşit toplam hareket kontrolü. Üst sınır 20 Aralık 01.20 UTC veya 25 CU. Kullanıcı açık oturumda devam etmek istedi.

[Code/Run, 19 Aralık 2026 22.59 UTC] [Hücre 1–3 ve ilk hareket eşliği](scan_adapt_20261220.md). Kullanıcı aynı A100'de takip aşamalarına da devam etmemizi istedi. Drive bağlandı, hazırlık 4 başladı. CPU'da 17 nesne ve koşul kontrolü ve 43 test geçti. d1b74a0 çalışma paketi 59f04386 aktarıldı. GPU sonucu bekleniyor.

[Run/Plan, 19 Aralık 2026 23.02 UTC] [Kimlikler ve eşli önseller](scan_priors_20261220.md). H5 satırları ve nokta sırası bağımsız tam bulut karşılaştırması geçti. Ham listede 230 ortak sahne var. Sahne düzeyinde ayrıklık iddiası yok. Kullanıcı aynı A100'de takip çalışmasını da istedi. Yeni soruda üç LION örneklemesi, yalnız kodlama ve ara değerleme kontrolleri ile sabit XYZ sıfır başlangıç planlandı. İki faz birlikte en geç 02.45 UTC veya 38 CU.

[Run, 19 Aralık 2026 23.25 UTC] [On hücreli kurulum](scan_adapt_20261220.md) aynı VM'de eksiksiz geçti. GPU ve beş derleme işareti, veri ve ağırlık doğrulaması tamam. Makbuz 52ea2f79. İki planın yerel denetiminde 48 test geçti. İlk GPU paketi 59f04386, sıradaki 5ad9f3a3.

[Run/Plan, 19 Aralık 2026 23.28 UTC] [İlk deneme](scan_adapt_20261220.md) OpenPoints multimethod eksikliğiyle ilk bloktan önce durdu. c97d445a arşivi iki yerde kontrol edildi. Önceki duman adımındaki üç sabit ek paketle aynı kaynak ve yeni dizin, r2.

[Run, 19 Aralık 2026 23.31 UTC] [İkinci giriş](scan_adapt_20261220.md). OpenPoints ek paketleriyle başlangıç eşliği geçti. 88 girdide 2.640 ortak skor vektörü tam aynı. En ağır blok 4.790,93 MiB, 50,52 sn.

[Run/Decision, 19 Aralık 2026 23.56 UTC] [Yerel hareket ile eşit toplamın karşılaştırması](scan_adapt_20261220.md). 56/56 blok, 50.400 ortak vektör tam aynı, arşiv c549e8dc iki yerde doğrulandı. 60 × 15 CurveNet yerel %77,89, eşit toplam %77,22. Fark +0,67 [−0,33, +1,67] puan. Sıfıra göre diğer 11 türde +13, dört gürültüde −4 doğru. Ayrı 120 satırda PointNeXt dört gürültüde −20 doğru. Varsayılan değişmedi. İkinci deney aynı A100'de başlatıldı.

[Run/Code, 20 Aralık 2026 00.04 UTC] [XYZ ve LION](scan_priors_20261220.md). Üç başlık ve iki önsel, üç örnekleme, N8 σ/α eşlemesi doğrulandı. Isınma tepe belleği 5.218,48 MiB. İlk Rotation ve Upsampling dilimleri kaydedildi. Süre ve maliyet sınırları değişmedi. Başlatıcının sabit not metni önceki deneyi anlatıyor. İkinci deney için yapılandırma ve gerçek komut esas alınacak ve ayrıca açıklama saklanacak.

[Run, 20 Aralık 2026 00.43 UTC] [Ortak örneklemede iki önsel](scan_priors_20261220.md). İlk 60 satırın tümü ve tekrarda iki dilim, 34/56 blok. CurveNet diğer 11 türde LION − XYZ +1,82 [0,00, +3,79] puan. Alt sınır tam sayılarla da sıfır. Dört gürültüde −7,08 puan. Ayrı 120 nesnelik grup ve tam arşiv denetimi bekleniyor.

[User report/Plan, 20 Aralık 2026 00.52 UTC] [İki grupta ortak on koşul](scan_shared_20261220.md). Önsel karşılaştırmasında 120 satırın Rotation sonucunu gördük. CurveNet XYZ 94, LION 106, VAE 107, kaynak 108. Kullanıcının aynı A100'de devam talebiyle daha önce hazırlanmış diğer beş koşulu, önceki deney arşivlendikten sonra çalıştırma planı. En çok 48 dakika ve 7,68 CU. Toplam sınır aynı.

[Run/Decision, 20 Aralık 2026 01.11 UTC] [XYZ ve LION](scan_priors_20261220.md). 56/56 blok, arşiv a157cb14 iki yerde ve 115.920 vektör doğrulandı. Eski ZIP notundaki şablon hatasına ilişkin yan dosya ec51e8d2. İlk 60 CurveNet 15 türde ortak kaynak %70,67, XYZ %77,44, LION %76,89. Diğer 11'de LION − XYZ +1,82 [0,00, +3,79]. VAE'ye göre −1,62. Ayrı 120 nesnede Rotation +10,00, dört gürültü −5,28 puan. Varsayılan değişmedi. 438,16 CU ve aynı boş A100 kontrolünden sonra [eksik beş koşul](scan_shared_20261220.md) için 7276cc1, paket a4a8bba9 ve 21 blok başlatıldı.

[Run/Open/Plan, 20 Aralık 2026 01.15 UTC] [A100'de eşlik kontrolü](scan_shared_20261220.md) XYZ ve kaynak için geçti. LION'un 32 tekrarda üç çekim ve üç başlıktaki 288 son kararından beşi değişti. Ortak tablo için bit eşliği sağlanmadı, geçiş durduruldu. İlk iki koşu ayrı kalacak. [Sabit girdiyle voxel ortalaması tanısı](scan_voxel_20261220.md) için 20 dk ve 3,20 CU, toplam sınır aynı.

[Code/Run, 20 Aralık 2026 01.20 UTC] [Tekrar tanısı](scan_voxel_20261220.md). Geçici voxel ortalaması, RNG ve kontrol sayımları için 51 test geçti. 632445c2 paketi aktarıldı. [Ayrı beş koşulun](scan_shared_20261220.md) ilk türünde CurveNet ortak kaynak 31, XYZ 49 ve LION 36,33 doğru. Çalışma devam ediyor.

[Run/Decision, 20 Aralık 2026 01.40 UTC] [Ortak on koşulun eksik beşi](scan_shared_20261220.md) tamamlandı. ba5506e6 iki yerde doğrulandı. Tek koşudaki 600 kararda CurveNet ortak kaynak ve XYZ %82,17, LION %82,06. LION − XYZ −0,11 [−2,00, +1,83]. İki koşu arasında 384/576 iz farkı ve 5/288 karar farkı yeniden görüldü. Birleşik hesap yalnız duyarlılık olarak kaydedildi. [Tekrar tanısı](scan_voxel_20261220.md) ceb59f7 ve 632445c2 ile 433,35 CU bakiyede aynı A100'de başladı.

[Run/Inference, 20 Aralık 2026 01.44 UTC] [L4 ve A100](scan_shared_20261220.md). 120 eğitim nesnesinin ortak 10 türünde 3.600 kaynak kararı aynı, olağan XYZ sıfır başlangıçta altı sınıf farklı. CurveNet, DGCNN ve PointNeXt doğruluk farkı −0,08, 0,00 ve −0,17 puan. Aynı 120 temiz satırda sınıf farkı yok. LION bu karşılaştırmada yok. Cihazla birlikte çalıştırılan paketler de değişti.

[Run/Plan, 20 Aralık 2026 01.49 UTC] [Aynı girdide voxel](scan_voxel_20261220.md) e5dee71a iki yerde doğrulandı. Rastgele durumlar eşit. Özgün voxel çağrılarında 128/128 fark, kontrollü 0/128. Kodlama ve VAE çözümü eşitlendi ancak 96 son bulutun tümünde izler farklı. Son sınıf değişimleri 8/288 ve 4/288. Tek işlem açıklaması yetersiz. [İkinci toplama denetimi](scan_scd_20261220.md) için ön kayıt, 20 dk ve 3,20 CU.

[Run/Plan, 20 Aralık 2026 02.00 UTC] [Sabit voxel ve SCD](scan_scd_20261220.md) ile bir süreç içinde 96/96 geç bulut grubu ve 288/288 son karar birebir aynı. Yalnız voxel sabitken aynı işte iki sınıf farkı var. deb893d9 iki yerde doğrulandı. İlk uyuşmazlığın görüldüğü süreçler arası denetim için aynı A100 ve kaynakta yeni çalışma kimliği. 20 dk ve 3,20 CU sınırı.

[Run/Decision, 20 Aralık 2026 02.10 UTC] [İkinci süreçte eşlik](scan_scd_20261220.md). Aynı 247 dosyayla 67799 ve 71044 işçilerinde iki sabit toplama için dört geçişin kodlama ve geç bulut özetleri, kabulü, sınıf skorları ve 288/288 son kararı birebir aynı. 32 farklı Rotation eğitim nesnesi. Yalnız voxel sabitken 96 geç grubun izi yine farklı. dcd9acf2 iki yerde doğrulandı. Toplam görülen maliyet 31,96 CU. tta-scan-adapt-a100-20261219-r1 açık ve boş. Üretim değişmedi. Geçmiş LION tekrar hatası korundu. [Yayın planında](plans/submission_20261218.md#sonraki-çalışma-için-başlangıç-talimatı) yöntem kilidi ve dış doğrulama açık.

[User report/Plan, 20 Aralık 2026 07.52 UTC] [LION başlangıcı, 15 bozulma ve örneklem](scan_mean_20261220.md). Kullanıcının atadığı tta-scan-mean-a100-20261220-r1, 425,34 CU. On hücre kurulumu ve yeni OBJ_BG eğitim örneklemi, üst sınır 15.20 UTC veya 72 CU. Resmî test kilitli.

[Run/Code, 20 Aralık 2026 08.03 UTC] [Yeni örneklem](scan_mean_20261220.md). 384 farklı eğitim kimliği, 15 sınıf × 4 ön plan dilimi. 15 tür şiddet 5 ve temiz 6.144 girdide XYZ geometrisi doğrulandı. Yüzey uyarılı üç ve aşırı seyrek dört satır ana hesapta korunacak. Drive onayı ve kurulum 1–3 tamam.

[Run, 20 Aralık 2026 08.27 UTC] [Kurulum ve A–G çalışması](scan_mean_20261220.md). On hücre doğrulandı, setup 60def4e9. 3ec7e7b ve paket a38b0273 ile 20261220T080500Z_scan_mean, 192 blok. 08.26.40 UTC komut başladı, durum bekleniyor.

[Run/Decision, 20 Aralık 2026 10.40 UTC] [384 eğitim nesnesi ve 15 bozulma, LION A–G](scan_mean_20261220.md) · [Makbuz](evidence/scan_mean_20261220/receipt.json). tta-scan-mean-a100-20261220-r1, 3ec7e7b, a38b0273, 20261220T080500Z_scan_mean. 192/192 blok, 6.144 gözlem ve 479.232 skor vektörü, 08.26.40–10.40.07 UTC. İki yerde doğrulanan 103.010.559 baytlık ZIP `result/scanobjectnn_c/scan_mean_20261220/20261220T080500Z_scan_mean.zip`, 2a755f4af3dfe584e8871f1f95c93b9f879cc0a0be83b693c66c448e8acd9587. Ortalamalı eksi örneklemeli LION CurveNet −0,07 [−0,44, +0,30] puan. Kaynak %72,96, XYZ %78,15, LION D %78,10, G %78,03. Dört gürültüde G kaynağa +22,03, diğer 11 türde −1,10 puan. Eğitim kümesinde ortak kaynak temiz üç modelde 384/384. Resmî test açılmadı. Ayarı koru. Bağımsız tarama protokolü ve kaynak eğitim ayrıklığı olmadan yayın iddiası yok. İlk tam blok ve sonrasında her aşama Drive'da korundu. Oturum açık, kapatma talimatı verilmedi.

[User report/Plan, 20 Aralık 2026 11.08 UTC] [Yeni geliştirme paneli](scan_preserve_20261220.md). Önceki tahsis sunucudan kayboldu. Kullanıcı A100'de sonraki testlerle devam istedi. 624 geliştirme satırı hariç, 384 yeni OBJ_BG eğitim satırı ve aynı 15 tür. Ön kayıt CurveNet XYZ t0 eksi PM ve ikincil olarak kaynakla ortalamalı LION aynı etikette buluşursa onu koruyan tek kural. Bu çalışma sahne bağımsızlığını kanıtlamaz. Resmî testler kapalı.

[Run/Open, 20 Aralık 2026 11.16 UTC] [Sabit kural ve eski panel](scan_preserve_20261220.md). 4c2a9dc'de kuralı kilitledikten sonra b64ee94 ile önceki 384 satırın arşivi yeniden sayıldı. CurveNet XYZ t0'a göre +0,75 puan, Rotation +4,29, dört gürültü −2,16, Background −9,47. Birleşik koruma hedefi sağlanmadı. Yeni 384 girişin iki üretimi aynı. 12 A100 tahsis denemesi 503. Yeni panel skoru yok.

[User report/Run, 20 Aralık 2026 11.21 UTC] [L4 ataması ve devam](scan_preserve_20261220.md). Kullanıcı tta-scan-preserve-l4-20261220-r1 oturumunu atadı. A100 istekleri durduruldu. İlk CLI bağlantı hatasından sonra aynı L4'te 1. hücre ile yeniden bağlantı geçti. Ön kayıt 4c2a9dc. Yeni GPU kontrolü tek NVIDIA L4, ücret 2,73 CU/saat. Yeni süre ve maliyet sınırı 18.00 UTC ve 20 CU.

[Run/Plan, 20 Aralık 2026 12.09 UTC] [L4 üzerinde yeni örneklem ve gecikme kontrolü](scan_preserve_20261220.md). 10 kurulum hücresi geçti. Yeni panelde 131c527, XYZ B1, ortalamalı LION geometri B16 ve üç model B32. İki tekrar kontrolü birebir eşleşti. Ana 192 blok başladı. İkinci aşama 1cc63f2 ile eşli CF30 ve B1 gecikmesi. Koşullu yürütümün LION gereksinimi önceki CurveNet'te 1.271/5.760. Bu oran hız ölçümü değildir. Kısıtlar ve hedefler değişmeden önceki deneylerden çıkarılan kural tutuldu.

[Run/Decision, 20 Aralık 2026 14.03 UTC] [L4, ikinci 384 nesne](scan_preserve_20261220.md) · [Makbuz](evidence/scan_preserve_20261220/receipt.json). Ön kayıt 4c2a9dc, kaynak 131c527, yerel result/scanobjectnn_c/scan_preserve_20261220/20261220T110100Z_scan_preserve.zip c47c107c, Drive eş. 192 blok ve ayrı SciPy hesabı geçti. 60 tabaka, örneklem 20261221, üreteç 20261219, eşli 10.000 tekrar 20261220. CurveNet 15 türde hizalı kaynak %73,49, sıfır XYZ PM %78,62 ve t0 %78,80, LION G %78,34, kural %79,48. t0 eksi PM +0,18 [−0,22, +0,60] puan. Kural eksi t0 +0,68 [+0,09, +1,30], gürültüde −3,56 puan. Birincil artış ve kuralın gürültüyü koruma şartı doğrulanmadı. Yeni test sonucu yok. D korunuyor.

[Run/Open, 20 Aralık 2026 14.11 UTC] 1cc63f2 CF30 ilk tekrarında 384 karardan 16 değişti, kapı durdu. Başarısız deneme result/preparation/scan_preserve_20261220/cf/mean.log. 72dd54a aynı CF30'u girdiler, üreteç ve sabit geometride yeniden okuma denetimleriyle ayrı kimlikte çalıştırıyor. Tek gerçekleşim için raporlanabilecek fark yöntem üstünlüğü anlamına gelmez.

[Run/Decision, 20 Aralık 2026 14.56 UTC] [CloudFixer kalibrasyonu ve girişten karara süre](scan_preserve_20261220.md) · [Grafik](evidence/scan_preserve_20261220/speed.png). İlk kalibrasyon, tanı dekoratörü ve tekli CurveNet sorunları sırasıyla 1cc63f2, 72dd54a ve 4f9414b. İlk sorunda aynı rastgele durumlara rağmen CF30 yeniden üretimleri arasında karar farkı gözlendi. Sabit geometriye tekrar bakınca kaynak ve doğruluk skorları aynı. 9ced8c7 yalnız zamanlamada projedeki iki tekil boyut düzeltmesiyle B2/B4 tam eşliği geçti. L4 CurveNet, 16 kimlik × 15 tür + temiz, yedi yöntem 1.792 süre. Bozuk ortalamaları yerel CF30 1051 ms, XYZ PM 473, XYZ t0 468, LION G 1151, tam 1841, koşullu 973. İki kural aynı çıktı. Koşullu p95 yerel CF30'dan 82 ms yüksek. Sıfır XYZ PM tek değişiklikle aday. Yalnız bu panelin hızına ve okuma karşılaştırmasına dayalı öneri. Her iki resmî veri kümesinde üstünlük henüz gösterilmedi.

[Run/Decision, 20 Aralık 2026 16.34 UTC] [Son karşılaştırma](scan_preserve_20261220.md) · [Bitirme planı](plans/finish_20261220.md). 9ced8c7, 20261220T142000Z_scan_cf_b1, result/scanobjectnn_c/scan_preserve_20261220/20261220T142000Z_scan_cf_b1.zip, 77e82445, eş Drive. Aynı 384 eğitim satırı, temiz + 15 sentetik tür, seed 0, tek oy 30 adım, 192 blok ve ayrı sayım geçti. CurveNet ham kaynak %73,70, CF30 yerel %78,48, ortak FPS %78,40, sıfır XYZ PM %78,62. PM eksi yerel CF30 +0,14 [−0,67, +0,94] puan, temiz −1,07 [−2,33, −0,03]. Kural +1,00 [+0,18, +1,84] ve temiz +0,19, dört gürültü −4,29. Tek gerçekleşim. Sıfır XYZ PM, süre öncelikli doğrulama adayı. D referans. Yeni resmî test sonucu yok. İki küme, temiz ve bağımsız tarama kanıtı olmadan genelleme iddiası desteklenmiyor. 16.34 UTC bakiye 381,08 CU, L4 kapatılmadı.

[User report/Plan, 20 Aralık 2026 17.31 UTC] [DGCNN hız pilotu](dgcnn_gate_20261220.md). Kullanıcının bu göreve atadığı hazır tta-scan-preserve-l4-20261220-r1. 5ce3829 tabanlı research/dgcnn-gate-20261220. Aynı 16 OBJ_BG eğitim taraması ve 16 koşul, B1, ayrı CF30, sıfır XYZ PM ve t0, LION ve koşullu karar. 20261220T173200Z_dgcnn_scan, tahmin 1,1–2,3 CU. ModelNet eğitim bölmesi ayrıca kontrol edilecek. Testleri açma, sonuç bekleniyor.

[Run/Decision, 20 Aralık 2026 18.02 UTC] [DGCNN ile iki hız pilotu](dgcnn_gate_20261220.md) · [Grafik](evidence/dgcnn_gate_20261220/speed.png) · [Son değerlendirme](plans/finish_20261220.md). b9ce065 ve fad8fd7, L4, B1, tohum 0. Eğitim verisi, 16'şar nesne × 15 bozulma ve temiz ayrı. result/scanobjectnn_c/dgcnn_gate_20261220/20261220T173200Z_dgcnn_scan.zip ve result/modelnet40_c/dgcnn_gate_20261220/20261220T174300Z_dgcnn_mn.zip. Yerel CF30'a göre XYZ PM 3,06× ve 3,09×, t0 3,21× ve 3,23×, koşullu 1,78× ve 1,60×. Koşullu 52/240 ve 66/240 LION çağrısı. İki küçük deneyde üç aday da bozuk doğrulukta CF30'un gerisinde. e5ce5ab ile 384 eğitim taramasında koşullu eksi PM +1,36 [+0,60, +2,15] puan, CF30'a göre +2,09 [+1,18, +3,03]. Toplu ve tek nesne kararları eşit değil. Ortak hedef için öncelikli aday artık koşullu, D korunuyor. Her iki veri kümesinde aynı yürütümde hız, doğruluk ve temiz koşulu doğrulanamazsa ortak üstünlük iddiasından vazgeç. Resmî test açılmadı. Arşivler hem VM hem Drive'dan eşleşti, L4 açık ve boş.

[User report/Plan, 20 Aralık 2026 18.12 UTC] [İki sınıflandırıcıda tam değerlendirme](paired_final_20261220.md). Kullanıcı altı yöntemi iki veri kümesinde DGCNN ve ikinci bir kaynak modelle çalıştırmayı onayladı. Aynı hazır L4 üzerinde veri ve kaynak doğrulaması. Test sonuçları henüz yok.

[Run, 20 Aralık 2026 18.25 UTC] [Tam karşılaştırma](paired_final_20261220.md). Kaynak a31e679, sabit ayar e9950b75, 20261220T182000Z_paired_final r1, tta-scan-preserve-l4-20261220-r1. İki kümenin 34 dosyası ve iki mimari doğrulandı. Çalışma devam ediyor. Yerel result/preparation/paired_final_20261220/run_r1.log ve MyDrive/thesis/result/paired_final_20261220/20261220T182000Z_paired_final/. İlk ısınma geçti. Bu aşamada sıralama veya genelleme kararı yok.

[Run/Open, 20 Aralık 2026 18.30 UTC] [İlk blok ve kurtarma kaydı](paired_final_20261220.md#devam-kaydı). 3/1.552 blok, 96 giriş. İlk blokta 384 kararın yerel bağımsız doğrulaması geçti, ca7e0690. 91 test geçti. Birincil CLI 39149 ve arşiv aktarıcısı 39595. Sonuçlar kısmi. İkinci bir iş başlatma.

[Run/Open, 20 Aralık 2026 18.51 UTC] [Temiz Scan test arşivi](paired_final_20261220.md#scanobjectnn-c-temiz-test-bölümü), 35bfe232. 19/19 blok. 581 nesnede koşullu eksi CF30 DGCNN +2,93 [+0,34, +5,51], CurveNet +1,89 [−0,52, +4,48]. Kaynağa göre +0,69 ve −1,72. Sonuçlar tek tohum ve bu koşulla sınırlı. Yerel rapor result/preparation/paired_final_20261220/report_r1.md, süreç 40218. Bozulmuş koşullar ve ModelNet testleri bekleniyor.

[Run/Inference, 20 Aralık 2026 18.55 UTC] [LION çağrıları ve tekrarlar](paired_final_20261220.md#lionun-ek-katkısı-ve-sürelerin-sınırı). Temiz Scan testinde t0'a göre net +16 ve +8 doğru. Hız örneğinde LION 0/16, 581 girdinin tamamında 92 ve 94 çağrı. CurveNet CF30 tekrarlarında 3/16 farklı karar, toplam doğruluk değişmedi. Bozuk set için çağrı sıklıkları ve tekrarlar ayrıca değerlendirilecek.

[Code/Run, 20 Aralık 2026 18.58 UTC] [Yerel kurtarma kontrolü](paired_final_20261220.md#önceki-arşivlerin-doğrulanması). Önceki sürümde göz ardı edilen PRIOR_ARCHIVE ayrı sayılıyor. Gerçek 35bfe232 arşivi ve geçici bir deneme kimliğiyle 581 kayıt doğru, dört uyumsuz plan reddedildi. Gerçek oturum ve çalışma değişmedi.

[Run/Open, 20 Aralık 2026 19.17 UTC] [Uniform](paired_final_20261220.md#scanobjectnn-c-uniform-şiddet-5), 948ec006, 581/581 kimlik ve iki mimari. Sıfır XYZ PM eksi yerel CF30 +2,75 ve +3,44 puan, koşullu −4,30 ve −0,34 puan. Koşullu yöntemde t0'a karşı temizdeki artışın yönü değişti. Bu aşamada tam ortalama veya seçim yok. Gaussian başladı.

[Run/Open, 20 Aralık 2026 21.41 UTC] [Dört gürültü türünde genelleme](paired_final_20261220.md#dört-gürültü-türünde-genelleme). 581 × 4 test görünümünde Sıfır XYZ PM ile yerel CF30 arasındaki fark DGCNN +1,33 ve CurveNet +2,24 puan. Aynı PM okumasıyla D'ye göre +11,57 ve +14,76. Koşullu eksi CF30 −3,36 ve −2,37. 15 tür ve ikinci küme tamamlanmadı. Kullanıcı ModelNet40-C dahil aynı faza devam edilmesini istedi.

[Run/Inference/Open, 21 Aralık 2026 03.11 UTC] [Tam ScanObjectNN-C sınaması](paired_final_20261220.md#scanobjectnn-c-tamamlandı). 16 doğrulanmış ZIP, 304 blok, 9.296 girdi. DGCNN ve CurveNet'te koşullu XYZ + LION G eksi yerel CF30 bozukta +1,06 [+0,09, +2,05] ve +1,27 [+0,23, +2,32], temizde +2,93 ve +1,89 puan. Ortalama hız oranları 1,58 ve 1,014. CurveNet zaman duyarlılığı 0,94–1,09 ve p95 artıyor. PM eksi eşlenmiş D +6,24 ve +7,13 puan. CLI 39149 aynı L4 üzerinde ModelNet40-C ilk bloğunu doğruladı. ModelNet40-C bitmeden ortak baseline kararı yok.

[Run/Open, 21 Aralık 2026 04.45 UTC] [Temiz ModelNet40-C sınaması](paired_final_20261220.md#modelnet40-c-temiz-test-bölümü). 2.468 kimlik, d8c8238e. Koşullu iki ağda %89,87, CF30 %89,26 ve %89,55. Koşullu için iki veri kümesinin iki ağında da temiz farkın %95 alt sınırı −1 puandan yüksek. Bu, sonuçların temiz veride istatistiksel olarak daha yüksek olduğu anlamına gelmiyor. Bozuk ModelNet40-C başladı.

[Run/Code/Open, 21 Aralık 2026 08.09 UTC] [r1 CLI bağlantı kaybı](paired_final_20261220.md#cli-bağlantı-kaybı-ve-aynı-oturumdan-izleme). 39149 sonlandı. Uzak 128991 aynı oturumda çalışıyor, 542 → 543 → 544 blok. Yalnız yerel aktarım süreci yenilendi. 59068 toplayıcı, 40218 raporlama. Drive ve çalışma durumu doğrulanmadan ikinci bir iş başlatma. ModelNet40-C'de üç koşul doğrulandı.

[Run/Plan, 21 Aralık 2026 09.13 UTC] [r1 kaybı ve yeni L4](paired_final_20261220.md#r1-kaybı-ve-r2-kurtarma). CLI yedek günlük son 584 doğrulanmış blok ve 19 tam arşiv. Atama beklenmedik biçimde kayboldu, etkin makine sıfır, 336,26 CU. Önceki bütçe ve süre içinde kurtarma yapılacak.

[Run/Open, 21 Aralık 2026 09.27 UTC] [İkinci L4 kurulumu](paired_final_20261220.md#r1-kaybı-ve-r2-kurtarma). Geçici kapasite hatalarının ardından 09.25.10 tek L4, tta-paired-final-l4-20261221-r2, gpu-l4-s-ut-asso1c0-n2chn4479uc1. Kurulum izleyicisi 61117. Hücre 1 ve aynı VM Conda bağlantısı geçti, hücre 2 çalışıyor. Önceki süre ve 210 CU üst sınırı geçerli. Kalan kurulum izni ve doğrulamalar olmadan değerlendirme devam etmeyecek.

[Run/Open, 21 Aralık 2026 09.34 UTC] r2 ilk iki hücre ve aynı boot doğrulandı. Hücre 2'de yalnız ertelenebilir fastrlock. Üçüncü hücrede kullanıcı Google Drive izni bekleniyor. Sunucu ve 61117 kurulum süreci korunuyor.

[Run/Open, 21 Aralık 2026 10.01 UTC] İlk Drive onayının süresi doldu. Aynı L4, aynı ilk iki hücre. [Yeni kullanıcı başlatmalı izin penceresi](paired_final_20261220.md#r1-kaybı-ve-r2-kurtarma), yerel süreç 62797, Terminal 62835, hücre 3 bekleniyor. Önceki hata kaydı ve oturum korundu.

[Run/Open, 21 Aralık 2026 10.20 UTC] [Son durum ve iki ModelNet40-C türü](paired_final_20261220.md#modelnet40-c-ara-sonuçları-ve-son-durum). Drive izni beklenen r2 ataması da kayboldu. 0 etkin makine ve 333,85 CU. Kullanıcının Drive erişimi olmadan kurtarma tamamlanamıyor. 19 çift doğrulanmış ZIP ve en az 46 Impulse bloğu. ModelNet40-C Uniform ve Gaussian ortalaması PM %89,51 ve %89,57, yerel CF30 %87,95 ve %88,29. Kalan 13 tür açık, baseline seçilmedi.

## 22 Aralık 2026 · CloudFixer için donmuş kaynak modeli ölçütü

[Paper/Code/Inference/Open] [Rapor](cloudfixer_frozen_review_20261222.md) · [Atıflar ve arama sınırları](evidence/cloudfixer_frozen_20261222/search.md) · [615 hücreden 44 satır](evidence/cloudfixer_frozen_20261222/means.csv). Kaynak dal gsd-multibackbone-study@5d0b89b, inceleme research/cloudfixer-frozen-review-20261222, ortak taban 30f1762. 27 aday, 24 güncel belge doğrulaması. DDA, Point-MAE I3'te 13/15 türde ve +0,16 puanla önde. Point2Vec T1'de CF %78,23 ve beş oyla %79,09. ModelNet40-C ve ShapeNet-C'de Uni-Adapter'ın basılı 3DD-TTA / CF† sıralaması hücre ortalamalarıyla tersine dönüyor. Uni-Adapter'ın üstünlüğü iki hesapta da geçerli. SATOR'un BN sıfırlaması ve GSDTTA'nın model adımı karşılaştırmayı sınırlıyor. Genel SOTA iddiasını kullanma.

[Run/Inference] Mevcut CSV'lerin eşli yeniden toplamı. ModelNet40-C şiddet 5, tohum 0, B96, ce4e1a2, `result/modelnet40_c/submit_controls_20261217/20261217T215645Z_full_s0.zip`. D eksi CF30, Point-MAE +3,53, DGCNN +0,64, Point2Vec −0,91 puan. Point2Vec'te Background ve Rotation −349, diğer 13 tür +13 doğru. ScanObjectNN-C B1, tohum 0, a31e679, [16 arşiv yolu](evidence/paired_final_20261220/scan_receipts.json). Koşullu eksi CF30, DGCNN +1,06, CurveNet +1,27 puan. Bu farklı adayların tek tohumlu sonuçları bağımsız doğrulama sayılmadı. Yeni ham veri, GPU veya Colab işlemi yok. Aynı bütçe ve sabit durumla eşlenmiş yeni sonuçlar dar Point2Vec yorumunu değiştirebilir.

## 22 Aralık 2026 · PM atıfları, proximal SCD, PCA ve bellekli yöntemler

[User report/Paper/Inference] [PM kararına](gsd_trajectory_attribution_20261025.md) DDA, CloudFixer Voting, TEDM, Li vd. ve tek yörünge için Wang vd. eklendi. [Geometri incelemesi](geometry_originality_20261222.md) SCD kaynağını 3DD-TTA'ya, sabit komşuluk çözümünü standart kuadratik proksimale, PCA sıralamasını Li vd. (2021) ile ilişkisine bağlıyor. PointDPS'nin Chamfer karşılaştırması incelendi. [CPU denetiminde](evidence/pm_geometry_cost_20261222/geometry.py) 32 çiftte en büyük çözüm hatası 4,44 × 10⁻¹⁶, yüzey puanı 24 eksen seçeneğinde aynı. Semantik yön seçimi iddiası desteklenmiyor.

[Run/Inference] [Arşivler, tohumlar ve doğrulama](evidence/pm_geometry_cost_20261222/README.md). Yerel tamamlanmış `7118875` ile 21 Aralık kesintisi tarihsel kaldı. `result/modelnet40_c/paired_final_20261220/20261220T182000Z_paired_final_modelnet_<tür>.zip` ve `result/scanobjectnn_c/paired_final_20261220/20261220T182000Z_paired_final_scan_<tür>.zip`, 30 bozulma arşivi, 15 tür, şiddet 5, tohum 0. Aynı D yörüngesinde PM eksi hizalanmış giriş ve t0 olasılık ortalaması DGCNN / CurveNet için ModelNet +1,00 / +0,82, Scan −4,45 / −3,47 puan. Sonradan yapılan kontrol tam DDA tekrarı sayılmaz. Sıfır başlangıçta Scan farkı küçüldü. Yeni aktarım ve çoklu tohum sonuçları yorumu değiştirebilir.

[Paper/Run/Open] [Uni-Adapter ve benzerleri](adapter_accuracy_speed_20261222.md) Uni3D-Large kaynağına göre güçlü artış ve düşük ek maliyet bildiriyor. Aynı kaynak, GPU ve akış olmadan nihai doğruluk ve hız farkı doğrudan yönteme atfedilemez. Tez yöntemi ve deney seçimi korunuyor. `research/cloudfixer-frozen-review-20261222@349a74b` üzerinde yalnız kaynaklandırma, araştırma notları, doğrulanmış küçük tablolar ve CPU tekrar sayımı seçildi. Başka daldaki süren deneyler, birincil ZIP'ler, sınıflandırıcı kodu, ayarlar ve ana çalışma ağacının yerel düzenlemeleri kapsam dışında. Yeni Colab çalışması yok.

## 23 Aralık 2026 · Yayın değerlendirmesinin başlangıç kaydı

[User report/Code] İnceleme öncesinde `origin/thesis-integration@7c2945b` üzerindeki [PM ve DDA](gsd_trajectory_attribution_20261025.md), [geometri ve atıflar](geometry_originality_20261222.md), [Uni-Adapter ve yerel hızlar](adapter_accuracy_speed_20261222.md) ile [yeniden sayım](evidence/pm_geometry_cost_20261222/README.md) doğrulandı. Tam iki ağlı, iki veri kümeli sonuç ile ek üç Scan modeli korunuyor. Mevcut beş ağlı ModelNet kısmi sonuçları tam ortalama olarak kullanmıyoruz.

[User report/Plan] Kullanıcının hız açıklaması, proksimal SCD'nin difüzyon yöntemlerine karşı avantaj sağladığı hipotezi. Aynı adım sayılı eski LION kontrolünü, güncel XYZ ve 9/10/30 adımlı yerel CloudFixer karşılaştırmalarını ayrı ele al. [Önceki açık soru](geometry_originality_20261222.md) için sonradan yapılan sınama, eşit sayıda dönüşe izin verirsek yüzey bilgisinin katkısı kalıyor mu? Kilitli yöntem ve etiketler korunacak. Var olan A, B ve D kayıtlarıyla beklenen rastgele seçimi, önerilen açıya göre iki uç sıralamayı ve aynı açı aralığında seçimi incele. Türü de eşleyen kontrol yalnız tanısal. Önceki sonuçlar görüldüğü için ön kayıt veya yeni bağımsız doğrulama sayılmayacak.

## 23 Aralık 2026 · Özgünlük ve yayın riski sonuçları

[Code/Run] [Yedi B1 arşivinde CPU tekrar hesabı](evidence/publication_risk_20261223/README.md) 128 nesne ve 17.664 tekrarlı karar içeriyor. D, hareket sayısı ve 5° aralığı eşit seçime karşı üç temel panelde +1,02 / +1,01 / +0,53 puan. Koşul da eşitlenince +0,16 / +0,09 / +0,06 puan, üç aralıkta da sıfır var. 30°–60° çift yönlü kontrollerde etki tekrarlanmadı. DGCNN temel panelinde CF30 → CF9 karşılaştırması CF30 ile D arasındaki süre farkının %97,53'ünü kapattı. D eksi CF9 +3,82 [+1,60, +6,35] puan. Önceki LION'da aynı N8 ve PM ile gradyanlı yola göre proksimal yol %27,67 kısa.

[Paper/Inference/Open] [Yayın kararı ve çürütme koşulları](publication_risk_20261223.md). Yeni çözücü, her veri kümesinde üstünlük ve hızın tamamını proksimal SCD'ye bağlama yüksek riskli. Erken test erişimi, Scan'de kayıp ve önceden seçili adayın ModelNet sonucu korunmalı. Kotasız açı kontrolü aynı korumayı gösterirse veya sabit katsayılı adım aynı maliyette aynı doğruluğu verirse bağımsız bileşen iddiası daralır.

[Code/Decision] Kaynak `research/publication-risk-20261223`, taban `origin/thesis-integration@7c2945b`. Yalnız inceleme, bağlantılar, yeniden hesap ve küçük sonuç tablosu seçildi. Arşivler ve modeller kaynak konumlarında. Tamamlanmamış ek deneyler, başka dallardaki düzenlemeler ve önceki ortam işleri bu kapsamın dışında. Yeni GPU çalışması, yöntem değişikliği veya aday seçimi yok.

[Run/Verification] Belgelenen komut yedi doğrulanmış ZIP’ten 101 sonuç satırını bayt düzeyinde yeniden üretti. Ayrı bir hesap A/B/D doğru sayılarını, dört rastgele kontrolün beklentisini ve değiştirilebilir hareket sayılarını, zaman ortalamaları ve oranlarını doğruladı. Üç temel panelde D ve CF30 önceki PM tablosuyla uyuştu. Yeni 51 yerel bağlantı ve başlık denetlendi. Bu kayıt ve dayanakların bütünleştirme sürümü `git log -1 --diff-filter=A -- knowledge/publication_risk_20261223.md` ile bulunur.

[User report/Plan, 21 Aralık 2026 10.52 UTC] [A100 kurtarması](paired_final_20261220.md#a100-ile-r3-kurtarması). Aynı research/paired-final-20261220 @ f354172, 19 ZIP ve Impulse 46 blok kanıtı. Kullanıcı tek yeni A100 ve telefondan Drive izniyle devam istedi. tta-paired-final-a100-20261221-r3, kurulum ve Drive denetimi bekleniyor. Yeni sonuç yok.

[Run/Open, 21 Aralık 2026 11.02 UTC] [Oturum durumu](paired_final_20261220.md#a100-ile-r3-kurtarması). r3 A100'de ilk hücre ve aynı boot doğrulandı, hücre 2 kesildi ve atama kayboldu. Kullanıcının istediği tek L4 isteği reddedildi. Adsız yeni standart A100'e işlem yapılmadı. 19 arşiv ve son 46 Impulse bloğu değişmedi. Yeni ölçüm yok.

[User report/Run, 21 Aralık 2026 11.05 UTC] [r5 A100 40 GB](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5). Kullanıcı A100'ü doğruladı ve bellek verimliliği istedi. tta-paired-final-a100-20261221-r5, CLI 0.8.1. İlk hücre ve aynı boot bağlantısı geçti, hücre 2 sürüyor. Gecikme ölçümlerini tekli tutarak bağımsız B1 hız ve bellek denetimi yapılacak. Yeni sonuç yok.

[Run/Open, 21 Aralık 2026 11.21 UTC] [r5 aynı A100](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5). İlk iki hücre tamamlandı. İlk mobil onaydan sonra üçüncü hücre CLI yanıtını alamadı. Yalnız bekleyen hücreyi kestik. Kayıt ve çekirdek doğrulaması sonrası aynı hücreye özel yeni istek, operatör 67667. Yeni araştırma sonucu henüz yok. Zaman raporu artık deneme ve GPU bazında ayrılıyor.

[Run/Open, 21 Aralık 2026 11.29 UTC] [r5 A100](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5). Kullanıcının isteğiyle Drive bağlantısı yenilendi. Üçüncü hücre telefondan Google onayında, PID 68252 ve 68270. Önceki iki kurulum adımı korundu.

[Run/Open, 21 Aralık 2026 11.43 UTC] [r5 A100](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5). Yerel izin istemi kapanmış, kullanıcı yeni bağlantı istedi. Aynı VM ve hazırlık kayıtlarıyla dördüncü Drive isteği ayrı terminalde 68713.paired-r5-drive4. Kullanıcının Google onayı bekleniyor.

[User report/Run, 21 Aralık 2026 11.44 UTC] [r5 A100 Drive bağlandı](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5). Telefondaki yeni onayla yetki aktarımı 200, gerçek bağlama, KNN okuma, üçüncü hücre ve config.json e9950b75 doğrulandı. Dördüncü hücre başladı. 19 arşivin yanında r1 günlüğünde görülen 46 bloğa ek bir Impulse bloğu bulundu.

[Run, 21 Aralık 2026 11.46 UTC] [Kurtarılan Impulse](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5). r1'e ait 47 blok ve 1.504 sıra yerel doğrulamadan geçti. Toplam 585/1.552 blok ve 18.204/48.784 girdi. Sonraki başlangıç 1504. Bunlar önceki çalışmanın sonuçları.

[Run, 21 Aralık 2026 11.59 UTC] [r5 A100](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5) kurulumunda CUDA/GCC, EMD ve Chamfer için sunucu ve günlük işaretleri doğrulandı. Altı adım tamam, yedinci aşama çalışıyor.

[Run, 21 Aralık 2026 12.12 UTC] [r5 doğrulama](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5). Aynı A100'de 10 kurulum adımı, beş derleme işareti, CUDA/GPU işlemleri, veriler ve ağırlıklar doğrulandı. setup_r5/canonical_verified.json b08ffb91. Eski arşiv ve kurtarma paketi denetimi başladı.

[Run, 21 Aralık 2026 12.13 UTC] [r5 deney başlangıcı](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5). Aynı ayarlar ve kurtarma paketi, Drive'da 19 arşiv ve 47 Impulse bloğu, ortam ve ek bağımlılıklar geçti. A100 CLI 70784 ve aktarım 70809 başladı. Kaynaklar ve ağırlıklar doğrulandı. A100'de ilk yeni blok henüz bekleniyor.

[Run, 21 Aralık 2026 12.21 UTC] [A100 ve önceki kayıtların yeniden doğrulanması](paired_final_20261220.md#kullanıcının-atadığı-a100-ile-r5). 34 girdi dosyası, kaynak, model ve yeni yazılan Drive kayıtları eşleşti. Scan 9.296 girdi, 304 blok yeniden sayıldı. Yerel 1.26.4 yuvarlama farkından sonra üç CSV'yi tam yeniden üreten NumPy 2.4.6 ile yalnız aktarım yeniden açıldı, PID 71394. Deney 36093 çalışıyor.

[Run/Open, 21 Aralık 2026 12.29 UTC] [r5 A100 ölçümü](paired_final_20261220.md#r5-a100-ölçümü). Dört bağımsız B1 işlemi kalibrasyonda 0,4327 girdi/sn, tek işleme göre %40,09 artış ve %83,76 boş bellek, aynı kararlar. Zaman örneği içeren bloklar tek işlem. Yeni 1504, 1536 ve 1568 blokları Drive'dan yerelde doğrulandı. Toplam 588 blok, 18.300 girdi. Saat 03.59.14 UTC 22 Aralık aktif süre sınırı. İlk kaba tahmin kalan süreyi aşıyor. CLI 70784 ve izleyiciler 71394, 71131 mevcut. Çalışma sürüyor.

[Run/Open, 21 Aralık 2026 13.34 UTC] [ModelNet40-C Impulse ve ilk üç tür](paired_final_20261220.md#impulse-tamamlandı-ve-upsampling-başladı). Impulse arşivi 1a856266, 47 L4 ve 31 A100 bloğu doğrulandı. İlk üç türde koşullu eksi CF30, DGCNN −1,43 ve CurveNet −0,53 puan. Sıfır XYZ PM +1,46 ve +1,16 puan. 12 tür henüz eksik. A100 r5 Upsampling'e geçti, 637 blok, 19.840 girdi. İkinci çalışma başlatılmadı.

[Run/Open, 21 Aralık 2026 15.00 UTC] [ModelNet40-C dört tür](paired_final_20261220.md#modelnet40-c-ilk-dört-gürültü-türü). Upsampling tam ZIP 2ae18650, 78 ek blok ve iki kopya doğrulandı. Koşullu yöntemin Upsampling farkları +0,77 ve +0,24 puan. Dört türde −0,88 ve −0,33, PM +1,25 ve +0,73. 11 tür tamamlanmadan genel karar yok. 21 arşiv, 694 blok. A100 r5 kullanılıyor.

[Run, 21 Aralık 2026 16.44 UTC] [Background'da kaynağa dönüş](paired_final_20261220.md#background-kararlarının-denetimi). 22 arşiv tamamlandı. CurveNet koşullu seçim t0 karşısında 4 doğru kazandı ve 575 doğru kaybetti. 2.202/2.468 tahmin tek etikette. DGCNN de 199 net doğru kaybetti. İlk beş türde PM ve koşullu CF30 gerisinde. Aynı A100'de Rotation başladı.

[Run/Open, 21 Aralık 2026 18.13 UTC] [Rotation ve altı tür](paired_final_20261220.md#rotation-ve-ilk-altı-bozulma). Rotation'da da PM, t0 ve koşullu iki ağda geride. Altı tür ortalamasında PM −1,56 ve −3,13 puan. Koşullu −4,38 ve −7,63 puan. Background koşullu net kaybın DGCNN'de 480/648, CurveNet'te 1.007/1.130 kadarını açıklıyor. A100 r5 Shear çalışıyor.

[Run/Open, 21 Aralık 2026 20.52 UTC] [Sekiz bozulma](paired_final_20261220.md#shear-ve-sonraki-modelnet40-c-arşivleri). Koşullu Shear'da iki ağda da önde ve Cutout'ta geride. Background dahil 8 türde PM −0,94 ve −2,72, t0 −1,22 ve −2,71, koşullu −3,21 ve −5,79 puan. A100 r5 Density başladı. 25 tam arşiv.

[Run/Open, 21 Aralık 2026 23.35 UTC] [10 bozulma](paired_final_20261220.md#shear-ve-sonraki-modelnet40-c-arşivleri). DGCNN'de PM 8 koşulda CF30 önünde. Büyük iki kayıpla ortalaması −0,38 [−0,87, +0,11] puan. CurveNet'te PM −2,08 puan. Koşullu −2,52 ve −4,18. 27 arşiv ve 36.476 girdi. A100 r5 Distortion başladı.

[Run/Open, 22 Aralık 2026 02.18 UTC] [12 tür](paired_final_20261220.md#distortion-ailesi) ve [süre sonu planı](paired_final_20261220.md#aynı-a100-üzerinde-kalan-blokların-planı). PM −0,21 ve −1,73, t0 −0,48 ve −1,80, koşullu −1,97 ve −3,27 puan. A100 r5 çalışıyor. 7.372 girdi ve yaklaşık 41 CU kaldı. İlk süre sonundan sonra yalnız doğrulanmış aynı atamada boş bloklarla devam planı.

[Run/Open, 22 Aralık 2026 04.00 UTC] [A100 süre sonu ve kurtarma](paired_final_20261220.md#aynı-a100-üzerinde-kalan-blokların-planı). 13 türde PM −0,21 ve −1,62 puan, koşullu −1,85 ve −2,92. r5 timeout 124, aynı makine boş, önceki kilit çöp toplama sonrası serbest. 44.424 girdi ve 1.414 blok doğrulandı. Kalan 4.360 girdi için r6 kaydı planlandı.

[Run/Open, 22 Aralık 2026 04.08 UTC] [A100 r6](paired_final_20261220.md#aynı-a100-üzerinde-kalan-blokların-planı). Aynı ayarlar ve makine, 30 arşiv ve 1.414 önceki blok eşleşti. Dört paralel B1 süreci kalibrasyonda +%40,59, %83,76 bellek boş. Occlusion 576–607 ilk yeni blok. 44.456 girdi. Yerel denetim, farklı çalışmalardaki süreleri ayrı raporlayacak.

[Run/Open, 22 Aralık 2026 05.18 UTC] [Occlusion ve 14 tür](paired_final_20261220.md#occlusion-tamamlandı). 31 arşiv, 46.316 girdi. PM −0,28 ve −1,59 puan, koşullu −1,75 ve −2,69 puan. Aynı A100'de son koşul LiDAR.

[Run/Inference, 22 Aralık 2026 06.58 UTC] [İki veri kümesinde nihai sonuç](paired_final_20261220.md#iki-veri-kümesinde-nihai-karşılaştırma). r6 kod 0, 1.552 blok, 48.784 girdi, 32 ZIP ve 585.408 karar doğrulandı. Koşullu yöntem CF30'a karşı Scan'de +1,06 ve +1,27, ModelNet'te −2,04 ve −2,73 puan. Sıfır XYZ PM ModelNet'te −0,63 ve −1,78. Background'ta CurveNet koşullu kaybı 1.007 doğru, tüm türlerde net 1.011. Tamamlanan sınamada iki veri kümesinde birden üstün aday yok. A100 açık, deney ve aktarım bitti.

[Code/Run, 22 Aralık 2026 08.25 UTC] [D ve Sıfır XYZ PM](paired_final_20261220.md#d-ve-sıfır-xyz-pm). İlk dört tür ortalamasında PM iki kümede ve iki ağda birinci. Tam ModelNet40-C DGCNN'de D'nin 427 net doğru üstünlüğünün 453'ü Cutout ve LiDAR'dan geliyor. Diğer 13 türde PM 26 doğru önde. Sunucu envanteri iki kez boş, tarife 0 CU/saat. Tüm arşivler önceden doğrulandı.

[User report/Plan, 22 Aralık 2026 09.19 UTC] [Üç ek kaynak model](xyz_three_20261222.md). Sıfır XYZ PM yeni referans, koşullu yöntem ikinci aday. 48.784 girdi, eski CF30 ve D ölçümleri korunuyor. L4 planı, 133,13 CU başlangıç bakiyesi.

[Run/Open, 22 Aralık 2026 09.42 UTC] [Üç ek ağ](xyz_three_20261222.md). Önceki iki ağ ve tarihsel CF30 ile D sayımları 150 tür/model eşleşmesinde denetlendi. L4 23.034 MiB. İlk iki hücreden sonra Drive onayı bekleniyor. Yeni doğruluk ölçümü yok.

[Run, 22 Aralık 2026 09.44 UTC] [Tarihsel referanslar](xyz_three_20261222.md#tarihsel-referanslar) CF30/D yanında önceki XYZ N8 ve Point-MAE LION sonuçlarını da ayrı tohum ve yöntemlerle kapsıyor. Ek 7 arşiv toplamı yerel olarak doğrulandı. Yeni GPU ölçümü beklemede.

[Run/Open, 22 Aralık 2026 10.23 UTC] [Drive erişimi](xyz_three_20261222.md#drive-erişimini-kurtarma). İlk izin istemi süre sonunda başarısızdı. Mevcut L4 korunarak yalnız bu işe ait askıda kalan ikinci istek kesildi. Üçüncü deneme yeni mobil izni bekliyor. 131,09 CU, 2,73 CU/saat. Bilimsel ölçüm henüz başlamadı.

[Run, 22 Aralık 2026 10.52 UTC] [Drive bağlantısı doğrulandı](xyz_three_20261222.md#drive-erişimini-kurtarma). Aynı L4, yeni kullanıcı izni gerekmedi. Hücre 3 iki işaret, bağlı dosya sistemi, Drive ve VM'deki dosyaların aynı SHA-256 değeriyle doğrulandı. Dördüncü hücrenin ilk bağlantısı koptu. Sunucuyla durum eşleştirilip yeniden gönderildi.

[Run, 22 Aralık 2026 11.19 UTC] [Üç modelin kurulumu](xyz_three_20261222.md#kurulumun-devamı). 00a7743 üzerinde aynı L4'te ilk yedi hücre tamamlandı. result/preparation/xyz_three_20261222/setup_r1/resume6.log ve next6.log. CLI 4, 6 ve 7 gönderimlerinde bağlantı kaybetti. Uzak makbuzlar ve boş çekirdek teyidinden sonra devam edildi. Yeni model doğruluğu henüz ölçülmedi.

[Run, 22 Aralık 2026 11.29 UTC] [Sıfır XYZ PM ve koşullu yöntem için L4](xyz_three_20261222.md#kurulumun-devamı). b7c9cdc, on hücre doğrulandı. result/preparation/xyz_three_20261222/setup_r1/canonical_verified.json bcd7d13c. ModelNet40-C temiz, 15 tür ve etiketler önceki 17 dosya ile aynı. Scan ve ek ağların hazırlığına geçildi.

[Run, 22 Aralık 2026 11.54 UTC] [Ek ortam ve deney başlangıcı](xyz_three_20261222.md#ek-ortam-ve-deney-başlangıcı). 1718d3d. Her iki veri kümesinde 17/17 dizi, üç kaynak okuyucusu ve ek ortam doğrulandı. result/preparation/xyz_three_20261222/{plan_r1.json,run_r1.log,collect_r1.log}. L4 kalibrasyonu başladı. Sonuç tablosu henüz doğrulanmadı.

[Run, 22 Aralık 2026 12.08 UTC] [İlk Scan temiz sonuçları](xyz_three_20261222.md#scanobjectnn-c-ilk-kayıtlar). Çalışan paket 1718d3d, dört B1 işçisi. result/preparation/xyz_three_20261222/scan_original_verified.json. 581 temiz örnekte üç ağ ortalaması Sıfır XYZ PM %71,08, koşullu %74,30. Point-MAE düşüyor. 15 tür ortalaması ve karşılaştırma bekleniyor.

[Run, 22 Aralık 2026 13.54 UTC] [Scan 9/15](xyz_three_20261222.md#scanobjectnn-c-ilk-kayıtlar). 1718d3d. Background dahil, temiz hariç. Beş modelin aynı dokuz türünde XYZ PM %61,17, koşullu %60,20, geçmiş CF30 %59,18 ve D %48,18. Üç ek modelde tarihsel kıyas, eşli çıkarım yalnız yeni iki yöntem arasında. Kalan türler bekleniyor.

[Run, 22 Aralık 2026 15.03 UTC] [ScanObjectNN-C nihai sonuçları](xyz_three_20261222.md#scanobjectnn-c-nihai-sonuçları). 1718d3d, tohum 0, B1, 16 ZIP, 304 blok ve 55.776 yeni karar. Beş kaynakta Background dahil 15 türde XYZ PM %55,29, koşullu %55,64, tarihsel ve eşli CF30 %53,62, D %45,28. XYZ PM beş modelde de önde. Koşullu Point-MAE'de CF30'un 0,36 puan altında. Son üç modelin CF30 kayıtları tarihsel. result/scanobjectnn_c/xyz_three_20261222/. ModelNet40-C başladı.

[Run, 22 Aralık 2026 17.35 UTC] [ModelNet 3/15](xyz_three_20261222.md#modelnet40-c-başlangıcı). 1718d3d, üç gürültü türünde beş ağın eşleşen sonuçları Sıfır XYZ PM %90,26, koşullu %87,59, CF30 %88,52, D %89,56. Arşivler yerel olarak doğrulandı. Henüz tam küme sonucu yok.

[Run, 22 Aralık 2026 19.24 UTC] [Background etkisi](xyz_three_20261222.md#modelnet40-c-başlangıcı). 1718d3d, beş ağla ModelNet40-C 4 türe Background eklendiğinde XYZ PM − CF30 +1,74'ten −0,59 puana döndü. Bu ara karşılaştırma 5/15, temiz ayrı. On tür daha bekleniyor.

[Run/Decision, 23 Aralık 2026 01.18 UTC] [Üç ek ağda iki yöntem tamamlandı](xyz_three_20261222.md#son-doğrulama-ve-karar). 1718d3d, tek L4, tohum 0, B1, 32 ZIP ve 292.704 karar. result/{scanobjectnn_c,modelnet40_c}/xyz_three_20261222/ ile result/preparation/xyz_three_20261222/recount/. 15 tür ve beş ağ, temiz hariç. Scan'de XYZ PM %55,29, koşullu %55,64, CF30 %53,62 ve D %45,28. ModelNet'te %73,09 / %71,41 / %73,53 / %74,05. [Background](xyz_three_20261222.md#background-etkisi) dahil XYZ PM farkı −0,44 puan, hariç +0,23. Üç yeni ağın D ve CF30 değerleri tarihsel. Sıfır XYZ PM referans kalıyor. Geçmiş test erişimi nedeniyle nedensel çıkarım yok. L4 açık, işler bitti.

[Code/Run, 23 Aralık 2026] Ortak kayıt research/paired-final-20261220 dalındaki 7d57c48'den seçildi. Taban origin/thesis-integration 26a5e94. Önceki iki sınıflandırıcının [A100'de tamamlanan ölçümleri](paired_final_20261220.md#iki-veri-kümesinde-nihai-karşılaştırma) ve [üç ek model](xyz_three_20261222.md#son-doğrulama-ve-karar) aynı hesapta kullanıldığından ikisinin de gerekli başlatıcı, doğrulama, test ve kanıt dosyaları eklendi. Mevcut yayın değerlendirmesindeki D korunuyor. Güncel referans Sıfır XYZ PM. Önceki devir notlarının tekrarları, yerel oturum yardımcıları, ham günlükler, ağırlıklar ve ZIP'ler ortak depoya alınmadı. İki deney için 11 test geçti.

[Run, 23 Aralık 2026 06.29 UTC] [Tamamlanmış üç model deneyinin oturumu](xyz_three_20261222.md#son-doğrulama-ve-karar) tta-xyz-three-l4-20261222-r1 artık sunucuda görünmüyor. İki sorguda etkin atama yok, 87,40 CU bakiye ve 0,00 CU/saat. Kapatma komutu verilmedi. Sonlanma nedeni ve saati bilinmiyor. 32 arşiv daha önce doğrulandı, sonuç kaybı saptanmadı.

[Run/Code, 23 Aralık 2026 06.33 UTC] [Oturum sonuçlarının tam denetimi](xyz_five_20261223.md#arşiv-denetimi). research/paired-final-20261220 @ 011ed81, önceki ortak sonuç d614ff1. result/{scanobjectnn_c,modelnet40_c}/{paired_final_20261220,xyz_three_20261222}/ içinde 64 ZIP ve Drive'dan önceden indirilen kopyalar. result/preparation/xyz_three_20261222/recheck_20261223.log. 3.104 blok, 878.112 karar, 9.216 zamanlama. Kimlikler, etiketler, kararlar ve 732 sonuç satırı eşleşti. [İki deneyin sayıları, tekil türler ve ara ortalamalar](evidence/xyz_three_20261222/session_totals.csv). Tohum 0, şiddet 5, Background dahil, temiz ayrı. XYZ PM eksi CF30 beş ağda Scan +1,67 ve ModelNet −0,44 puan. Üç ek ağın kontrolleri tarihsel. CF30 süre tekrarlarının 70/1.024 kararı farklı. Bu sayım yeni bir deney değildir. Yeni eşli B1 ölçümleri sıralamayı değiştirebilir.

[Code/Run] 23 Aralık 2026, kaynak research/paired-final-20261220 @ 1a46caf, ortak taban d614ff1. Yerel kapanış gözlemi, sonuç dizini, sayı tabloları ve sınamalar seçildi. Geçici denetim betiği, ham veriler ve kurulum dosyaları yerel kaldı.

[Run/Inference, 23 Aralık 2026] [Beş ağda t0, PM ve koşullu karar](plans/xyz_next_20261223.md). Kaynak research/paired-final-20261220 @ cc5f789, ortak taban 90d8ad5. result/{scanobjectnn_c,modelnet40_c}/{paired_final_20261220,xyz_three_20261222}/ içindeki 64 ZIP. Tohum 0, şiddet 5, 15 tür, temiz ayrı. [204 satırlık sayım](evidence/xyz_three_20261222/readout_audit.csv). PM eksi t0 Scan +0,014 ve ModelNet +0,116 puan. Koşullu eksi t0 Scan +0,365 [−0,041, +0,785], ModelNet −1,561 [−1,736, −1,385] puan. ModelNet'te −2.889 net doğrunun −1.847'si Background. Üç ek ağın doğrulukları arşivden, tekil t0 süreleri ölçülmedi. Yeni GPU deneyi veya eşik değişikliği yok. Farklı nesneler ve aynı çağrı sayılı CF9 kontrolü önerilen yorumu değiştirebilir. Kaynak dalındaki 9411387 üzerinden analiz, kod, sayım ve sınama seçildi. Ham skorlar ve ZIP'ler yerelde korunuyor.

## 2026-12-23 · DGCNN, CF9 ve bileşen kontrolleri

[User report/Plan, 09.57 UTC] Kullanıcı aynı yeni L4'te iki çalışmayı istedi. [Ön kayıt ve kurtarma](cf9_components_20261223.md). Çalışma ağacı research/paired-final-20261220@3896b36, ilk talep tta-cf9-components-l4-20261223-r1, başlangıç 87,40 CU. Sonuç yok.

[Paper/Code/Run, 10.09 UTC] [Proksimal SCD kökeni](proximal_scd_origin_20261223.md) ve [L4 oturum kaydı](cf9_components_20261223.md). Guess & Guide v1 esin kaynağı görüntü ölçümü. PointDPS v1 S1/S2 kontrollerinde doğrudan Chamfer var. Sabit komşu kapalı çözümünün genel SCD proksimalinden farklılığını CPU karşı örneği sınadı. L4 gpu-l4-s-ass1a1-rtjcxq01uc2s Conda sonrası aynı boot doğrulandı.

[Paper/Code/Run, 10.13 UTC] [Bouzeid vd., IEEE SSP 2025, §2.2–2.3](https://www.tesa.prd.fr/documents/26/article_ssp.pdf#page=2) iki buluta Chamfer veri terimi ve denoiser uyguluyor. Açık gradyan ve dönüş için Gauss–Newton var. [Kaynak ve karşı örnek](proximal_scd_origin_20261223.md). fe6a9d2 ile 39 yerel test geçti. Sonraki çalışma süreci screen cf9r1next, PID 43919, kurulumun doğrulanmasını bekliyor. Henüz çıkarım veya yeni doğruluk ölçümü yok.

[Code/Run] Araştırma kaynağı research/paired-final-20261220 @ 54087c6, ortak taban 3e2ac63. Kapsam kaynak incelemesi, cebirsel karşı örnek ve yerelde doğrulanan ön kayıtlı deney paketi. Geçici kurulum ve hesap erişimi dosyaları, ham veri ve ağırlıklar hariç tutuldu. Bu kayda ait yeni GPU doğruluğu veya hızı yok.

## 26 Aralık 2026 · Flow Matching’in 3B TTA’ya uygulanabilirliği

[Paper/Open] [İnceleme](flow_matching_20261226.md), [28 OpenAlex sorgusu](evidence/flow_matching_20261226/queries.csv), [160 tekil kimlik](evidence/flow_matching_20261226/records.csv) ve [60 akademik kaynak](evidence/flow_matching_20261226/references.bib). Toplam 227 sorgu-kayıt eşleşmesi. TTA-Flow ve Flow-TTA başka alanlarda doğrudan TTA yapıyor. MRFM nokta yoğunlaştırmada testte adım bütçesini optimize ediyor. A2CFlow ve C-LaV LiDAR algısında yakın örnekler. Aynı tek nesne ve donmuş sınıflandırıcı protokolünde FM çalışması doğrulanmadı. Tarama öncelik kanıtı sağlamıyor.

[Code/Run/Inference] Temel 8261054, kaynak research/flow-matching-review-20261226@178ad99. [§10–15](flow_matching_20261226.md) arşiv yollarını ve yerel 46b3eb6 ile b65116b kayıtlarını ayırıyor. Şiddet 5, tohum 0, beş modelde ScanObjectNN-C'nin dört türünde PM eksi hizalı girdi +23,83 puan, diğer 11 türde −1,53. Daha önce erişilmiş testler. Eşit düğümlerde DDIM ve normalize Euler eşitliği skaler olarak kontrol edildi. SCD düzeltmesini aynı biçimde taşımak gerekiyor. Yeni eğitim, çıkarım veya sonuç klasörü yok. Sıfır XYZ PM korunuyor. Kısa XYZ aynı sonucu verirse veya eşli doğrudan regresyon FM’yi yakalarsa FM’ye özgü kazanç savunulmamalı.

[Code] Birleştirme kapsamı araştırma notu, kaynakça, sorgular ve dizinler. Deney kodu, ham sonuçlar, yayın PDF’leri ve yerel okuma kopyası dışarıda. BibTeX ayrıştırması, 56 arXiv sürümü, kayıt sayımları, yerel bağlantılar, beş modelin grupları, 10.000 skaler deneme ve Git farkı kontrol edildi.

## 26 Aralık 2026 · ShapeNet-C ve PointDA-10 kaynakları

[Paper/Code] [Veri ve entegrasyon raporu](shapenet_integration_20261226.md). 3DD-TTA Tablo 1, ShapeNetCore v2 tabanlı 55 sınıflı ShapeNet-C'yi, CloudFixer Tablo 5, PointDA-10'daki aktarım yönlerini ölçüyor. Ortak tez dalının 8261054 sürümü incelendi, yalnız başka araştırma notları eklenen 8d7d5ab üzerine alındı. Kaynak research/shapenet-review-20261226@e5e9ee2. Mevcut çalışma kopyası gsd-multibackbone-study@5d0b89b korunuyor.

[Run] Veri hazırlama ve CPU denetimi. Ana çalışma kopyasında `result/preparation/shapenet_20261226/`, önceki 23b3 çalışma ağacında `result/preparation/pointda10_scannet_t50_20261201/assets/PointDA_data.zip`. [21 dosyanın SHA-256 listesi](evidence/shapenet_20261226/SHA256SUMS) ve [sonuçlar](evidence/shapenet_20261226/audit.json). 10.261 satırda temiz ve 15 şiddet-5 dosyası, 55 etiket, aynı üç Point-MAE kopyası, CPU'da Point-MAE ve XYZ durum uyumu. 19.870 PointDA dosyası ve 2.492 test girdisinde okuyucu denetlendi. Sınıf sayımları görüldü. Model çıkarımı, deney tohumu, eğitim veya Colab çalışması yok. CLI tohum 0 ile yalnız ayrıştırıldı.

[Inference/Open] Hazır paketi dondurulmuş Point-MAE ile üçüncü küme için öner. MATE ile 36 fark, SHREC ile beş fark, iki farklı üretici çıktısı ve eksik CAD kimlikleri nedeniyle tam yazar eşliği açık. LiDAR satır 5163 için 648,53 GiB ara tahsis riski var. Daha güçlü kimlik kanıtı gelirse veriyi yeniden karşılaştır. Yöntem kilitlenene kadar PointDA'da yeni başarı ölçme. Sıfır XYZ PM referansı değişmedi.

[Code] Yalnız inceleme, özet kanıtlar ve bağlantılı kayıtlar birleştirildi. Deney kodu değişmedi. Lisanslı veriler, ağırlıklar, yerel denetim günlükleri ve geçici dosyalar yayımlanmadı. Dosya özetleri, CSV sayıları, okuyucu girdileri, komut seçenekleri, yerel bağlantılar ve Git farkı kontrol edildi.

## 26 Aralık 2026 · ShapeNet-C ile eşli yerel akış

[Code] Temel `295daf3`, `feature/shapenet-flow-20261226@88cc038`. [Akış ve ZIP rehberi](shapenet_flow_20261226.md), [kanıt](evidence/shapenet_flow_20261226/smoke.json), [yeniden sayım](evidence/shapenet_flow_20261226/verify.py). Hazır 10.261 satırlı sürüm, ShapeNetCore XYZ önseli, 55 sınıflı Point-MAE, ham ve hizalı kaynak, tek oy CF9, CF30 ve ortak Sıfır XYZ yolu. CUDA uzantıları korunarak CPU'da FPS, kNN ve Chamfer desteği eklendi. Üç yöntem dosyası, iki ortak model/yardımcı değişikliği, kılavuz ve küçük denetim kayıtları seçildi. Özel veriler, ağırlıklar, yazar kaynak kopyaları, ham sonuçlar ve yerel ortam Git dışında.

[Run] Level 0 CPU, Gaussian 5, satır 0, B1, tohum 0. `result/shapenet_c/pointmae_xyz_cf/` altında ilk `20261226-091222_gaussian_0_1` geliştirme kaydında anahtar 10261. Önceki iki veri kümesinin sırasına dönüldükten sonra anahtar 20522 ile `20261226-092019_gaussian_0_1` doğrudan, `20261226-092116_gaussian_0_1` doğrulanmış ZIP'ten. 385 skor birebir aynı, altı karar ve etiket 14. Dönüş önerisi reddedildi. İki ağın durumları korundu. `result/preparation/shapenet_flow_20261226/shapenet_c_10261_s5.zip` 26 dosya. 105 test ve 43 alt test geçti. LiDAR 5163'te yeni tekrar filtresi ile dört geçerli nokta ve sonlu kNN değerleri elde edildi.

[Inference/Open] Bu bulgu tek girdide CPU'da paket ve uygulama eşliğiyle sınırlı. Aynı koşullarda skor veya durum farkı çıkarsa eşlik kabul edilmez. Uç satırda sınıflandırma, CUDA ve tam kıyas açık. Drive aktarımı kullanıcıda. Eğitim, GPU çalışması ve uzaktan bağlantı yapılmadı. Sıfır XYZ PM referansı değişmedi.

## 26 Aralık 2026 · LION makalesi, GSD ve bağımsız kontroller

[Paper/Code] [Sonuçlar ve kaynaklar](lion_paper_20261226.md) · [Tablolar, arşiv yolları ve komutlar](evidence/lion_paper_20261226/README.md) · [Protokol](lion_paper_protocol_20261226.md). Dal `research/lion-paper-20261226`, ilk taban `295daf3`, son taban `4994b63`, bütünleştirilen bilimsel kayıt `1193fd02dfbbf7421fc03ec56108c8dfef537efe`. Yeniden sayım araçları, kontrol amaçlı isteğe bağlı sabit N8, CPU denetimi, geliştirme girdisi üreticisi, GPU protokolünün çalıştırıcısı, testleri ve küçük kanıtları seçildi. Özel bulutlar, ham ZIP, ağırlıklar, ortamlar ve geçici Colab araçları yerelde. XYZ araştırma dosyaları ve varsayılanları korunuyor.

[Run] Level 3 kapsamındaki 14 Kasım 240 ZIP, iki küme × dört model, 15 tür, şiddet 5, tohum 0, B32. Proksimal N8 PM − kendi sonu +0,448 ile +1,586 puan, %95 nesne bootstrap aralığı 7/8 satırda sıfırın üstünde. 2 Aralık eski Point-MAE kollarında +1,397 ve +1,262 puan. Ekimde aynı PM altında GSD esinli spektral ek iki panelde −0,171 ve −0,052 puan. Yerel 5/35’e göre proksimal PM tam B32 eşleştirmelerinde 4/6 artıyor. ModelNet40-C’de DGCNN ve CurveNet Background’da kaybediyor. 8 Kasım B128 Point-MAE’de gradyanlı N8 PM’ye karşı 148,297 → 107,259 ms/girdi, 59.351 → 44.761 MiB, −0,014 [−0,181, +0,154] puan. 5/35’e göre −0,132 puan ve %2,69 daha uzun süre. Aynı gürültü, farklı başlangıç latentleri. Kasım terminal pilotunda yerel tekrar eşiğini 55/80 geçemedi. Önceki beklentiler bu makbuzlarla güncellendi.

[Run] Level 1 CPU, `result/preparation/lion_paper_20261226/probe2/`. Arşivdeki 16 ilk durumda aynı maskelerle amaç özdeşliği doğrulandı. ModelNet40-C A pilotu, 16 nesne × Density ve Occlusion, tohum 0. Proksimal PM − son buluttan dört FPS oyu Point-MAE’de 22−21, DGCNN’de 19−20 doğru. Dört kararın başlık bütçesi aynı. İki CPU geçişi aynı kararları verdi. Yeniden sayılan CSV ve denetim çıktıları `result/preparation/lion_paper_20261226/replay.KSpxB6/` altında birebir doğrulandı. 109 test, 2 alt test geçti. Git dışı yeniden kodlama önbelleğine bağlı 1 eski test atlandı.

[Run/Open] 09.10–09.21 UTC, kullanıcının yetkilendirdiği eşli geliştirme fazı. `tta-lion-paper-{a100,l4,t4}-20261226-r1` için sırasıyla 6/3/2 istek, [tümü reddedildi](evidence/lion_paper_20261226/allocation.json). Süre üst sınırları 6/9,5/10,5 saat ve 60/30/20 CU, tahminler ve durdurma koşulları protokolde. `result/preparation/lion_paper_20261226/` altında [SHA-kilitli kaynak ve girdiler](evidence/lion_paper_20261226/snapshot.json). Eğitimden 80+80 nesne, temiz ve 15 tür, 0/1/2 tohum, LION all55 raw, Point-MAE ve DGCNN. 0/7.680 yeni GPU gözlemi. Atanmış LION VM’si, bu işe ait ücret, Drive aktarımı veya GPU sonuç arşivi yok. Başka oturuma dokunulmadı.

[Inference/Open] SCD ve genel ortalama için ilk buluş savı yok. Sonraki adım, tahsis sağlandığında aynı latent ve gürültüyle süren altı kolun çalıştırılması. Sabit adım proksimalle aynı faydayı verirse ya da PM dört son oya karşı iki kümeye taşınmazsa bu bileşenlerin bağımsız üstünlüğü savunulmayacak. Yayımlanmış 3DD-TTA’yı iki veri kümesinde doğruluk veya sürede geçme hedefi açık.

## 26 Aralık 2026 · ShapeNet-C paketini bağlı Drive'dan okuma

[User report/Code] Kullanıcı `thesis/dataset/shapenet_c_10261_s5.zip` yüklemesini bildirdi ve bu çalışmanın kod ve bilgi kayıtlarının ortak dala alınmasını istedi. Temel `c11581d`, dal `feature/shapenet-flow-20261226`, kod `9acf693`. [Kullanım](shapenet_flow_20261226.md) ve [doğrulama](evidence/shapenet_flow_20261226/verify.py). `--drive-zip` bağlanmış Drive'dan dosyayı okur, ZIP'i ve 26 dosyayı doğrular. İlk varsayılan hedef `/content/shapenet_c`. Standart on hücre ve yerel `--assets` akışı korundu. ZIP, model ağırlıkları, çalıştırma günlükleri ve önbellek Git dışında.

[Run] 09.42 UTC, Level 0, CPU, B1, Gaussian şiddet 5, satır 0, tohum 0. `result/shapenet_c/pointmae_xyz_cf/20261226-094237_gaussian_0_1/` yerel ZIP ile çalıştırıldı. `result/preparation/shapenet_drive_20261226/` altında ek kontroller. ZIP SHA-256 `6b7dbd83f57ec1b170df8542e054b1bde213c4a490256c66446e6c56b795a933`. Temiz [10261,2048,3] ve etiket [10261,1] dosyaları ZIP içinden okunup denetlendi. 55 etiketin hepsi var. Önceki iki koşuyla 385 skor birebir eşleşti, ağlar değişmedi. Tekrar kullanım ve hatalı dosyaların reddi geçti. 105 test ve 43 alt test başarılı.

[Open] Kullanıcı bu aşamada kod ve kayıt güncellemesi istedi. Colab oturumu, GPU maliyeti veya uzak dosya okumaları yok. İlk GPU denemesinde uzak dosyanın boyutu veya özeti uyuşmazsa model çalıştırılmadan durulmalı. Temiz test verisi pakette mevcut. Temiz doğruluk ölçülmedi.

## 26 Aralık 2026 · Akış hızının seçili adımlarda proksimal SCD ile yönlendirilmesi

[User report/Inference] Kullanıcı [yöntem önerisinin](flow_matching_guidance_20261226.md) ve [önceki taramanın](flow_matching_20261226.md) ortak dala alınmasını istedi. Temel `origin/thesis-integration@4ef94e6`, kaynak `research/flow-guidance-20261226@87ec1ac`. İlk taramanın `178ad99` ve dizininin `8d7d5ab` ortak dalda olduğu doğrulandı. Kapsam yeni not, [ek BibTeX](evidence/flow_matching_20261226/guidance.bib) ve ilgili bilgi kayıtları. Deney yapılmadığından çalıştırma kodu, ham veri, makale kopyaları ve ağırlıklar kapsam dışında.

[Paper/Code] WFM tüm ModelNet40 sınıflarında etiket koşullu üretim öğrenmiş. ScanObjectNN değerlendirmesi tek başına üretim eğitimi kanıtı vermiyor. CloudFixer `f043e24` temiz eğitim H5'lerini ve doğrulama için temiz testi açıyor. Kendi doğrulamamızı yalnız eğitimden ayır. Bozuk-temiz çiftler kullanılırsa aynı çiftlerle regresyon ve koşullu difüzyon kıyasları gerekli.

[Run] Yerel belge, veri ve cebir denetimi. `result/preparation/dgcnn_gate_20261220/modelnet40_ply_hdf5_2048.zip` içindeki yedi H5 ve kimlik listesi geçti. 9.840 ve 2.468 tekil ad arasında kesişim sıfır. Zaman ve maske denetimi 816 tam kesirli durumda geçti. Rastgele çekim, yeni model, GPU veya yeni `result/` çıktısı yok. Önceki DGCNN ölçümü `result/scanobjectnn_c/cf9_components_20261223/20261223T095700Z_cf9_components_scan_*.zip`, şiddet 5, tohum 0, yerel çözümleme `b65116b`. Önceki üç kanıt dosyası bayt düzeyinde korundu. 28 sorgu, 227 eşleşme, 160 tekil kayıt, 60 + 4 ayrı BibTeX girdisi ve yerel bağlantılar denetlendi.

[Open] Sıfır XYZ PM korunuyor. Dondurulmuş ağla seçili adımları ve eşit katsayı kontrolünü sına. Yeni eğitim için önerilen tohumlar 0, 1, 2. Eşit maliyette kısa difüzyon aynı sonucu verirse FM'ye özgü üstünlük iddiasını bırak. Önceden görülmüş testleri bağımsız teyit sayma.

## 26 Aralık 2026 · LION’da geçmiş yöntemler ve yeni testlerin sırası

[Code/Run] [İnceleme ve plan](lion_next_tests_20261226.md) · [Eşli sayım ve komut](evidence/lion_paper_20261226/README.md). `research/lion-paper-20261226`, temel `ac36a8d`, araştırma kaydı `824c7f2c926d8ff8c237c5f38fcdaa27019aac29`. Önceki Level 3 kapsamlı tam tek tohum ve 140’ar nesnelik keşif panelleri, şiddet 5, tohum 0, 15 tür. 240 Kasım ZIP’i, tarihsel 5/35, GSD ve ek altı kaynak ZIP’i, 28 Ekim C/CS ve 31 Ekim gradyanlı sonuçları. Girdiler ve kaynak doğrulaması bağlantıda. `result/preparation/lion_paper_20261226/coverage.s9dHaq/coverage.csv` ile yayımlanan 72 satır aynı. 31 Ekim’in 24 kesiti ayrıca kontrol edildi. İlgili 36 test geçti. Yalnız betik, küçük tablo, yorum ve deney planı seçildi. Ham dosyalar, yerel tekrarlar ve özel veriler Git dışında.

[Run/Inference] ModelNet40-C Background’da 5/35 doğru, proksimal PM yanlış ve dört tekil okumada da doğru olmayan sayı DGCNN’de 971/1.058, CurveNet’te 987/1.058. Eski 10/30 GSD + PM bu olayların 712 ve 718’inde doğru. Seçilmiş kayıplar yöntem kazanımı olarak toplanamaz. Eşli 28 Ekim alt panelinde aynı tanı için sade C 38/53 ve 40/56, C+S 41/53 ve 42/56. 31 Ekimde gradyanlı 8/35 PM’nin 5/35 karşısında her iki kümedeki +2,00 ile +2,81 puanlık farkı iki mimari ve ayrıcalıklı çizelgeye ait. Tarihsel tek tohum aralıkları yeni koşu belirsizliğini içermez.

[Open] Önce PM ve proksimali aynı N5 içinde ayır. Sonra bütün girdilerde sekiz çağrıda başlama düzeyi ve zaman aralıklarını birlikte değiştir. Sabit geniş zaman aralığında 35 adım karşılaştırması ekle. Geniş N8’in diğer 14 türü ya da temizi bozması ortak fayda iddiasını zayıflatır. η=0 tek başına stil gradyan maliyetini ayırmıyor. Ek adımlar yalnız öneri, mevcut ön kayıt ve GPU paketi değiştirilmedi. Yeni çıkarım veya Colab işlemi yok.

## 26 Aralık 2026 · Anlık hız ve geçici son şekil ile iki SCD önerisi

[User report/Paper/Code] Kullanıcı kalan adımları tamamlayarak bulunan şekille hız düzeltmesini, Hui ve WFM ağırlıklarının eğitim maliyetini azaltıp azaltmayacağını sordu. [Yöntem ve erişim denetimi](flow_matching_guidance_20261226.md). Yazar kaynaklarında bu iki modelin uygun ağırlığı doğrulanmadı. WFM'nin güncel kodunda sınıf gizleme olanağı var. Makale modelinin böyle eğitildiği doğrulanmadı.

[Run] Temel `origin/thesis-integration@c287efc`. Kaynak `research/flow-guidance-20261226@c904926`. [CPU kontrolü](evidence/flow_matching_20261226/endpoint_check.py) ve [çıktı](evidence/flow_matching_20261226/endpoint_check.json). Level 0, tohum 0, B1, ShapeNet-C Gaussian şiddet 5 satır 0, t80 ve dört ters güncelleme, t0 dahil beş ε çağrısı. Yerel `result/preparation/flow_endpoint_20261226/` içinde `trace.log`, `cpu.log`, `cpu_verify.log` ve `endpoint_check.json`. İlk ve tekrarlanan JSON eşit. Düzeltme yönlerinin kosinüsü 0,723 ile 0,981 arasında. Sınıflandırıcı kararı ölçülmedi. ModelNet ve Scan için `result/preparation/paired_final_20261220/{modelnet,scan}_labels.npy` özgün test etiket dizileriyle eşleşti. Ham veri, paket ağırlıkları ve yinelenen günlükler dışarıda.

[Open] Yeni FM eğitimi veya GPU deneyi yapılmadı. Eşit çağrı ve süre altında ek kazanç yoksa geçici yürütmeyi bırak. Sıfır XYZ PM ve önceki doğrulama kuralları korunuyor.

## 26 Aralık 2026 · WFM klonunda checkpoint denetimi

[User report/Code/Run] Kullanıcı tam klon üzerinden ağırlıkları denetlemeyi ve ince ayar kararını açıklamayı istedi. [Kapsam ve koşullu eğitim yolu](flow_matching_guidance_20261226.md#8--wfm-deposu-ve-ince-ayar-kararı). WFM `9a90030`, sekiz dal, 107 commit, 364 ayrı dosya içeriği. Git bütünlüğü geçti. Model yükleme işlevi var. ShapeNet ve ModelNet40 için WFM ağırlığı veya indirme bağlantısı doğrulanmadı. Defter ve eğitim imzası statik olarak karşılaştırıldı.

[Code/Open] Tez tabanı `7c67316`, `research/flow-guidance-20261226@2e44a82`. Yalnız yöntem, soru ve denetim notları. Bağımsız klon tez ağacının dışında kaldı. Model koşusu, tohum veya yeni `result/` dizini yok. Ağırlık edinilirse önce sınıfsız donmuş önseli ölç. İnce ayarı ancak doğrulamada ek yarar gösterirse koru.

## 26 Aralık 2026 · FM kullanan 3B test zamanı uyarlaması için ölçüt denetimi

[Paper/Code/Open] [Üç kıyasa odaklı tarama](flow_matching_20261226.md#üç-bozulma-kıyasına-odaklı-ek-tarama). Taban `7407fd8`, `research/flow-guidance-20261226@c0520b3`. [Ek sorgular](evidence/flow_matching_20261226/benchmark_queries.csv) ve [kayıtlar](evidence/flow_matching_20261226/benchmark_records.csv) sayım ve bağlantı denetiminden geçti. 12 sorguda 83 eşleşme, 45 tekil OpenAlex kimliği. İlk taramayla üç ortak kimlik var. Tam makale kopyaları ve geçici arama çıktıları kapsam dışında. Deney, tohum veya yeni `result/` dizini yok.

[Inference] Üç veri kümesinden birinde bile FM'nin testte nesne sınıflandırmasını uyarladığı bir deney tablosu bulunursa değerlendirme değişir. Nokta yoğunlaştırma veya başka bir çalışmaya atıf bu koşulu sağlamıyor.

## 26 Aralık 2026 · 11.18 UTC · LION’da bütün bozulmalar için aynı işlem

[User report/Code] Kullanıcı Background dahil bütün girdilerde aynı adımlarla ilerlenmesini istedi. [Sabit N5 ve N8](lion_uniform_20261226.md). `research/lion-paper-20261226` dalı, başlangıç `7407fd8`, deney kodu `a1ef9e6`, ek sayım ve tahsis kaydı `a271724`. Ortak `6066476` ile birleştirilen rapor `01f0d5f`. Yöntem, kontrol kodu, testler, [küçük tablolar ve komutlar](evidence/lion_paper_20261226/README.md) entegrasyon kapsamında. Önceki arşivler, ağırlıklar ve yerel Colab araçları büyük veya ortama özel olduğu için Git dışında kaldı. Ana çalışma ağacında, XYZ’de ve üretim 3DD-TTA varsayılanlarında değişiklik yok.

[Run/Inference] Level 3 kapsamalı arşiv, keşif, şiddet 5 ve çıkarım tohumu 0. 240 ZIP, 15 tür, B32. Dört başlığın ortak kimliklerle ortalama proksimal N8 PM eksi sabit N5 son farkı ModelNet40-C +1,546 [1,339, 1,747], ScanObjectNN-C +2,014 [1,598, 2,444] puan. Aynı nesnelerin bütün tür ve başlıkları birlikte 10.000 kez örneklendi. Bootstrap tohumu 20261226. ModelNet40-C Point-MAE B128’de diğer 14 tür aynı. Yalnız kontrolden N35’i çıkarınca fark +2,410 puan değişirken ikisinden de çıkarınca +0,402 [0,270, 0,530] değişti. Eşit N8’de proksimal PM eksi gradyanlı son +1,151 puan, iki tarafta PM varken −0,014 puan. Daha kısa süre yalnız aynı ayarlı N8 PM’ye göre, N5’e göre %33,44 daha uzun. Tek bileşene hız atfetme. Son iki CPU sayımı `result/preparation/lion_paper_20261226/recount_uniform{3,4}/` altındaki altı dosyada birebir eşleşti. 134 test ve 59 alt test geçti. Bir eski yeniden kodlama testi Git dışı önbelleği bulamadığı için atlandı.

[Run/Open] [r2 geliştirme ön kaydı](lion_paper_protocol_20261226.md). Kapsam içindeki yetkiyle 11.13 UTC’de `tta-lion-paper-a100-20261226-r2` talebi. Tahmin 4–7,5 saat, 36–75 CU, etkin sınır 8,5 saat ve 85 CU. [Ret](evidence/lion_paper_20261226/uniform_allocation.json) yaklaşık iki saniye. LION’a ait açık VM, hesaplama, Drive çıktısı, maliyet ve kapatma işlemi yok. Yerel günlük `result/preparation/lion_paper_20261226/r2/setup/new.log`. Kapasite sağlandığında önce beşer sonra sekizer adımda iki eğitim paneli, 0/1/2 ve ayrı B1/B16 ölçümü. Eşit N ve PM ile fark kalmıyorsa doğruluk iddiasını okuma katkısıyla sınırla. Stil türevi kapalı kontrol tüm hız değişimini açıklıyorsa proksimal işleme özgü süre savı kurma.

## 26 Aralık 2026 · Veri kümesinden bağımsız 3B TTA ve Flow Matching

[Paper/Inference/Open] [Kapsam ve ölçütler](flow_matching_20261226.md#veri-kümesi-kısıtı-olmadan-3b-tta). [UBone3D](flow_matching_20261226.md#5-ubone3d-ile-son-şekilden-hız-düzeltmesi) mevcut hızla son şekli kestirip geç adımlarda ölçüm gradyanıyla hızı yönlendiriyor. MRFM yerel çözüm bütçesini optimize ediyor. Önceki genel test zamanı uyarlaması ifadesi bu ayrımla daraltıldı. FM'yi dağılım kaymasına uyarlama yöntemi olarak değerlendiren bir nokta bulutu deneyi bulunursa bu sonuç değişir. Sınıflandırmada proksimal SCD'nin ek yararı henüz ölçülmedi.

[Code/Open] Ortak taban `a544d12`, `research/flow-guidance-20261226@b6a75ae`. Yalnız araştırma notları ve [üç ek başlık ve özet sorgusunun](evidence/flow_matching_20261226/field_queries.csv) [26 tekil kaydı](evidence/flow_matching_20261226/field_records.csv) eklendi. 28 eşleşmenin başlık, kimlik, tarih ve DOI alanları yanıtlarla eşleşti. Yerel bağlantılar ve başlık hedefleri denetlendi. Geçici aramalar ve yayın kopyaları Git dışında. Literatür incelemesi kapsamında deney, tohum, protokol değişikliği veya yeni `result/` dizini yok.

## 26 Aralık 2026 · Etiketsiz LION panelleri Kaggle'da doğrulandı

[User report/Code/Run/Open] [İşletim ve tekrar](lion_kaggle_20261226.md), [teslim kimlikleri](evidence/lion_paper_20261226/kaggle_submission.json). `research/lion-paper-20261226`, `afb7bda` üzerine `6a07f72` ve `fb9baf3`. İki kümede 80'er eğitim nesnesi, 15 türün tamamında aynı N5 veya N8, temiz ayrı, tohumlar 0/1/2. Point-MAE ve DGCNN ayrı. Kaggle'da özel girdi üzerinden altı dosya, DDIM100 ve sekiz model durum özeti doğrulandı. Drive bağlanmadı. İlk üç donanım isteği CPU ortamı verdi. Erişim değişimi sonrasında gönderilen kısa kontrolün ikinci sürümü ve bilimsel işin ilk sürümü 12.32 UTC'de kuyrukta. Yerel `result/preparation/lion_paper_20261226/kaggle/`. Derlenmiş CUDA ve gerçek örneklerle her iki işçinin ilerleyişi, 672 kabul edilmiş blok ve [eşli r2 ölçütleri](lion_paper_protocol_20261226.md) yokken doğruluk, hız veya GPU verimliliği sonucu çıkarılmayacak. Önce mevcut sürümleri ve `collect.log` dosyasını kontrol et.

## 26 Aralık 2026 · CloudFixer XYZ özelliklerini Flow Matching için koruma

[User report/Paper/Code] Kullanıcı doğrudan katman uyumuna bakarak ince ayar ile sıfırdan eğitim arasında seçim yapmak istedi. [Katmanlar ve yayınlar](flow_matching_guidance_20261226.md#9--cloudfixer-ağırlıklarını-hız-ağına-aktarma). WFM'nin 6 × 512 × 4 düzeni ve Point-MF'nin 12 × 512 × 8 düzeni farklı koşullandırmalar kullanıyor. ModelNet40 ağırlıklarının tamamı CloudFixer'ın kendi gövdesiyle korunabiliyor.

[Run/Inference] Taban `026f386`, `research/flow-guidance-20261226@c39289b`. [CPU denetimi](evidence/flow_matching_20261226/cloudfixer_velocity.py) ve [kayıt](evidence/flow_matching_20261226/cloudfixer_velocity.json). Yazar kodu `f043e24`, WFM kodu `9a90030`. Sentetik B1, tohum 20261226. Üç adım çiftinde yönlendirmesiz hız dönüşümü hatası en çok 5,01 × 10⁻⁶. Gradyan kontrolü geçti. Ayrı dikkat karşılaştırmasında ilk sabit mutlak eşik aşıldı. Özgün ara girdilerde hem mutlak hem göreli farklar raporlandı. Son iki koşu birebir aynı JSON'u verdi. Sayımlar, bağlantılar ve Git farkı denetlendi. Çalışma yöntem notları ve küçük denetim kaydıyla sınırlı. Dış kod ve ağırlıklar yeniden dağıtılmadı. GPU, model güncellemesi, sınıflandırma veya yeni `result/` dizini yok.

[Open] İlk aday, donmuş kontrolün ardından son iki blok ve çıkışın ince ayarı. Temiz performansı koruyan bir geliştirme kazancı yoksa donmuş denetimi koru. Aynı mimaride sıfırdan eğitim verim veya aktarım üstünlüğü gösterirse öneriyi değiştir. Sıfır XYZ PM mevcut tez referansı.

## 26 Aralık 2026 · İnce ayarda eşleme ve açısal hız

[User report/Paper/Code] Kullanıcının eğitim verisi ve ortak açısal hız soruları için [yöntem ve deneyler](flow_matching_training_20261226.md). Taban `7c8701e`, `research/flow-guidance-20261226@3e33d72`. ModelNet40 eğitim arşivi `result/preparation/dgcnn_gate_20261220/modelnet40_ply_hdf5_2048.zip` ve ağırlık `result/preparation/cloudfixer_20261110/diffusion_model_transformer_modelnet40.npy` ilgili eski çalışma ağaçlarından salt okunur kullanıldı. Yöntem notları, iki CPU kontrolü ve [eşleme](evidence/flow_matching_20261226/coupling_probe.csv) ile [dönüş](evidence/flow_matching_20261226/angular_probe.csv) ölçümleri dahil. Ağırlık, ham veri, PDF kopyaları ve üç nesnenin koordinatlarını içeren yerel etkileşimli HTML Git dışında. Yeni `result/` dizini yok.

[Run/Inference/Open] Keşif, B1, 2.048 nokta, 40 eğitim nesnesi, seçim 20261226, gürültü ve Z dönüş tohumu 20261226 + nesne sırası. İki zaman ve üç eşlemede 240, açı için 120 kaydın kimlikleri, dışlamaları, oranları ve tablo ortalamaları denetlendi. k80'de bağımsız, OT, hibrit ortalama göreli hız hatası sırasıyla 0,517, 3,534 ve 1,838. Ek gürültüsüz tek tahmindeki rijit bileşenle X ve Z için 15° başlangıçta ortalama kalan hata 13,883° ve 15,015°. Temiz sürüklenme 0,173°. İlk tercih bağımsız Gauss ve ayrı eğim deneyi. Doğru karar kaybı veya tek açı regresyonuna karşı yarar bulunmaması ek açısal akış önerisini zayıflatır. Ön eğitim etkisi, tek çekim ve sınıf başına tek nesne genellemeyi kısıtlıyor. Ağırlık güncellemesi, GPU ve test verisinde sınıflandırma yok.

## 26 Aralık 2026 · Kaynakta bozulma kullanımı ve Uni-Adapter

[User report/Paper/Code] [Yedi difüzyonsuz yaklaşımın eğitim verisi](tta_training_20261226.md). Taban `10407d9`, `research/flow-guidance-20261226@f038c64`. Uni3D `64e03c3`, Uni-Adapter `cf0d8b1`, MATE `6741944` ve ModelNet40-C `fad786c` kaynaklarını makalelerle karşılaştırdık. MATE'in makalesindeki ölçekleme ve öteleme çağrısı yayımlanan ortak eğitim döngüsünde kapalı. Uni-Adapter'ın B1, şiddet 5, Uni3D-Large tablolarındaki 90 hücreden altı ortalama ve üç kazanç doğrulandı. Sırasıyla ModelNet40-C, ShapeNet-C ve ScanObjectNN-C için +10,55, +4,49, +8,26 puan. Yazarların ölçümü. Bu incelemede çalıştırma protokolü ve tohum uygulanmıyor. Yeni `result/` dizini, eğitim, GPU veya ağırlık güncellemesi yok. Kapsam yalnız bilgi notları. Başkalarının çalışma ağaçları, makale kopyaları, dış kod ve ağırlıklar dahil edilmedi. Yerel bağlantılar ve Git farkı denetlendi.

[Inference/Open] Temiz kaynak kontrolünü koru. Eğitim kimliklerinden farklı şiddetlerde eşli onarımı aynı başlangıçla ayrıca dene. Hazır test şiddetleri arasında eğitim ve test ayırma. Görülmeyen bozulma ailesine taşınmayan kazanç genelleme iddiasını, doğrudan regresyonu geçememek akışın ek yararını, proksimal SCD kapalıyken aynı sonucu almak test düzeltmesinin katkısını zayıflatır. Uni-Adapter'ın geçmişe erişimi ve metin girdisi karşılaştırmada açık kalmalı.

## 26 Aralık 2026 · Tek uzun eğitim, artırma ve SCD çerçevesi

[User report/Paper/Code] Kullanıcı bir uzun ince ayar fırsatı olabileceğini belirtti. ModelNet40-C'nin hazır örnekleri, özgün bozulma üreticisi ve reçeteleri eğitim ve seçim dışında. [21 kaynaklı ayrı tarama](tta_augmentation_20261226.md), [güncel öneri ve sınama planı](flow_matching_pilot_20261226.md) ve [geometri kanıtı](evidence/flow_matching_20261226/scd_frame_probe.csv). Taban `c7dc703`, kaynak ve bütünleştirilen içerik `research/flow-guidance-20261226@0602a9f`. 15 türlük ModelNet40-C beyan edilen benzer artırmalara izin veriyor. 7 türlük ModelNet-C benzer eğitim işlemlerini dışlıyor. Önceki ayrı eğitimler bütçeye bağlı kaldı.

[Run] Keşif amaçlı B1 CPU, toplam 40 temiz eğitim nesnesi, dört giriş durumu, iki uç ve üç SCD seçeneği. Nesne seçimi 20261226, üretim 20261227 + eğitim satırı. Önceki ağaçlarda `result/preparation/dgcnn_gate_20261220/modelnet40_ply_hdf5_2048.zip` ve `result/preparation/cloudfixer_20261110/diffusion_model_transformer_modelnet40.npy` salt okunur. `f043e24` yazar kodu. İlk eksen işareti hatalı taslak dışlandı. Yazarın eksen dönüşüyle ve bilinen ters eğimle iki koşu aynı 320 satırı verdi. Donmuş k80 tahmininde hizalı SCD, ham SCD'ye göre eğimde 39/40, eğim ve gürültüde 38/40 koordinat hatasını düşürdü. Gürültülü sentetik yarı yolda SCD kapalı daha iyi. 120 açısal ölçüm ve `b65116b` arşivinin Scan Rotation satırları tekrar hesaplandı. Önceki Scan arşivi `result/scanobjectnn_c/cf9_components_20261223/20261223T095700Z_cf9_components_scan_*.zip`. Bu incelemede yeni test verisi okunmadı. Sekiz özet satırı, nesne eşleşmeleri, bağlantılar ve Git farkı doğrulandı. Yeni `result/` dizini yok. PDF kopyaları, ağırlıklar, ham veri, geçersiz taslak ve diğer dalların çalışmaları kapsam dışında.

[Inference/Open] İlk aday bağımsız gürültü ve eğimle, temiz ve birleşik örnekler dahil tek bir sınıfsız eşli onarım modeli. Büyük açıda SCD kapatma, küçük açıda açısal hareketi bastırma ve gözlemi taşıma seçenekleri ayrıca ölçülecek. Başarı yalnız aynı üreticide kalırsa genelleme iddiasını, hizalama öğrenilen açıyla temiz kaybı artırırsa otomatik dönüş tercihini geri çek. Sıfır XYZ PM değişmedi. GPU, ince ayar, sınıflandırma ya da eşik seçimi yapılmadı.

## 26 Aralık 2026 · Flow Matching kararlarının kaydı

[User report/Decision/Open] `858e58a` üzerine `research/flow-guidance-20261226@c7cd562` ile [tez kapsamına](thesis_scope.md#26-aralık-2026--flow-matching-araştırmasının-kapsamı) ve [deney protokolüne](experiment_protocol.md#26-aralık-2026--flow-matching-kararları) karar özeti eklendi. ModelNet40-C dosyaları ve üreticisi eğitim ile seçim dışında. Kaynakta ince ayar, testte sabit ağırlıklar planlanıyor. Eşit karışım, bölüm oranları ve açısal eşikler açık. Yerel bağlantılar ve Git farkı denetlendi. Yalnız bilgi notları değişti. Yeni deney, tohum, ağırlık veya `result/` çıktısı yok.

## 26 Aralık 2026 · LION iki T4 üzerinde çalışıyor

[Run/Open] [Ara durum ve kanıt](lion_kaggle_20261226.md). `research/lion-paper-20261226`, çalıştırıcı `6a07f72`, kabul denetimi `fb9baf3`, `result/preparation/lion_paper_20261226/kaggle/progress-163055Z.log`. 16.30.55 UTC'ye kadar her kümede B16 ile 44 eşli geliştirme bloğu, tohum 0. İlk ortak bitişten sonraki 79 telemetri örneğinde iki kart da etkin. N5/N8 karşılaştırması için 0/1/2 tohumları, 672 blok, günlükler, model ve makbuz denetimi tamamlanmadan doğruluk veya hız sonucu çıkarma.

## 26 Aralık 2026 · LION eşli puanlama ve süre ayrımı

[Code/Run/Open] `research/lion-paper-20261226@bf69d7f`. [Kabul sonrası komut ve tablo tanımları](lion_kaggle_20261226.md). Çalışan iki T4'ün uygulaması değişmedi. Yerel `result/preparation/lion_paper_20261226/kaggle/` içinde yapay teslim, bozuk blok, etiket sırası, etkileşim, temiz ve B1/B16 ayrımı kontrol edildi. 138 test, 59 alt test geçti. Önceden eksik tarihsel arşiv nedeniyle bir test atlandı. Tohumlar 0/1/2, 80 nesne/küme, şiddet 5'te all15 ve ayrı temiz. Güçlü kazanım iddiasını engelleyen ortak r2 eşikleri geçerli. Puanlayıcı hazırlığı yeni GPU sonucu sağlamaz.

## 27 Aralık 2026 · LION sabit N5 ve N8, iki T4 tamamlandı

[User report/Run] Kullanıcı son ölçümde oturumun kapatılmasını istedi. [Kaggle v1](lion_kaggle_20261226.md) işi kapandı. `research/lion-paper-20261226`, çalıştırıcı `6a07f72`, kabul `fb9baf3`, puanlama `bf69d7f`. `result/preparation/lion_paper_20261226/kaggle/delivery-submission/{raw,analysis,recount}/` ve `result/{modelnet40_c,scanobjectnn_c}/lion_paper_20261226/lion-dev-20261226-t4/`. 672 blok, 10 CSV ve rapor iki analizde eşleşti. 138 test, 59 alt test geçti, önceki Git dışı yeniden kodlama testi atlandı. Eğitimden 80+80 nesne, tohumlar 0/1/2, 15 tür şiddet 5, Background aynı adım, temiz ayrı. [Sonuçlar ve %95 eşli aralıklar](lion_kaggle_results_20261227.md).

[Run/Inference/Open] Yerel N5 son karara karşı N5 proksimal PM, ModelNet Point-MAE'de +0,14 [−0,50 … 0,75] puan. Ortak ölçüt geçilmedi. N8 proksimal PM aynı yerel N5'e karşı dört hücrede +1,39 ile +3,08 puan kazandı. Bütçe değişti. İki tarafta da N8 PM ile Point-MAE B1 süresi %49,32 ve %49,11 azaldı, doğruluk alt uçları −0,25 ve −0,11 puan. Stil adımı tek başına kazanç sağlamadı. Sabit adım benzer hızda ve tüm PM doğruluk farkları sıfırı kapsıyor. Dört son FPS'ye karşı PM yararı Point-MAE'de var, DGCNN'de belirsiz. Bağımsız nesnelerde eşit N8 için iki kümenin herhangi birinde B1 azalışı %15 altı veya doğruluk alt sınırı ≤−0,30 puan olursa hız iddiasını bırak. Yeni GPU işi yok.

## 27 Aralık 2026 · LION arşivi, önceki yöntemler ve ICHORA

[User report/Code/Run] Kullanıcı yayın olasılığının açık değerlendirilmesini ve CloudFixer öncesi yöntemlerin taranmasını istedi. [Rapor, önceki çalışmalar, kaynaklar, komut ve kanıt sınırları](lion_legacy_20261227.md). `research/lion-paper-20261226@fc76dd0` üzerine yerel CPU sayımı. `result/preparation/lion_paper_20261226/ichora_20261227/{knowledge_index.tsv,replay4.csv,replay5.csv}`. Girdiler `result/preparation/lion_paper_20261226/kaggle/delivery-submission/raw/` ve [Kasım–Aralık makbuzları](evidence/lion_paper_20261226/README.md). 379 Markdown dosyası dizinlendi. 16 panelde 96 eşli karşılaştırma ve her birinin 15 türde net doğru sayıları iki çalıştırmada aynı. T4 80+80 geliştirme nesnesi, 17 Aralık 64 Scan nesnesi, tohumlar 0/1/2. Kasım ve 2 Aralık tam testleri tohum 0. Şiddet 5, Background dahil tek işlem, temiz ayrı. Yeni GPU süresi yok.

[Run/Inference/Open] 14 Kasım proksimal N8'de son oyu çıkarmak Point-MAE için ModelNet +0,146 [0,024, 0,270], Scan +0,356 [0,138, 0,574] puan. Diğer üç mimaride ortak artış yok. Geriye dönük seçim ve aynı nesnelerin tekrarları. T4'te yerel N5'e karşı sabit katsayılı N8 PM Point-MAE +3,08 ve +2,47 puan. Proksimal N8 PM +3,08 ve +2,64. Genel özgünlük iddiasını sınırlı tut. Birincil değerlendirme değişmedi. Yeni nesnelerde altıncı tahminde kesme karar eşliğini veya ölçülmüş hız kazancını vermezse erken durma adayını bırak. Sabit katsayıya göre ayrışma çıkmadan proksimal paydaya özel performans iddiası kurma.

## 26 Aralık 2026 · Sıfır XYZ PM bileşenlerinin eşli denetimi

[Code/Run/Inference] [26 Aralık XYZ denetimi](xyz_contributions_20261226.md). Taban 8261054, kaynak research/paired-final-20261220@46b3eb6, `result/scanobjectnn_c/cf9_components_20261223/20261223T095700Z_cf9_components_scan_*.zip`. Scan DGCNN, tohum 0, 15 tür şiddet 5, temiz ayrı, B1 L4. Sabit gradyan yerine proksimal adım −0,06 puan ve +2,09 [+1,56, +2,60] ms. Tam yöntem eksi PCA ve PM kapalı +0,41 [−0,05, +0,88] puan. Önceden değerlendirilmiş veride XYZ t0 eksi CF9 +5,05 puan ve −9,97 ms. 16 arşiv doğrulandı. Bağımsız veride tekrarlanmayan hız veya doğruluk farkı genellenmeyecek. Yöntem değişmedi.

## 26 Aralık 2026 · XYZ başlangıç ve yüzey denetimi

[User report/Code/Run/Inference] [İki alanlı pilot](xyz_joint_20261226.md) ve [Ayrı LION çalışma kaydı](lion_paper_20261226.md). Kaynak research/xyz-contribution-audit-20261226@b65116b. `result/preparation/xyz_joint_20261226/{modelnet_dev.zip,scan_dev.zip,pilot.csv,wide.csv}`. Eğitimden 240 geliştirme nesnesi × 16 koşul. Ayrılmış 240 doğrulama kimliği kullanılmadı. İlk tanıda 40 ModelNet ve 45 Scan nesnesi, temiz, Gaussian, Rotation, şiddet 5, tek çekim / sıfır, t50, sabit gradyan. 255 eşli sıfır kaydı tekrarlandı. Scan'de geniş öneri + yeniden yüzey onayı dar kurala göre Rotation hata farkı −2,39° [−4,53, −0,42], ama üç ek temiz dönüş var. Sonradan incelenen ayar varsayılan yapılmadı. Top-1 ve farklı tohumlarda tekrarlanmazsa geometri bulgusu sınıflandırma iddiasına dönüşmeyecek. Colab ve resmî test kullanılmadı.

## 26 Aralık 2026 08.57 UTC · XYZ eğitim bölümü

[User report/Plan] [DGCNN altı koşul, süre ve geri dönüş](xyz_joint_classify_20261226.md). Ortak eğitim örnekleminde iki başlangıç ve üç PCA koşulu. L4 envanteri boş, çalışma henüz başlamadı.

[User report/Run/Open, 09.10 UTC] L4 CLI HTTP 503 sonrası kullanıcı boş L4'ü XYZ'ye atadı. tta-xyz-joint-l4-20261226-r1, gpu-l4-s-ase1b1-2rlv6hym5led5, 2,73 CU/saat. Tek boş çekirdek, GPU 23.034 MiB, işlem veya eski depo yok. İlk hücre ayrı başladı. Yerel 85 nesne pilotu devam ediyor. [Kayıt](xyz_joint_classify_20261226.md).

[Run/Inference, 09.19 UTC] [Yerel sınıf pilotu](xyz_joint_classify_20261226.md). 85 nesne × 3 koşul × 9 karar ve önceki geometriyle tüm hareketler eşlendi. Rotation sıfır başlangıçta F−D, ModelNet +5, Scan +2 doğru. Geniş ve yeniden onaylı aday Scan Rotation +2 ve temiz iki alanda −1 doğru. Tüm bozulma ve CUDA sonuçları bekleniyor.

[Run/Open, 09.21 UTC] İlk üç hazırlık hücresi doğrulandı. 18 veri ve 1 kod parçası aktarıldı. Kullanıcı Drive izni ve makbuzu geçti. CUDA hazırlığı başladı. [Kayıt](xyz_joint_classify_20261226.md).

[Run/Plan, 09.55 UTC] Tek L4 10/10 kurulum geçti. 20261226T095535Z_xyz_joint, [sabit kod ve deney](xyz_joint_classify_20261226.md). 2 × 120 × 16, sınıflandırma başlatılıyor.

[Run/Open, 10.18 UTC] [XYZ DGCNN geliştirme](xyz_joint_classify_20261226.md). 16 ModelNet bloğu Drive üzerinde. Scan akışı devam ediyor. İlk blok ayrı indirilerek doğrulandı.

[Run/Inference, 10.41 UTC] [L4, 32/32 blok, 34.560 karar](xyz_joint_classify_20261226.md). F−C ModelNet +0,39, Scan +8,83 puan. F−D +0,78 ve +0,22. F−E +2,56 ve +2,67. Tam gelişim panelinde F−kaynak +9,00 ve −1,17. Geniş onayı varsayılan yapma. Arşiv 1760c3d3 VM/Drive/yerel eşit.

[Plan, 10.45 UTC] [Tek ortak Gauss örneğini 0,5 ile ölçekleme ve müdahale sayısını eşleme](xyz_joint_classify_20261226.md). 20261226T104509Z_xyz_half. Aynı L4, ek 20–30 dk.

[Run/Inference/Open, 11.11 UTC] [XYZ DGCNN geliştirme ve yarım gürültü](xyz_joint_classify_20261226.md) tamamlandı. 20261226T095535Z_xyz_joint (1760c3d3) ve 20261226T104509Z_xyz_half (d428ce46) arşivleri VM, Drive ve yerelde doğrulandı. 64/64 blok, 49.920 karar, aynı 3.840 girdinin kaynak skorlarında azami mutlak fark 0. Onaylı PCA ile tam / yarım / sıfır gürültüde 15 tür ortalaması ModelNet %68,11 / %69,50 / %68,50 ve Scan %62,39 / %69,61 / %71,22. Sıfırda eşit sayıda rastgele müdahale beklentisine göre onay +0,37 ve +0,72 puan. Referans değişmedi. Ayrılmış doğrulama kullanılmadı. 11.11.18 UTC bakiye 631,38 CU, ilk farka göre 5,45 CU azalma. L4 tta-xyz-joint-l4-20261226-r1 korundu, 2,73 CU/saat.

[User report/Plan, 11.32 UTC] [Üç alan ve CloudFixer](xyz_transfer_20261226.md). Eski L4 sunucudan düştü. Aynı donanımı yenileyip önceki arşivlerden ve ShapeNet-C paketinden devam et.

[Run/Plan, 11.59 UTC] [XYZ aktarım protokolü](xyz_transfer_20261226.md). Kullanıcının atadığı T4 Standard ilk üç hücreyi geçti. Geliştirme güven denetiminde F üzerine −0,17 ve +3,17 puan, örtülme ve LiDAR geometrisinde son dönüşün tersi 415/480 nesneyi temiz veriye yaklaştırdı. Bozulma adını kullanan bu tanı ana yönteme katılmıyor. 13 yerel test.

[Run, 12.36 UTC] Kurulum 12.33.05 UTC tamamlandı. [Üç alan](xyz_transfer_20261226.md) ShapeNet-C Drive ZIP 4.005.459.416 bayt, SHA-256 6b7dbd83, 26 üyede eşitlik. T4 üzerinde iki ağırlık yüklendi.

[User report/Plan, 14.39 UTC] [Üç alanda gerilemeler ve SCD müdahaleleri](xyz_repair_20261226.md). Aynı T4 üzerinde küçük eğitim denemeleri. ShapeNet testini ayrı tut. Drive ham v2 klasörü ve SHREC ayrımı bulundu.

### 2026-12-26 · ShapeNet-C ve XYZ

[Run] [Point-MAE, 64 × 15, şiddet 5](xyz_transfer_20261226.md). XYZ − CF30 −1,56 puan [−5,94,+2,19]. Aynı yörünge kuralında onaylı PCA − kapalı +0,52 [−0,21,+1,15]. Toplam 5 ek doğru Rotation'dan. [Eğitim pilotu](xyz_repair_20261226.md) için 32 SHREC nesnesi ayrı doğrulandı.

### 2026-12-26 · Üç veri kümesinde XYZ ve CF30

[Run] [Aynı T4 ve sabit gradyanlı F](xyz_transfer_20261226.md) eksi standart CF30, 15 bozulma, iki geliştirme ve bir test alt kümesinde −1,17 / −0,44 / −1,56 puan. [Üç alandaki kayıplar](evidence/xyz_repair_20261226/losses.csv) içinde Background her üçünde de en az 5 puan. ShapeNet-C'de t50 yüzey onayında PM ile 574, son okuma ile 581 doğru. Önceki proksimal PM ile karıştırma.

## 2026-12-27 · XYZ ön işlem, önsel aktarımı ve özgünlük

[Run/Inference] [Rapor](xyz_karsilastirma_20261227.md) ve [plan, kimlikler, tam arşiv konumları](xyz_repair_20261226.md). research/xyz-contribution-audit-20261226, seçim dcd4825, aktarım 379e476, tek yön ba3a24b, dayanıklılık 6742bcb, DGCNN eşit filtre 21aac81. Aynı T4, şiddet 5, tohum 0, 120 + 120 geliştirme ve 64 test nesnesi × 15. Tek yönlü filtreli PM eksi aynı filtreli CF30 +0,11 / −0,17 / −1,56 puan. ShapeNet-C'de ModelNet40 önseliyle +1,35. Göreli kazanç değişimi +2,92 [−0,10, +6,56]. Eşli nesne bootstrap 10.000, 20261230. Alt küme ve yüksek belirsizlik nedeniyle iddia sınırlandı.

[Run/Inference/Open] 40 + 45 + 32 eğitim nesnesi, şiddet 1–5 ve alternatif üretim. Koşullu ayıklama temiz kontrolü korudu ancak daha basit SOR2'ye her alanda kaybetti. İkinci yön veriye özel dönüşü içeriyor ve bilinmeyen pozda rastgele eşini aşamadı. İlk iki alanda seçim ve geliştirme örnekleri iç içe. 10 başarılı ölçüm arşivi ve 184 blok tekrar doğrulandı. Güncel ana tez referansı korunuyor. Doğrulama paneli açılmadı.

## 2026-12-27 · XYZ ve LION için başlangıç gürültüsü, dönüş ve kaynak kalibrasyonu

[User report/Paper/Code] Ortak başlangıç veya guidance üzerine makale ve CloudFixer tipi dönüş ile yüzey onaylı PCA'nın kıyası incelendi. [Kaynaklar ve deney önerisi](xyz_initialization_literature_20261227.md). Taban research/xyz-contribution-audit-20261226 ec77414, ortak dal fc76dd0. LION'ın kendi araştırma koluna müdahale yok.

[Run] [Çevrimdışı analiz ve ham dizinler](evidence/xyz_noise_20261227/README.md). result/preparation/xyz_joint_classify_20261226/{20261226T095535Z_xyz_joint,20261226T104509Z_xyz_half}/. DGCNN, 120 + 120 eğitim nesnesi, 15 tür, şiddet 5, t80, 8 güncelleme, %95 gradyanlı SCD, t0, tek eşli çekim. Kaynak yüzey yüzdeliğiyle {0, 0,5, 1} genliği, t50 yüzey onayında sıfıra göre +0,56 [−0,44 … +1,56] / −0,83 [−2,39 … +0,61] puan. 10.000 nesne bootstrap, tohum 20261227, kalibrasyon ve çekim sabit. En iyi sabite göre tür başına en iyi ayar 19 / 5 ek doğru. Etiketli tanı hesabı örnek bazlı seçim için üst sınır değil.

[Inference/Open] Basit yüzey kuralı elendi. Geometrik dağılımın yararı eş enerji, yön ve ilk güncelleme kontrollerinde kaybolursa başlangıca özgü üstünlük iddiasını bırak. 6B dönüşü ortak zaman ve hedefte ayrı kıyasla. Yeni GPU deneyi, model değişikliği veya kapatma işlemi yok. 08.57 UTC civarında Colab CLI sunucuda etkin oturum bildirmedi.

## 2026-12-27 · Başlangıç planının kabulü ve ayırt edici zaman seçimi

[User report] Kullanıcı [sırayı](plans/xyz_noise_initialization_20261227.md) onayladı. Sonuç ve literatürün thesis-integration dalına gönderilmesini, aynı araştırma dalı ve çalışma ağacında yeni oturum için devir istedi. Geometri ve yön önerilerinin yanında Discriminator-Guided Adaptive Diffusion'ın uyarlanmasını ekledi.

[Paper/Code/Plan] Araştırma tabanı 436bcaa. Makale §3.2–4 ile yazarların 2782710 sürümü karşılaştırıldı. Eşik 0,5. Kodda ayrık tarama, eşik geçilmediğinde veya yüksek zamanlarda ilk zamana geri dönüş ve farklı çekim var. Eğitim yükleyicisi yayımlanan ağaçta bulunamadı. İlk kontrol sabit zamanlar ve seçilen zamanları nesneler arasında karıştırma. Aynı zaman dağılımında fark kaybolursa örnek bazlı fayda iddiasını bırak. Bu aşamada yeni GPU çalıştırması veya test verisi seçimi yok.

[Code/Run] 27 Aralık 2026 · Ortak dal için seçki. Kaynak `research/xyz-contribution-audit-20261226@d55bf51d2bd058c9854ec569d800496785ece6d8`, hedef tabanı `b2348ec`. XYZ ölçümleri, olumsuz sonuçlar, eğitim bölmeleri, makbuzlar, tekrar ve analiz kodu, testler, literatür ve takip planı alındı. Aktarım yalnız knowledge kapsamındadır. Eski LION devir metninin yerini ortak daldaki güncel LION kaydı aldı. Geçici VM yükleme ve hazırlama sarmalayıcıları stage.py ile raw_phase.py araştırma dalında kaldı. Ham veri, ağırlık ve ZIP arşivleri eklenmedi. Birleşik ağaçta beş XYZ test modülü 28/28 geçti. 97 CSV'nin alan sayıları, 27 JSON, yeni yerel bağlantılar ve önceki ortak notların korunması doğrulandı. Eski Scan denetimi özgün arşiv ağacıyla aynı CSV'yi üretti.

## 27 Aralık 2026 · SCD yönlendirmesinin ek maliyeti

[User report/Run/Inference] Kullanıcı gradyanlı SCD'ye göre geri yayılımsız işlemin maliyetine odaklandı. [Analiz ve tekrar komutu](lion_backprop_20261227.md). `research/lion-paper-20261226@236fe56`. `result/preparation/lion_paper_20261226/kaggle/delivery-submission/analysis/timing_blocks.csv`, 2.688 kayıt. T4 Point-MAE N8, 15 tür şiddet 5, B1/B16, zaman tohum 0 üç tekrar, doğruluk 80+80 eğitim nesnesinde 0/1/2. B1'de yalnız son kararda %57,66/%57,27, PM ile %49,32/%49,11 uçtan uca azalma. PM için alt uçlar −0,25/−0,11, yalnız son için −0,92/−0,50 puan. Yalnız geri yayılım zamanı ölçülmedi. 7 Kasım `result/modelnet40_c/lion_guidance_pilot/raw/20261107T105912Z_technical.zip` üzerindeki CPU tanısı `result/preparation/lion_paper_20261226/scd_cost_20261227/` altında iki kez doğrulandı. Eşleşmeler yeniden seçildiğinde 16 durumda da alt sınır geçerli. Sabit adım 15'inde daha düşük ham SCD verdi. Ayrı bileşen ölçümü açık. Bağımsız veride iki kümeden birinde ≥%15 B1 tasarrufu ve >−0,30 alt uç birlikte sağlanmazsa ilgili verimlilik iddiasını bırak.

## 27 Aralık 2026 · Colab TPU taşınabilirlik denetimi

[User report/Code/Inference/Open] 10.12 UTC. Taban `abb4cb5`, `research/flow-guidance-20261226@1cbf096`. [Donanım incelemesi](flow_matching_pilot_20261226.md#27-aralık-2026--colab-tpu-uygunluğu). Colab CLI 0.8.1 yerel yardımı, kurulum notebook'u, CUDA bağımlılıkları ve CloudFixer `f043e24` incelendi. Tüm zincirde CUDA derlemeleri var. Ayrı FM ince ayarı daha sınırlı bir aday. Eşli hız, sayısal doğruluk ve kayıttan devam sınanmadan donanım tercihi değişmedi. Kapsam belgelerle sınırlı. Git farkı ve bağlantılar doğrulandı. Oturum açılmadı, eğitim veya aktarım yok. Süre, ücret, bellek, veri, tohum, Drive ve `result/` kaydı bu incelemede uygulanmıyor.

## 27 Aralık 2026 · Üç kümede LION pilotu ve SCD'nin doğrudan süre ölçümü

[User report/Code/Run/Inference] Kullanıcı sınırlı pilot ve geri yayılım profilini seçti. [Sonuç, tablolar, sınırlılıklar ve tekrar komutları](lion_pilot3_20261227.md). `research/lion-paper-20261226`, taban `abb4cb5`, ön kayıt `480b4a9` → `46da5c2`, `result/preparation/lion_pilot3_20261227/{raw1,analysis1,recount1}`. Level 1. Sabit N5 ve N8, 15 bozulma, şiddet 5, temiz ayrı, Point-MAE, tek tekrar, B16 ortak anahtarlar 0/16/32/48, B1 anahtar 0. İki T4 işçisi 282/282 blok ve altı alanı tamamladı. 13.25 UTC Kaggle COMPLETE, 48,65 saat kaldı. Yeni hesaplama açılmadı.

[Run/Inference] 64'er nesnede proksimal N8 PM eksi yerel N5 son ModelNet +0,83 [−1,04, +2,60], Scan +3,85 [+1,56, +6,35], ShapeNet +1,77 [−0,10, +3,85] puan. Eşit N8 PM ile düzeltmesiz kıyas üç kümede pozitif, sabit katsayı karşısında yalnız Scan aralığı pozitif. G8 geri yayılımı 873–878 ms. Proksimal yol sekiz çağrının tümünü kaldırdı, SCD düzeltme süresi %98,73–98,78 ve uçtan uca süre %48,36–48,81 azaldı. B1 tek nesne, 15 tür, iki kart. Eşit bütçede −0,30 puan sınırı ve N5'e göre ayrı +2 puan hedefi yalnız Scan'de desteklendi. Kamera ve yerel kaynak farkları çözülmeli. Ek yöntemde kilitli P8 PM'ye göre her kümede en az +1 puan ve pozitif alt uç aranacak. Tam tarama, ek gürültü veya bozulmaya özel ayar yok.

## 27 Aralık 2026 · 16.06 UTC · Gradyan hesaplamadan Chamfer ile güncelleme

[User report/Paper/Code/Inference] [Genişletilmiş özgünlük taraması](lion_gradient_free_prior_20261227.md). `research/lion-paper-20261226@6ee8e74` üzerinde yerel uygulama ve önceki bilgi kayıtlarını makale, ek ve yazar kodlarıyla karşılaştırdım. Saha vd. CD hedefli türevsiz latent arama, Yue vd. sağlam CD ile rijit parçacık araması, I-Scene kırpılmış simetrik CD ile açı seçimi yapıyor. Quach vd. ICIP 2020 Denklem 3 ile yazarların `graph_refining` kodu çift yönlü komşulardan gradyan hesaplamadan nokta güncelliyor. Yönlerin ağırlığı makaledeki denklem ve kodda farklı. CPD Şekil 4'ün farklı eşleşme varsayımları altında bizim forma indirgenişini cebirsel olarak denetledim. Bu inceleme deney kapsamını değiştirmedi. LION'un temiz yerel tahmininde iki yönlü kırpılmış sabit eşleşmelerin çözümünü aynı gürültüyle DDIM'e aktarmaya özgü daha erken bir karşılık bulunursa katkı iddiasını daralt.

## 27 Aralık 2026 · 17.33 UTC · LION'da girdiye göre erken çıkış

[User report/Code/Run] [Kural, kalibrasyon, tam arşiv ve pilot, ICHORA değerlendirmesi, tekrarlama komutları](lion_adaptive_pm_20261227.md). `research/lion-paper-20261226@6ee8e74` ve `7155d00`, taban `26e092c`. Level 1, θ=0,50. Eşiği yalnız 80'er ModelNet ve Scan geliştirme nesnesi × 15 × 3 tohum ile seçtim. Point-MAE eski B32 test arşivinde yerel N5 son kararına göre +2,23 / +2,70 puan. Tek tohum, önceki testlere geriye dönük uygulama. Yeni B1 pilotu her kümede aynı 32 nesne × 16 koşul × 7 kol, panel konumu 0–31 tohumu. `result/preparation/lion_adaptive_20261227/{raw1,analysis1,recount1}/`. Kaggle `batuhanorhon1/lion-adaptive-20261227/1` tamamlandı, iki kart kapandı. 96 makbuz ve 10.752 karar doğrulandı. Kalan 47,46 saat.

[Run/Inference/Open] 15 bozulmada F6'ya göre süre %43,00 / %42,45 / %48,86 azaldı. Doğruluk 0,000 [−1,042, +1,042] / +0,625 [−0,417, +1,875] / −1,042 [−2,083, −0,208] puan. %1 geometrik hareket filtresi geç çıkış üretti, ortalama gecikme F6 düzeyine döndü. SCD için geri yayılımı kaldırma ana katkı, adaptif PM düşük ortalama süre seçeneği. Yeni kimlikler ve çoklu tohumlarla her kümede F6'ya göre süre azalması ≥%15 ve doğruluk alt ucu >−0,30 gösterilirse varsayılan çıkış kararını yeniden değerlendir. Başvuru için kaynak karşılaştırılabilirliği ve eşit çıkışlı gradyan kontrolü öncelikli.

## 28 Aralık 2026 TRT · LION ile özgün 3DD-TTA kodunda veri hazırlama

[User report/Code/Run] [Denetim, mevcut doğruluklar, sınırlılıklar ve tekrar komutları](lion_fork_audit_20261228.md). `research/lion-paper-20261226@6d94b40`, yazar sürümü `107305f`. Yerel CPU'da `result/preparation/lion_fork_20261228/{check1,check2}.{log,csv}`. Şiddet 5, B32, NumPy `[20261228, tür sırası, ilk satır]`, temiz hariç. Scan etiketlerini özgün okuyucu için bellekte sütuna çevirince 581 × 15 Scan ve 10.261 × 15 ShapeNet satırında ham veri, etiket, LION girişi ve temsili çıktıdan FPS öncesine dönüş birebir eşleşti. İki CSV aynı. Tek koordinat değişikliği yakalandı. Ayrıca 64 ShapeNet pilot nesnesinin etiketleri ve temiz dahil 16 koşuldaki girdileri ana paketle eşleşti. İlgili 68 test ve 16 alt test geçti. Yeni sınıflandırma, GPU oturumu veya model değişikliği yok.

[Inference/Open] Scan'de uyarlamasız Point-MAE ile yayın arasında 27,42 puan var. ShapeNet'te tam doğruluk farkı bilinmiyor. Önce kaynak, başlangıç nokta sayısı, ağırlık ve sınıf sırasını denetle. Yazarların gerçek dosyaları veya eşli gerçek model çıktılarında farklı bir dönüşüm görülürse aynı dosyalarla sınırlı ön işleme sonucunu yeniden değerlendir.

## 28 Aralık 2026 · LION makalesi için oturum devri

[User report/Code/Run] [Yeni oturumun görev metni ve deney sırası](plans/lion_handoff_20261228.md). Kullanıcı `3DD-TTA-worktrees/lion-paper-20261226` çalışma ağacında ve `research/lion-paper-20261226` dalında devam edecek. Başlangıç ve ortak dal `1e386afb2cab6b472b5875e249b5950adf9a0e0f`. Devir sırasında yeni model çalıştırılmadı ve GPU tahsis edilmedi. Önceki bilimsel kayıtlar aynen korundu.

[Run] `result/preparation/` altında `lion_paper_20261226/kaggle/delivery-submission/{analysis,recount}` içinden 8, `lion_pilot3_20261227/{analysis1,recount1}` içinden 10, `lion_adaptive_20261227/{analysis1,recount1}` içinden 5 ortak sonuç dosyası Git'teki [kanıtlarla](evidence/lion_paper_20261226/) bayt düzeyinde eşleşti. İki pilotta 282 ve 96 NPZ, ikişer başarılı işçi çıkışı var. Üç pilot paketinin, üç yerel panel bildiriminin, üç Point-MAE ve bir LION ağırlığının SHA-256 değerleri [kayıtla](evidence/lion_paper_20261226/pilot3/registration.json) uyuştu. `lion_fork_20261228/check{1,2}.csv` ve kaydedilmiş geometri tablosu aynı.

[Run/Open] [`SHAPE_IDS`](evidence/xyz_transfer_20261226/report.py), `registration.json` içindeki `panel.shapenet_c.ids` ve `{0,5163}` kümelerinin ikili kesişimleri boş. Toplam 130 eski satır dışlanınca 10.131 aday kalıyor. Bu yalnız satır kimliği denetimi. CAD kimliği ve ön eğitimle örtüşme açık. Yeni oturumda önce uyarlamasız kaynak sonuçlarını incele. Scan nokta sayısı etkisi tekrarlanmazsa diğer üretim ve ağırlık farklarını sınayıp yorumu güncelle. ShapeNet-C'de tam kaynak ile ayrılmış LION doğrulamasını ayrı raporla.

## 28 Aralık 2026 · [Uyarlamadan önceki LION kaynak farkı](lion_source_20261228.md)

[Run] `research/lion-paper-20261226`, taban `ed2103d`, ön kayıt ve GPU `23d61fd`, yerel sayım `f111f1d`. `result/preparation/lion_source_20261228/{raw1,analysis1,recount1}` ve `result/{scanobjectnn_c,shapenet_c}/source_only/20261228-064745_lion-source-20261228/`. Çevrimdışı iki T4, B16, FPS1024, dondurulmuş Point-MAE. 104 makbuz ve 175.796 karar doğrulandı. GPU işi COMPLETE, 47,23 saat kaldı. Scan arşivi 15 tür %34,08 L4 B4 yeniden sayım, T4'te Gaussian 187/581 aynı. Düzey 2 iç içe Scan 0/1/2 tohumlarında Gaussian 5 için 2.048 eksi 1.024 farkı −1,32 puan [−2,58, −0,06]. Şiddet 8 iki girişte de daha kötü. Tek düzen ShapeNet tam kaynak 87.034/153.915, %56,55. Pilot %36,46, pilot sınıf paylarıyla bütün küme %37,05.

[Inference/Open] SMART-PC MATE-SO* ile ShapeNet 15/15, Scan 2/15 tür eşleşiyor. 3DD-TTA ile kaynak farkı sürüyor. Sınıf permütasyonu ve son parti açığı kapatmıyor. Özgün yayın kimlikleri veya çalıştırma kaydı elde edilirse kararı gözden geçir. `result/preparation/lion_validation_20261228/` altında 128'er satır puanlar açılmadan sabitlendi. Sonraki kıyas eşli yerel N5 ve G8. Tam kaynakla ayar seçimi yok.

## 28 Aralık 2026 · [Yerel LION'un eşli doğrulama ve maliyet ölçümü](lion_validation_20261228.md)

[Run] `research/lion-paper-20261226` dalında kaynak aşaması `4d41efd` ile ortak dala alındı. Ön kayıt ve GPU `ddb37fe`, ilk sayım `b7c14d7`. Düzey 1 genişletilmiş pilot. 128'er satır, 15 tür ve temiz, 0/1/2, aynı B16 bloklarda donmuş LION all55 ve Point-MAE. `result/preparation/lion_validation_20261228/{raw1,analysis1,recount1}` ve `result/{modelnet40_c,scanobjectnn_c,shapenet_c}/lion_paper/20261228-080207_lion-validation-20261228/`. İki T4 9 sa 33 dk. CLI erişimi son üç kayıttan önce kesildi. Yetkili oturum yenilendiğinde kalıcı günlüğün, kapanışın ve 468 makbuzun tamamı doğrulandı. Tek sürüm COMPLETE, kalan 37,68 saat.

[Run] P8 PM − N5 son +2,38 [1,51, 3,30], +3,04 [1,96, 4,15], +2,95 [2,00, 3,92] puan. G8 PM karşısında B1 süre azalması %48,72 / %48,63 / %48,94. Alt uçlar −0,295 / −0,399 / −0,295. P8'in G8'e karşı üç kümede birden 0,30 puanlık kayıp sınırını sağladığı gösterilemedi. Düzeltmesiz ve son bulut FPS4 kollarına üstünlük var. Sabit katsayı farkları sıfırla uyumlu. Temiz kaynak farkı −2,60 / 0 / −3,65.

[Inference/Open] Toplam yöntem farkını yalnız proksimal paydaya atfetme. İlk beş tür N5'e karşı net 434/482 ek doğruyu sağladı. Bu keşif bulgusunu yeni panelde sına. Öncelik Scan'de G8 doğruluk alt sınırı, ardından sabit tam karşılaştırma. Ortak hedef ve yayın değerlendirmesi daha büyük bir panelde değişebilir. Yeni yöntem seçilmedi.


## 30 Aralık 2026 · LION N8, eksik ShapeNet-C taraması

**[User report/Run/Open, 30 Aralık 2026] [LION N8 tam testinin durdurulması](lion_n8_20261230.md)** · ShapeNet-C ilk dört türde P8 PM %62,00, varsayılan katsayılı yerel 3DD-TTA N8 son %59,11. Dört türün sonuçları 15 türe genellenemez. Upsampling kısmi. Yeni tam işler gönderilmedi. İkinci işin kapanışını kontrol et. Eğitimden ayrılmış panelleri testten ayrı tut.

[Code/Run] research/lion-paper-20261226, ef4c19c tabanı, 7364508 planı, bbb1323 sayımı, a21f7b8 arşivi. Şiddet 5, seed 0, her türde sabit N8, p=0,95. γ=η=0,01 son ile τ=0,1 P8 PM farkı ilk dört türde +2,88 [2,67, 3,11] puan. Önceden görülmüş test. Bu seçim gürültü türlerine yoğunlaştığı için genelleme açık. Üç kümenin tüm türlerinde pozitif alt sınır olmadan ortak üstünlük iddiası kurma. 41.044 çiftin ham dosyası result/preparation/lion_n8_20261230/shape1/raw1.zip, ayrı 2.048 ara karar result/preparation/lion_n8_20261230/snapshot3.zip. Eğitim paneli için mevcut P8 ve G8, varsayılan N8 gereksinimini karşılamıyor.

## 30 Aralık 2026 · ShapeNet-C ikinci iş kapandı

[User report/Run] [Kapanış ve kurtarılan çıktı](lion_n8_20261230.md#kapanış--30-aralık-2026). `ada10d8` ara kaydından sonra `batuhanorhon1/lion-n8-shape2-20261230/1` için `CANCEL_ACKNOWLEDGED` doğrulandı. Kalan kota 28,83 saat. Ham dosyalar `result/preparation/lion_n8_20261230/shape2/cancelled_raw.zip`. Upsampling s5 tohum 0, 22 blok ve 2.816 satırda N8 son / P8 son / P8 PM 2.206 / 2.250 / 2.265 doğru. İlk 2.048 satır bu sayıya dahil. Tam test çıkarımı yapılmadı. Yeni iş yok.

## 2026-12-27 · Ortak dal doğrulaması ve aynı XYZ ağacında devam

[Run] `research/xyz-contribution-audit-20261226@d55bf51` seçkisi, `origin/thesis-integration@b2348ec` üzerine [236fe566074dd93dd01146237d878992b21f20a6](https://github.com/BatuhanOrhon/3DD-TTA/commit/236fe566074dd93dd01146237d878992b21f20a6) olarak gönderildi. 09.33.57 UTC'de yerel commit, fetch ve ls-remote aynı SHA'yı bildirdi. 196 knowledge dosyası, 28/28 test, 97 CSV ve 273 bağlantı kontrolü. Önceki LION oturum promptu ile geçici stage.py ve raw_phase.py ortak seçkiye alınmadı. Ham veriler, arşivler ve ağırlıklar yerelde kaldı. Araştırma sırası, literatür dosyası ve üç alanlı rapor yayınla aynı baytlara sahip. Sonrasında bu dal ve yerel çalışma ağacı için [yeni oturum promptu](plans/xyz_noise_handoff_20261227.md) hazırlandı. İlk iş çiftlere dayalı kovaryans adayının CPU denetimi. Bu devir yeni GPU deneyi içermiyor.

## 27 Aralık 2026 · Başlangıçta karşılıklı komşu çiftleri

[Code/Run/Plan, 09.43 UTC] Aynı XYZ çalışma ağacı bdc1aaf. [Ayrık kalibrasyon ve L4 yürütme kaydı](xyz_pairs_20261227.md). 4 CPU testi, 120 + 120 temiz kaynak nesnesi ve ayrı 120 + 120 geliştirme nesnesinde 3.840 girdi. Çift kapsamı %58,61 / %60,79. Katsayılar %27,40 / %24,74 girdide eşit. Çiftsiz örnek yok. Kaynak referansı ab0d17bd. Ham kayıtlar `result/preparation/xyz_pairs_20261227/`. Başarı ölçümü bekleniyor. Kullanıcının çalıştırma onayı mevcut. İlk L4 sınırı 5 saat, önceki T4 ataması kapsam dışı.

[Run/Open, 10.08 UTC] [Yerel CPU kontrolü](xyz_pairs_20261227.md) 34b407e, `result/preparation/xyz_pairs_20261227/20261227T094702Z_pairs_cpu/`. 19/32 blok doğrulandı. T4 korunuyor. 09.44–10.00 UTC arasındaki beş L4 isteği “precondition failed” sonucu verdi. Henüz kendi Colab tahsisimiz, Drive yedeğimiz veya yeni CUDA skorları yok.

[Run/Inference/Open, 10.19 UTC] [CPU ön pilotu ve aynı çalışma ağacında devam](xyz_pairs_20261227.md#yerel-ön-pilotun-sonucu). Taban bdc1aaf, uygulama 34b407e. `result/preparation/xyz_pairs_20261227/20261227T094702Z_pairs_cpu_complete.zip`, SHA-256 7e9a879102421c0d0641d2fec63b27b5d8917d189e300c773eb494ca4563d5d0, 31 dk 58 sn, 32/32 blok. Seed 20261226, özgün giriş anahtarları, B1, 15×3 bozuk gözlem ve üçer temiz. Yedi kol × 96 girdi, her biri dokuz çağrı. Çift eksi eş normlu izotropik ModelNet 37−37, Scan 30−32 doğru. Karıştırmaya karşı net fark yok. Üç nesne seçim için yetersiz. Yedi L4 talebi reddedildi. Bu çalışma için etkin VM yok. Atanmamış T4 ve ayrılmış doğrulama korunuyor. Tekrar noktası iki tam L4 eğitim paneli, alternatif başlangıçlar daha sonra.

[User report/Run/Open, 10.25 UTC] [Canlı L4'e bağlanma talimatı](xyz_pairs_20261227.md#kullanıcının-açıkladığı-canlı-l4) önceki yeni tahsis önerisinin yerini aldı. CLI envanteri yalnız T4 gösterdi. Kullanıcıya atama ve hesap eşleşmesi soruldu. Mevcut L4 bekleniyor. Ek deney, yeni tahsis veya başka oturuma müdahale yok.

## 27 Aralık 2026 · Kullanıcı tarafından atanan T4

[User report/Run, 10.28 UTC] Mevcut `gpu-t4-hm-ass1a0-1itcorkjf8n4c` bu iş için açılmış. Kullanıcı açıkça bu T4'ü atadı. [Oturum, bütçe, kaynak ve kurtarma](xyz_pairs_20261227.md#kullanıcının-bu-çalışmaya-atadığı-t4-high-ram). Mevcut çekirdeğe CLI ile bağlanıldı, yeni atama yapılmadı. 1. hücre ve aynı VM'de Conda kontrolü geçti. T4'te yedi kol birlikte çalıştırılacak. Ayrı kapatma yetkisi yok.

[Code/Run, 10.40 UTC] [Aynı T4 ile devam](xyz_pairs_20261227.md#kullanıcının-bu-çalışmaya-atadığı-t4-high-ram), db490d5. İki eğitim paneli ve paket için 19/19 yükleme, üçüncü hücrede Drive ve KNN makbuzu geçti. Dördüncü hücre kuruluyor. [Önceki T4 referansı](evidence/xyz_transfer_20261226/receipt_modelnet.json) ve 44 ortak kaynak dosyası doğrulandı. Önceki küresel tohum, işlem sırası ve başlık grupları ayrı. Yeni yedi kolun birincil karşılaştırmasına eski logit ekleme.

[Run/Plan, 11.18 UTC] [Kurulum ve 120 + 120 geliştirme pilotu](xyz_pairs_20261227.md#kullanıcının-bu-çalışmaya-atadığı-t4-high-ram). İki istemci kopuşundan sonra aynı makinede 10 hücre geçti, derlemeler tekil. Kurulum 8a9ec418, uzak a458cd46, 24 varlık, T4. Başlatılacak `result/preparation/xyz_pairs_20261227/20261227T111815Z_xyz_pairs.py`, yerel db490d5, kaynak ab8697cb, tek çekim, yedi kol, temiz ve 15 bozulma. Eski kontrol skorları ayrı, doğrulama kapalı.

[Run/Open, 11.31 UTC] [T4 temiz blokları doğrulandı](xyz_pairs_20261227.md#kullanıcının-bu-çalışmaya-atadığı-t4-high-ram). `result/preparation/xyz_pairs_20261227/first_t4/20261227T111815Z_xyz_pairs/` içinde iki panel, 1.680 karar, 15.120 denoiser çağrısı, eşit katsayıda 59/59 eş logit. Sınıflandırma kalibrasyonunda üst sınırlar 8 ve 4, gerçek gruplar 7 ve 4+3. Karar için kalan 30 bozuk blok ve arşiv bekleniyor.

[Run/Inference/Decision, 14.44 UTC] [Karşılıklı çiftler, 120 + 120 eğitim nesnesi](xyz_pairs_20261227.md#karar--eş-bütçeli-t4-geliştirme-pilotu), db490d5. [T4 makbuzu](evidence/xyz_pairs_20261227/t4/receipt.json), `result/preparation/xyz_pairs_20261227/20261227T111815Z_xyz_pairs_complete.zip`, a8ecc194. Aynı Drive SHA. Level 1, 3 sa 24 dk 48 sn, 32 blok, 26.880 karar, 241.920 çağrı. Çift eksi eş norm +0,33 / +0,17 puan, eksi karıştırma −0,17 / −0,83, eksi önceden seçilen sabit −0,06 / −4,78. Scan sıfır kıyası [−7,17, −2,44]. İlk aday geçmedi. Tam Gauss'a göre kazanç, çiftlere özgü etkiyi göstermiyor. Sonraki onaylı adım önsel yön ve guidance. T4 korunuyor.

[Code/Run/Plan, 14.49 UTC] [Önsel yönü ve guidance](xyz_direction_20261227.md). Aşama 1 kararı bddf977. Aynı T4 ve 16.26.44 UTC üst sınırı. Kaynak ffce8083, 40 + 15 eğitim nesnesi, dokuz ve on çağrı ayrı, 12 kol. Üç test ve CPU'da iki gerçek girdide 24 zincir geçti. Kullanıcı onaylı sıra, süre ve doğrulama koşulları kaydedildi.

[Run/Open, 14.56 UTC] [Önsel ve ilk tahmin pilotu](xyz_direction_20261227.md) 707600d, 20261227T145035Z_xyz_direction. T4’te aynı oturum, 2 temiz blok, 660 karar ve 6.380 ağ çağrısı yerelde doğrulandı. 30 bozuk blok bekleniyor.

[Paper/Code, 14.58 UTC] [DGAD kaynak karşılaştırması](plans/xyz_noise_initialization_20261227.md#3-ek-discriminator-guided-adaptive-diffusionın-3b-uyarlaması) yeniden kontrol edildi. [Makale §4](https://arxiv.org/html/2604.23636) ve [2782710 eğitim kodu](https://github.com/fmolivato/dgadiffusion/blob/2782710ae9e1ba16d2dab4aff02fb6d94fbfc740/main.py#L49-L173) aynı eğitim ayarlarını vermiyor. Kök dataset.py bu sürümde 404. [Seçim kodu](https://github.com/fmolivato/dgadiffusion/blob/2782710ae9e1ba16d2dab4aff02fb6d94fbfc740/eval_reconstruction.py#L292-L343) ilk eşik geçişini alıyor. Geçiş olmaması ilk indisi, 60 dahil daha geç seçimler sıfırı veriyor. 3B'de t80 geri dönüşü bizim ön kayıtlı tercihimiz. Bu kaynak denetimi yeni sınıflandırma sonucu içermiyor.

[User report/Run/Open, 15.18 UTC] [Yön pilotunun sekiz ara bloğu](xyz_direction_20261227.md), 707600d. İki alanda ilk üç bozulma, dokuz ve on çağrılı bütçeler ayrı. Önsel yönü ve ilk tahmin müdahalesi bu üç türde sıfırı geçmedi. 165/165 girdide yön ve eşdeğer ön düzeltmenin argmax kararı aynı. İnceleme sonrası sabit protokol korundu.

[User report/Plan, 15.22 UTC] [Mevcut oturumda uzatılan deney yetkisi ve çalışma penceresi](xyz_extension_20261227.md). Kullanıcı yaklaşık 12 saatliğine ayrılıyor. Planlanan testler ve yeni bulgulara göre ek koşular onaylı. Tek mevcut T4, 597,98 CU, 2,17 CU/saat. Aktif yön koşusunun planı sabit, sonraki işler için üst sınır 28 Aralık 03.22 UTC. Başka atama veya kapatma izni yok.

[Code/Run/Plan, 15.33 UTC] [Kaynak üretimi ve hedef benzetimi](xyz_time_20261227.md). Eğitim H5'inde yeni 64+32 kimlik/alan. Bir CPU çekimi 501 çağrı, üretim kolunun beş zaman çizelgesi doğrulandı. Planlanan kaynak üretimi için aynı T4'te 96 bağımsız çekim. Eğitim ve kabul kararı henüz yok.

[Code/Run, 15.39 UTC] [3B zaman uyarlaması ön kaydı ve testler](xyz_time_20261227.md#dondurulacak-seçim-kuralı), e64fce4 tabanı. 4/4 kontrol, iki eğitim girdisinde 270 denoiser çağrısı ve t80'de önceki B1 uygulamasıyla eşit 6 logit vektörü. Üretim paketi aynı T4'e CLI üzerinden aktarıldı. Devam eden yön koşusuna ikinci hücre gönderilmedi.

[Code/Run/Plan, 15.44 UTC] [Poz kıyası ön hazırlığı](xyz_pose_20261227.md), bc36f00. İki test, 100 ortho6d dönüşü, iki girdi, yedi yolda eşit t50, 32 eski bloğun satır eşlemesi geçti. Tek Adamax adımı yaklaşık 2°, aynı hedefte 8 adımlık ikinci maliyet kontrolü de kilitlendi. GPU sırası değişmedi.

[Run/Decision, 16.17 UTC] [Yön ve ilk guidance](xyz_direction_20261227.md#karar--aynı-maliyette-yön-ve-guidance) 707600d, [T4 makbuzu](evidence/xyz_direction_20261227/t4/receipt.json). Yerel `result/preparation/xyz_direction_20261227/20261227T145035Z_xyz_direction_complete.zip`, SHA 3306bc51, T4 ve Drive aynı. Level 1, 40 + 15 eğitim nesnesi, 32 blok, 10.560 karar, 102.080 çağrı, 86 dk 10 sn. Ön kayıtlı ilk tahmine yön ve ilk guidance, iki alanda iki bütçede de önceden iyi sabitten geride. Ters işaretin aynı 10 çağrıda sabite farkı +1,83 [−0,17, +4,00] ve +1,78 [−3,11, +8,00]. Bu kontrolün aday olarak değerlendirilmesi sonuç sonrası. Başka eğitim nesnelerinde teyit gerekli.

[User report/Plan/Run, 16.19 UTC] [3B zaman seçicisi için 96 üretim](xyz_time_20261227.md), 8944fe8, `20261227T161840Z_xyz_source`, PID 25004. Aynı T4, ilk üretimler 21–22 sn, sınır 17.33.40 UTC. Aktif genişletilmiş çalışma penceresi korunuyor.

[Code/Run/Plan, 16.23 UTC] [İlk altı üretim](xyz_time_20261227.md) ve [ters işaret tekrar protokolü](xyz_reverse_20261227.md). 3.006 üretim çağrısı doğrulandı. Sonuç sonrası ters işaret için ilk 55'in dışındaki 185 eğitim nesnesi, ek ilk tahmin kontrolü, beş on çağrılı kol kilitlendi. Zaman ve poz sırası değişmiyor.

[Run/Inference, 16.57 UTC] [96 üretim ve altı donmuş zaman seçicisi](xyz_time_20261227.md#dondurulan-ağlar-ve-alan-denetimi), 8944fe8 ve 4470b51. Arşivler 3e4403c7 ve c4a523d9. 48.096 üretim çağrısı, 37 dk 23 sn, 6 CPU eğitimi. İlk modelin geçiş bulamama oranı %42,67 ve %81,33. Üretilmiş ve gerçek temiz Scan'i %68 civarında ayırabilmesi olası karıştırıcı. Henüz nesne sınıfı sonucu yok.

[Run/Open, 17.05 UTC] [Zaman pilotu](xyz_time_20261227.md) 8571ac8, 20261227T165840Z_xyz_time. İki temiz blok T4 ve yerelde eşleşti, 825 karar. Önceki T4'e karşı t80'de 165/165 argmax aynı. [LION kanallarının aktarım protokolü](xyz_lion_20261227.md) yerelde hazır, kalibrasyon 120'şer ayrı temiz satır, 2 test. `result/preparation/xyz_time_20261227/test_bundles.log` dört CLI paketi için sağlama, sözdizimi ve yalıtılmış içe aktarım başarılı.

[Run/Decision, 18.40 UTC] [Dondurulmuş seçim karşılaştırması](xyz_time_20261227.md#karar--zaman-seçimi), 8571ac8, f25a00ef. 32 blok, 13.200 gerçek yol, 118.800 çağrı. T4 ve Drive doğrulandı. Aynı histogramın kesin karıştırma beklentisine göre +0,075 / −2,074 puan. En iyi sabitin gerisinde. [T60 sıfır keşfi](xyz_short_20261227.md) 55 nesnede önceki iyi sabit karşısında +0,33 / +5,33 puan, aralıklar sıfırı içeriyor. Sonuç sonrası başka eğitim satırlarında tekrar. Tam ve sıfır t80 eşleşmesi 1.760/1.760, çiftlerde beş argmax ayrılığı. Yeniden oluşturulan iki katsayı oranında küçük kayma bulundu.

[Plan/Run, 18.41 UTC] [Poz pilotu](xyz_pose_20261227.md), 1c784e2. `20261227T184038Z_xyz_pose2`, PID 29173, aynı T4, 590,75 CU. Ana işlem başladı. Yedi B1 yolu, ek bağımsız açı kontrolü. Sert sınır 19.55.38 UTC.

[Code/Run/Plan, 18.46 UTC] [Seçicisiz zaman tekrarının kilidi](xyz_short_20261227.md). 80 + 105 tamamlayıcı satır, beş sabit yol. İki temiz CPU örneği ve iki önceki arşivde bütün satırların adreslenmesi geçti. Beş çift farkı ana örneklemden ayrı sınanacak.

[Run/Decision, 19.34 UTC] [Poz ve açı deneyi](xyz_pose_20261227.md#karar--poz-ve-yüzey-onayı), 1c784e2, 15a0a900. 6.160 karar ve 165 ek açı doğrulandı. Onaylı PCA ile ModelNet'teki altı ek doğru Rotation'dan, Scan net sıfır. Bir ve sekiz adımlı 6B iki alanı birlikte geçmedi.

[Plan/Run, 19.35 UTC] [Ters işaret tekrarı](xyz_reverse_20261227.md), 48dadf0, 20261227T193430Z_xyz_reverse. Aynı T4, PID 31892. 80 + 105 tamamlayıcı geliştirme nesnesi. İlk 55 ve ayrılmış doğrulama dışarıda.

[Run/Decision, 27 Aralık 21.41 UTC] [Ters işaretin tekrarı](xyz_reverse_20261227.md#karar--ters-işaretin-tekrarı), 48dadf0, 1ea122ab. 14.800 karar. İlk pilot dışındaki 80 + 105 eğitim nesnesinde eşit on çağrılı iyi sabite göre −1,42 / +1,08, CF30'a göre −4,00 / +1,90 puan. İki alanda ortak üstünlük yok.

[Plan/Run, 27 Aralık 21.41 UTC] [LION aktarımı](xyz_lion_20261227.md). Aynı oturum, 96a0334, 20261227T214125Z_xyz_lion, PID 34765. B1, N8, stil ve dördüncü kanalı koruyan dokuz kol.

[Run/Decision, 27 Aralık 22.45 UTC] [LION dokuz kol](xyz_lion_20261227.md#karar--lion-aktarımı) 96a0334, 34aeed92. Çift ve ters yön iki alanı birlikte geçemedi. Dördüncü kanal sabit tam Gauss iken sıfır eksi tam ilk üç kanalda −1,50 / +11,11 puan, 40 + 15 nesne. 7.920 karar. İlk makbuzdaki ortak süre birimi yeniden sayımla düzeltildi.

[Failure/Recovery/Run, 22.46 UTC] [Sıfır t60 tekrarı](xyz_short_20261227.md). 02260cc ile ilk gönderim modül girişinin eksikliği yüzünden sıfır bloklu kısmi arşiv üretti, 05cdfa69. İndirildi ve korundu. Komut satırı sınaması ve düzeltme 7283640. Aynı T4 20261227T224623Z_xyz_short2, PID 37521, 581,89 CU, çalışma başladı.

[Code/Plan, 28 Aralık 01.51 TSİ] [LION ek kanal karşılaştırması](xyz_channels_20261228.md) 1ae57c7. Scan ilk üç kanalda sıfır eksi tam birincil tekrar. Ana üç kol, sonra ayrı dördüncü kanal kontrolü. Yalnız aynı T4 içinde. Dört CPU testi ve yalıtılmış başlatma geçti.

[Run/Decision, 28 Aralık 00.40 UTC] [Sabit kısa zamanlar](xyz_short_20261227.md#karar--kısa-zaman-tekrarı), 7283640, 48320dc6. 14.800 ana karar ve 10 ayrı B1 sayısal kontrol yolu. Sıfır t60 eksi sıfır t80 +0,50 / +1,90. ModelNet yarım t80'e −0,33. CF30'a −2,50 / +1,78. Beş argmax farkını oranla ayırdık. T4, Drive, yerel arşiv doğrulandı.

[Plan/Run, 00.41 UTC] [LION tekrarı](xyz_channels_20261228.md). Aynı T4, 577,73 CU, PID 39386, 09f6ab2, 20261228T004033Z_xyz_channels. İki B1 ısınması geçti.

[Plan/Code, 28 Aralık 00.46 UTC] [Sıfır t60 ve t52 yüzey onayı](xyz_pose52_20261228.md). Kısa zaman tekrarındaki ModelNet kayıplarından 16/30 Rotation üzerinde. Önceden var olan kapalı t60 arşivlerine karşı tek yeni kol. Dört CPU girdisi ve iki panelde eski T4 kontrolleri eşlendi. Aynı VM ve kalan süre koşulu.

[Plan/Code, 28 Aralık 00.52 UTC] [Aynı tohumla LION tekrarlanabilirlik denetimi](xyz_replay_20261228.md). İki ısınmada VAE imzaları koşular arasında farklı ama ilk üç kolun altı kararı aynı. Zaman kalırsa 15 Scan nesnesi ve tek ModelNet 189 için ilk 768 kararı ve imzaları yeniden ölç. Aynı satırlar bağımsız gözlem olarak sayılmayacak.

[Run/Decision, 28 Aralık 02.35 UTC] [LION kanal tekrarı](xyz_channels_20261228.md#karar--dördüncü-kanalı-ayıran-tekrar), 09f6ab2, 240bb841. İlk pilot dışındaki 105 Scan nesnesinde sıfır eksi tam +3,68 [1,59, 5,78], dördüncüye ek gürültü kaldırılınca +3,62 [1,33, 5,97]. Birincil tekrar geçti. 80 ModelNet nesnesinde −1,50. İki alanda temiz kayıp var. 14.800 karar doğrulandı.

[Plan/Run, 02.36 UTC] [T52 ile sıfır t60](xyz_pose52_20261228.md), 56e407b, 20261228T023515Z_xyz_pose52, PID 41621. Aynı T4, 573,57 CU.

[Run/Inference, 28 Aralık 02.40 UTC] [Ek gürültü karşılaştırması](xyz_session_20261227.md#aynı-nesnelerde-ek-gürültü-etkisi). Aynı 105 Scan nesnesinde XYZ t80, t60 ve LION N8 sıfır eksi tam +8,44 / +5,59 / +3,68 puan. 80 ModelNet nesnesinde üç aralık da sıfırı içeriyor. İlk dokuz tam makbuzun kaynak, hücre, arşiv ve fiziksel çağrıları ayrı yeniden sayıldı.

[Run/Decision, 28 Aralık 03.07 UTC] [Kısa zaman ve yüzey onayı](xyz_pose52_20261228.md#karar--kısa-zaman-ve-yüzey-onayı), 56e407b, f9034f9e. 3.840 karar. T60 ve t52 15 türde %69,44 / %73,11. CF9'a +7,67 / +6,22, CF30'a −0,17 / +1,72 puan. ModelNet'te kapalı t60'a göre 19 net kazanımın 18'i Rotation. Scan diğer 14'te net üç kayıp.

[Plan/Run, 03.08 UTC] [Aynı tohum denetimi](xyz_replay_20261228.md). Bakiye 572,49 CU, mevcut T4, PID 42431, b32a319, 20261228T030721Z_xyz_replay.

[Run/Decision, 28 Aralık 03.19 UTC] [Aynı tohum kontrolü](xyz_replay_20261228.md#karar--aynı-tohumla-sayısal-kararlılık), b32a319, 4dc966a1. 256 gürültü imzası eşleşti. 768 kararın 10'u değişti, 9'u Scan. İlk 15 Scan satırındaki sıfır eksi tam farkı +11,11'den +12,89'a geldi. Ana tahmin ayrı 105 satırdan. Aynı kimlikler tek kez sayıldı.

[Run/Decision, 28 Aralık 03.19 UTC] [Oturum özeti](xyz_session_20261227.md#oturum-kararı) · [11 tam koşunun sayımı](evidence/xyz_session_20261227/runs.csv). T4'te 114.240 sınıflandırma kararı. Ek gürültü etkisi Scan'de iki ailede de görüldü. İki geliştirme alanını birlikte geçen yöntem çıkmadı. Ayrılmış doğrulama ve resmî testlere geçilmedi. Yerelde 19 test geçti. Yeni atama istenmedi ve kapatma talimatı verilmedi.

## 2026-12-28 · Kullanıcının açtığı L4

[Plan] [On hücrelik kurulum](xyz_setup_20261228.md) için oturum, kaynak kimlikleri, maliyet, durma ve kurtarma ölçütleri kaydedildi.

## 2026-12-28 · Başlangıçta iki alanda artış ve aynı L4'e devir

[User report/Run/Inference/Open, 06.15 UTC] Kullanıcı deneylerin sonraki ajan oturumunda sürmesini istedi. [Devir](plans/xyz_l4_handoff_20261228.md) ve [ayrıntılar](xyz_session_20261227.md#ortak-artış-hangi-karşılaştırmada-var). Başlangıç `1ac61c3`. Eski T4 arşivlerinden DGCNN, 120'şer geliştirme nesnesi, şiddet 5, 15 tür ve ayrı temiz. Sabit t60'ta ek Gauss'u sıfırlama +1,83 [+0,28, +3,44] / +6,06 [+3,78, +8,50] puan. Nesne bazında 10.000 eşli tekrar, 20261227. Kalan 80 + 105'te ModelNet aralığı sıfırı kapsıyor. Yüzey onaylı t52 eklenince CF30'a karşı −0,17 / +1,72 puan. Bulgular keşif.

[Code/Run] [Yerel sayım](evidence/xyz_session_20261227/filter_margin.py) `result/preparation/xyz_pose52_20261228/20261228T023515Z_xyz_pose52_complete.zip` (f9034f9e) ile `result/preparation/xyz_repair_20261226/20261227T013338Z_xyz_equal_modelnet_complete.zip` (93fbf6c7) içeriklerini 32 blokta eşledi. Mevcut diğer kararlar korunursa, sabit filtreyle aynı filtreli CF30'u geçmek için değişen 92 / 123 girdide en az 76 / 79 doğru gerekir. ModelNet'te bu müdahalenin üst sınırı +0,94. [Yeni ajan](plans/xyz_l4_handoff_20261228.md) önce L4 eşliğini denetleyip küçük ortak artışı sınayacak. Yeni doğruluk ölçülmedi.

[Code/Run, 06.17 UTC] Önceki 11 arşivin fiziksel sayımları, t52'nin 13 CSV'si ve iki panelin birleşik 6 CSV'si eski dosyalarla bayt bayt aynı. [T52](xyz_pose52_20261228.md) Scan CF9 farkının %95 üst sınırındaki yazım hatası +9,35'ten [ham tabloya](evidence/xyz_pose52_20261228/t4/scan_external_paired.csv) göre +9,28'e düzeltildi. Nokta tahmini ve karar değişmedi. [L4'te 1–3 tamamlandı, 4 sürüyor](xyz_setup_20261228.md). Kullanıcı sonraki deneyleri ve aynı L4'ü [yeni ajana](plans/xyz_l4_handoff_20261228.md) devrediyor.

## 2026-12-28 · Aynı L4'e devir ve eğitim girdilerinin eşlenmesi

[User report/Code/Run, 06.34 UTC] [Plan, denetim ve makbuzlar](xyz_l4_20261228.md). Başlangıç 7fc0b5f, kurulum PID 45814 devam ediyor. Beş arşiv, iki ham geliştirme paketi ve 32 blokta eşleşme. Değişen 92 ve 123 girdi, temiz 0. Scan Drive Gaussian5 paketi ve eğitim arşivi ayrı doğrulandı. T60 poz kapalı yarım kolu 40 + 15 nesnede eksik. İlk kıyas aynı filtreli CF30. Kullanıcının ShapeNet sorusu üzerine eski 32 SHREC eğitim nesnesini ayrı geliştirme denetimine ekledik. Yeni L4 sonucu henüz yok.

## 28 Aralık 2026 · Aynı ön işlemli CF30 ve başlangıç gürültüsü

[Code/Run] [Aşama günlüğü, ön kayıt, komutlar, girdiler ve makbuzlar](xyz_l4_20261228.md) · [Kurulum](xyz_setup_20261228.md). Yetkili tek L4 `tta-xyz-setup-l4-20261228-r1`. Kurulumda 8'in bağlantı kesintisinden sonra işaretler doğrulandı, 9–10 tamamlandı. SHA ve nitelik denetimleri, T4/L4 ayrışması nedeniyle aynı cihazda 3.840 girdi. Girdi 60c5f4bd, sabit B1, 20261226, örnek anahtarı ve tohum 20261227 ile nesne bazında 10.000 eşli tekrar. Yerel kök `result/preparation/xyz_l4_20261228/<kimlik>_complete.zip`, Drive `MyDrive/thesis/result/xyz_l4_20261228/<kimlik>/`. Sonuçlar geliştirme, 120'şer eğitim nesnesi ve ayrı 32 SHREC eğitim nesnesi.

[Run] a1ca470, filtreli t60 sıfır ve yüzey onaylı t52 eksi aynı filtreli CF30, şiddet 5. [İlk B](evidence/xyz_l4_20261228/20261228T065208Z_xyz_full5_pairs.csv) +0,56 [−1,17, +2,39] ve +2,28 [+0,17, +4,44] puan. Temiz −0,83 / +1,67. [Ayrı SHREC](evidence/xyz_l4_20261228/20261228T093714Z_xyz_shape5_pairs.csv) Point-MAE +1,04 [−2,29, +4,58], temiz 0. [d72954a tekrar](evidence/xyz_l4_20261228/20261228T105251Z_xyz_cross5_pairs.csv) +1,33 / +2,17. XYZ skorları birebir, CF30 236 kararda ayrıştı. ModelNet 80 kalan nesnede −0,92 ve −0,33. Yarım ve t52 aynı kalan grupta CF30'a karşı −0,08. Ayrılmış 120'şer nesneye geçme koşulu karşılanmadı.

[Run/Inference] f5df7b8, 2291e8d, 9c32e77. T60 filtresiz ve poz kapalı, sıfır eksi tam, şiddet 1 ve 3'te +0,28 / +1,94 ve +0,33 / +3,17. SHREC −0,42 ve −1,04. Yarıma karşı iki DGCNN kümesinde ortak kazanç yok. Hangi girdilerde yarımın fayda sağladığı [günlükte](xyz_l4_20261228.md). LION N8 d72954a, VAE, stil ve dördüncü kanal eşlemesiyle şiddet 1 ve temiz kontrol 12.49 UTC itibarıyla başladı. Aynı yerel ve Drive düzeni. Karar ve belirsizlik işlem sonunda ayrı kaydedilecek.

## 28 Aralık 2026 · LION N8 ve SHREC kontrolleri tamamlandı

[Run] Aynı L4, d72954a ve 8b6eb45, kaynak d01b186c, 20261227 ve nesne anahtarları. [Kararlar, %95 eşli aralıklar ve zamanlar](xyz_l4_20261228.md) · [12 tam makbuzun dökümü](evidence/xyz_l4_20261228/runs.csv) · [T4 ve L4 karşılaştırmaları](evidence/xyz_l4_20261228/comparison.csv). 120 + 120, VAE, stil, DDIM 70→0 ve dördüncü kanal sabit. LION yarım eksi tam şiddet 1'de +2,17 / +2,11, 3'te +1,78 / +2,06, temiz −1,67 / −1,67. T4 şiddet 5 −0,17 / +3,00. XYZ'de şiddet 1 ve 3'te yarım eksi tam +0,78 / +1,56 ve +0,83 / +3,11. Bu karşılaştırmalarda CF30 referans alınmıyor. SHREC eğitim kontrolünde ayrı Point-MAE ile eş filtreli sistem +1,04. Son ZIP ilk TLS hatasından sonra aynı CLI bağlantısı ve normal sertifika doğrulamasıyla alındı. 12/12 yerel ve uzak arşiv eşleşti. 291 blok, 8 sa 31 dk 42 sn, yaklaşık 23,28 CU iç süre. Tüm çalışma kimlikleri ve SHA-256 değerleri dökümde.

[Decision/Open] Yarım gürültü güçlü sabit kontrol. Temiz ve şiddet 5 işaretleri iki aile için genel iddiayı desteklemiyor. Birincil sistemin ortak artışı geliştirme sonucu olarak korunuyor. Kalan 80 ModelNet nesnesinde CF30 eksiğini iki tekrarda da kapatamaması kararı belirledi. [Sayısal sapmayı](reproduction_gap.md) ayır, yeni aday basit kontrolleri iki kalan grupta da geçmeden doğrulamayı açma. 15.36 UTC `tta-xyz-setup-l4-20261228-r1` hâlâ tek atama. GPU kapatılmadı.

[Run/Open, 28 Aralık 2026 20.04 UTC] [L4 durum kontrolü](xyz_l4_20261228.md). 12/12 tamamlanma işareti, 291 blok ve 12 yerel ZIP özeti tekrar doğrulandı. Son iş bittikten sonra açık bırakılan L4 artık sunucuda listelenmiyor. Sıfır atama var. Ne zaman ve neden sonlandığı bilinmiyor. Yeni GPU açılmadı.

[Run/Inference, 28 Aralık 2026 20.16 UTC] [Filtrenin üreticiye duyarlılığı](xyz_l4_20261228.md#filtrenin-üreticiye-duyarlılığı--28-aralık-2016-utc). İlk L4 şiddet 5 ölçümünde eş filtre açılınca XYZ−CF30 farkının değişimi ModelNet / Scan / SHREC için +16 / +13 / +5 net doğru. Background payı +16 / +11 / +5. Sabit ortak ön işlemle elde edilen sonuç üreticiden bağımsız filtre katkısı sayılmaz. Önceki eşik incelemesi ve farklı yerleşimlerdeki olumsuz sonuçlar geçerli. Ayrılmış nesneler kullanılmadı.

[Code/Run, 28 Aralık 2026] 1c1be0e, [SOR2 maske sayımları](xyz_l4_20261228.md#sor2-ortak-ön-işlem-olarak-kullanılabilir-mi) 272 temiz bulutun tamamına ve Background dışındaki 3.808 girdinin 3.807'sine müdahale gösterdi. T60/t52 sınıflandırması ölçülmedi. [SCD türev kontrolü](xyz_l4_20261228.md#scd-hangi-koordinatları-güncelliyor) üç L4 kaynak paketinde temiz tahminin sabit adımlı gradyanını doğruladı. Gözlemde kalıcı kayma ayrı deney. Yerel CPU, ayrılmış örnekler kapalı.

## 28 Aralık 2026 · SOR2, dönüş ve uyarlanabilir örnekleme için yeni devir

[User report/Plan] [Devir](plans/xyz_next_handoff_20261228.md) · [Deneyler ve karar ölçütleri](plans/xyz_next_experiments_20261228.md) · [Kaynaklar ve makale yorumu](xyz_sor_rotation_noise_sources_20261228.md). Taban `0b9b1fd`, aynı çalışma ağacı ve dal. `6742bcb` içindeki SOR denemesi PCL ve DUP-Net ile belgelenmiş. Belirli bir TTA makalesinden alındığı doğrulanmadı. CloudFixer'da R ve Δ her girdide birlikte optimize edilir. Sabit t50 pilotu tam CF30 dönüşünü içermedi. Yeni deneyler genel filtre etkisini, son dönüş aktarımını, tek zincirde hedef yenilemeyi, başlangıç genliği, zamanı ve ters adım sayısını ayırıyor. Wang vd. §4.3 yakın 3B öncül.

[Code/Run/Inference] `result/preparation/xyz_l4_20261228/`, `20261228T065208Z_xyz_full5` ve `20261228T105251Z_xyz_cross5`, eski tek çekim, koşullu k=8, şiddet 5, geliştirme, yeni model çıkarımı yok. Kalan 80 ModelNet nesnesinde 871 sıfır doğrusu + 31 yarımın düzelttiği = 902/1.200 erişilemez üst sınır. İlk CF30 882, tekrar 875 doğru, en çok +1,67 ve +2,25 puan. Yalnız iki mevcut yolu seçme sınırı. Aynı kayıttaki Scan 1.217 + 36 = 1.253/1.575. Etiketli sınır karar kuralına giremez. Önceden ayrılmış nesnelere erişilmedi.

[Run] Devir komutları bu ağaçta denendi. 12 arşiv ve 291 blok özeti, 3 birim testi, 4.352 bulutun 48 SOR2 sayım satırı eşleşti. Önerilen 8 zaman çizelgesinde CPU float32 indisleri korundu. GPU ölçümü yapılmadı. 20.43 UTC Colab salt okunur envanterindeki tek L4 önceki görev uç noktasıyla uyuşmuyor. Farklı oturuma bağlanılmadı, atama açılmadı veya kapatılmadı. İlk yeni iş CPU kontrolü. Önceki işin ayrılmış doğrulama sınırları geçerli.

[User report/Run/Plan, 28 Aralık 2026 20.59 UTC] c872576 üzerinde [XYZ yerel eşlemesi ve r2 kurulumu](xyz_next_20261228.md). 12 arşiv, 291 blok ve 26 sabit satır doğrulandı. Kullanıcı mevcut L4'e yalnız kurulum için erişim verdi. 27qcx1vn7839y, 35–60 dk, yaklaşık 1,59–2,73 CU. Eski L4 işi devralınmıyor. Ayrılmış nesneler kapalı.

[Code/Run/Inference, 28 Aralık 2026 21.08 UTC] [SOR2 ve geometriye bağlı H](xyz_next_20261228.md). `13d0ef7`, `result/preparation/xyz_l4_20261228/20261228T105251Z_xyz_cross5/`. SOR2 4.352/4.352 maskede ve 48 sayımda aynı. DGCNN, tek t0, şiddet 5, B1, 20261226, eşli 10.000 tekrar 20261227. Kararlar skorlar açılmadan d4020930 ile sabitlendi. Kalan 80/105 nesnede H eksi sıfır +0,83 [+0,25,+1,42] ve −0,06 [−1,02,+0,76] puan. İki alanda iyi sabiti geçmedi. H elendi, eşik taraması yok. Eş SOR2 sınıflandırması açık.

[User report/Code, 28 Aralık 21.11 UTC, İstanbul 29 Aralık] [Depo talimatı](../AGENTS.md) ve [Colab becerisi](../.codex/skills/colab-research-operator/SKILL.md) için donanım seçimi güncellendi. Kalan kota, kurulumu paylaşan deney sayısı, toplam süre, tepe bellek ve birim maliyet başına iş değerlendirilecek. Küçük işler CPU veya ekonomik GPU'da kalmalı. Uzun bir dizi deneyde tekrar kullanılan A100 zaman kazandırıp kotaya sığıyorsa bir miktar ek maliyet kabul edilebilir. Kullanıcının seçtiği donanım ve B1 kısıtları korunur.

[Run/Code, 28 Aralık 21.19 UTC] [CF30 yerel izi, geçişler ve r2](xyz_next_20261228.md). İki gelişim girdisinde üç maske ve iki yol CPU'da sonlu, 9/30 çağrı. Koşullu maskeyle iki izli CF30 tekrarında 700/700 alan eşleşti. Otuzuncu Adamax güncellemesinden sonra (y + Δ) @ R birebir. Sekiz çizelge gerçek önselde doğrulandı. 19 unittest ve 52 pytest geçti. Bu sonuçlar GPU sapmasını açıklamıyor. L4 r2 aynı açılış, 1–3 geçti. İlk kontrol sorgusunda ve 2'ye geçişte CLI zaman aşımları kaydedildi. 4 başladı, ilk üç hücre tekrarlanmadı.

[User report/Run/Plan, 28 Aralık 21.57 UTC] [26 CPU girdisi ve yeni GPU kapsamı](xyz_next_20261228.md). Sıralar CPU'da eşleşti, 54.782 alan çifti. Kullanıcı bu oturumdaki planlı testlere devam edilmesini, hepsi bittiğinde L4'ün kapatılabileceğini belirtti. Sadece r2. Kurulum 1–8 geçti. İlk GPU deneyi 12 + 14 CF30 izleri, 25 dk sınırı. Ayrılmış nesneler ve resmî test kapalı.

[Run, 28 Aralık 21.59 UTC] [Aynı L4 r2 üzerinde on hücre](xyz_next_20261228.md) geçti. `e46571c8` kurulum makbuzu ve Drive kopyası birebir. 55 dk 04 sn, yaklaşık 2,51 CU. 24 varlık ve beş yerel GPU kontrolü. Sonrasında 26 girdilik tanı başladı, `20261228T215946Z_xyz_trace5`, 22.24.46 UTC kesme.

[Run/Inference, 28 Aralık 22.09 UTC] [CF30 ayrışma tanısı](xyz_next_20261228.md). d29ac12, 26 girişin 11 bloğu doğrulandı. bc2125b9, 250 sn, 0,19 CU. 78 izli çiftin ilk farkı Chamfer gradyanında. İlk 2.804 farklı elemanın tümünde çoklu ters eşleşmeler ve sıralama ile tam yeniden üretim. Sınıf skorları birleştirilmeyecek. [SOR2 pilotu](evidence/xyz_next_20261228/sor.py) c822467, `20261228T220748Z_xyz_pilot5`, 102.960 yeni çağrı, 880 giriş, 90 dk sınır. Kullanıcı tüm planlı oturum testleri ve yedekler bitince L4 r2'yi kapatmaya izin verdi.

[Run, 28 Aralık 22.11 UTC] [SOR2 köken kontrolü](xyz_next_20261228.md) 272 eğitim bulutu × üç üretim × üç çekim. Dağınık eklemede ModelNet ve Scan'de ek noktaların %76,52 ve %83,42'si silindi. Üç kümede yalnız %0,45 ve %0, gerçek nokta kaybı %2,11 ve %2,98. Bu bir doğruluk ölçümü değil.

[Run, 28 Aralık 23.00 UTC] [SOR2 ilk pilot](xyz_next_20261228.md). `20261228T220748Z_xyz_pilot5` e00c41d2, 880 satır, 32 blok, 51 dk 22 sn, 2,34 CU. Aynı SOR2 ile XYZ eksi CF30 +2,00 / +2,67 puan. XYZ içinde koşullu k=8'e göre −4,33 / −1,33. 14 türde iki alanda da ham kontrolün gerisinde. Temiz ModelNet −2,50. R2 L4'te ters CF30, eş sayıda rastgele silme ve kaynak kontrolü başladı, `20261228T230028Z_xyz_controls5`, 00.40.28 UTC kesme.

[Run, 28 Aralık 23.59 UTC] [Pilotun ikinci sırası](xyz_next_20261228.md). aa5fae6a, 32 blok, 58 dk 07 sn, yaklaşık 2,64 CU. 2.640 CF30 girdisinde önceki sıra ile beş özet aynı. XYZ eksi eş SOR2'li CF30 +2,50 / +1,33 puan. XYZ SOR2 eksi aynı sayıda rastgele silme +1,33 / +0,89, her iki aralıkta da sıfır var. Kalan 80+105 için `20261228T235947Z_xyz_remaining5`, 346.320 sorgu + ısınma, 04.09.47 UTC kesme.

[Run/Decision, 29 Aralık 02.54 UTC] [SOR2 kalan 80 + 105](xyz_next_20261228.md). 60706012, 32 blok, 2.960 girdi, 2 sa 53 dk 49 sn, yaklaşık 7,91 CU. XYZ'de SOR2 eksi koşullu k=8 −3,42 / −0,83 puan. Ham kontrole göre Background dışında −3,75 / −0,68, temiz −1,25 / −1,90. Filtre geçmedi. Aynı SOR2'li CF30'a karşı ilk sırada +0,42 / +3,30. Kalan grubun ikinci sırası başladı, `20261229T025448Z_xyz_reverse5`, 266.400 çağrı + ısınma, 06.09.48 UTC kesme.

[Run/Decision, 29 Aralık 05.08 UTC] [İki CF30 sırasıyla filtre kararı](xyz_next_20261228.md). 57787603, 32 blok, 2 sa 11 dk 52 sn ≈6 CU. 11.520 eşlemede tüm çekimler aynı, 748 sınıf kararı değişti. Pilot dışında SOR2'li XYZ eksi SOR2'li CF30 +0,42 ve +0,92 / +3,30 ve +2,86 puan. ModelNet'te koşullu k=8'e göre iki sistem de kaybetti. SOR2 geçmedi. Dönüş çalışması `20261229T050838Z_xyz_pose5` başladı. 880 sınıflandırma, 275 bilinen açı, 08.28.38 UTC kesme.

[Run/Decision, 29 Aralık 07.07 UTC] [R0–R5 ve açı paneli](xyz_next_20261228.md). cf0450a8, 32 blok, 1 sa 57 dk 45 sn ≈5,36 CU. 275 bilinen yönde t52 hedefi için Chamfer üç deneme arasında en düşük değerini düzeltmesiz konumda aldı. Kademeli dönüş eksi onaylı PCA −0,33 / +1,78 puan. Ortak aday çıkmadı. 3B ve 3C `20261229T070722Z_xyz_adaptive5`, 08.57.22 UTC kesme. Dönüş kapalı, 55 nesnede V kalibrasyonu.

[Run/Decision, 29 Aralık 08.07 UTC] [V, T, N ve sürekli genlik](xyz_next_20261228.md). 2c830a9b, 32 blok, 58 dk 26 sn ≈2,66 CU. Üç Gauss düzeyi sıralandı. N eksi t60 −1,33 / −0,89 puan, B1 temiz dahil %26,38 / %11,31 daha kısa. Sürekli genlik ile karıştırmanın toplam doğru sayıları aynı. Seçiciler iki alanda ilerleme koşullarını karşılamadı. 08.08 UTC'de `20261229T080807Z_xyz_protect5` başladı, SCD 8 kol, 09.38.07 UTC kesme.

[Run/Decision, 29 Aralık 08.45 UTC] [SCD, 880 eğitim girdisi](xyz_next_20261228.md). `b2d0754` üzerinde `20261229T080807Z_xyz_protect5`, 36964395, 32 blok, 36 dk 40 sn ≈1,67 CU. Gözlemi kalıcı güncellemek tahmin düzeltmesine göre −2,83 / −13,78 puan. Canlı türev +0,33 / 0 puan ve yaklaşık 2,5 kat gecikme. Referansla sınırlanan SOR2 ham kontrolün doğru sayısını iki alanda da korudu, geçmedi. Aynı veri ve sabit önselle 20261226 temel tohumu, 20261227 nesne bootstrap. [Eşli aralıklar](evidence/xyz_next_20261228/20261229T080807Z_xyz_protect5_paired.csv).

[User report/Run/Decision, 29 Aralık 08.47 UTC] [Oturum kapanışı](xyz_next_20261228.md) · [Sekiz çalışma ve bütün imzalar](evidence/xyz_next_20261228/runs.csv). Yerel `result/preparation/xyz_next_20261228/<run_id>_complete.zip`, Drive `MyDrive/thesis/result/xyz_next_20261228/<run_id>/`. 235 blok. Yerel, VM ve Drive boyut ve SHA-256 kontrolleri geçti. Paketler 10 sa 32 dk 11 sn ≈28,76 CU. 7.528 ölçümde ortalama GPU %68,2. Yalnız yetkili `tta-xyz-setup-l4-20261228-r2` kullanıcı koşulu sağlanınca kapatıldı. 08.47.20 UTC etkin atama 0 ve 508,46 CU. Tekil geçiş yok. Birleşim ve doğrulama açılmadı. Ayrılmış 120 + 120 nesne ve resmî test kapalı. Yeni atama yetkisi yok.

[Paper/Code/Run/Decision, 30 Aralık 2026] [R5, yüzey ve dinamik örnekleme](xyz_r5_20261230.md). Taban 9e1dbdf, CPU profili ve plan 595610d, 880 etiket bağımsız karar 7b5e288, açı planı 60c20a7, geometri f5fef14, deney kodu 9436cee. Aynı eğitim pilotu, eşli 10.000 nesne bootstrap, 20261227. İlk R5 yönü onaylanmazsa t52 onaylı PCA ile devam etmek yalnız PCA'ya göre +0,67 [0, 1,50] / +1,78 [0, 4,00] puan. Aynı kuralda PCA'yı çıkarmak 3 / 1 doğru kaybettirdi. 85 seçili girdide ek açının CPU etkisi onaylı 1,5 kat için 0 / 0, onaylı iki kat için 0 / +1 doğru. 84/85 başlangıç sınıfı L4 ile uyumlu. Düzlem artığıyla T+N −2,17 / −0,44 puan. Yerel result/preparation/xyz_r5_20261230/ ve [makbuzlar, süre ve tohumlar](xyz_r5_20261230.md#tekrarlama). 30/30 test. Ana kontrol onaylı PCA kaldı. Yeni GPU, ayrılmış örnek ve resmî test kullanılmadı.

[User report/Run, 30 Aralık 08.57 UTC] [Yeni L4 için Drive izni](xyz_r5_20261230.md#30-aralık--yeni-l4-için-drive). Kullanıcı tek mevcut L4'ü atadı. CLI 0.8.1, `tta-xyz-r5-l4-20261230-r1`, ilk fiziksel L4 ve boot kontrolü b90e746f. Başlangıçta MyDrive bağlı değildi. 08.57.41 UTC kullanıcı Terminal'inde Drive izin sayfası tarayıcıda açıldı. Kullanıcı onayı ve Enter sonrası aynı oturumda bağlantı doğrulanacak. Yerel durum `result/preparation/xyz_r5_20261230/l4_r1/`. Kurulum ve araştırma başlatılmadı.

[User report/Plan/Run, 30 Aralık 09.20 UTC] [Atanan L4 ve pilot](xyz_r5_20261230.md#30-aralık--yeni-l4-için-drive) · [deney planı](evidence/xyz_r5_20261230/live_design.md). Kullanıcı Drive'ı onaylayıp sonraki planlı testleri istedi. Hücreler 1–3 doğrulandı. Bekleyen ikinci izin isteği kontrollü kesildi ve kullanıcı Terminal'inde aynı kodla tamamlandı. 5b4d9d3 üzerinde üç ZIP aktarıldı, 6bb6debb dönüş 10 kol, d698af09 başlangıç ve N 11 kol, f6f69eac CF30 7 kol. Her paket B1, eğitim pilotu 40/15 nesne, şiddet 5, 15 tür ve temiz. Yerel 33/33 test. Atama değişiminde ve kurulum hatasında bağımlı işi durdur. Canlı testler için on hücrenin ve Drive kurulum kopyasının doğrulanması bekleniyor. Her paket için ayrı yerel ve Drive dizini. Bu yeni oturumda kapatma yetkisi yok.

[Run, 30 Aralık 09.47 UTC] [L4 ortamı ve başlangıç](xyz_r5_20261230.md#30-aralık--yeni-l4-için-drive). 10/10 kurulum, 90e7b3ae doğrulama kaydı hem VM hem Drive hem yerelde aynı. İlgili kurulum günlükleri result/preparation/xyz_r5_20261230/l4_r1/. 506,28 CU. B1 dönüş çalışması 20261230T094611Z_xyz_direction5, süre sınırı 11.36.11 UTC. 28 kol üç aşamada, her aşamada 880 eğitim girdisi. Resmî değerlendirme yok.

[Run/Decision, 30 Aralık 10.27 UTC] [Canlı dönüş](xyz_r5_l4_20261230.md#dönüş). 20261230T094611Z_xyz_direction5, c26c9f7, 89da1673 doğrulandı. 880 tek zincirde seçilen kolla çıktı eşliği. Onaylı ×2 ile 439 / 185, yalnız onaylı PCA 435 / 180. Temiz hareket ve ModelNet temiz koşulu geçmedi. Tek matris R5 yaklaşık %8 daha kısa, beş sınıf kararı değişti. 20261230T102739Z_xyz_budget5 başladı, kesme 12.27.39 UTC. Kalan 504,45 CU.

[Run/Decision, 30 Aralık 11.04 UTC] [Başlangıç ve çevrimiçi adım sayısı](xyz_r5_l4_20261230.md#başlangıç-ve-adım-sayısı). 20261230T102739Z_xyz_budget5, c26c9f7, 2cfd70c9. 32 blok ve 11 kol doğrulandı, 36 dk 7 sn ≈1,64 CU. T ve a seçimi −0,83 / +0,89 puan. Birleştirilmiş SCD ile 525/825 bozuk girdide 7 çağrı seçildi, sabit 9 çağrıya göre %13,85 / %12,95 daha kısa. Aynı SCD ile sabit 7 çağrı %21,51 / %22,02 süre kazandırdı. Temiz ModelNet ve iki alanın doğruluk alt sınırı geçmedi. Aynı L4'te 20261230T110424Z_xyz_factors5 başladı, kesme 14.04.24 UTC. 11.06 UTC 502,64 CU.

[Run, 30 Aralık 11.10 UTC] [Dönüş ve başlangıç kontrolü](xyz_r5_l4_20261230.md#dönüş). Poz kapalı T60 a=0 skorları iki ayrı pakette 880/880 birebir aynı. 85/85 eski L4 R5 sınıfı ve 170/170 CPU büyütme kararı yeni L4 ile eş. Rotation'da onaylı ×2 en yüksek 27,42° / 29,18°. Eşli CF30 karşılaştırması için her imzalı pakette aynı kimlik, maske, etiket, anahtar ve modeli şart koş. Yazarın iki aynı çekimli çalışmasını ayrı tut. Bu paketler arası ek analiz keşif amaçlı. 33/33 yerel test geçti.

[Run/Decision, 30 Aralık 12.26 UTC] [CF30 zaman ve gürültü](xyz_r5_l4_20261230.md#cloudfixer-zaman-ve-gürültü-deneyi). 20261230T110424Z_xyz_factors5, 8013627, kaynak f6f69eac, ZIP 041a3cbc. 32 blok, 184.800 önsel çağrısı, 81 dk 42 sn ≈3,72 CU. Sabit t37, tabakalı ve rastgele zamanda taze ε eksi tekrarlanan ilk ε ortalama +4,00 [1,28, 7,06] / +7,26 [4,89, 9,63] puan. Taze ε ile sabit t37 eksi bağımsız +0,17 / 0. Aynı anahtarlı bağımsız tekrar 37 / 18 sınıfı değiştirdi. [İki ayrı ölçüm](evidence/xyz_r5_20261230/paired_cf30.csv). Bu bulgu XYZ'de girişe gürültü ekleme önerisi vermiyor.

[Run/Decision, 30 Aralık 12.29 UTC] [Üç paket doğrulandı](xyz_r5_l4_20261230.md#karar-ve-tekrar). Yerel result/preparation/xyz_r5_20261230/<kimlik>_complete.zip ve MyDrive/thesis/result/xyz_r5_20261230/<kimlik>/. 128.663.910 bayt, 96 blok, 24.640 sınıflandırma ve 345.348 ölçülen önsel çağrısı. 20261226, nesne bootstrap 20261227. 33/33 test. Son bağımsız arşiv denetiminde CLI dizin varsayımı başarısız oldu. Aynı VM'de proje dizini ayarlandıktan sonra üç Drive ve üç VM boyut ve SHA-256 özeti yerelle eşleşti, GPU işlemi 0. Deneyler 7,19 CU, kurulum ve aktarma dahil ilk gözlemden paket sonuna bakiye farkı 9,46 CU. Tek L4 tta-xyz-r5-l4-20261230-r1. İki alanda yeni aday yok. Ayrılmış nesneler açılmadı.

[Run, 30 Aralık 12.32 UTC] [Pilot raporu](xyz_r5_l4_20261230.md), 38219b9. Üç arşiv doğrulandı. Çalışan GPU işi yok, tta-xyz-r5-l4-20261230-r1 açık, 498,77 CU ve 2,73 CU/saat. Önceki r2 izni kullanıldı. Bu L4'ün kapatılması için kullanıcı yanıtı bekleniyor. Yeni iş başlatılmadı.

[Run/Inference, 30 Aralık 17.43 UTC] [Hibritin kararları ve koşullu tam veri hesabı](xyz_r5_l4_20261230.md#30-aralık--tam-veri-için-koşullu-tahmin). 675e5a0. Yerel result/preparation/xyz_r5_20261230/ altındaki 20261230T094611Z_xyz_direction5 ve 20261230T110424Z_xyz_factors5. Mevcut şiddet 5 pilotunda 825 bozuk girdi, 80 R5, 17 PCA, 728 dönüşsüz. İki CF30 gözlemine göre doğrudan aktarım +4,50–4,67 / +3,56–4,00 puan. Pilot dışında önceki PCA farkı esas alınır ve yalnız ek hibrit etkisi tam korunursa 0,00 / +4,52 puan. Bu iki varsayımı ayıran ölçüm pilot dışı hibrit eksi PCA. Yeni test yok. Sunucu envanteri 0, bakiye 497,86 CU, önceki atama listelenmiyor. Kapatma işlemi yapılmadı.

[User report/Run, 30 Aralık 18.34 UTC] [Hibrit ×2 filtre ve eksen duyarlılığı](xyz_r5_sensitivity_20261230.md). 8443380 ön kayıt, b8db820 CPU deneyi, a86b325 çerçeve kontrolü. 825 bozuk girdide aynı normaller ve dönüş için sekiz başka koordinat sistemi, 2.232/6.600 ilk karar ve 251/640 son karar değişti. R5 için son açı tavanı tek öneriye dokundu, tavanlı ve tavansız ret. Aynı eğitim pilotunda CPU filtre çiftleri ve açı denetimi yerel result/preparation/xyz_r5_20261230/20261230T183110Z_sensitivity/ altında sürüyor.

[Run, 30 Aralık 18.38 UTC] [Hibrit ×2, k=8 eksi ham](xyz_r5_sensitivity_20261230.md#hibrit-2-için-doğrudan-eşli-deney). 432,65 sn, yaklaşık 845 MiB en yüksek RSS. 880 maske eş, 44 çiftte iki CPU çıkarımı, 836 özdeş girdi, altı çiftte tam tekrar. Tüm filtreli değişen çiftlerde önceki L4 sınıfı eş. ModelNet +21/600, Scan +10/225. Diğer 14 türde sıfır fark. Tüm net kazanım Background. Açılar için ayrı sınama sürüyor.

[Run/Decision, 30 Aralık 18.44 UTC] [Hibrit ×2 ve alternatif eksenler](xyz_r5_sensitivity_20261230.md#aynı-nesneler-ve-alternatif-dönüşler). b8db820, özet 8c72714. 55 eğitim nesnesi, 4 koşul, 739,13 sn, en yüksek RSS 856.096.768 bayt. Aynı büyüklükte yeni eksende 15/55 R5 seçimi değişti. ×2 onaylı 12 örnekte 10 geometrik iyileşme, 2 gerileme ve net +1 doğru. 10°'de iki büyütme de hatayı artırdı. 45°'de 16 iyileşme ve 5 gerileme ile +3 doğru. Filtre ve açı sonuçları bağımsız tez katkısı veya dondurulmuş yeni aday sağlamıyor. [Ham imzalar](evidence/xyz_r5_20261230/sensitivity.sha256). 33/33 test ve örnek hesaplar geçti. Yeni GPU kullanılmadı.

## 30 Aralık 2026 · XYZ sonuçlarının ortak dala aktarımı

[User report/Run] Kullanıcı, eldeki sonuçları ve gerekli kodu `thesis-integration` dalına göndermeyi ve yeni sohbeti kendisi açmak üzere [aynı worktree ve dal için devir metni](plans/xyz_handoff_20261230.md) hazırlamayı istedi. Kaynak `research/xyz-contribution-audit-20261226` üzerinde `6ba7311bdff27f193dde7cb19790ce3b433a3b17`. Önceki kaynak `d55bf51` sonrasındaki [XYZ sonuçları](xyz_session_20261230.md), olumsuz kontroller, deney kodu, testler, özet kanıtlar ve GPU maliyet kuralı seçildi. Hedefin LION çalışması korundu. Eski bağımsız LION devri, geçici aktarım araçları, ham arşivler, ağırlıklar ve önbellekler kapsam dışında kaldı.

[Run] `28e5eee` tabanlı ayrı Git indeksinde 56 CPU testi, 25 SHA-256 dosya denetimi, 96 blok içeren üç L4 raporu, eşli karşılaştırma, filtre ve eksen analizi geçti. 14 doğruluk ve 14 fark kaynak CSV'lerle uyuştu. T4 başlık bağlantıları düzeltildi. 960 yerel bağlantı, kaynak sözdizimi, CSV/JSON yapısı ve Git farkı denetlendi. 19.11 UTC'de [fb3b1ed9dd73a20a17a78c71c8dcde9985f49896](https://github.com/BatuhanOrhon/3DD-TTA/commit/fb3b1ed9dd73a20a17a78c71c8dcde9985f49896) uzak dalda doğrulandı. Yeni GPU çalışması, ayrılmış örnek veya resmî test yok.

[Run] [Devir dosyasındaki komutlar](plans/xyz_handoff_20261230.md#cpu-ile-tekrarlama) bu worktree'de geçti. Önceki gürültü çalışmasının üç testiyle toplam 59/59. Entegrasyon kopyasında yerel yazar kodu yolu eksikken dokuz test dosya bulamadı. Aynı `result/preparation/xyz_joint_classify_20261226/unpacked/official` kaynakları bağlanınca 59/59 geçti. Bu kaynaklar ve eğitim paketleri yerel tekrar için gerekli.

## 1 Ocak 2027 · DRN-PnP iddialarının denetimi

[Code/Run/Inference] [İnceleme](drn_review_20270101.md) ve [yeniden üretim](evidence/drn_review_20270101/README.md). Araştırma tabanı c360e89. İki geliştirme panelinden 3.840 geometri sayımı ve mevcut t60 yüzey kontrolünde 120 CPU zinciri iki kez bayt eş çalıştı. 55 LiDAR girdisinde ilk SCD sonrası 15.157/21.370 kopya ilk temsilcisinden 10⁻⁴ üzerinde uzaklaştı. 55 Cutout girdisi 724 tekil satırla başladı. 738.368 satır-adımda derece 12'yi aşmadı. 59 test ve karşı örnek geçti. Yerel çıktı `result/preparation/drn_review_20270101/`. Önceki tam test sayımları, 31 Aralık tamamlama ve 1 Ocak DDIM eğitim pilotları ayrı sürüm ve protokollerle değerlendirildi. Gürültü ve ileri eş sayısının etkileşimi açık. Üretim, tez referansı ve ayrılmış paneller değişmedi. GPU kullanılmadı.

## 1 Ocak 2027 UTC · 2 Ocak TSİ · DRN-PnP Kaggle sınamaları

[User report/Code/Run] [Ön kayıt](plans/drn_kaggle_20270101.md), [rapor](drn_kaggle_20270101.md), [tekrar ve makbuzlar](evidence/drn_kaggle_20270101/README.md). İlk inceleme 3625eb6 ortak dala gönderildi. Yeni çalışma ağacı ve dal research/drn-kaggle-20270101 bu sürümden açıldı. Kaynak sürümleri abac320, 19df350, 45318b1 ve c5b56d0. Özel T4×2, internet kapalı, beş tamamlanmış sürüm, 262 blok. Ham sonuçlar `result/preparation/drn_kaggle_20270101/{control01,half01,geometry01,transport01,impact01}/raw/`. Girdi imzaları, sınıflandırıcılar, önsel, yerel uzantılar, tüm işlerin çıktı özetleri ve eşli kontroller doğrulandı. Ana pilot 40 + 15 TRAIN, 15 bozulma şiddet 5 ve temiz, B1, sekiz geçiş ve t0, t52 açık ve kapalı. Tohum 20270101 + alan × 100000 + kimlik, ikinci çekim +1000000. Yarı kesim 20261231, 40 + 45 + 32 TRAIN. 10.000 nesne bootstrap. Deneyler keşif düzeyinde.

[Run/Inference] K=8 t52 referansına göre A1 +2,67 [1,25, 4,25] / −2,00 [−4,00, −0,22], A2 −1,83 / −12,44 ve A3 +0,33 / −4,44 puan. İleri eş sınırı, yönlü yarı kesimde H'yi hedefin çok altında iyileştirdi, F'yi 117/117 nesnede kötüleştirdi. 17 girdideki aşma için yalnız yüksek dereceli satırları değiştirmek sınıflandırma doğruluğunu değiştirmedi. Kör maske aynı kararları verdi. Başarı eşiğini geçen birincil kol yok. A4, genişletme ve LION aktarımı devreye girmedi. Üretim, tez referansı, ayrılmış doğrulama ve resmî test değişmedi.

[Code/Run] Ortak dala aktarımın kaynağı `research/drn-kaggle-20270101@d2c14f2`. Deney kodu, testler, ön kayıt, sonuçlar ve sıkıştırılmış kanıtlar seçildi. Hesaba özgü gönderim için `entry.py` ile `pack.py` araştırma dalında kaldı. Ham arşivler, veri ve model ağırlıkları Git kapsamı dışında tutuldu. Ayrı entegrasyon ağacında 64/64 test ve önceki karşı örnek geçti. Özet tabloları yeniden üretildiğinde değişmedi. Beş işin ham tesliminden önceki yeniden üretim de dosya düzeyinde eşleşti.

## 2 Ocak 2027 · Chamfer uzaklıklarıyla gürültünün yerini seçmek

[User report/Paper/Code] Kullanıcı ilk olarak kırpma öncesi nokta uzaklıklarının başlangıçta ve ara adımlarda kullanılmasını önerdi. [Yöntem ve ölçümler](scd_noise_20270102.md), [literatür](scd_noise_literature_20270102.md), [sıralı plan](plans/scd_noise_20270102.md), [tekrar](evidence/scd_noise_20270102/README.md). Taban `00d2f4c`. 31 Aralık TRAIN kararları `result/preparation/xyz_pilot_20261231/reports/20261231T070953Z_paired_controls/`, kaynak `research/xyz-contribution-audit-20261226@1620db6`. K=8 kapalı, üçer B1 çekim, ilk sekizer geliştirme nesnesi, şiddet 5. İleri SCD dışındaki satırlara altı geçişte gürültü veren `n1_tail`, sıfıra göre makro15 düzeyinde −5,56 / +2,50 / +0,28 puan, sabit sayılı sekiz türde −6,25 / 0,00 / −0,52.

[Run] `research/scd-noise-study-20270102`, kayıtlar `fa8fe98`, `7b33e90` ve `7733690`. Yeni CPU ölçümleri `7b33e90`, `060bd9f`, `32d7069`. Ham çıktı `result/preparation/scd_noise_20270102/`. Girdi üretimi [20261219, uid, tür indisi], müdahaleler 20270102 + alan × 1000000 + uid, 3 çekim, 10.000 eşli nesne bootstrap, tohum 20270102. Kör okuyucu, k=8 kapalı, ek satır yok. Nokta tanısında 96 bulut × 2 zaman, 132.704 satır. Impulse'ta t52 en yüksek yaklaşık %5 satırın isabeti ters uzaklık %96,03, ileri %44,95, aynı satır %95,71. Ters ölçü Gaussian ve Uniform'da %25,86 ve %14,27. Bu iki hedef, kırpma ve ölçekleme öncesi en büyük gürültü normlarının yaklaşık %5'i.

[Run/Inference] Tanıdan sonra seçilen 8 + 8 Impulse eğitim nesnesi, t52 poz kararı ve t0, donmuş DGCNN. Tek 52→45 yenilemesi 9 çağrı, R eksi sıfır −4,17 [−12,50, 0,00] / 0,00 [0,00, 0,00] puan. Ayrı t60 ölçümüyle yeniden başlatma 1+9 çağrı, −8,33 [−20,83, 0,00] / 0,00 [0,00, 0,00]. İlk ara adım girişimi skaler boyut uyuşmazlığıyla ilk karar satırından önce durdu, düzeltmeden sonra tam olarak tekrarlandı. Yeniden başlatmada iki örnekte R ve D aynı noktaları farklı sıraladı ve çekim kararı değişti. Sonraki ölçüm ortak satırda aynı Gauss vektörünü koruyacak. D'yi ve rastgele konumu iki alanda da geçmeyen bir yöntem Chamfer'a özgü doğruluk artışı sayılmayacak. Çalışma keşifsel. Üretim, referans, ayrılmış doğrulama ve resmî testler değişmedi. Yeni GPU işi yok.

[Code/Run] Ortak dala aktarım kaynağı `research/scd-noise-study-20270102@b44765b`, taban `00d2f4c`. Deney kararlarının sırasını korumak için altı kayıt birlikte aktarıldı. Literatür, ölçümler, plan, küçük kanıt tabloları, tekrar kodu ve görselleştirme şablonu dahil. Veri içeren yerel HTML, ham girdiler, ağırlıklar, makale kopyaları ve geçici günlükler kapsam dışında. 96 bulutluk tanı ham girdilerden ikinci kez, yerel HTML de şablondan tekrar üretildi ve bayt eşliği sağlandı. Ayrı entegrasyon ağacında 67/67 test geçti. Beş özet tablosu tekrar üretildi ve 55 göreli bağlantı denetlendi.
