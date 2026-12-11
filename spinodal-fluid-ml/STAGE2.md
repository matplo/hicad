# Stage 2: sensitivity gate for PET2 on the injected-clump control

Stage 1 ([RESULTS.md](RESULTS.md)) found OmniLearned PET2 (compact, four kinematic channels, no species, no pair interaction) far less sensitive than
a gradient-boosting model on proton-pair counts on the injected-clump control (5% of the protons moved into one clump of width 0.05 GeV:
AUC 0.573 ± 0.015 vs 0.962 ± 0.006). Stage 2 asks: **is there a PET2 configuration that matches the pair-count baseline?** No physics statement
(two-phase vs Maxwell vs crossover) is made before one does.

## Gate protocol
- Rows: Maxwell samples, ε_sw = 2, detectable view. Label 0 = the sample, label 1 = the same sample with a fraction f of its protons moved into one
  clump of momentum spread σ (`controls.move_protons`, as in stage 1: no particle added or removed, B and Q unchanged).
- Folds: grouped 5-fold by initial state (`sfml.folds`): test fold j, validation fold j+1, training the rest. Training/validation pool
  f ∈ {0.02, 0.05, 0.1, 0.2, 0.4} (2 (original, injected) pairs per sample); every f ∈ {0.01, 0.02, 0.05, 0.1, 0.2} is scored on the held-out fold;
  σ ∈ {0.05, 0.2} GeV. Model selection on the validation loss only.
- **Metric: mean of the per-fold AUCs** (each fold is scored by its own model; out-of-fold scores of different fold models are never pooled).
  Error bar = standard error over folds (per-fold AUCs averaged over seeds first). Optional state bootstrap: `--n-boot`.
- Reference: the pair-count GBDT (and the proton-count GBDT) of stage 1, fitted on exactly the same rows, folds and seeds in every run.
- Negative control: `--control shuffled` permutes training and validation labels; the AUC must be 0.5.
- **Gate criterion: a variant passes if its per-fold mean AUC at f = 0.05, σ = 0.05 GeV is ≥ (pair-count GBDT AUC at the same point) − 0.03.**
  `summarize_stage2.py` prints PASS/fail per variant.

## What was implemented
| piece | file |
|---|---|
| species/charge channels (one-hot p, p̄, π+, π−, K+, K−, other, plus charge; 12 input channels), cloud selection (all / proton / baryon) | `sfml/convert.py` (`to_features_pid`) |
| `SfEventPET` (subclass of omni-wflow's `EventPET`, which is unchanged): pair interaction with **wrapped Δφ**, pair-feature bias, k*-neighbourhoods | `sfml/models.py` |
| variants V0–V5, `--set key=value` overrides | `sfml/variants.py` |
| device-resident training (`--device auto|cpu|cuda`, `--batch`, `--amp`), s/epoch and parameter count | `sfml/learn2.py` |
| gate script, event-cache `prep` | `run_stage2.py` |
| table and figure | `summarize_stage2.py` |
| one-node launcher and job lists | `scripts/stage2_node.sh`, `configs/stage2_gate_jobs.txt`, `configs/stage2_bench_jobs.txt` |
| tests | `tests/test_stage2.py` |

Variants (names are stored in the run JSON together with all flags):
| name | content |
|---|---|
| V0 | stage-1 model, unchanged (tested: same parameters in the same order, same output as `EventPET`) |
| V1 | V0 + species one-hot and charge |
| V2 | V1 + OmniLearned pair interaction (`use_int`, `local_int`) with wrapped azimuth |
| V3 | V2 features on a proton-only cloud (`--set cloud=baryon` for all baryons) |
| V4 | small model (dim 128, depth 8) with the features of `--base` (V1/V2/V3/V5; default V2) |
| V5 | V1 + attention bias from an MLP on (log k*, \|Δy\|, \|Δφ\|, same species) and neighbours chosen by smallest k* (pair relative momentum in the pair rest frame; the "SpinoNet" idea of plan 04) |

**Azimuth pitfall (OmniLearned 0.2.0).** Its `get_dr`/`get_kt`/`get_mass` use the raw difference of the azimuths and its kNN embedding uses Euclidean
coordinates, so nothing wraps φ at ±π. We do not monkeypatch the library: `models.lhc_pair_features` recomputes the same three "lhc" features (log m², log ΔR,
log kT) with Δφ wrapped, and feeds them to the library's own interaction MLPs; the kNN neighbourhood is the periodic one of omni-wflow. Tests: the pair features
(and k*, Δy) are invariant under a common rotation, the library's are not (documented), and the full V2/V3/V5 logits are invariant under common rotations
when the absolute azimuth is not an input (`--set phi_input=none`; the default `periodic` keeps stage 1's sin/cos(φ) embedding and relies on rotation
augmentation, as in stage 1). The m² feature uses 2 sinh²(Δη/2) + 2 sin²(Δφ/2) instead of cosh − cos (identical, no float32 cancellation for close pairs).
Pair features are computed in float64 and outside autocast.

**Differences from `learn.fit` (declared).** Clouds are padded once into one device tensor and augmented on the device (rotation, η flip); the random
particle re-permutation of stage 1 is dropped (the network is permutation-equivariant, tested). Same optimiser, loss, selection, defaults (12 epochs,
patience 3, batch 32, lr 7e-4, 2 rotations at test time). Results are therefore reproducible in distribution, not bitwise, relative to stage 1.

## Running on a GPU node
```bash
export SFML_DATA=<dataset dir with the *.h5 files>   SFML_TAG=<cache name, e.g. e3_central_1000x3_sw2_4>
# 1. benchmark first (~20 min): s/epoch per variant on the full 30 000-sample data, jobs sharing GPUs
scripts/stage2_node.sh configs/stage2_bench_jobs.txt $OUT/bench
python summarize_stage2.py $OUT/bench --bench          # s/epoch, params, peak GPU memory
# 2. the gate (12 jobs: V0-V3, V5, V4 x sigma 0.05, 0.2), resumable
scripts/stage2_node.sh configs/stage2_gate_jobs.txt $OUT/gate
python summarize_stage2.py $OUT/gate --out figures/stage2_gate     # table + AUC-vs-f figure
```
`stage2_node.sh` takes `GPUS` (default: all listed by `nvidia-smi`, else 4), `JOBS_PER_GPU` (default 2), `CORES` (threads per job = CORES / slots) and
`PYTHON`; GPUs are assigned round robin through `CUDA_VISIBLE_DEVICES`; each job line must contain `--name`, and a job is skipped when `OUTDIR/<name>.json`
exists (JSONs are written atomically when a job ends; logs in `OUTDIR/logs`, one DONE/FAIL line per job in `OUTDIR/status.txt`; the event cache is built once
before the jobs start). A single job: `python run_stage2.py gate --variant V3 --sigma 0.05 --data <dir> --device cuda --amp`. Cheap runs: `--states N`,
`--max-samples M`, `--only-folds 0 1`, `--seeds 1`, `--epochs`.
Cost estimate: one gate job ≈ epoch_seconds × 12 epochs × 15 fold-seed models; at 30 000 samples the Maxwell ε_sw = 2 set has 5 000 rows, i.e. ≈ 10× the
smoke runs' events per epoch. Memory: the pair bias holds ≈ batch × N² × 2·dim floats per layer (N ≈ 300 detectable particles; 170 for protons only), hence batch 16 for V4.
**The `--amp` (bf16 autocast) path was exercised on CPU only** (a unit test runs the V2 forward/backward under CPU bf16 autocast); on CUDA it is untested. The bench list
contains a V2 fp32 job for comparison; if `--amp` fails on the GPU drop it.

## Local smoke results (CPU, REDUCED pilot runs; an indication, not the gate result)
Reductions with respect to the gate protocol: pilot data only (500 Maxwell samples from 100 initial states, ε_sw = 2, instead of 5 000 samples from 1 000 states);
**6 epochs** instead of 12 (patience 3 not reached: validation loss was still falling in every run); **1 seed** instead of 3; f ∈ {0.05, 0.2}, σ = 0.05 only; the
5 folds were run. The 100-state pilot gives ~20 states per fold, so per-fold AUCs are noisy (SEM below). V4 was not run as a gate (see timings). Shuffled-label controls: V0 and V3 only, 3 epochs, 1 seed (see below).

AUC (mean of 5 per-fold AUCs ± SEM over folds):
| model | parameters | CPU s/epoch | f = 0.05 | f = 0.2 | gate (f = 0.05) |
|---|---|---|---|---|---|
| pair-count GBDT | - | - | 0.961 ± 0.005 | 0.999 ± 0.000 | reference |
| V0 (stage 1) | 105 304 | 12.6 | 0.546 ± 0.011 | 0.822 ± 0.018 | fail |
| V1 species | 106 336 | 12.6 | 0.543 ± 0.007 | 0.788 ± 0.019 | fail |
| V2 + interaction | 107 044 | 47.7 | 0.743 ± 0.015 | 0.946 ± 0.008 | fail |
| V3 protons + interaction | 107 044 | 19.3 | 0.857 ± 0.020 | 0.940 ± 0.010 | fail |
| V5 k* bias + k* neighbours | 106 916 | 51.3 | 0.731 ± 0.008 | 0.987 ± 0.004 | fail |
| V4-V2 (small) | 2 713 535 | 280.6 (one epoch, timing run) | not run | not run | not run |

![smoke](figures/stage2_smoke_pilot.png)

Reading (provisional, one seed, 6 epochs, 20 states per fold): the species channels alone do nothing (V1 ≈ V0); the pair interaction helps strongly (V2, and V3 most
at f = 0.05, where the proton-only cloud also halves the cost); the explicit k* bias (V5) is best at f = 0.2. No variant reaches the gate (GBDT − 0.03 = 0.931 at f = 0.05) in these
reduced runs, but the gap at f = 0.05 closed from 0.42 (V0) to 0.10 (V3) and the training was not converged, so the gate must be decided on the GPU runs. The
shuffled-label negative control finished after the numbers above were fixed (3 epochs, 1 seed, same rows and folds): V0 PET2 0.503 / 0.555 and V3 PET2 0.557 / 0.733
at f = 0.05 / 0.2, the shuffled GBDTs 0.499 / 0.549 (pair counts) and 0.519 / 0.561 (proton count). **V3 is not at 0.5 for this single seed.** Check: an *untrained* V3
network (seed 1, 2, 3, 4) scores the original vs the f = 0.2 sample with AUC 0.08, 0.93, 0.69, 0.11 — a randomly initialised point-cloud network responds strongly to the
clump, with a seed-dependent sign, and with the same initial seed in all folds a short training on shuffled labels keeps that sign. So the single-seed shuffled control is not
a valid "= 0.5" test for the interaction variants; it is only meaningful averaged over several seeds (the sign is random) — run the shuffled job with `--seeds 1 2 3 4 5`
and report the seed-mean and the per-seed values (the summarizer averages over seeds; per-seed numbers are in the JSON). The signal curves are not affected: the labels fix the sign.
This is a diagnosis from one untrained-model check and one shuffled run, not a tested fix.

CPU timings: the smoke runs shared 16 cores (5 jobs × 3 threads, one epoch = 1 200 training + 400 validation events, ~275 particles per event, 170 for V3).
A separate one-epoch timing batch (6 jobs × 3 threads at once, so more contended) gave V0 31.0, V1 32.0, V2 105.2, V3 51.1, V4-V2 280.6 (batch 16), V5 107.2 s/epoch. Use the GPU bench for planning.

## Tests
`PYTHONPATH=. python -m pytest -q` in this directory: species features, cloud selection, wrap invariance, k* check, V0 ≡ stage-1 model, local embedding vs the library,
forward pass of every variant on CPU, degenerate clouds, rotation invariance of V2/V3/V5, training loop (fp32 and bf16 autocast), the gate script end to end on a pilot subset
(needs `data/pilot_s1`), shuffled control and the summarizer, the launcher with a fake runner (round robin, resume, failure handling), the shipped job lists.


# Stage 2b: physics tasks

## Gate result that unlocks them (GPU, 30 000-sample production dataset, 5 folds x 3 seeds)
At f = 0.05, sigma = 0.05 GeV (injected clump, Maxwell eps_sw = 2) the per-fold mean AUC of the pair-count GBDT is 0.969; PET2 V2 0.962, **V3** (proton-only
cloud + wrapped-azimuth pair interaction) **0.964**, **V5** (k* attention bias) **0.964**, so V2, V3 and V5 pass the gate (>= GBDT - 0.03); V0 and V1 reach
about 0.90 and V4 is worse. A100 time per epoch with `--amp`, two jobs per GPU: V3 7.4 s, V5 12.2 s, V2 15.1 s. The physics tasks therefore use V3 and V5, with
V0 (the stage-1 model) as the reference. A V3 or V5 AUC on a physics task is only interpretable relative to this sensitivity: the network can find a 5% proton
clump of width 0.05 GeV, not necessarily the (unknown) signal of the EoS difference.

## Tasks (`python run_stage2.py physics ...`)
```
python run_stage2.py physics --variant V3 --eos-a two_phase --eos-b maxwell --eps-sw 2 --mode unpaired --data <dataset dir> --device cuda --amp
```
Rows: all samples of EoS a and b at the given eps_sw, detectable view (as stage 1). Class 1 = EoS a. Folds: grouped 5-fold by initial state (`sfml.folds`: all K
samples and both EoS of a state are in the same fold; test fold j, validation fold j+1, training the rest); the same rows and folds for every variant and for the baselines.
**Metric: mean of the per-fold AUCs, +- standard error over folds (per-fold values averaged over seeds first); out-of-fold scores of different fold models are never pooled.**

| mode | task | baselines on the same rows |
|---|---|---|
| `unpaired` | per-sample binary classification a vs b | GBDTs on the pair-count features (9), the proton count (1), and a 25-feature summary set (`baselines.features_ext`: species counts, net B and Q, mean pT, rapidity widths, proton pair counts, same-sign pion pair counts) |
| `paired` | Siamese diagnostic of stage 1: two samples of the same initial state, which one is EoS a? The same network scores both clouds, pair logit s(first) - s(second) (antisymmetric); up to 10 pairs per state for training/validation, all K x K pairs for testing | logistic regressions on feature differences (pair counts, proton count, summary) |

The 25-feature summary set is **not** the 31-feature set of the production campaign (its definition is not in this repository); replace `features_ext` if that
set is made available.

### Outputs per run (`<name>.json`, `<name>_scores.npz`)
1. **Accuracy vs N events** (unpaired only). Per test fold, tuples of N samples of the same class from N *different* initial states of that fold (one random sample per
   state; 2000 random tuples per class and fold; N = 1 uses every sample) are scored by the **sum of the per-sample logits** s = logit_1 - logit_0; AUC and balanced
   accuracy (sign of the sum) for N in {1, 2, 5, 10, 20, 50}, per fold. **Assumptions:** events are independent given the class (so log-likelihood ratios add), and the
   network logit is an LLR-like calibrated score (balanced cross entropy; not tested, no recalibration is applied). N is n/a where a test fold has fewer than N
   initial states (the pilot has ~20 per fold; production ~200). Tuples of different draws share events, so the points of the curve are not independent.
   The same combination is applied to the GBDT scores (decision function). The paired mode has no per-event calibrated score and has no N curve.
2. **Score vs truth** (unpaired): per fold, Spearman correlation of the score with `truth_enh7` (fluid-level N = 7 moment enhancement) within each class, and the AUC of
   the class-a samples in quantile bins of their own truth against all class-b samples (and the reverse), plus pooled-truth bins with class counts. If the network picks up
   the clumping, the AUC rises with the truth bin. Paired: Spearman of the pair logit with truth(first) - truth(second). **`truth_*` is never an input**: it is
   read into `meta` only for these statistics (`sfml/io.py`); a test permutes the truth column of the cache and checks that all scores are unchanged.
3. **Controls.** `--control shuffled`: training and validation labels permuted (use `--seeds 1 2 3 4 5` and average, see the gate section: one seed need not give 0.5). 
   `--control parity` (`--eos-a maxwell --eos-b maxwell`, any EoS): the data contain **no independent same-EoS split** (every unit is one fluid run resampled K times),
   so the label is the parity of the sample index within one EoS. This is a label-null control of the pipeline (folds, scoring, N-combination, truth statistics); its
   limitation: the two "classes" are resamplings of the same fluid run of the same initial state, so it cannot probe run-to-run fluctuations of the fluid, and for odd K
   the classes are imbalanced (K = 5: 3 : 2).

### Job list, launcher, summary
`configs/stage2b_physics_jobs.txt`: 29 jobs for one 4-GPU node (2 jobs per GPU): the three EoS pairs x eps_sw {4, 2} x {V3, V5} x {unpaired, paired}, V0 unpaired for
two_phase vs maxwell at eps_sw 2, shuffled-label controls (V3, unpaired, eps_sw 2, 5 seeds) for the three pairs, one parity control. Order: two_phase vs maxwell with V3 first.
**Estimated cost 1.5 node-hours** (11.8 slot-hours / 8 slots; `scripts/estimate_node_hours.py`): from the gate s/epoch above, unpaired = 0.5 x and paired = 1.0 x the events
per epoch of a gate job, 12 epochs x 5 folds x seeds, +15% overhead; V0 assumed as costly as V3; early stopping makes this an upper estimate.
```
SFML_DATA=<dataset dir> SFML_TAG=<name> scripts/stage2_node.sh configs/stage2b_physics_jobs.txt $OUT/physics
python summarize_stage2.py $OUT/physics --out figures/stage2b_physics   # .md tables + _auc.png, _nevents.png, _truth.png
```
The launcher now takes an optional first word per job line (`gate` or `physics`, default `gate`), and **locks the output directory**: `OUTDIR/.lock` holds "PID HOST";
a second launch refuses (exit 3) while that PID is alive or when the lock was written on another host (liveness unknowable: remove the lock by hand if you are sure);
a stale lock (dead PID, same host) is replaced; the lock is removed on exit and on TERM/INT. The summarizer's figure legends now list the curves of every panel (the gate
figure used the last panel only).

## Local checks
Unit tests only (`PYTHONPATH=. python -m pytest -q tests`; the end-to-end tests use 1 epoch and few states of the pilot): N-event combination, truth statistics,
antisymmetric Siamese training, the physics runs (unpaired, paired, parity, shuffled), fold grouping, identical rows for every variant, truth never an input,
summaries and legends, launcher lock (concurrent launch, stale lock, foreign-host lock, cleanup on failure and TERM), the real runner through the launcher on one physics line,
the shipped job list. **No local training smoke was run, by design**; the first real check is a short run on the GPU node.
