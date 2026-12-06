# Stage 1 results: pipeline, controls and paired diagnostic on the pilot (S1)

Data: pilot S1, 3 A GeV central Pb+Pb, 100 initial states × {two-phase, Maxwell, crossover} × ε_sw ∈ {2, 3, 4} ε_s, K = 5 samples per unit
(4 500 samples). Stage 1 uses ε_sw = 2 and 4. Model: omni-wflow's compact PET2 (`EventPET`, installed OmniLearned 0.2.0 PET2 components,
32-dim embeddings, two body blocks, one head block, four heads, five neighbours, periodic φ adapter), trained from scratch on CPU.

## Summary
- **Pipeline works and the negative control passes.** With shuffled training labels every classifier gives AUC 0.494–0.508 (fold SEM 0.013–0.026).
- **Positive control (protons moved into a clump, no particles added) is detected, but PET2 is less sensitive than a proton-pair-count
  baseline.** Detectable view, ε_sw = 2, clump spread σ = 0.05 GeV: moving 5% of the protons (≈ 9 protons) gives AUC 0.573 ± 0.015 ± 0.028
  for PET2 and 0.962 ± 0.006 for gradient boosting on counts + pp pair counts; PET2 needs f ≈ 0.2 (≈ 37 protons) for AUC 0.88. For a broader
  clump (σ = 0.2 GeV) the two are closer (f = 0.1: PET2 0.618 ± 0.019, pairs 0.658 ± 0.014). A proton-count-only model stays at 0.49–0.64:
  the moved protons change only the acceptance, not the content.
- **Unpaired two-phase vs Maxwell and the paired diagnostic are at chance** for PET2 and for both baselines (all AUCs 0.456–0.535, each within
  about 2 standard errors of 0.5). With 100 initial states the resolution is ≈ 0.02–0.04 in AUC per task, so effects at the level the
  positive control reaches for f ≲ 0.05 cannot be excluded.
- In the tasks without a learnable signal PET2 collapses to a constant output (validation loss ln 2 = 0.693; accuracy exactly 0.500); the
  AUC is then the ranking of nearly identical scores. This is the expected behaviour, not a failure, but it means PET2 extracted nothing.

## What was run
All commands from `spinodal-fluid-ml/` with `PYTHONPATH=.` (Python 3.11, torch 2.14, omnilearned 0.2.0, scikit-learn 1.9, CPU only):
```
python -m pytest -q tests                                   # 10 tests pass
python run_stage1.py <task> [options] --threads N --out runs/stage1     # one line per job: configs/stage1_jobs.txt, configs/stage1_jobs_b.txt
python summarize_stage1.py --runs runs/stage1 --figures figures > runs/stage1/tables.md
```
Common settings (defaults of `run_stage1.py` / `sfml.learn.DEFAULT`): representation `ideal` (η, φ, log p_T, log E; true energy, so the mass
is implicitly visible), compact PET2, AdamW lr 7e-4, batch 32, at most 12 epochs, early stopping on the validation loss (patience 3),
augmentation by common azimuthal rotation, η → −η and particle-order shuffling, scoring averaged over 2 rotations. Grouped 5-fold by
`state_id` (fold seed 0): test fold j (20 states), validation fold j+1 (20 states), training the other 60 states. Training seeds 1, 2, 3.
Model inputs never contain `origin`, `truth_*`, `state_id`, `sample`, `seed`, `unit` or the stored order (`origin` is not even loaded).

Tasks:
- `shuffled` / `unpaired`: one sample per input, two-phase vs Maxwell, 1 000 samples per ε_sw. `shuffled` permutes training and validation
  labels and is evaluated against the true labels.
- `paired`: Siamese input, both samples of a pair from the same initial state (two-phase and Maxwell, or two-phase and crossover), in random
  order; the shared network scores each sample and the pair logit is the score difference (antisymmetric, so the order carries no
  information). Training/validation: 10 random of the 25 (two-phase, partner) combinations per state; test: all 25 per state (2 500 pairs).
  Baseline: logistic regression without intercept on the standardised difference of the baseline features.
- `inject`: the 500 Maxwell samples per ε_sw vs the same samples after `sfml.controls.move_protons`: round(f·N_p) protons of the full
  sample are moved into k = 1 clump that moves with the velocity of one of its members, with an isotropic Gaussian momentum spread σ per
  component in the clump frame; particle content, B and Q are unchanged (checked). The detectable view is applied after moving. One pooled
  classifier per (σ, ε_sw, view), trained with two (original, moved) pairs per sample at distinct f ∈ {0.02, 0.05, 0.1, 0.2, 0.4}, evaluated
  at each f ∈ {0.01, …, 0.4}.
- Baselines (ideal PID, `sfml.baselines`): `proton count` = N_p in the view; `counts + pp pairs` = N, N_p, N_p̄, N_π+, N_π− and the numbers of
  proton pairs with q_inv < 0.05, 0.1, 0.2, 0.4 GeV; histogram gradient boosting (60 iterations, 7 leaves), fitted on the training folds.

Uncertainties: the AUC is the mean of the five per-fold AUCs (each test fold is scored by its own model); "± a" is the standard error over
the five folds (mean over seeds), "± b" the standard deviation over training seeds (when > 1 seed), "boot" a bootstrap of initial states
within folds (500 replicates; available for batch B). Accuracies are pooled over folds with a bootstrap over initial states. The
gradient-boosting baselines are deterministic, so their seed spread is 0 in the unpaired tasks.

Compute: ≈ 1.8 h wall-clock in two batches on one 16-core machine (six jobs in parallel, 2–3 threads each); the sum of job wall times is
≈ 4.9 h for the retained runs (plus ≈ 2 h of discarded injection runs, see below), i.e. roughly 15–20 core-hours in total (estimate from
allotted threads, not measured).

## Results
### Negative control: shuffled training labels (two-phase vs Maxwell)

| view | eps_sw | vs | classifier | AUC: mean of folds ± fold SEM [± seed sd] | accuracy ± boot | inputs (n) | seeds | epochs run |
|---|---|---|---|---|---|---|---|---|
| detectable | 2 | maxwell | PET2 (compact) | 0.494 ± 0.026 ± 0.007 | 0.500 ± 0.000 | 1000 | 3 | 4-11 |
| detectable | 2 | maxwell | counts + pp pairs (GBDT) | 0.502 ± 0.023 ± 0.018 | 0.498 ± 0.016 | 1000 | 3 | - |
| detectable | 2 | maxwell | proton count (GBDT) | 0.505 ± 0.019 ± 0.020 | 0.500 ± 0.015 | 1000 | 3 | - |
| detectable | 4 | maxwell | PET2 (compact) | 0.498 ± 0.013 ± 0.005 | 0.499 ± 0.001 | 1000 | 3 | 4-12 |
| detectable | 4 | maxwell | counts + pp pairs (GBDT) | 0.497 ± 0.016 ± 0.014 | 0.504 ± 0.014 | 1000 | 3 | - |
| detectable | 4 | maxwell | proton count (GBDT) | 0.508 ± 0.018 ± 0.013 | 0.507 ± 0.016 | 1000 | 3 | - |

### Unpaired: two-phase vs Maxwell, one sample per input

| view | eps_sw | vs | classifier | AUC: mean of folds ± fold SEM [± seed sd] | accuracy ± boot | inputs (n) | seeds | epochs run |
|---|---|---|---|---|---|---|---|---|
| detectable | 2 | maxwell | PET2 (compact) | 0.505 ± 0.031 ± 0.008 | 0.500 ± 0.000 | 1000 | 3 | 4-10 |
| detectable | 2 | maxwell | counts + pp pairs (GBDT) | 0.483 ± 0.013 ± 0.000 | 0.495 ± 0.014 | 1000 | 3 | - |
| detectable | 2 | maxwell | proton count (GBDT) | 0.485 ± 0.020 ± 0.000 | 0.488 ± 0.015 | 1000 | 3 | - |
| detectable | 4 | maxwell | PET2 (compact) | 0.521 ± 0.017 ± 0.018 | 0.502 ± 0.001 | 1000 | 3 | 4-11 |
| detectable | 4 | maxwell | counts + pp pairs (GBDT) | 0.494 ± 0.011 ± 0.000 | 0.500 ± 0.015 | 1000 | 3 | - |
| detectable | 4 | maxwell | proton count (GBDT) | 0.495 ± 0.009 ± 0.000 | 0.502 ± 0.014 | 1000 | 3 | - |
| all | 2 | maxwell | PET2 (compact) | 0.486 ± 0.014 (boot 0.016) | 0.500 ± 0.000 | 1000 | 1 | 4-8 |
| all | 2 | maxwell | counts + pp pairs (GBDT) | 0.469 ± 0.020 (boot 0.019) | 0.480 ± 0.016 | 1000 | 1 | - |
| all | 2 | maxwell | proton count (GBDT) | 0.503 ± 0.017 (boot 0.018) | 0.513 ± 0.016 | 1000 | 1 | - |

### Paired diagnostic: two samples of one initial state, which one is two-phase?

| view | eps_sw | vs | classifier | AUC: mean of folds ± fold SEM [± seed sd] | accuracy ± boot | inputs (n) | seeds | epochs run |
|---|---|---|---|---|---|---|---|---|
| detectable | 2 | crossover | PET2 (compact) | 0.474 ± 0.028 ± 0.012 | 0.493 ± 0.019 | 2500 | 3 | 4-11 |
| detectable | 2 | crossover | counts + pp pairs (logistic, difference) | 0.456 ± 0.022 ± 0.005 | 0.478 ± 0.020 | 2500 | 3 | - |
| detectable | 2 | crossover | proton count (logistic, difference) | 0.465 ± 0.027 ± 0.027 | 0.477 ± 0.019 | 2500 | 3 | - |
| detectable | 2 | maxwell | PET2 (compact) | 0.475 ± 0.036 ± 0.008 | 0.479 ± 0.019 | 2500 | 3 | 4-11 |
| detectable | 2 | maxwell | counts + pp pairs (logistic, difference) | 0.509 ± 0.020 ± 0.005 | 0.514 ± 0.020 | 2500 | 3 | - |
| detectable | 2 | maxwell | proton count (logistic, difference) | 0.461 ± 0.028 ± 0.020 | 0.480 ± 0.021 | 2500 | 3 | - |
| detectable | 4 | crossover | PET2 (compact) | 0.528 ± 0.032 | 0.518 ± 0.020 | 2500 | 1 | 4-12 |
| detectable | 4 | crossover | counts + pp pairs (logistic, difference) | 0.515 ± 0.023 | 0.512 ± 0.022 | 2500 | 1 | - |
| detectable | 4 | crossover | proton count (logistic, difference) | 0.491 ± 0.015 | 0.484 ± 0.020 | 2500 | 1 | - |
| detectable | 4 | maxwell | PET2 (compact) | 0.535 ± 0.038 | 0.529 ± 0.019 | 2500 | 1 | 4-12 |
| detectable | 4 | maxwell | counts + pp pairs (logistic, difference) | 0.509 ± 0.028 | 0.505 ± 0.020 | 2500 | 1 | - |
| detectable | 4 | maxwell | proton count (logistic, difference) | 0.523 ± 0.020 | 0.518 ± 0.017 | 2500 | 1 | - |

### Positive control: Maxwell samples vs the same samples with a fraction f of the protons moved into one clump

**view detectable, eps_sw 2, sigma 0.05 GeV, k = 1** (500 Maxwell samples, 3 seed(s); mean moved protons per sample: f=0.01: 2.0, f=0.02: 3.9, f=0.05: 9.2, f=0.1: 18.5, f=0.2: 37.0, f=0.4: 74.0)

| classifier (AUC: mean of folds ± fold SEM [± seed sd]) | f = 0.01 | f = 0.02 | f = 0.05 | f = 0.1 | f = 0.2 | f = 0.4 |
|---|---|---|---|---|---|---|
| PET2 (compact) | 0.503 ± 0.003 ± 0.002 | 0.521 ± 0.007 ± 0.014 | 0.573 ± 0.015 ± 0.028 | 0.685 ± 0.027 ± 0.052 | 0.882 ± 0.030 ± 0.029 | 0.945 ± 0.014 ± 0.025 |
| counts + pp pairs (GBDT) | 0.517 ± 0.006 ± 0.005 | 0.650 ± 0.013 ± 0.011 | 0.962 ± 0.006 ± 0.001 | 0.989 ± 0.002 ± 0.001 | 0.999 ± 0.000 ± 0.000 | 1.000 ± 0.000 ± 0.000 |
| proton count (GBDT) | 0.491 ± 0.005 ± 0.003 | 0.504 ± 0.008 ± 0.008 | 0.489 ± 0.011 ± 0.008 | 0.521 ± 0.019 ± 0.004 | 0.576 ± 0.014 ± 0.003 | 0.641 ± 0.014 ± 0.003 |

**view detectable, eps_sw 2, sigma 0.2 GeV, k = 1** (500 Maxwell samples, 3 seed(s); mean moved protons per sample: f=0.01: 2.0, f=0.02: 3.9, f=0.05: 9.2, f=0.1: 18.5, f=0.2: 37.0, f=0.4: 74.0)

| classifier (AUC: mean of folds ± fold SEM [± seed sd]) | f = 0.01 | f = 0.02 | f = 0.05 | f = 0.1 | f = 0.2 | f = 0.4 |
|---|---|---|---|---|---|---|
| PET2 (compact) | 0.503 ± 0.003 ± 0.001 | 0.503 ± 0.005 ± 0.003 | 0.539 ± 0.011 ± 0.004 | 0.618 ± 0.019 ± 0.009 | 0.781 ± 0.038 ± 0.025 | 0.906 ± 0.026 ± 0.037 |
| counts + pp pairs (GBDT) | 0.497 ± 0.006 ± 0.002 | 0.506 ± 0.009 ± 0.005 | 0.522 ± 0.013 ± 0.008 | 0.658 ± 0.014 ± 0.001 | 0.943 ± 0.005 ± 0.002 | 0.998 ± 0.001 ± 0.001 |
| proton count (GBDT) | 0.497 ± 0.011 ± 0.003 | 0.492 ± 0.010 ± 0.009 | 0.496 ± 0.018 ± 0.010 | 0.505 ± 0.015 ± 0.002 | 0.545 ± 0.021 ± 0.006 | 0.602 ± 0.018 ± 0.008 |

**view detectable, eps_sw 4, sigma 0.05 GeV, k = 1** (500 Maxwell samples, 3 seed(s); mean moved protons per sample: f=0.01: 2.0, f=0.02: 3.8, f=0.05: 9.1, f=0.1: 18.3, f=0.2: 36.6, f=0.4: 73.1)

| classifier (AUC: mean of folds ± fold SEM [± seed sd]) | f = 0.01 | f = 0.02 | f = 0.05 | f = 0.1 | f = 0.2 | f = 0.4 |
|---|---|---|---|---|---|---|
| PET2 (compact) | 0.501 ± 0.002 ± 0.001 | 0.515 ± 0.008 ± 0.002 | 0.576 ± 0.013 ± 0.007 | 0.729 ± 0.023 ± 0.027 | 0.912 ± 0.025 ± 0.027 | 0.972 ± 0.012 ± 0.012 |
| counts + pp pairs (GBDT) | 0.523 ± 0.005 ± 0.002 | 0.640 ± 0.007 ± 0.006 | 0.958 ± 0.005 ± 0.001 | 0.991 ± 0.002 ± 0.001 | 0.997 ± 0.001 ± 0.001 | 0.999 ± 0.001 ± 0.000 |
| proton count (GBDT) | 0.495 ± 0.003 ± 0.001 | 0.495 ± 0.004 ± 0.006 | 0.520 ± 0.013 ± 0.005 | 0.518 ± 0.011 ± 0.007 | 0.566 ± 0.020 ± 0.007 | 0.604 ± 0.013 ± 0.006 |

**view detectable, eps_sw 4, sigma 0.2 GeV, k = 1** (500 Maxwell samples, 1 seed(s); mean moved protons per sample: f=0.01: 2.0, f=0.02: 3.8, f=0.05: 9.1, f=0.1: 18.3, f=0.2: 36.6, f=0.4: 73.1)

| classifier (AUC: mean of folds ± fold SEM [± seed sd]) | f = 0.01 | f = 0.02 | f = 0.05 | f = 0.1 | f = 0.2 | f = 0.4 |
|---|---|---|---|---|---|---|
| PET2 (compact) | 0.507 ± 0.002 | 0.507 ± 0.006 | 0.535 ± 0.007 | 0.593 ± 0.021 | 0.741 ± 0.020 | 0.897 ± 0.013 |
| counts + pp pairs (GBDT) | 0.495 ± 0.011 | 0.496 ± 0.009 | 0.523 ± 0.018 | 0.578 ± 0.009 | 0.899 ± 0.005 | 0.997 ± 0.001 |
| proton count (GBDT) | 0.508 ± 0.003 | 0.508 ± 0.004 | 0.525 ± 0.010 | 0.510 ± 0.012 | 0.542 ± 0.014 | 0.590 ± 0.027 |

**view all, eps_sw 2, sigma 0.05 GeV, k = 1** (500 Maxwell samples, 1 seed(s); mean moved protons per sample: f=0.01: 2.0, f=0.02: 3.9, f=0.05: 9.2, f=0.1: 18.5, f=0.2: 37.0, f=0.4: 74.0)

| classifier (AUC: mean of folds ± fold SEM [± seed sd]) | f = 0.01 | f = 0.02 | f = 0.05 | f = 0.1 | f = 0.2 | f = 0.4 |
|---|---|---|---|---|---|---|
| PET2 (compact) | 0.501 ± 0.001 | 0.504 ± 0.004 | 0.522 ± 0.009 | 0.565 ± 0.016 | 0.729 ± 0.019 | 0.871 ± 0.017 |
| counts + pp pairs (GBDT) | 0.519 ± 0.006 | 0.667 ± 0.009 | 0.988 ± 0.006 | 0.999 ± 0.001 | 0.999 ± 0.001 | 0.999 ± 0.001 |
| proton count (GBDT) | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |

## Figures
![Injected-clump control](figures/stage1_injected_clump_auc.png)

*Figure 1.* Injected-clump control, detectable view: AUC (original vs moved sample) as a function of the fraction f of protons moved into one
clump, for clump momentum spread σ = 0.05 and 0.2 GeV and ε_sw = 2 and 4. Points: mean of five grouped folds (500 Maxwell samples, 100
initial states); error bars: fold SEM or within-fold bootstrap (larger of the two) and seed spread in quadrature. ε_sw = 4, σ = 0.2 GeV has one
seed.

![Controls and tasks](figures/stage1_controls_summary.png)

*Figure 2.* Shuffled-label control, unpaired two-phase (2φ) vs Maxwell (M) and the paired diagnostic (2φ vs M, 2φ vs crossover X), for PET2 and
the two baselines (in the paired task the baselines are logistic regressions on feature differences). Error bars as in Fig. 1.

## Interpretation
1. The data path is sound: particle counts, B and Q agree with the event table, folds never share an initial state, and a model trained on
   shuffled labels gives chance. Nothing leaks from the stored order or the bookkeeping columns.
2. The positive control sets the sensitivity scale of this set-up. A compact PET2 trained from scratch on 60 initial states (300 Maxwell
   samples) needs up to ≈ 5 times more clumped protons than a gradient-boosting model on proton-pair counts to reach the same AUC for a tight
   clump, and is comparable to ≈ 1.5 times worse for a broad one (σ = 0.2 GeV); for a
   tight clump (σ = 0.05 GeV) the pair counts find f = 0.05 almost perfectly (0.96), PET2 only at the 0.57 level. PET2 does learn momentum-space
   correlations (it beats the proton-count model in every configuration at f ≥ 0.1), but with this training size and no pair features it is not
   the most sensitive tool. The control does not depend strongly on ε_sw (it only uses Maxwell samples as the background).
3. The equations of state are not separated per sample in the detectable view, with or without pairing to the same initial state, and
   not by the proton-pair-count model either. In particular the paired diagnostic, which removes the initial-state fluctuations, is at
   chance (PET2 0.474–0.535). With the pilot statistics this means: if information exists, it is smaller than what moving ≈ 5% of the protons
   into one tight clump produces for PET2 (AUC ≈ 0.57), or than ≈ 2% for the pair-count model (AUC ≈ 0.65).
4. The full view ("all", one seed, ε_sw = 2) does not change the picture for the unpaired task (PET2 0.486 ± 0.014). For the moved protons the
   pair-count model gains (f = 0.05: 0.988 vs 0.962), PET2 does not (0.522 vs 0.573), probably because the larger point cloud (≈ 620 particles,
   most of them pions and neutrons) dilutes its five-neighbour (η, φ) neighbourhoods.

## Deviations from the requested scope (declared)
- View `all`: run only for unpaired two-phase vs Maxwell and the injected clump (σ = 0.05 GeV), ε_sw = 2, one seed. Shuffled, paired and
  ε_sw = 4 in the full view were not run (cost: the full view is ≈ 2× slower).
- ε_sw = 4: paired (vs Maxwell and vs crossover) and injected clump with σ = 0.2 GeV have one training seed instead of three.
- Injected clump: one clump (k = 1), σ ∈ {0.05, 0.2} GeV, six f values; one pooled classifier per configuration, no per-f specialists.
- Paired task: training and validation use 10 of the 25 sample combinations per initial state (test: all 25), to halve the cost.
- Not done in stage 1: unpaired two-phase vs crossover, Maxwell-vs-crossover control, Maxwell-vs-Maxwell control (needs independent fluid
  runs of the same states; the K samples of one unit share a fluid run), regression of `truth_enh7`, accuracy vs number of combined events,
  the 31-feature baseline and factorial moments, the `track`/`pid` representations, interaction features, pretrained weights, ε_sw = 3.
- Metric change during the campaign: the first version pooled the out-of-fold scores of the five fold models into one AUC. Because each fold
  model has its own score offset, the pooled AUC is diluted toward 0.5 (for PET2 in a one-epoch test: 0.688 pooled vs 0.838 per fold). All
  numbers here are per-fold means. The injection runs were therefore repeated (batch B, which also saves the out-of-fold scores as `.npz`
  and bootstraps initial states within folds); the first injection runs were discarded. The unpaired, shuffled and paired runs (batch A) were
  not repeated: their JSON files contain the per-fold AUCs, from which the tables are computed, with the fold SEM as uncertainty (no
  within-fold bootstrap, no saved scores). Their `auc` field is the pooled value and should not be used.
- Compute exceeded "a few hours" if counted in core-hours (≈ 15–20 core-hours including the discarded runs); wall-clock ≈ 1.8 h.

## What stage 2 (production dataset, 1 000 initial states, ε_sw ∈ {2, 4}, 30 000 samples) should do
1. Use the same code (`run_stage1.py` with `--data` pointing to the production files and `--tag e3_central_1000x3_sw2_4`) with grouped 5-fold
   (or the stored hash split for a final test) and per-fold metrics; 10× more training states should reduce the AUC uncertainty to
   ≈ 0.007–0.01 per task.
2. First repeat the injected-clump curve: it measures how PET2's sensitivity scales with the number of training states. Gate: no EoS
   statement from PET2 until it is at least as sensitive as the pair-count model on this control.
3. Make PET2 see pairs: OmniLearned's interaction features (`use_int`, `local_int`, plan 05, O2/O3), a neighbourhood in 3-momentum (or
   relative momentum q) instead of (η, φ), and the species channel (`pid` representation); compare from-scratch and pretrained (`pretrain_s`)
   on GPU with the `small` configuration. Keep the compact model as the reference.
4. Then the physics tasks: paired diagnostic (two-phase vs Maxwell and vs crossover) per ε_sw and view, unpaired tasks, Maxwell-vs-crossover
   as a control, the 31-feature and factorial-moment baselines, accuracy vs the number of combined events, Spearman correlation of the score
   with `truth_enh7` within the two-phase class.
5. Ask the production side for (a) independent fluid runs of the same states for a Maxwell-vs-Maxwell control and (b) emission positions
   (coordinate-space positive control) and afterburner stages, to locate where between the fluid and the final state the clumping is lost.
6. Calibrate the injected-clump scale against the fluid: estimate what f and σ the measured fluid clumping (`truth_enh7`) corresponds to, so
   that "not separated" can be turned into a statement about the physics.
