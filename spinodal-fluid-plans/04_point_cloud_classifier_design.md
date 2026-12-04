# Handover: an all-particle event classifier for spinodal clumping (design, implementation, tests)

*Written 2026-12-03. Audience: an agent who implements and tests the network on the existing data. Read first: project journal ch. 06 (plan), ch. 10 (baseline
classifier: chance), the 2026-12-03 status report, and `05_omnilearned_test_plan.md` (the same protocol, Sect. 2 here, applies to both networks).*

**Repository rule:** classifier/analysis code does **not** go into the generator repository (github.com/matplo/spinodal-fluid). Use a separate
repository (proposal: a new private repo `spinodal-fluid-ml`; ask the user) or `analysis/` of the private project journal. The generator's HDF5 files are the interface.

## 1. What the network must be able to see
- **Where the signal is in the fluid:** baryon-density clumps (two-phase EoS) vs smooth matter (Maxwell, crossover). Pilot S1: median N = 7 moment
  enhancement 2.7–3.4× higher for two-phase.
- **How it can reach the final state:** a clump is a local baryon excess moving with one collective velocity. At particlisation its protons get that
  velocity plus a thermal spread (T ≈ 100–140 MeV at the surface, comparable to the velocity differences), then SMASH rescatters them.
  The signal is therefore expected in **multi-proton correlations in velocity space** (groups of protons with similar rapidity and transverse velocity),
  possibly with an excess of baryons relative to pions in such groups — not in single-particle spectra or yields (pilot: identical within 0.6%).
- Pair counts at small k* were tested and are blind (ch. 10). Higher-order groupings (3+ protons), their event-by-event fluctuation and
  baryon–pion composition are not yet tested. A network that sees all particles and their pairwise relations can test them jointly.
- Prior results to keep in view: arXiv:1906.06562 (same fluid model, Cooper–Frye + decays, no afterburner): coordinate space ≈ 95%, momentum space
  52–54% with ≈ 1.2·10⁵ training events. arXiv:2107.05590 (UrQMD + hydro EoS, CBM): crossover vs first order 77% per event, 99.5% when 20 events
  are combined. **Our pilot has 4 500 samples from only 100 initial states — far too few to train a network; see Sect. 5.**

## 2. Common evaluation protocol (both networks, all tasks)
1. **Tasks:** binary per EoS pair — (b) two-phase vs Maxwell, (a) two-phase vs crossover, and Maxwell vs crossover as a control; separately per ε_sw
   (2, 3, 4 ε_s), per afterburner stage, per view (`detectable`: all species except n, n̄ and π⁰, with |y| < 1, 0.05 < p_T < 3 GeV, as defined in the generator's `dataset.py`; `all`: every particle, an upper bound).
2. **Splits by initial state only.** All samples of one initial state, under every EoS, are in the same fold. With few states use grouped k-fold
   (k = 5); with ≥ 2 000 states use the dataset's train/val/test hash split. Report mean ± standard error over folds or a bootstrap over initial states.
3. **No truth leakage in the inputs:** never feed `origin`, `truth_*`, `state_id`, `sample`, `seed`, `eos_*`; shuffle particle order inside every
   event (the stored order has thermal particles first and the corona appended); check that B_net, Q_net are identical across classes.
4. **Negative controls (must give 50%):** label permutation; Maxwell vs Maxwell from independent fluid runs of the same states; a multiplicity-only model.
5. **Positive controls (must give > 50%, sets the sensitivity scale):**
   - coordinate space: particle emission positions (x, y, z, t) instead of momenta — expected high (cf. ≈ 95%); needs positions in the dataset (Sect. 5);
   - fluid truth: regression of `truth_enh7` from the point cloud (does the score track clumping at all?);
   - injected signal: take Maxwell samples, move a fraction f of the protons into k groups with a common velocity and thermal spread σ; scan f and σ to
     obtain the minimum detectable clustering.
6. **Metrics:** accuracy and ROC AUC per event; **accuracy versus number of events N combined** (N = 1, 5, 10, 20, 50; sum of per-event log-likelihood
   ratios from calibrated scores, or an event-set model, Sect. 3.4); correlation (Spearman) of the two-phase score with `truth_enh7` within the two-phase class.
7. **Interpretable baselines alongside:** the 31-feature gradient boosting of ch. 10; scaled factorial moments F₂–F₄ of the proton number in
   (y, p_x, p_y) cells versus cell size (intermittency analysis, standard for density fluctuations), event-by-event; their own classifier.

## 3. Proposed architecture: pair-aware point-cloud transformer ("SpinoNet", working name)
### 3.1 Inputs per particle i (rotation-invariant for central events)
`y_i`, `log p_T,i`, `β_T,i = p_T/m_T`, `log E_i`, species embedding (p, p̄, n, n̄, π⁺, π⁻, π⁰, K⁺, K⁻, K⁰, Λ/Σ, other; 8–16 dims), charge, baryon number.
The azimuth φ enters **only through pair differences**, which makes the model exactly invariant under rotations about the beam axis (central events);
y → −y is a symmetry of symmetric collisions → random flip augmentation. For non-central collisions later: add φ relative to an estimated event plane.
### 3.2 Pair features U_ij (the physics channel)
`ln k*_ij` (pair-rest-frame relative momentum), `Δy_ij`, wrapped `Δφ_ij` as (sin, cos), `ln |Δβ_T|`, relative velocity `|v_i − v_j|` (Lorentz-invariant
form `sqrt(1 − 1/(u_i·u_j)²)`), `ln m_ij`, flags same species / both baryons / opposite charge. Computed on the fly on the GPU.
### 3.3 Network
- particle embedding: MLP (in → 64 → 64), GELU, layer norm;
- L = 4 attention blocks (d = 64, 4 heads) in the Particle-Transformer form: attention logits get an additive bias `B_ij = MLP(U_ij)` per head
  (pair MLP 3 layers, width 32), so pair correlations act directly;
- 2 class-attention blocks with a learned class token → event embedding (64);
- head: MLP → 1 logit (binary task) or K logits; optional auxiliary head regressing `log truth_enh7` (train-time only; drop for evaluation if it leaks).
- ≈ 0.2–0.3 M parameters (small on purpose: few initial states). Masking for variable multiplicity (pad to the batch maximum, 400–700 particles,
  `detectable` view ≈ 250–350). Memory: N² pair tensor, 700² × 4 heads × batch 32 fp16 ≈ 0.1 GB per block — fits the 24 GB TITAN RTX.
- Variant for cost/ablation: attention restricted to baryons + k nearest neighbours in (y, β_T, φ); DeepSets/PointNet baseline without pair features
  (as in arXiv:1906.06562 / 2107.05590) to show what the pair channel adds.
### 3.4 Ensemble (multi-event) model
Event-set head: mean (and variance) of the event embeddings of N events of the same class → MLP. Trained with N sampled per batch in {1, …, 20}.
Compare with the offline sum of per-event log-likelihood ratios. For physics: ensembles mimic an experiment that accumulates many events at one setting.
### 3.5 Paired diagnostic (not experimentally realisable, but tells whether information exists)
Siamese input: two samples of the same initial state, one per EoS, in random order; predict which is two-phase. This cancels initial-state
fluctuations and gives an upper bound on the information per event. Do it before the unpaired task.

## 4. Training
AdamW (lr 3·10⁻⁴, weight decay 0.05), cosine schedule, batch 32–64 events, fp16 autocast with gradient scaling (TITAN RTX has no bf16), early stopping
on validation AUC, 3 seeds per configuration. Inputs standardised with training-set statistics. Augmentation: y-flip; for `all` view optionally
random dropping of 5% of particles. Log everything (config, git hash of the ML repo, dataset sha256) with each result.

## 5. Data needed (coordinate with the production agent, `01_production_campaign.md`)
- **Now:** pilot S1 (100 states × 3 EoS × ε_sw 2/3/4 × K = 5; archive `pilot_s1_dataset.tar.gz`, available on request; HDF5 schema in the generator's `tools/pipeline/dataset.py`).
  Enough for the pipeline, the negative controls and the paired diagnostic (Sect. 3.5), not for a trained unpaired classifier.
- **Gate G7 dataset (request):** ≥ 2 000 initial states at 3 A GeV central × {two-phase, Maxwell, crossover} × ε_sw {2, 4} × K = 10, with afterburner
  `off`, `decays_only`, `full` for a 200-state subset, and **particle emission positions stored** (schema v2). Estimate: 12 000 units ≈ 28 h on one
  TITAN RTX once SMASH runs batched (≈ 86 h at the pilot rate of 140 units/h). The number of independent initial states matters more than K.

## 6. Work plan and acceptance tests for the implementing agent
1. Loader from the HDF5 files (read-only), views and acceptance as in Sect. 2; unit test: per-sample particle counts equal the event table's `n_*` columns.
2. Model, pair features, masking; unit tests: permutation invariance (shuffle particles → identical output to 1e-5), rotation invariance about z
   (random φ rotation → identical output), padding invariance.
3. Negative controls on the pilot: 50% within errors. Injected-signal curve on the pilot Maxwell samples (Sect. 2.5).
4. Paired diagnostic on the pilot for all EoS pairs, ε_sw and both views.
5. Unpaired training with grouped 5-fold on the pilot (expected: chance; report anyway), then on the G7 dataset when available.
6. Accuracy vs N events; score–truth correlation; comparison with the gradient-boosting and factorial-moment baselines and with OmniLearned (doc 05).
7. Report: one project-journal chapter (method, all numbers with errors, figures made with the project figure style), code in the ML repository, outputs archived.
Stop and report if a positive control fails (pipeline bug) or a negative control is above chance (leakage).

## 7. Working rules
Every number from code that was run; declare any deviation (subsampling, fewer seeds) at the top of the report. Neutral wording in anything public.
If a command is blocked by a safety check, do not retry it through another tool — simplify or ask. Remote jobs: confirm a job id before saying a job runs.
