# Handover: OmniLearned tests on the spinodal-fluid datasets (revised plan, 2026-12-03)

*Replaces the classifier section of the project journal, ch. 06, as the working plan. Evaluation protocol: `04_point_cloud_classifier_design.md`, Sect. 2
(splits by initial state, negative and positive controls, accuracy vs number of events). Code stays outside the generator repository.*

## 1. Starting point
- OmniLearned: pretrained point-cloud transformer for particle physics, arXiv:2510.24066; the user's fork github.com/matplo/omnilearned-sbi
  (fork of ViniciusMikuni/OmniLearned). CLI: `omnilearned dataloader | train | evaluate`; `--dataset custom --path ROOT` reads `ROOT/custom/{train,val,test}/*.h5`;
  `--fine-tune --pretrain-tag pretrain_s` (also `_m`, `_l`) loads a pretrained checkpoint; `--use-pid --pid-idx 4 --pid-dim 9`; `--interaction --local-interaction`
  enable pair (interaction) features; `--num-classes`; `evaluate` writes per-event outputs to an `.npz`.
- Exporter (generator repo, already written): `tools/pipeline/export_omnilearned.py CHUNK.h5 ... --out ROOT --name custom --view detectable --label eos`
  → `data` (N, M, 5) = [d_eta, d_phi, log p_T, log E, species], species table 1 = p, 2 = p̄, 3 = π⁺, 4 = π⁻, 5 = K⁺, 6 = K⁻, 7 = n, 8 = other (0 = padding);
  d_eta = rapidity and d_phi = azimuth in the collision frame (no jet axis). Label order in `export_info.json`.
- Known adaptation points (from reading the fork): φ is periodic but the fork wraps it only in the pair mass, not in its distance/k_T features nor in the
  kNN neighbourhood; the fork's default species recipe merges p, K → π and n → K_L (our exporter's table is used instead); no bf16 on the TITAN RTX.
- Status: **nothing trained yet.** The pilot's summary-feature baseline is at chance (project journal, ch. 10).

## 2. Steps
**O0 — install and smoke test (GPU node, separate env with PyTorch).** Install the fork (`pip install -e .`); run the README's top-tagging example for one
epoch (`omnilearned dataloader --dataset top`, `omnilearned train ... --size small --epoch 1`) to validate the install; check that the pretrained `pretrain_s`
checkpoint can be fetched (needs network access from the node; ask the user if blocked). Record versions and the fork commit.

**O1 — export and checks on the pilot.** Export pilot S1 with `--view detectable` and `--view all`, one export per ε_sw, binary tasks by filtering EoS pairs
(add a `--eos` filter to the exporter only via a PR the user approves, or filter in a small script outside the repo). The pipeline's 70/15/15 hash split leaves
only ≈ 15 states in test: **use grouped 5-fold instead** (five exports with different held-out state groups). Checks: particle counts per event equal the
HDF5 event table; φ distribution flat; no padding inside events; label balance per fold.

**O2 — φ handling (choose by measurement, not by assumption).** (a) as is, with random φ rotation augmentation; (b) patch the fork (in the fork, not the
generator) to wrap Δφ in all pair features and the kNN metric; (c) export Cartesian (p_x, p_y, p_z) if the fork's 3D mode accepts it. Test on the injected-signal
control (Sect. 2.5 of doc 04): the variant that detects the injected clustering at the smallest strength wins.

**O3 — training variants on the pilot.** small model; from scratch vs fine-tuned from `pretrain_s`; with and without `--interaction --local-interaction`;
3 seeds each; per EoS pair and ε_sw. Expected: chance for the unpaired task (too few initial states) — the run establishes cost, stability and the controls.

**O4 — controls (must pass before any physics statement).** label permutation and Maxwell-vs-Maxwell → 50%; injected-signal curve; coordinate-space
positive control once positions are in the dataset (schema v2, G7 data).

**O5 — G7 dataset (≥ 2 000 initial states, afterburner stages, positions).** Train on the dataset split; report per event, per stage (off / decays_only / full),
per view, per ε_sw; accuracy vs number of events N from the evaluate `.npz` (sum of per-event log-likelihood ratios; calibrate first on validation).
Compare with SpinoNet (doc 04), the gradient-boosting baseline and factorial moments.

**O6 — scaling and decision.** Accuracy vs number of training initial states (250, 500, 1 000, 2 000) → extrapolate the dataset size the production
campaign must deliver; deliver a go/no-go note for the large stages S2–S4 to the user.

## 3. Compute and data
TITAN RTX (24 GB, fp16): small model, 4 500–60 000 events — hours per training. Perlmutter A100 for O5/O6 at scale (allocation "alice"; the campaign
budget reserves ≈ 300 node-h for classifier training, stage T). Pilot data: archive `pilot_s1_dataset.tar.gz` (available on request); G7 data from the production agent.

## 4. Deliverables
Project-journal chapter per milestone (O1–O3 pilot; O5–O6 G7), numbers with errors, figures in the project style; configs and exact commands; the fork commit used;
`.npz` outputs archived. Any fork patch as a PR to the user's fork with a description; nothing in the generator repository.
