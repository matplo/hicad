# spinodal-fluid-ml

Classifier work on **spinodal-fluid** events with OmniLearned and an all-particle point-cloud transformer. The generator
(https://github.com/matplo/spinodal-fluid) stays free of classifier code; its HDF5 datasets are the interface.

**Stage 2 (sensitivity gate for PET2 variants, GPU launcher) and stage 2b (physics tasks): [STAGE2.md](STAGE2.md).**

**Plans:** [../spinodal-fluid-plans/05_omnilearned_test_plan.md](../spinodal-fluid-plans/05_omnilearned_test_plan.md) (OmniLearned, steps O0–O6) and
[../spinodal-fluid-plans/04_point_cloud_classifier_design.md](../spinodal-fluid-plans/04_point_cloud_classifier_design.md) (own network and the common
evaluation protocol). Motivation: [status report 2026-12-03](https://matplo.github.io/spinodal-fluid/reports/2026-12-03_v020_pilot.html) — large
clumping in the fluid, but no separation of the equations of state in simple final-state observables or a summary-feature classifier.

## Questions
- (a) first-order transition vs crossover: two-phase vs crossover EoS;
- (b) spinodal clumping vs equilibrium first-order transition: two-phase vs Maxwell EoS;
- where between the fluid and the final state the information is lost (afterburner off / decays only / full; coordinate vs momentum space).

## Reuse of `omni-wflow/`
[`../omni-wflow/`](../omni-wflow/README.md) provides the whole-event OmniLearned (PET2) adapter, azimuth handling, training/evaluation commands,
paired AUC bootstrap and the injected-clump generator. Use it rather than re-implementing; add a spinodal-fluid data source next to its toy
generator. For the injected-signal control, **move existing protons** into clumps instead of adding protons: spinodal-fluid conserves baryon number
exactly, and an added clump is found trivially by a proton-count baseline.

## Data
**On Perlmutter (all users):** datasets, environments and builds — [PERLMUTTER.md](PERLMUTTER.md); file format — [DATA.md](DATA.md).

- Input: spinodal-fluid dataset files (HDF5 schema v1, `tools/pipeline/dataset.py` in the generator): per sample the final particles
  (p_x, p_y, p_z, E, PDG, charge, baryon number, origin) and an event table (initial state, EoS, ε_sw, sample, truth moments).
- Pilot S1 (3 A GeV central, 100 initial states × {two-phase, Maxwell, crossover} × ε_sw = 2, 3, 4 ε_s, 5 samples per unit, SMASH afterburner;
  4 500 samples, 49 MB): available on request; place the files in `data/pilot_s1/`.
- Next dataset (gate G7): ≥ 2 000 initial states, afterburner stages, emission positions — see plan 01 of `../spinodal-fluid-plans/`.
- Data, checkpoints and run outputs are not committed (`.gitignore`).

## Rules from the protocol (plan 04, Sect. 2)
Splits by initial state only (grouped k-fold for the pilot); never use `origin`, `truth_*`, `state_id`, `sample` or the stored particle order as input;
negative controls (shuffled labels, Maxwell vs Maxwell) must give 50%, positive controls (injected clumps, coordinate space) must give > 50% before
any physics statement; report accuracy versus the number of events combined.

## Layout
```
spinodal-fluid-ml/
  sfdata.py          # standalone reader of the generator's HDF5 (schema v1)
  sfml/              # stage 1 package (exists)
    io.py            #   load samples via sfdata into flat arrays (views all / detectable), origin never loaded; detectable mask for modified events
    folds.py         #   grouped k-fold by state_id (test fold j, validation fold j+1, training the rest) and a disjointness check
    convert.py       #   samples -> omni-wflow PET2 input [eta, phi, log pT, log E] (shuffled order), augmentation (rotation, eta flip, order)
    controls.py      #   label permutation; injected-clump control that MOVES existing protons (no particles added, B and Q unchanged)
    baselines.py     #   proton / pion counts and proton-pair counts at small q_inv (ideal PID)
    learn.py         #   short training loops around omni-wflow's EventPET: per-event classifier and paired (Siamese) diagnostic
    metrics.py       #   per-fold AUC, bootstrap over initial states within folds, accuracy
  run_stage1.py      # tasks: unpaired | shuffled | paired | inject  (one JSON + out-of-fold score .npz per run)
  run_stage2.py      # stage 2: sensitivity gate (injected-clump curve per PET2 variant); stage 2b: `physics` task -> see STAGE2.md
  summarize_stage2.py# stage-2 table and figure; scripts/stage2_node.sh runs a job list on one GPU node
  summarize_stage1.py# tables (markdown) and figures from the run JSONs
  configs/           # job lists of the executed stage-1 campaign
  tests/             # pytest: counts vs event table, permutation invariance, grouped folds, injected-clump closure
  figures/           # PNG figures referenced in RESULTS.md
  RESULTS.md         # stage-1 numbers with uncertainties, interpretation, plan for stage 2
  data/              # local only: pilot_s1/*.h5, data/cache/*.npz
  runs/              # local only: run JSONs, scores, logs
```
Environment: Python with `torch`, `omnilearned==0.2.0`, `h5py`, `scikit-learn`, `matplotlib`, `pytest` (as in `../omni-wflow/requirements.txt`).
Run from this directory: `PYTHONPATH=. python -m pytest -q tests` and `PYTHONPATH=. python run_stage1.py --help`.

## Order of work
1. Loader and views for the pilot files; check particle counts against the event table.
2. Hook the pilot data into the omni-wflow PET2 adapter; negative controls; injected-clump (proton-moving) sensitivity curve.
3. Paired diagnostic (two samples of one initial state, which one is two-phase?) — tells whether information exists per event.
4. Unpaired tasks on the pilot with grouped 5-fold (expected near chance with 100 initial states; establishes cost and stability).
5. G7 dataset: per stage, per view, per ε_sw; accuracy vs number of events; scaling with the number of training initial states.
