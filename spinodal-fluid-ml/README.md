# spinodal-fluid-ml

Classifier work on **spinodal-fluid** events with OmniLearned and an all-particle point-cloud transformer. The generator
(https://github.com/matplo/spinodal-fluid) stays free of classifier code; its HDF5 datasets are the interface.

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

## Planned layout
```
spinodal-fluid-ml/
  data/            # local only: pilot_s1/*.h5, exports for OmniLearned
  sfml/            # loader for the generator's HDF5, views and acceptance, exports, controls
  configs/         # one JSON per study (task, view, eps_sw, model, seeds)
  runs/            # local only: training outputs, evaluate .npz, figures
  RESULTS.md       # numbers with uncertainties, per milestone
```

## Order of work
1. Loader and views for the pilot files; check particle counts against the event table.
2. Hook the pilot data into the omni-wflow PET2 adapter; negative controls; injected-clump (proton-moving) sensitivity curve.
3. Paired diagnostic (two samples of one initial state, which one is two-phase?) — tells whether information exists per event.
4. Unpaired tasks on the pilot with grouped 5-fold (expected near chance with 100 initial states; establishes cost and stability).
5. G7 dataset: per stage, per view, per ε_sw; accuracy vs number of events; scaling with the number of training initial states.
