# spinodal-fluid plans

Planning documents for the next phase of **spinodal-fluid**, an open GPU event generator for spinodal clumping at high baryon density
(fluid dynamics with a first-order equation of state → Cooper–Frye particlisation → SMASH afterburner → per-event point clouds).

- Code: https://github.com/matplo/spinodal-fluid (release [v0.2.0](https://github.com/matplo/spinodal-fluid/releases/tag/v0.2.0))
- Status reports: https://matplo.github.io/spinodal-fluid/reports/ — the latest, [v0.2.0 and pilot dataset](https://matplo.github.io/spinodal-fluid/reports/2026-12-03_v020_pilot.html), motivates these plans:
  the fluid-stage clumping is large (median N = 7 moment enhancement 2.7–3.4× above the Maxwell and crossover controls), but no simple final-state
  observable and no summary-feature classifier separates the equations of state after particlisation and rescattering.

| document | content |
|---|---|
| [01_production_campaign.md](01_production_campaign.md) | data production: gate G7 (where between fluid and final state the signal is lost), Perlmutter port, scenario stages and budget, decisions needed |
| [04_point_cloud_classifier_design.md](04_point_cloud_classifier_design.md) | an all-particle, pair-aware point-cloud transformer and the common evaluation protocol (splits by initial state, negative and positive controls, accuracy vs number of events) |
| [05_omnilearned_test_plan.md](05_omnilearned_test_plan.md) | OmniLearned tests on the spinodal-fluid datasets, steps O0–O6 |

## Relation to `omni-wflow/` in this repository
[`omni-wflow/`](../omni-wflow/README.md) already implements a whole-event OmniLearned (PET2) workflow with injected-clump signals, paired AUC
uncertainties and baselines ([results](../omni-wflow/RESULTS.md)). Plans 04 and 05 should reuse it where possible:
- its PET2 whole-event adapter and azimuth handling for steps O0–O3 of plan 05;
- its injected-clump generator as the injected-signal positive control of plan 04 (Sect. 2.5), with one change: spinodal-fluid events conserve
  baryon number exactly, so the control must **move existing protons** into a clump rather than add protons — otherwise a proton-count baseline
  detects the injection trivially (in the omni-wflow pilot the ideal proton-count baseline reaches AUC 0.916 for one 8-proton clump, as high as PET2).

The generator's HDF5 datasets (schema in spinodal-fluid `tools/pipeline/dataset.py`) are the interface; classifier code stays outside the generator repository.
