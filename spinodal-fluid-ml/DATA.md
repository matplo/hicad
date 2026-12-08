# spinodal-fluid datasets: what is in the files and how to read them

Reader: [`sfdata.py`](sfdata.py) (standalone, needs only `numpy` and `h5py`). Generator: https://github.com/matplo/spinodal-fluid
(release v0.2.0; the writer and the authoritative schema are `tools/pipeline/dataset.py` and `docs/pipeline.md` there).

## 1. What a dataset is
Pb+Pb collisions at a few A GeV, simulated in four stages: SMASH initial state → ideal fluid with a first-order (or crossover) equation of state
on the GPU → Cooper–Frye particlisation on the switching surface ε = ε_sw → SMASH hadronic afterburner. Baryon number and charge are exactly conserved
in every sample.

| term | meaning |
|---|---|
| initial state (`state_id`) | one SMASH event (central, b = 0); the same initial states are run with every EoS (**paired data**) |
| EoS (`eos_label`) | `table_two_phase` (first order with spinodal instability: clumping), `table_maxwell` (same phases, equilibrium first order: no instability), `table_crossover` (same phases, no transition) |
| `eps_sw` | switching energy density in units of ε_s = 0.144 GeV/fm³; lower = more of the event passes through the fluid |
| unit | one initial state × one EoS × one ε_sw = one fluid run |
| sample (= one row of the event table) | one Cooper–Frye particle sample of a unit, after the afterburner; K = 5 samples per unit |

Physics questions: (a) first order vs crossover (`table_two_phase` vs `table_crossover`); (b) spinodal clumping vs equilibrium first order
(`table_two_phase` vs `table_maxwell`).

## 2. Available datasets
| name | content | samples | size |
|---|---|---|---|
| pilot S1 | 3 A GeV central, 100 initial states × 3 EoS × ε_sw ∈ {2, 3, 4}, K = 5 | 4 500 | 49 MB (10 files) |
| `e3_central_1000x3_sw2_4` | 3 A GeV central, 1 000 initial states × 3 EoS × ε_sw ∈ {2, 4}, K = 5 (produced on NERSC Perlmutter, 2026-12-05) | 30 000 | ≈ 0.3 GB (20 files) |

Both are on NERSC Perlmutter, readable by every Perlmutter user — paths, software and quick start: [PERLMUTTER.md](PERLMUTTER.md). Each dataset directory has a `SHA256SUMS`. One file holds all samples of a block of
consecutive initial states (`chunk_states`, 10 or 50), for every EoS and ε_sw.

## 3. File layout (HDF5, schema `spf_pipeline_dataset`, version 1)
```
/particles/px, py, pz, E, mass     float32 [N_particles_total]   GeV, collision (centre-of-mass) frame, beam along z
/particles/pdg, charge, baryon, origin   int32 [N_particles_total]
/events/offset, n_particles        CSR index: row i owns particles[offset[i] : offset[i] + n_particles[i]]
/events/<column>                   one value per row (sample), see below
/configs/<eos>_sw<eps>             attributes: full configuration (JSON), EoS table SHA-256, code version, seeds
root attributes                    scenario (JSON), afterburner (JSON), acceptance (JSON), eos_labels, schema, schema_version
```
**Particle `origin`:** 0 thermal (emitted from the fluid, untouched), 1 corona (never fluid; SMASH hadrons of the dilute rim, identical for all EoS of
one initial state), 2 changed by the afterburner (rescattered with mixed ancestry, or produced), 3 unknown.

**Event-table columns** (`d.table[...]`):

| group | columns |
|---|---|
| identification | `state_id`, `eos_label`, `eos_id`, `eps_sw`, `e_lab_gev`, `impact_fm`, `sample` (0…K−1), `seed`, `unit`, `split` (0 train, 1 val, 2 test), `surface_closed` |
| multiplicities (all particles) | `n_total`, `n_thermal`, `n_corona`, `n_afterburner`, `n_p`, `n_pbar`, `n_n`, `n_nbar`, `n_pip`, `n_pim`, `n_pi0`, `n_Kp`, `n_Km`, `B_net`, `Q_net` |
| fluid truth (same for the K samples of a unit) | `truth_mom5_max`, `truth_mom7_max` (max normalised baryon-density moments), `truth_enh5`, `truth_enh7` (max enhancement relative to the fluid start: the clumping strength), `truth_clumps_max`, `truth_clumps_end`, `truth_t_end_fm`, `truth_t_fluid_end_fm` |
| CSR index | `offset`, `n_particles` |

## 4. Reading
```python
from sfdata import SFDataset

with SFDataset("e3_central_1000x3_sw2_4_chunk0000.h5") as d:
    print(d.summary())                                      # samples per EoS and eps_sw, splits
    idx = d.select(eos="table_two_phase", eps_sw=2, split="train")
    p = d.event(idx[0])                                     # all final particles of one sample
    q = d.event(idx[0], view="detectable")                  # without n, nbar, pi0; |y| <= 1, 0.05 <= pT <= 3 GeV
    q = d.event(idx[0], view="detectable", y_max=0.5)       # acceptance can be overridden
    print(len(p["px"]), p["baryon"].sum(), d.table["B_net"][idx[0]])   # B and Q of the particles equal B_net, Q_net
```
Mid-rapidity proton number per sample, compared between EoS on the same initial states:
```python
import glob, numpy as np
from sfdata import SFDataset, rapidity

rows = []
for f in sorted(glob.glob("DATA/*.h5")):
    with SFDataset(f) as d:
        for i in range(len(d)):
            p = d.event(i)
            n_p = int(((p["pdg"] == 2212) & (np.abs(rapidity(p["E"], p["pz"])) < 0.5)).sum())
            rows.append((d.table["state_id"][i], d.table["eos_label"][i], d.table["eps_sw"][i], n_p))
```
Point clouds for a network (zero-padded arrays plus mask; particle order shuffled inside each event):
```python
with SFDataset(f) as d:
    idx = d.select(eps_sw=2, split="train")
    idx = idx[np.isin(d.table["eos_label"][idx], ["table_two_phase", "table_maxwell"])]
    X, mask = d.point_cloud(idx, view="detectable", max_particles=512, features=("px", "py", "pz", "pdg", "charge"))
    y = d.labels(idx, classes=("table_two_phase", "table_maxwell"))       # 0 = two-phase, 1 = Maxwell
```
Command line summary: `python sfdata.py DATA/*.h5`. Typical multiplicities at 3 A GeV: ≈ 615 particles per sample (all), ≈ 280 (detectable).

## 5. Rules for classifier studies (to avoid fooling ourselves)
- **Split by initial state only.** Use the stored `split` (a hash of `state_id`) or group k-fold on `state_id`; never split rows at random: the K samples
  and the EoS partners of one initial state share the same corona particles, which a network can memorise.
- **Never use as input:** `origin`, any `truth_*` column, `state_id`, `sample`, `seed`, `unit`, and the stored particle order (thermal first, corona
  appended). `sfdata.point_cloud` shuffles the order.
- Units are GeV, the frame is the collision (centre-of-mass) frame, rapidity is along z. Central collisions are symmetric under rotations about z and
  under y → −y: good augmentations.
- Baseline so far (pilot, journal of the project): proton yields, proton-number fluctuations, small-k* proton pairs and a gradient-boosting classifier
  on 31 summary features do **not** separate the EoS (chance level), although the fluid-level clumping (`truth_enh7`) differs by a factor ≈ 3.
  Any claimed separation should be checked against shuffled labels and Maxwell-vs-Maxwell controls (see `../spinodal-fluid-plans/04_point_cloud_classifier_design.md`, Sect. 2).
