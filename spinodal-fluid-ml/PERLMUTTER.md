# spinodal-fluid on NERSC Perlmutter: data and software for collaborators

Everything below is in one directory on the Perlmutter community file system, **readable by every Perlmutter user** (read-only; please copy
rather than modify):

```
/global/cfs/projectdirs/alice/ploskon/hicad
```

Data guide (file format, columns, rules for classifier studies): [DATA.md](DATA.md). Reader: [sfdata.py](sfdata.py) (also copied next to each dataset).

## 1. Datasets
| directory (under the path above) | content | samples | size |
|---|---|---|---|
| `runs/e3_central_1000x3_sw2_4/dataset/` | Pb+Pb 3 A GeV central, 1 000 initial states × {two-phase, Maxwell, crossover} × ε_sw ∈ {2, 4} ε_s, 5 samples per fluid run, SMASH afterburner; produced 2026-12-05 | 30 000 | 287 MB, 20 files |
| `runs/pilot_s1/dataset/` | pilot: 100 initial states × the same 3 EoS × ε_sw ∈ {2, 3, 4} ε_s, 5 samples per fluid run, SMASH afterburner | 4 500 | 49 MB, 10 files |

Each `dataset/` has a `SHA256SUMS`; each run directory has a `README.md` (production run) or `run_info/` (pilot) with the exact configuration.
Checks on the production run: 6 000 fluid runs, 0 failed; baryon number and charge identical in all samples of a fluid run.

## 2. Quick start
```bash
module load conda
conda activate /global/cfs/projectdirs/alice/ploskon/hicad/envs/spf-cuda      # Python 3.12 with numpy, h5py, scipy
python /global/cfs/projectdirs/alice/ploskon/hicad/runs/e3_central_1000x3_sw2_4/sfdata.py \
       /global/cfs/projectdirs/alice/ploskon/hicad/runs/e3_central_1000x3_sw2_4/dataset/e3_central_1000x3_sw2_4_chunk0000.h5
```
```python
import sys, glob
D = "/global/cfs/projectdirs/alice/ploskon/hicad/runs/e3_central_1000x3_sw2_4"
sys.path.insert(0, D)
from sfdata import SFDataset
for f in sorted(glob.glob(D + "/dataset/*.h5")):
    with SFDataset(f) as d:
        idx = d.select(eos="table_two_phase", eps_sw=2, split="train")
        p = d.event(idx[0], view="detectable")      # px py pz E mass (GeV) pdg charge baryon origin
        X, mask = d.point_cloud(idx[:64], view="detectable", max_particles=512)
```
Your own environment works as well (`pip install numpy h5py` and a copy of [sfdata.py](sfdata.py)). For training, request a GPU node of your own
project (e.g. `salloc -A <project>_g -C gpu -q interactive -N 1 -t 01:00:00 --gpus-per-node=4`) and read the files in place.

## 3. Software (built, ready to use)
| path (under the path above) | what |
|---|---|
| `envs/spf-cuda` | conda env: CUDA 12.9 toolkit, GCC 13, CMake, Ninja, Python 3.12 (numpy, h5py, scipy, pyyaml) — used to build and run the generator |
| `envs/spf-smash` | conda env with the compilers and libraries SMASH was built with |
| `src/spinodal-fluid/` | generator, release v0.2.0 (https://github.com/matplo/spinodal-fluid), built for A100 in `build/cuda-ampere80/` (`spf_collide`, `spf_tests`; test suite passes on Perlmutter A100) |
| `src/smash/build/smash` | SMASH 3.4.2 with Pythia 8.316 (initial states and hadronic afterburner) |
| `data/eos_tables/` | equation-of-state tables: two-phase, Maxwell, crossover (`.bin` + `.json` with SHA-256) |
| `data/smash_events/e3/seed1_1000/` | the 1 000 SMASH initial states of the production run (3 A GeV, seed 1) |
| `logs/` | installation and run scripts (`install.sh`, `stage7_*.sh` tests, `prod_*.sh` production, `final.sh` merge and checks) and their logs |

## 4. Producing more data
Copy, do not run in place: the generator and SMASH write next to their working directories and SMASH writes a tabulation cache.
```bash
MY=$SCRATCH/spf && mkdir -p $MY && cp -r /global/cfs/projectdirs/alice/ploskon/hicad/runs/e3_central_1000x3_sw2_4/scenario.json $MY/
# edit $MY/scenario.json: name, initial_states, eos, eps_sw, and "afterburner": {"cache_dir": "<a directory of yours>"}
```
Then follow the production recipe used here: [../spinodal-fluid-plans/01_production_campaign.md](../spinodal-fluid-plans/01_production_campaign.md) and the scripts in `logs/`
(`prod_outer.sh` starts a 4-node, 4 h interactive allocation; each node runs `tools/pipeline/run_units.py` with `--task-index/--task-count`; finish with one
`--merge-only` pass). Measured on Perlmutter: ≈ 456 fluid runs per hour per node (3 A GeV central, 5 samples, afterburner on); the 6 000-run production
took ≈ 3.3 h on 4 nodes. Notes: GPU jobs use `-C gpu` and the QOS names `regular`, `premium`, `interactive`, `debug` (the `gpu_*` names shown by
`sacctmgr` are rejected at submission).

## 5. Contact
Questions about the data or the generator: open an issue in https://github.com/matplo/spinodal-fluid (generator) or https://github.com/matplo/hicad (analysis).
