# Standalone SAGT training

This folder contains the SAGT implementation and the minimum
training utilities needed to run it. It does not modify or depend on files in
the original `spinodal-fluid-ml/` folder.

## Layout

```text
SAGT-train/
  sfdata.py                  # HDF5 dataset reader
  run_stage1.py              # unpaired, shuffled, paired and injected-clump tasks
  train_pilot.sh             # pilot training launcher
  sfml/                      # loading, folds, baselines, metrics and training loop
  sagt/
    model.py                 # structure-aware momentum graph transformer
  tests/
    test_sagt.py
  data/                      # place local HDF5 datasets here
  runs/                      # generated results, not source code
```

## Requirements

```bash
pip install numpy h5py torch scikit-learn pytest
```

## Run

Place the dataset's `.h5` files in `data/pilot_s1/dataset`, then run:

```bash
cd SAGT-train
bash train_pilot.sh
```

Or select a different dataset and device:

```bash
DATA=/absolute/path/to/dataset DEVICE=cuda bash train_pilot.sh
```

Use `DEVICE=cpu`, `DEVICE=cuda`, `DEVICE=mps`, or `DEVICE=auto`.

Direct command-line example:

```bash
python run_stage1.py unpaired \
  --data /absolute/path/to/dataset \
  --tag my_dataset \
  --view detectable \
  --eps-sw 2 \
  --compare maxwell \
  --seeds 1 2 3 \
  --folds 5 \
  --device auto \
  --out runs/pilot
```

## Tests

```bash
python -m pytest -q tests/test_sagt.py
```

Dataset-dependent tests are skipped when no HDF5 files are present.
