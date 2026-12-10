#!/usr/bin/env python3
"""Node-hour estimate of a stage-2b job list from the A100 s/epoch measured in the stage-2 gate (2 jobs per GPU, --amp, 30 000-sample data).

    python scripts/estimate_node_hours.py configs/stage2b_physics_jobs.txt [--gpus 4 --jobs-per-gpu 2]

cost of one job = s/epoch(variant) x events-per-epoch factor x epochs x folds x seeds x (1 + overhead), in slot-seconds; node-hours = sum / slots / 3600.
Events per epoch relative to a gate job (training + validation clouds per epoch; 1000 initial states, 5 samples each, eps_sw fixed):
  gate      16 000  (600 training states x 5 samples x 2 twins x 2 labels + 200 validation states x 5 x 2 x 2)
  unpaired   8 000  (6 000 training + 2 000 validation samples of the two EoS)               -> factor 0.5
  paired    16 000  (600 states x 10 pairs x 2 clouds + 200 x 10 x 2)                        -> factor 1.0
Assumptions that are NOT measured: V0 costs as much as V3 (it should be cheaper), epochs = 12 (early stopping makes jobs shorter), overhead 15% for the
GBDT/logistic baselines, the N-event combinations and the truth statistics.
"""
import argparse
import re
import sys
from pathlib import Path

S_PER_EPOCH = {"V0": 7.4, "V1": 7.4, "V2": 15.1, "V3": 7.4, "V5": 12.2}   # A100, --amp, 2 jobs per GPU (gate benchmark); V0/V1 assumed = V3
FACTOR = {"unpaired": 0.5, "paired": 1.0}
EPOCHS, FOLDS, OVERHEAD = 12, 5, 0.15


def job_seconds(line):
    g = lambda opt, default: (re.search(r"--%s (\S+)" % opt, line) or [None, default])[1]
    variant = g("variant", "V0")
    seeds = re.search(r"--seeds ((?:\d+ ?)+)", line)
    n_seeds = len(seeds.group(1).split()) if seeds else 3
    return S_PER_EPOCH[variant] * FACTOR[g("mode", "unpaired")] * EPOCHS * FOLDS * n_seeds * (1 + OVERHEAD)


def estimate(path, gpus=4, per_gpu=2):
    lines = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    total = sum(job_seconds(ln) for ln in lines)
    return len(lines), total / (gpus * per_gpu) / 3600.0, total / 3600.0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs")
    p.add_argument("--gpus", type=int, default=4)
    p.add_argument("--jobs-per-gpu", type=int, default=2)
    a = p.parse_args()
    n, nodeh, slot_h = estimate(a.jobs, a.gpus, a.jobs_per_gpu)
    print("%d jobs, %.1f slot-hours, %.1f node-hours (%d GPUs x %d jobs)" % (n, slot_h, nodeh, a.gpus, a.jobs_per_gpu))
