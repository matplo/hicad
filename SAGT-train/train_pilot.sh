#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

DATA="${DATA:-${HERE}/data/pilot_s1/dataset}"
OUT="${OUT:-${HERE}/runs/pilot_s1_graph}"
DEVICE="${DEVICE:-auto}"

python run_stage1.py unpaired \
  --data "$DATA" \
  --tag pilot_s1_graph \
  --view detectable \
  --eps-sw 2 \
  --compare maxwell \
  --seeds 1 2 3 \
  --folds 5 \
  --fold-seed 0 \
  --device "$DEVICE" \
  --threads 4 \
  --n-boot 500 \
  --out "$OUT"
