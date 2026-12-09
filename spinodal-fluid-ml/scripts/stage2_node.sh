#!/usr/bin/env bash
# Run a list of run_stage2.py jobs on ONE multi-GPU node: up to JOBS_PER_GPU concurrent jobs per GPU, GPUs in round robin.
#
#   scripts/stage2_node.sh JOBLIST OUTDIR
#
# JOBLIST: one run_stage2.py gate command line (arguments only, without the task: the launcher adds "gate") per line; blank lines and lines starting with '#' are ignored. Every line must
#   carry '--name NAME': the job counts as finished when OUTDIR/NAME.json exists (jobs are resumable: finished jobs are skipped on restart).
#   Environment variables in a line ($SFML_DATA, ...) are expanded at launch.
# Environment (all optional unless stated):
#   SFML_DATA       dataset directory with the *.h5 files (required by the shipped job lists)
#   SFML_TAG        cache name of the dataset (default: dataset)         SFML_CACHE  cache directory (default: OUTDIR/cache)
#   GPUS            number of GPUs to use (default: all that nvidia-smi lists, else 4)
#   JOBS_PER_GPU    concurrent jobs per GPU (default 2)
#   CORES           CPU cores to share between the jobs (default: nproc); each job gets CORES / (GPUS*JOBS_PER_GPU) threads
#   PYTHON          interpreter (default python)           RUNNER  command that runs one job (default "$PYTHON run_stage2.py")
# Outputs: OUTDIR/<name>.json (written when a job finishes), OUTDIR/logs/<name>.log, OUTDIR/status.txt (one DONE/FAIL line per job).
set -u
JOBS=${1:?usage: stage2_node.sh JOBLIST OUTDIR}
OUT=${2:?usage: stage2_node.sh JOBLIST OUTDIR}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
JOBS=$(cd "$(dirname "$JOBS")" && pwd)/$(basename "$JOBS")
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd)
PYTHON=${PYTHON:-python}
RUNNER=${RUNNER:-"$PYTHON run_stage2.py"}
M=${JOBS_PER_GPU:-2}
if [ -z "${GPUS:-}" ]; then
  GPUS=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
  [ "${GPUS:-0}" -ge 1 ] || GPUS=4
fi
SLOTS=$((GPUS * M))
CORES=${CORES:-$(nproc 2>/dev/null || echo 8)}
export SFML_THREADS=${SFML_THREADS:-$(( CORES / SLOTS > 0 ? CORES / SLOTS : 1 ))}
export OMP_NUM_THREADS=$SFML_THREADS MKL_NUM_THREADS=$SFML_THREADS
export SFML_TAG=${SFML_TAG:-dataset}
mkdir -p "$OUT/logs"
export SFML_CACHE=${SFML_CACHE:-$OUT/cache}
mkdir -p "$SFML_CACHE"
rm -rf "$OUT/.claims"; mkdir -p "$OUT/.claims"
cd "$HERE" || exit 1

# job table: index|name|command
TABLE=$OUT/.jobtable
: > "$TABLE"
i=0
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ''|'#'*) continue;; esac
  name=$(printf '%s\n' "$line" | sed -n 's/.*--name[ =]\([^ ]*\).*/\1/p')
  [ -n "$name" ] || { echo "job without --name: $line" >&2; exit 2; }
  printf '%d|%s|%s\n' "$i" "$name" "$line" >> "$TABLE"
  i=$((i + 1))
done < "$JOBS"
echo "$(date +%T) $i jobs, $GPUS GPUs x $M, $SFML_THREADS threads per job"

# the event cache is built once, before the jobs start (jobs would race to write it)
if [ -n "${SFML_DATA:-}" ] && [ ! -f "$SFML_CACHE/${SFML_TAG}_all.npz" ]; then
  $RUNNER prep --data "$SFML_DATA" --tag "$SFML_TAG" --cache-dir "$SFML_CACHE" > "$OUT/logs/prep.log" 2>&1 \
    || echo "prep failed (see logs/prep.log); the jobs will build the cache themselves"
fi

worker() {  # worker SLOT: take unclaimed, unfinished jobs from the table until none is left
  local gpu=$(( $1 % GPUS ))
  while IFS='|' read -r idx name cmd; do
    [ -f "$OUT/$name.json" ] && continue
    mkdir "$OUT/.claims/$idx" 2>/dev/null || continue       # atomic claim
    local t0=$SECONDS
    if ( export CUDA_VISIBLE_DEVICES=$gpu; eval "$RUNNER gate $cmd --out \"$OUT\"" ) > "$OUT/logs/$name.log" 2>&1 && [ -f "$OUT/$name.json" ]; then
      echo "DONE $name gpu=$gpu $((SECONDS - t0))s" >> "$OUT/status.txt"
    else
      echo "FAIL $name gpu=$gpu $((SECONDS - t0))s (see logs/$name.log)" >> "$OUT/status.txt"
    fi
  done < "$TABLE"
}
for s in $(seq 0 $((SLOTS - 1))); do worker "$s" & sleep 1; done
wait
echo "$(date +%T) finished; status:"; cat "$OUT/status.txt" 2>/dev/null
