#!/usr/bin/env bash
# Run a list of run_stage2.py jobs on ONE multi-GPU node: up to JOBS_PER_GPU concurrent jobs per GPU, GPUs in round robin.
#
#   scripts/stage2_node.sh JOBLIST OUTDIR
#
# JOBLIST: one run_stage2.py command line per line (arguments only; an optional first word 'gate' or 'physics' names the task, default gate); blank lines and lines starting with '#' are ignored. Every line must
#   carry '--name NAME': the job counts as finished when OUTDIR/NAME.json exists (jobs are resumable: finished jobs are skipped on restart).
#   Environment variables in a line ($SFML_DATA, ...) are expanded at launch.
# Environment (all optional unless stated):
#   SFML_DATA       dataset directory with the *.h5 files (required by the shipped job lists)
#   SFML_TAG        cache name of the dataset (default: dataset)         SFML_CACHE  cache directory (default: OUTDIR/cache)
#   GPUS            number of GPUs to use (default: all that nvidia-smi lists, else 4)
#   JOBS_PER_GPU    concurrent jobs per GPU (default 2)
#   CORES           CPU cores to share between the jobs (default: nproc); each job gets CORES / (GPUS*JOBS_PER_GPU) threads
#   PYTHON          interpreter (default python)           RUNNER  command that runs one job (default "$PYTHON run_stage2.py")
# Lock: OUTDIR/.lock holds "PID HOST" of the running launcher; a second launch on the same OUTDIR refuses to start while that PID is alive (or, when the
#   lock was written on another host and liveness cannot be checked, always: remove OUTDIR/.lock by hand if you are sure). A stale lock (dead PID, same
#   host) is replaced. The lock is removed when the launcher exits.
# Outputs: OUTDIR/<name>.json (written when a job finishes), OUTDIR/logs/<name>.log, OUTDIR/status.txt (one DONE/FAIL line per job).
set -u
JOBS=${1:?usage: stage2_node.sh JOBLIST OUTDIR}
OUT=${2:?usage: stage2_node.sh JOBLIST OUTDIR}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
JOBS=$(cd "$(dirname "$JOBS")" && pwd)/$(basename "$JOBS")
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd)

# ---- one launcher per output directory
HOSTNAME_NOW=$(hostname 2>/dev/null || echo host)
ME="$$ $HOSTNAME_NOW"
LOCK=$OUT/.lock
acquire() { ( set -C; printf '%s\n' "$ME" > "$LOCK" ) 2>/dev/null; }
alive() {  # alive PID: kill -0 succeeds, or fails with "not permitted" (a process of another user/step)
  local err; err=$(kill -0 "$1" 2>&1) && return 0
  case "$err" in *ermitted*) return 0;; esac
  return 1
}
if ! acquire; then
  read -r opid ohost < "$LOCK" 2>/dev/null || true
  if [ -n "${opid:-}" ] && { [ "${ohost:-}" != "$HOSTNAME_NOW" ] || alive "$opid"; }; then
    echo "refusing to start: $LOCK is held by launcher PID $opid on $ohost (running, or on another host); two launchers must not share $OUT" >&2
    exit 3
  fi
  echo "replacing stale lock of PID ${opid:-?}" >&2
  rm -f "$LOCK"
  acquire || { echo "refusing to start: lost the race for $LOCK" >&2; exit 3; }
fi
cleanup() { [ "$(cat "$LOCK" 2>/dev/null)" = "$ME" ] && rm -f "$LOCK"; }
trap cleanup EXIT
WORKERS=""
killtree() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do killtree "$c"; done; kill -TERM "$1" 2>/dev/null; }
on_signal() {  # stop the workers and their running jobs before the EXIT trap releases the lock
  local w; for w in $WORKERS; do killtree "$w"; done
  wait 2>/dev/null
  exit 143
}
trap on_signal INT TERM HUP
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
    task=gate
    case "$cmd" in gate\ *|physics\ *) task=${cmd%% *}; cmd=${cmd#* };; esac
    if ( export CUDA_VISIBLE_DEVICES=$gpu; eval "$RUNNER $task $cmd --out \"$OUT\"" ) > "$OUT/logs/$name.log" 2>&1 && [ -f "$OUT/$name.json" ]; then
      echo "DONE $name gpu=$gpu $((SECONDS - t0))s" >> "$OUT/status.txt"
    else
      echo "FAIL $name gpu=$gpu $((SECONDS - t0))s (see logs/$name.log)" >> "$OUT/status.txt"
    fi
  done < "$TABLE"
}
for s in $(seq 0 $((SLOTS - 1))); do worker "$s" & WORKERS="$WORKERS $!"; sleep 1; done
wait
echo "$(date +%T) finished; status:"; cat "$OUT/status.txt" 2>/dev/null
