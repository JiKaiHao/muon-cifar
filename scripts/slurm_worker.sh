#!/bin/bash
# One GPU allocation that executes queued phase scripts in order.
#
# GPU queue waits on this cluster are long, so a single job stays alive and
# runs whatever is dropped into $QUEUE as NNN-name.sh, oldest name first. Each
# script runs from the repository root with the project environment active.
# The job exits after IDLE_LIMIT seconds with an empty queue, or when a file
# named STOP appears. A script that fails halts the queue (later scripts stay
# pending) so that a broken phase is never silently skipped.
#
#   sbatch scripts/slurm_worker.sh
#
#SBATCH --job-name=muon_airbench
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=runs/_slurm/worker-%j.log

set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
QUEUE="$REPO/runs/_slurm/queue"
DONE="$REPO/runs/_slurm/done"
IDLE_LIMIT="${IDLE_LIMIT:-1500}"
mkdir -p "$QUEUE" "$DONE"
# The same script may be queued on several partitions; only the first to start
# does the work, so results in one output root never mix GPU types.
if ! mkdir "$REPO/runs/_slurm/LOCK" 2>/dev/null; then
  # A worker killed at its time limit cannot remove its lock. The lock is
  # stale when no other worker job of this user is running.
  others=$(squeue -h -u "$USER" -n muon_airbench -t R -o %i | grep -v -x "${SLURM_JOB_ID:-0}" || true)
  if [ -n "$others" ]; then
    echo "worker $others holds the lock; exiting"
    exit 0
  fi
  echo "taking over a stale lock"
fi
trap 'rm -rf "$REPO/runs/_slurm/LOCK" "$REPO/runs/_slurm/RUNNING"' EXIT

source "$REPO/../envs/muon/bin/activate"
export PYTHONUNBUFFERED=1
# Compiler caches go to node-local scratch; nothing here affects results.
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/inductor"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton"

echo "worker start $(date -Is) job=${SLURM_JOB_ID:-none} host=$(hostname)"
nvidia-smi
echo started > "$REPO/runs/_slurm/RUNNING"

idle=0
while [ ! -e "$QUEUE/STOP" ]; do
  next=$(ls "$QUEUE" 2>/dev/null | grep -E '\.sh$' | sort | head -n 1)
  if [ -z "$next" ]; then
    if [ "$idle" -ge "$IDLE_LIMIT" ]; then
      echo "idle limit reached $(date -Is)"
      break
    fi
    sleep 15
    idle=$((idle + 15))
    continue
  fi
  idle=0
  name="${next%.sh}"
  echo "=== begin $name $(date -Is)"
  bash "$QUEUE/$next" > "$DONE/$name.log" 2>&1
  code=$?
  echo "$code" > "$DONE/$name.exit"
  mv "$QUEUE/$next" "$DONE/$next"
  echo "=== end $name exit=$code $(date -Is)"
  if [ "$code" -ne 0 ]; then
    echo "halting queue after failure in $name"
    touch "$QUEUE/STOP"
  fi
done
rm -f "$REPO/runs/_slurm/RUNNING"
echo "worker exit $(date -Is)"
