#!/bin/bash
# Write the task lists and submit the three studies:  bash submit.sh [all|cmp|alpha|rank]
# Extra make_tasks.py options go in TASK_ARGS, e.g.  TASK_ARGS="--reps 20" bash submit.sh
# Resubmitting is safe: finished runs are skipped.
set -euo pipefail
cd "$(dirname "$0")"
export SLURM_SUBMIT_DIR="$PWD"
source ./env.sh
mkdir -p logs "$OUT/tasks"
python ../make_tasks.py --outdir "$OUT/tasks" ${TASK_ARGS:-}
for study in cmp alpha rank; do
  if [[ "${1:-all}" == all || "${1:-all}" == "$study" ]]; then
    n_var="ARRAY_${study^^}"; n="${!n_var}"
    TASKS="$OUT/tasks/tasks_$study.jsonl" STRIDE="$n" \
      sbatch --job-name="sctas_$study" --export=ALL --array=0-$((n - 1)) run_array.sbatch
  fi
done
