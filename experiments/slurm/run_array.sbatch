#!/bin/bash
#SBATCH --job-name=sctas
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.log
# One array task runs every STRIDE-th line of TASKS. Submitted by submit.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source ./env.sh
python ../run_tasks.py --tasks "$TASKS" --index "$SLURM_ARRAY_TASK_ID" --stride "$STRIDE" --out "$OUT"
