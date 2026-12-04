# Cluster settings; override any of these in your shell before running submit.sh.
: "${OUT:=$PWD/../../results}"              # shared storage for tasks/, results/, runs/
: "${VENV:=$PWD/../../.venv}"               # python -m venv .venv && pip install -e .
: "${ARRAY_CMP:=24}" "${ARRAY_ALPHA:=16}" "${ARRAY_RANK:=48}"
export OUT ARRAY_CMP ARRAY_ALPHA ARRAY_RANK
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
command -v module >/dev/null 2>&1 && module load python/3.11 2>/dev/null || true
source "$VENV/bin/activate"
