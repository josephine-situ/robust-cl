#!/bin/bash
#SBATCH --job-name=lincurv
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-4
#SBATCH --output=logs/lincurv_%A_%a.out
#SBATCH --error=logs/lincurv_%A_%a.err

# How nearly linear is each constraint (2026-12-16)? probe_linearity.py, task i:
# setting SETTINGS[i], redraws 0-9 (done ones skipped), on the stored theta0 and radius (c).
#   sbatch experiments/submit_linearity.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
S=(ode net wfp grid pricing2)
I=${SLURM_ARRAY_TASK_ID:-0}
for K in 0 1 2 3 4 5 6 7 8 9; do python experiments/probe_linearity.py --setting "${S[$I]}" --redraw "$K"; done
