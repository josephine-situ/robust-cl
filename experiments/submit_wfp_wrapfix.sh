#!/bin/bash
#SBATCH --job-name=wfp-wrapfix
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=4:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/wfp_wrapfix_%A_%a.out
#SBATCH --error=logs/wfp_wrapfix_%A_%a.err

# Dead bootstrap fits in W2 / W3 (check_dead_fits.py, 2026-11-30): per redraw
# (array index = redraw), refit the dead networks with the guarded cold_fit, then
# rerun the wrapper at P = 20 (a grid) and P = 50 (a = 0) where results were moved.
#   sbatch --array=2,7,12,... experiments/submit_wfp_wrapfix.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} redraw ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
K="${SLURM_ARRAY_TASK_ID:-0}"
python experiments/probe_wfp.py --stage wrapfix --redraw "$K" --threads 1
python experiments/probe_wfp.py --stage wrapper --redraw "$K" --threads 1
python experiments/probe_wfp.py --stage wrapper --redraw "$K" --threads 1 --wrap-p 50
