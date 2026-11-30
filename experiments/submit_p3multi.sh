#!/bin/bash
#SBATCH --job-name=p3-focp
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=6:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/p3_%x_%A_%a.out
#SBATCH --error=logs/p3_%x_%A_%a.err

# P3 (experiments/probe_p3multi.py): FO-CP with three learned constraints on the
# reactor (benzene >= 50, ethane <= 0.055, H2 recovery >= 0.62), one run per
# array index (noise redraw k with cost vector k), 6 parallel starts.
#   sbatch --array=0-19 experiments/submit_p3multi.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS="${SLURM_CPUS_PER_TASK:-6}"
python experiments/probe_p3multi.py --stage focp --redraw "${SLURM_ARRAY_TASK_ID:-0}"
