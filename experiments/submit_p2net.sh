#!/bin/bash
#SBATCH --job-name=p2net
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=3:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/p2net_%x_%A_%a.out
#SBATCH --error=logs/p2net_%x_%A_%a.err

# Probe P2-net (experiments/probe_p2net.py): SS2 go/no-go, PROPOSED design.
#   STAGE=truth sbatch -J p2net-truth experiments/submit_p2net.sh
#   STAGE=runs  sbatch --array=0-11 -J p2net-runs --dependency=afterok:<truth> experiments/submit_p2net.sh
#               8 runs (cohorts) per task, 96 in all; resumable per run
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} stage ${STAGE:-?} on $(hostname) at $(date)"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
T="${SLURM_ARRAY_TASK_ID:-0}"
case "${STAGE:?set STAGE=truth|runs}" in
  truth) python experiments/probe_p2net.py --stage truth ;;
  runs)  python experiments/probe_p2net.py --stage runs --first $(( 8 * T )) --n 8 ;;
esac
