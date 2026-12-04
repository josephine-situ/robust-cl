#!/bin/bash
#SBATCH --job-name=nsweep
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/nsweep_%x_%A_%a.out
#SBATCH --error=logs/nsweep_%x_%A_%a.err

# Training-size sweep (experiments/probe_nsweep.py; JS, 2026-12-04). One array per
# instance and n; PER redraws per task (default 1; array index T: redraws PER*T .. PER*T+PER-1).
# Every stage checkpoints per row, so a requeue resumes.
#   INST=wfp  N=1250 sbatch --array=0-99 -J ns-wfp1250 experiments/submit_nsweep.sh
#   INST=wfp  N=5000 sbatch --array=0-99 -J ns-wfp5000 experiments/submit_nsweep.sh
#   INST=grid N=150  PER=2 sbatch --array=0-49 -J ns-grid150 experiments/submit_nsweep.sh
#   INST=grid N=600  PER=2 sbatch --array=0-49 -J ns-grid600 experiments/submit_nsweep.sh
# Smoke test (redraw 900, deleted afterwards):
#   INST=wfp N=1250 K0=900 PER=1 sbatch -p mit_quicktest -t 15 --no-requeue -J ns-smoke experiments/submit_nsweep.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} inst ${INST:-?} n ${N:-?} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS="${SLURM_CPUS_PER_TASK:-6}"
export FOCP_WORKERS="${SLURM_CPUS_PER_TASK:-6}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
T="${SLURM_ARRAY_TASK_ID:-0}"
PER="${PER:-1}"
K0="${K0:-0}"
for K in $(seq $(( K0 + PER * T )) $(( K0 + PER * T + PER - 1 ))); do
  python experiments/probe_nsweep.py --inst "${INST:?}" --n "${N:?}" --redraw "$K"
done
