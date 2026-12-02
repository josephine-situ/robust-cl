#!/bin/bash
#SBATCH --job-name=posterior
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/posterior_%A_%a.out
#SBATCH --error=logs/posterior_%A_%a.err

# The check at the final decision (experiments/probe_posterior.py; JS 2026-12-02,
# item C): 200 fresh-noise retrains per redraw, every stored decision scored.
# INST=reactor|wfp|grid|pricing|pricing2 (ARM=ode|net for the reactor). Task T does
# redraws PER*T .. PER*T+PER-1 (PER default 10), so 100 redraws are 10 tasks.
# Resumable: retrains are stored per redraw (posterior_*.npz).
#   INST=grid sbatch --array=0-9 experiments/submit_posterior.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} inst ${INST:-?} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS="${SLURM_CPUS_PER_TASK:-1}"
T="${SLURM_ARRAY_TASK_ID:-0}"
PER="${PER:-10}"
for K in $(seq $(( PER * T )) $(( PER * T + PER - 1 ))); do
  python experiments/probe_posterior.py --inst "${INST:?}" --arm "${ARM:-ode}" --redraw "$K" ${EXTRA:-} \
      || echo "redraw $K failed"
done
