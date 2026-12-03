#!/bin/bash
#SBATCH --job-name=bootcal
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/bootcal_%x_%A_%a.out
#SBATCH --error=logs/bootcal_%x_%A_%a.err

# Simulation-calibrated constant margin (experiments/probe_bootcal.py), PER redraws
# per task (checkpointed per simulation, so a requeue resumes). One array per setting:
#   INST=reactor_ode sbatch --array=0-24 -J bc-ode experiments/submit_bootcal.sh
#   INST=reactor_net sbatch --array=0-24 -J bc-net experiments/submit_bootcal.sh
#   INST=wfp         sbatch --array=0-24 -J bc-wfp experiments/submit_bootcal.sh
#   INST=grid        sbatch --array=0-24 -J bc-grid experiments/submit_bootcal.sh
#   INST=pricing2 GRB_THREADS=6 sbatch --array=0-24 -c 6 -J bc-p2 experiments/submit_bootcal.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} inst ${INST:-?} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS="${GRB_THREADS:-1}"
export MIP_LIMIT="${MIP_LIMIT:-3600}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
T="${SLURM_ARRAY_TASK_ID:-0}"
PER="${PER:-4}"
for K in $(seq $(( PER * T )) $(( PER * T + PER - 1 ))); do
  python experiments/probe_bootcal.py --inst "${INST:?}" --redraw "$K" --B "${B:-50}"
done
