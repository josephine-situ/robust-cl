#!/bin/bash
#SBATCH --job-name=cmargin
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/cmargin_%x_%A_%a.out
#SBATCH --error=logs/cmargin_%x_%A_%a.err

# Certified margins on the reactor (both arms) and WFP (experiments/probe_cmargin.py),
# FO-CP's prescribed radius and separation under the 1-hour, 6-core budget; PER redraws
# per task (checkpointed per iteration, so a requeue resumes):
#   INST=reactor_ode sbatch --array=0-24 -J cm-ode experiments/submit_cmargin.sh
#   INST=reactor_net sbatch --array=0-24 -J cm-net experiments/submit_cmargin.sh
#   INST=wfp         sbatch --array=0-24 -J cm-wfp experiments/submit_cmargin.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} inst ${INST:-?} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS="${GRB_THREADS:-1}"
export FOCP_WORKERS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
T="${SLURM_ARRAY_TASK_ID:-0}"
PER="${PER:-4}"
for K in $(seq $(( PER * T )) $(( PER * T + PER - 1 ))); do
  python experiments/probe_cmargin.py --inst "${INST:?}" --redraw "$K"
done
