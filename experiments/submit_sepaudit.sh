#!/bin/bash
#SBATCH --job-name=sepaudit
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=8:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/sepaudit_%A_%a.out
#SBATCH --error=logs/sepaudit_%A_%a.err

# Separation audit (review 2026-12-21; probe_sepaudit.py): at FO-CP's reported
# decision (radius (c), eps = 0.1, known sigma, the protocol), the original
# separation's zero start replayed, then the zero start and 30 random starts with
# 50 steps and 8 halvings; no master solves. The picks (25 redraws per setting,
# seed 20261221) are fixed in results/paper_a/prelim/sepaudit_picks.json before
# the audit. One task per decision: task T audits pick T % 25 of setting T / 25
# (reactor_ode, reactor_net, wfp, grid, pricing2). Checkpointed per constraint.
#   sbatch --array=0-124 experiments/submit_sepaudit.sh
# MAP=theta0 (2026-12-22): the same audit with every trial retrained from theta0
# (the paper's training map); writes sepaudit0_*. Needs the first audit's files.
#   MAP=theta0 sbatch --array=0-124 experiments/submit_sepaudit.sh
#   STAGE=check sbatch --partition=mit_quicktest --time=0:15:00 --array=0 experiments/submit_sepaudit.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS=6 FOCP_LTY=closed
if [ "${STAGE:-run}" = check ]; then
  python experiments/probe_sepaudit.py --stage check
  exit 0
fi
T="${SLURM_ARRAY_TASK_ID:-0}"
SETTINGS=(reactor_ode reactor_net wfp grid pricing2)
python experiments/probe_sepaudit.py --stage run --map "${MAP:-warm}" --setting "${SETTINGS[$(( T / 25 ))]}" --index "$(( T % 25 ))"
