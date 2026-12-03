#!/bin/bash
#SBATCH --job-name=focp-f2bias
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/focp_f2bias_%A_%a.out
#SBATCH --error=logs/focp_f2bias_%A_%a.err

# Model bias on the reactor (JS, 2026-12-02, item B; outline Section 3, "Remark:
# the true function"). FO-CP at plain radius (c) (s = 1, the committed radius, as
# f2_<arm>_r<k>_a1_s1.json, so each run pairs with that row on the stored theta0) with
#   --bias-margin           floor raised by sqrt(max(0, sigma_hat^2 - sigma^2)), the
#                           OOF residual RMS beyond the known noise   (_s1_bias)
#   --trust hull            x in the convex hull of the training designs (_s1_hull)
#   both                                                               (_s1_bias_hull)
# 1-hour budget per decision, as decided 2026-12-02. Task T = redraw T, the ODE arm
# (the test) then the net arm (control: no bias, so the margin is pure cost).
#   sbatch --array=0-99 experiments/submit_f2_bias.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS="${GRB_THREADS:-6}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS="${FOCP_WORKERS:-6}" FOCP_LTY="${FOCP_LTY:-closed}"

# Follow-up (2026-12-02 night): does the bias margin stand in for the oversized radius?
#   SCALES="0.5 0.75" BIAS_ONLY=1 PER=5 sbatch --array=0-19 experiments/submit_f2_bias.sh
# (task T: redraws PER*T .. PER*T+PER-1; outputs f2_<arm>_r<k>_a1_s<s>_bias.json)
T="${SLURM_ARRAY_TASK_ID:-0}"
PER="${PER:-1}"
if [ -n "${BIAS_ONLY:-}" ]; then FIXES=("--bias-margin"); else FIXES=("--bias-margin" "--trust hull" "--bias-margin --trust hull"); fi
for K in $(seq $(( PER * T )) $(( PER * T + PER - 1 ))); do
  for ARM in ode net; do
    for S in ${SCALES:-1}; do
      for FIX in "${FIXES[@]}"; do
        python experiments/probe_focp.py --stage f2 --arm "$ARM" --redraw "$K" --threads 1 \
            --r-scale "$S" --variants multi --budget 3600 --max-iter 500 $FIX
      done
    done
  done
done
