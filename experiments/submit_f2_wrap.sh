#!/bin/bash
#SBATCH --job-name=focp-f2wrap
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=8:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/focp_f2wrap_%A_%a.out
#SBATCH --error=logs/focp_f2wrap_%A_%a.err

# W1 (paper/paper_plan.md, "Wrapper reruns"): the reactor wrapper of f2_base,
# a in {0, 0.05, 0.1, 0.2, 0.3, 0.5}, at TL seconds (default 3600), on the
# stored fits of job 30532214 (never refit), logging every incumbent.
# Task T: arm net for T < 100, arm ode otherwise; redraw T % 100.
#   pilot (10 redraws per arm):  sbatch --array=0-9,100-109 experiments/submit_f2_wrap.sh
#   full:                        sbatch --array=0-199 experiments/submit_f2_wrap.sh
#   smoke test:  TL=60 sbatch --array=100 -p mit_quicktest -t 15:00 experiments/submit_f2_wrap.sh
# Rows are saved as they finish, so a preemption loses at most one solve.
# ONE thread (see submit_f2.sh).
# R2 (2026-12-03), P = 50 at a = 0 under the 1-hour, 6-core protocol (networks 20-49
# fitted and stored on first use):
#   WRAP_P=50 GRB_THREADS=6 sbatch --array=0-199 -c 6 --mem=16G experiments/submit_f2_wrap.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS="${GRB_THREADS:-1}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore

# PER tasks per array index (default 1), to stay under preemptable's submit cap:
#   PER=5 WRAP_P=50 GRB_THREADS=6 sbatch --array=0-39 -c 6 --mem=16G -t 12:00:00 experiments/submit_f2_wrap.sh
PER="${PER:-1}"
I="${SLURM_ARRAY_TASK_ID:-0}"
for T in $(seq $(( PER * I )) $(( PER * I + PER - 1 ))); do
  if [ "$T" -lt 100 ]; then ARM=net; else ARM=ode; fi
  python experiments/probe_focp.py --stage f2_wrap --arm "$ARM" --redraw $(( T % 100 )) \
      --threads 1 --time-limit "${TL:-3600}" --wrap-p "${WRAP_P:-20}"
done
