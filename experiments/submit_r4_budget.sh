#!/bin/bash
#SBATCH --job-name=r4-budget
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=4:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/r4_budget_%A_%a.out
#SBATCH --error=logs/r4_budget_%A_%a.err

# R4 (paper_plan.md, "Finalization", 2026-12-03): the reactor and WFP FO-CP rows were
# run on ONE core with 120 s masters and a 20-round cap, before the 1-hour, 6-core
# budget per decision was decided (2026-12-02). Every run where that protocol could
# have bound (loop over 3,600 s on one core, not converged in 20 rounds, or a master
# stopped at its 120 s limit) is rerun here under the budget: 6 parallel separation
# starts, Gurobi on 6 threads, each master gets the rest of the hour, no round cap.
# Same stored theta0, radius and data; outputs beside the originals with suffix _b.
#   sbatch --array=0-9 experiments/submit_r4_budget.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=6
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS=6 FOCP_LTY=closed

# instance:arm:scale:redraw (from experiments/audit_budget.py, 2026-12-03)
RUNS=(reactor:net:1:18 reactor:net:1:54 reactor:net:1:72 reactor:net:1:86
      reactor:ode:0.75:86 reactor:ode:1:44 reactor:ode:1:86
      wfp:-:1:50 wfp:-:1:78 wfp:-:0.75:81)
IFS=: read -r INST ARM S K <<< "${RUNS[${SLURM_ARRAY_TASK_ID:-0}]}"
if [ "$INST" = reactor ]; then
  python experiments/probe_focp.py --stage f2 --arm "$ARM" --redraw "$K" --threads 1 \
      --r-scale "$S" --variants multi --budget 3600 --max-iter 500 --suffix _b
else
  python experiments/probe_wfp.py --stage focp --redraw "$K" --threads 1 --net cv \
      --r-scale "$S" --budget 3600 --max-iter 500 --suffix _b
fi
