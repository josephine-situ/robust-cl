#!/bin/bash
#SBATCH --job-name=focp-f2conf1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=2:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/focp_f2conf1_%A_%a.out
#SBATCH --error=logs/focp_f2conf1_%A_%a.err

# One-sided split conformal and C-MICL (JS, 2026-11-29) on F2's stored
# baseline fits (job 30532214): rows conformal1 / cmicl1 for every alpha, the
# published two-sided q at alpha = 0.1 re-derived and asserted equal to
# f2base's (pairing check). Same 120 s limit as f2_base.
# Task T covers indices I = T*CHUNK ... T*CHUNK + CHUNK - 1 (CHUNK default 10):
# arm net for I < 100, arm ode otherwise; redraw I % 100. About 25 s each, and
# the per-user submit limit (about 200 queued jobs) rules out one task per run.
#   sbatch --array=0-19 experiments/submit_f2_conf1.sh
# ONE thread (see submit_f2.sh).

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

T="${SLURM_ARRAY_TASK_ID:-0}"
CHUNK="${CHUNK:-10}"
for I in $(seq $(( T * CHUNK )) $(( T * CHUNK + CHUNK - 1 ))); do
    if [ "$I" -lt 100 ]; then ARM=net; else ARM=ode; fi
    python experiments/probe_focp.py --stage f2_conf1 --arm "$ARM" --redraw $(( I % 100 )) --threads 1
done
