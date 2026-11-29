#!/bin/bash
#SBATCH --job-name=focp-f2fast
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=6:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/focp_f2fast_%A_%a.out
#SBATCH --error=logs/focp_f2fast_%A_%a.err

# Paired check of the FO-CP speed-ups S1 + S2 (paper/paper_plan.md,
# "Speed-ups"): F2's multistart loop at s = 1 on the STORED theta0, clean fits
# and radius (c), with the six starts in parallel (FOCP_WORKERS=6, one
# process and one thread each) and the closed-form mixed derivative
# (FOCP_LTY=closed). Output tagged _fast beside the stored f2_*.json; no
# attack (it is reporting only). Compare clean / truth / cost and wall time
# with the stored F2 runs, redraw by redraw.
#   sbatch --array=0-19,100-119 experiments/submit_f2_fast.sh
#   tasks < 100: arm net, else arm ode; redraw T % 100
# 24G: each worker's vectorized Hessian peaks at about 1.5 GB (8G was OOM-killed
# with 6 workers, job 30996724).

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
export FOCP_WORKERS="${FOCP_WORKERS:-6}" FOCP_LTY="${FOCP_LTY:-closed}"

T="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$T" -lt 100 ]; then ARM=net; else ARM=ode; fi
python experiments/probe_focp.py --stage f2 --arm "$ARM" --redraw $(( T % 100 )) --threads 1 \
    --variants multi --suffix _fast --no-attack
