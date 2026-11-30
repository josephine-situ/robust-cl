#!/bin/bash
#SBATCH --job-name=focp-radsh
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=4:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/focp_radsh_%A_%a.out
#SBATCH --error=logs/focp_radsh_%A_%a.err

# Recipe step 1 (paper/paper_plan.md): the method's sigma estimated from 5-fold
# out-of-fold residuals (sigmahat_*.json), then radius (c) at that sigma
# (radius_c_*_sh.json), on the stored theta0. CPU only; the FO-CP loops that use
# them run on a GPU (submit_f2_gpu.sh with SH=1).
# Task T covers indices I = T*CHUNK ... (CHUNK default 10): arm net for I < 100,
# arm ode otherwise; redraw I % 100.
#   sbatch --array=0-19 experiments/submit_radius_sh.sh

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
    python experiments/probe_focp.py --stage radius_c --arm "$ARM" --redraw $(( I % 100 )) --threads 1 --sigma-hat
done
