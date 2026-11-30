#!/bin/bash
#SBATCH --job-name=sigrob
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=6:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/sigrob_%A_%a.out
#SBATCH --error=logs/sigrob_%A_%a.err

# Robust sigma-hat candidates (experiments/probe_sigma_robust.py) on the stored
# theta0 of the reactor arms and WFP. Task T covers indices I = T*CHUNK ...
# (CHUNK default 10): I < 100 arm net, I < 200 arm ode, else WFP; redraw I % 100.
#   sbatch --array=0-29 experiments/submit_sigma_robust.sh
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
T="${SLURM_ARRAY_TASK_ID:-0}"
CHUNK="${CHUNK:-10}"
for I in $(seq $(( T * CHUNK )) $(( T * CHUNK + CHUNK - 1 ))); do
    if [ "$I" -lt 100 ]; then INST=net; elif [ "$I" -lt 200 ]; then INST=ode; else INST=wfp; fi
    python experiments/probe_sigma_robust.py --inst "$INST" --first $(( I % 100 )) --n 1
done
