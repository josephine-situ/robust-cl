#!/bin/bash
#SBATCH --job-name=net-cv
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-9
#SBATCH --output=logs/net_cv_%x_%A_%a.out
#SBATCH --error=logs/net_cv_%x_%A_%a.err

# The network's architecture by MIO screen + CV (probe_focp.screen_net, cv_net),
# one architecture per task, ARCHS[T] (probe_focp.NN_ARCHS):
#   INSTANCE=reactor|wfp STAGE=screen sbatch -J net-screen experiments/submit_net_cv.sh
#   INSTANCE=reactor|wfp STAGE=cv sbatch -J net-cv --dependency=afterok:<screen> ...
# The CV task of an architecture that failed the screen exits at once.
# Resumable (screen: one file per architecture; CV: per alpha). ONE thread.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} ${INSTANCE:-?} ${STAGE:-?} on $(hostname) at $(date)"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore

T="${SLURM_ARRAY_TASK_ID:-0}"
ARCHS=(5 10 20 50 100 10x5 20x5 32x32 64x64 64x64x64)
A=${ARCHS[$T]}
case "${INSTANCE:?set INSTANCE=reactor|wfp}:${STAGE:?set STAGE=screen|cv}" in
  reactor:screen) python experiments/probe_focp.py --stage screen_net --arch "$A" ;;
  reactor:cv)     python experiments/probe_focp.py --stage cv_net --arch "$A" ;;
  wfp:screen)     python experiments/probe_wfp.py --stage net_screen --arch "$A" ;;
  wfp:cv)         python experiments/probe_wfp.py --stage net_cv --arch "$A" ;;
esac
