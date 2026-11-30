#!/bin/bash
#SBATCH --job-name=wfp-redo
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=6:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/wfp_redo_%j.out
#SBATCH --error=logs/wfp_redo_%j.err

# Every WFP stage on the CV network for ONE redraw (K, default 91), in order:
# FO-CP + nominal + margins + C-MICL + conformal, FO-CP at s = 0.5 and 0.75,
# FO-CP with sigma-hat, the wrapper (P = 20, a grid; then P = 50 at a = 0), the
# one-sided conformal stage. For a redraw whose stored theta0 was a dead fit
# (redraw 91, 2026-11-30): its old files are moved to superseded_dead_theta0/
# first, and probe_focp's cold_fit now rejects dead fits. Resumable per stage.
#   K=91 sbatch experiments/submit_wfp_redo.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} redraw ${K:-91} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS=6
K="${K:-91}"
W="python experiments/probe_wfp.py --redraw $K --threads 1"
$W --stage focp --net cv
$W --stage focp --net cv --r-scale 0.5
$W --stage focp --net cv --r-scale 0.75
$W --stage focp --net cv --sigma-hat
$W --stage wrapper
$W --stage wrapper --wrap-p 50
$W --stage conf1
