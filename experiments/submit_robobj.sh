#!/bin/bash
#SBATCH --job-name=robobj
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=1-00:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/robobj_%A_%a.out
#SBATCH --error=logs/robobj_%A_%a.err

# A robust objective on pricing2 (JS, 2026-12-04; experiments/probe_robobj.py): per
# redraw, the fit stage (theta0_r = the polished revenue network, its clean-label fit,
# radius (c) for revenue from probe_multi's own demand draws, joint with the stored
# demand W), then the run stage (the stored nominal and constraints-only FO-CP rows
# re-judged; FO-CP on constraints and objective at s = 1, 0.75, 0.5 x R_joint; the
# robust objective alone at R_obj), every FO-CP decision under the one protocol
# (1 hour on 6 cores, 60-s intermediate masters, MIP start, certified fallback).
# Resumable: each stage skips what its files already hold.
#   smoke (outputs of the run stage deleted afterwards; the fit files are kept):
#   sbatch -p mit_quicktest --time=00:15:00 --array=0 --export=ALL,PER=1,FIRST=0,SCALES=1,BUDGET=240 experiments/submit_robobj.sh
#   sbatch --array=0-49 --export=ALL,PER=2,FIRST=0 experiments/submit_robobj.sh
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
T="${SLURM_ARRAY_TASK_ID:-0}"
PER="${PER:-2}"
FIRST="${FIRST:-0}"
for K in $(seq $(( FIRST + PER * T )) $(( FIRST + PER * T + PER - 1 ))); do
  python experiments/probe_robobj.py --stage fit --redraw "$K" --threads 1 </dev/null
  python experiments/probe_robobj.py --stage run --redraw "$K" --threads 1 ${SCALES:+--scales $SCALES} ${BUDGET:+--budget $BUDGET} </dev/null
done
echo "done at $(date)"
