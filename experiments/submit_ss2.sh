#!/bin/bash
#SBATCH --job-name=ss2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=6:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/ss2_%x_%A_%a.out
#SBATCH --error=logs/ss2_%x_%A_%a.err

# SS2 with FO-CP (experiments/probe_ss2.py; paper_plan.md "Third example", I19).
#   Model choice (one architecture per task; ARCHS below):
#   STAGE=screen sbatch --array=0-3 -J ss2-screen -p mit_quicktest -t 15 -c 1 --mem 8G experiments/submit_ss2.sh
#   STAGE=cv     sbatch --array=0-3 -J ss2-cv -c 1 --mem 8G --dependency=afterok:<screen> experiments/submit_ss2.sh
#   Runs (one cohort per task, 6 workers; resumable per radius block and per iteration):
#   STAGE=run    sbatch --array=0-4 -J ss2-run experiments/submit_ss2.sh   # pilot; s = 1, 0.5, 0.25
#   STAGE=run S="1" sbatch --array=... experiments/submit_ss2.sh           # other radius scales
#   Baselines on the stored fits (after the run stage):
#   STAGE=base    sbatch --array=0-4 -J ss2-base -c 1 --mem 8G experiments/submit_ss2.sh
#   STAGE=wrapper sbatch --array=0-4 -J ss2-wrap -c 1 --mem 8G experiments/submit_ss2.sh   # P=50 for more models
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} stage ${STAGE:-?} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
T="${SLURM_ARRAY_TASK_ID:-0}"
ARCHS=(5 10x5 20x10 32x32)
case "${STAGE:?set STAGE=screen|cv|run|base|wrapper}" in
  screen) python experiments/probe_ss2.py --stage screen --arch "${ARCHS[$T]}" ;;
  cv)     python experiments/probe_ss2.py --stage cv --arch "${ARCHS[$T]}" ;;
  run)    export FOCP_WORKERS="${SLURM_CPUS_PER_TASK:-6}"
          # radius scales in sequence (they share the run's JSON and its radius)
          for SC in ${S:-1 0.5 0.25}; do
              python experiments/probe_ss2.py --stage run --run "$T" --r-scale "$SC"
          done ;;
  base)   python experiments/probe_ss2.py --stage base --run "$T" ;;
  wrapper) python experiments/probe_ss2.py --stage wrapper --run "$T" --wrap-p "${P:-20}" ;;
esac
