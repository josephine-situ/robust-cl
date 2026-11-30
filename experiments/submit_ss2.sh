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
#   Per redraw (fits, theta0 polished, baseline fits, radius over all cohorts; 6 workers):
#   STAGE=fit  sbatch --array=0-1 -J ss2-fit experiments/submit_ss2.sh            # array index = redraw
#   Per (redraw K, cohort = array index): FO-CP at R_union and R_cohort, nominal, margins,
#   conformal, C-MICL, wrapper; resumable:
#   STAGE=run K=0 sbatch --array=0-95 -J ss2-run --dependency=afterok:<fit> experiments/submit_ss2.sh
#   (S="1 0.5" radius scales of R_union and R_cohort, S="" none; FB="4 3 2 1.5 1 0.5" the
#   certified-fallback ladder below the cohort's own radius; TL the wrapper's limit, s)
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
case "${STAGE:?set STAGE=screen|cv|fit|run}" in
  screen) python experiments/probe_ss2.py --stage screen --arch "${ARCHS[$T]}" ;;
  cv)     python experiments/probe_ss2.py --stage cv --arch "${ARCHS[$T]}" ;;
  fit)    export FOCP_WORKERS="${SLURM_CPUS_PER_TASK:-6}"
          python experiments/probe_ss2.py --stage fit --redraw "$T" ;;
  run)    export FOCP_WORKERS="${SLURM_CPUS_PER_TASK:-6}"
          python experiments/probe_ss2.py --stage run --redraw "${K:?set K=redraw}" --cohort "$T"               --scales ${S-1} ${FB:+--fallback $FB} --time-limit "${TL:-3600}" ;;
esac
