#!/bin/bash
#SBATCH --job-name=chemo-real
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=4:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/chemo_real_%x_%A_%a.out
#SBATCH --error=logs/chemo_real_%x_%A_%a.err

# Real-chemotherapy FO-CP pilot (experiments/probe_chemo_real.py; R5, JS 2026-12-04).
#   CV on the real labels, one architecture per task (those that passed SS2's screen):
#   STAGE=cv  sbatch --array=0-3 -J chemo-cv -p mit_quicktest -t 15 -c 1 --mem 8G --no-requeue experiments/submit_chemo_real.sh
#   Fits, out-of-fold sigma, theta0, radius (c) over the 10 cohorts' slices (6 workers):
#   STAGE=fit sbatch -J chemo-fit --dependency=afterok:<cv> experiments/submit_chemo_real.sh
#   Per cohort (array index = cohort / 10): nominal, margins, FO-CP at R_union and R_cohort,
#   each under the 1-hour, 6-core budget (BUDGET, s; EXTRA = more probe flags):
#   STAGE=run sbatch --array=0-9 -J chemo-run --dependency=afterok:<fit> experiments/submit_chemo_real.sh
#   Or all 10 cohorts in one job when the array would hit the submit cap:
#   STAGE=runall sbatch -J chemo-runall -t 12:00:00 experiments/submit_chemo_real.sh
#   Smoke test (one cohort, short budget, union radius only):
#   STAGE=run BUDGET=240 EXTRA=--union-only sbatch --array=0 -J chemo-smoke -p mit_quicktest -t 15 --no-requeue ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} stage ${STAGE:-?} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS="${SLURM_CPUS_PER_TASK:-1}"   # the 6-core budget: Gurobi gets the job's CPUs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS="${SLURM_CPUS_PER_TASK:-1}"
T="${SLURM_ARRAY_TASK_ID:-0}"
ARCHS=(5 10x5 20x10 32x32)
case "${STAGE:?set STAGE=cv|fit|run|summary}" in
  cv)      python experiments/probe_chemo_real.py --stage cv --arch "${ARCHS[$T]}" ;;
  fit)     python experiments/probe_chemo_real.py --stage fit ;;
  run)     python experiments/probe_chemo_real.py --stage run --cohort $(( 10 * T )) --budget "${BUDGET:-3600}" ${EXTRA:-} ;;
  runall)  for C in 0 10 20 30 40 50 60 70 80 90; do      # one job, cohorts in turn (submit cap); resumable
             python experiments/probe_chemo_real.py --stage run --cohort "$C" --budget "${BUDGET:-3600}" ${EXTRA:-}
           done ;;
  summary) python experiments/probe_chemo_real.py --stage summary ;;
esac
