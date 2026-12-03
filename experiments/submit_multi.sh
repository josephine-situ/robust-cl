#!/bin/bash
#SBATCH --job-name=multi
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/multi_%x_%A_%a.out
#SBATCH --error=logs/multi_%x_%A_%a.err

# The grid and pricing examples (experiments/probe_multi.py). INST=grid|pricing.
#   Model choice (one architecture per task; ARCHS below):
#   INST=grid STAGE=screen sbatch --array=0-4 -J grid-screen -p mit_quicktest -t 15 -c 1 --mem 8G --no-requeue experiments/submit_multi.sh
#   INST=grid STAGE=cv     sbatch --array=0-4 -J grid-cv -c 1 --mem 8G -t 6:00:00 --dependency=afterany:<screen> experiments/submit_multi.sh
#   Per redraw (array index = redraw): fits, baseline fits, radius (c); then every method:
#   INST=grid STAGE=fit sbatch --array=0-99 -J grid-fit experiments/submit_multi.sh
#   INST=grid STAGE=run sbatch --array=0-99 -J grid-run --dependency=aftercorr:<fit> experiments/submit_multi.sh
#   (TL = the wrapper's Gurobi limit in seconds, default 3600; EXTRA = more probe flags)
#   R3 (2026-12-03), recipe step 1 (estimated sigma), then FO-CP at s = 1 with it:
#   INST=grid STAGE=sigmahat sbatch --array=0-99 -J grid-sh experiments/submit_multi.sh
#   INST=grid STAGE=run EXTRA="--sigma-hat --skip-baselines --scales 1 --gap-scales" sbatch --array=0-99 ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} inst ${INST:-?} stage ${STAGE:-?} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS="${GRB_THREADS:-1}"   # Gurobi threads (the budget pilot: the job's CPUs)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS="${SLURM_CPUS_PER_TASK:-1}"
T="${SLURM_ARRAY_TASK_ID:-0}"
ARCHS=(5 10x5 16x16 20x10 32x32)
case "${STAGE:?set STAGE=screen|cv|fit|run}" in
  screen) python experiments/probe_multi.py --inst "${INST:?}" --stage screen --arch "${ARCHS[$T]}" ;;
  cv)     python experiments/probe_multi.py --inst "${INST:?}" --stage cv --arch "${ARCHS[$T]}" ;;
  fit|run|sigmahat)
    # PER redraws per task (default 1: task T = redraw T), to stay under preemptable's
    # 256-job submit cap; stages that share a run file must use the same PER (aftercorr).
    PER="${PER:-1}"
    for K in $(seq $(( PER * T )) $(( PER * T + PER - 1 ))); do
      case "$STAGE" in
        fit)      python experiments/probe_multi.py --inst "${INST:?}" --stage fit --redraw "$K" ${EXTRA:-} ;;
        run)      python experiments/probe_multi.py --inst "${INST:?}" --stage run --redraw "$K" --time-limit "${TL:-3600}" ${EXTRA:-} ;;
        sigmahat) python experiments/probe_multi.py --inst "${INST:?}" --stage sigmahat --redraw "$K" ${EXTRA:-} ;;
      esac
    done ;;
esac
