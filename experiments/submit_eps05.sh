#!/bin/bash
#SBATCH --job-name=eps05
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/eps05_%x_%A_%a.out
#SBATCH --error=logs/eps05_%x_%A_%a.err

# A second target level (2026-12-04): FO-CP at radius (c) for eps = 0.05, read off
# each redraw's stored 200 draws (the 191st smallest W; no new draws), known sigma,
# under the 1-hour, 6-core budget per decision: reactor and WFP as R4 (each master
# gets the rest of the hour, no round cap), grid and pricing2 as pricing2's
# prescribed rows (60-s intermediate masters, MIP start; the certified row ..c).
# PER redraws per task (checkpointed, resumable):
#   INST=reactor_ode sbatch --array=0-24 -J e05-ode experiments/submit_eps05.sh
#   INST=reactor_net sbatch --array=0-24 -J e05-net experiments/submit_eps05.sh
#   INST=wfp         sbatch --array=0-24 -J e05-wfp experiments/submit_eps05.sh
#   INST=grid        sbatch --array=0-24 -J e05-grid experiments/submit_eps05.sh
#   INST=pricing2    sbatch --array=0-24 -J e05-p2 experiments/submit_eps05.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} inst ${INST:-?} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=6
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS=6 FOCP_LTY=closed
T="${SLURM_ARRAY_TASK_ID:-0}"
PER="${PER:-4}"
for K in $(seq $(( PER * T )) $(( PER * T + PER - 1 ))); do
  case "${INST:?}" in
    reactor_ode|reactor_net)
      python experiments/probe_focp.py --stage f2 --arm "${INST#reactor_}" --redraw "$K" --threads 1 \
          --variants multi --budget 3600 --max-iter 500 --no-attack --radius-eps 0.05 ;;
    wfp)
      python experiments/probe_wfp.py --stage focp --net cv --redraw "$K" --threads 1 \
          --budget 3600 --max-iter 500 --radius-eps 0.05 ;;
    grid|pricing2)
      if [ "$INST" = grid ]; then
        # compute matching (same run file, so in the same task, before FO-CP): the grid's
        # wrapper solves that stopped at the hour on one core, again on 6 (no-op elsewhere)
        python experiments/probe_multi.py --inst grid --stage run --redraw "$K" --time-limit 3600             --redo-limit-hit wrapper --scales --gap-scales
      fi
      python experiments/probe_multi.py --inst "$INST" --stage run --redraw "$K" --skip-baselines \
          --scales 1 --gap-scales --mip-start --budget 3600 --inter-limit 60 --radius-eps 0.05 ;;
  esac
done
