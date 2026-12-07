#!/bin/bash
#SBATCH --job-name=cmatch
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/cmatch_%A_%a.out
#SBATCH --error=logs/cmatch_%A_%a.err

# Compute matching (2026-12-04): every method gets one hour on six cores per
# decision. experiments/audit_limits.py lists the reported solves the protocol could
# have bound below that: single solves that stopped at 120 s on one core (reactor and
# WFP C-MICL), wrapper solves that stopped at the hour on ONE core (reactor P = 20,
# grid), and estimated-sigma FO-CP loops that hit a 120-s master or the 20-round cap
# (reactor, WFP; R4's test). Each is rerun here on the same stored fits, at 3,600 s on
# 6 Gurobi threads (FO-CP: --budget 3600, 6 parallel separation starts, no round cap,
# as R4); single solves replace their rows, the old ones kept under "superseded";
# FO-CP reruns write beside the originals with suffix _b.
# One task per line of experiments/compute_match_tasks.txt (stage:arm:redraw:kinds):
#   sbatch --array=0-60 experiments/submit_compute_match.sh
# (The grid's 7 wrapper reruns share the run file with the eps = 0.05 runs, so they run
# inside submit_eps05.sh's grid tasks.)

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

mapfile -t TASKS < experiments/compute_match_tasks.txt
IFS=: read -r ST ARM K KINDS <<< "${TASKS[${SLURM_ARRAY_TASK_ID:-0}]}"
echo "task: $ST $ARM $K $KINDS"
case "$ST" in
  f2base)   python experiments/probe_focp.py --stage f2_base --arm "$ARM" --redraw "$K" --threads 1 \
                --redo-limit-hit "$KINDS" --mip-limit 3600 ;;
  f2conf1)  python experiments/probe_focp.py --stage f2_conf1 --arm "$ARM" --redraw "$K" --threads 1 \
                --redo-limit-hit "$KINDS" --mip-limit 3600 ;;
  f2wrap)   python experiments/probe_focp.py --stage f2_wrap --arm "$ARM" --redraw "$K" --threads 1 \
                --time-limit 3600 --redo-limit-hit wrapper ;;
  f2sh)     python experiments/probe_focp.py --stage f2 --arm "$ARM" --redraw "$K" --threads 1 --sigma-hat \
                --variants multi --budget 3600 --max-iter 500 --no-attack --suffix _b ;;
  wfpconf1) python experiments/probe_wfp.py --stage conf1 --redraw "$K" --threads 1 \
                --redo-limit-hit "$KINDS" --mip-limit 3600 ;;
  wfpsh)    python experiments/probe_wfp.py --stage focp --net cv --redraw "$K" --threads 1 --sigma-hat \
                --budget 3600 --max-iter 500 --suffix _b ;;
  gridwrap) python experiments/probe_multi.py --inst grid --stage run --redraw "$K" --time-limit 3600 \
                --redo-limit-hit wrapper --scales --gap-scales ;;
  *) echo "unknown stage $ST"; exit 1 ;;
esac
