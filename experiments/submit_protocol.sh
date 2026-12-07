#!/bin/bash
#SBATCH --job-name=proto
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/proto_%x_%A_%a.out
#SBATCH --error=logs/proto_%x_%A_%a.err

# One FO-CP protocol for every decision (JS, 2026-12-04): probe_multi's focp() with
# --budget 3600 --inter-limit 60 --mip-start and the certified fallback, as pricing
# already runs it (the paper's "Budget" paragraph): one hour on 6 cores per decision,
# 60-s intermediate masters (one with no incumbent gets the rest of the hour), no
# round cap, MIP start, separation starts in parallel, the cheapest certified decision
# reported with its master's status. Per redraw: eps = 0.1 (the stored radius (c)),
# eps = 0.05 (the 191st of the same 200 draws), then estimated sigma. New files / rows
# (_sb60, focpsb60*), nothing committed is overwritten. The grid's tasks first rerun
# its wrapper solves that hit the hour on one core (compute matching; same run file).
# Checkpointed, resumable. PER redraws per task:
#   INST=reactor_ode sbatch --array=0-49 -J p-ode  --export=ALL,INST=reactor_ode,PER=2 experiments/submit_protocol.sh
#   INST=reactor_net sbatch --array=0-49 -J p-net  --export=ALL,INST=reactor_net,PER=2 experiments/submit_protocol.sh
#   INST=wfp         sbatch --array=0-49 -J p-wfp  --export=ALL,INST=wfp,PER=2         experiments/submit_protocol.sh
#   INST=grid        sbatch --array=0-49 -J p-grid --export=ALL,INST=grid,PER=2        experiments/submit_protocol.sh
# The frontier (FRONTIER=1, a second array once the first is under way): reactor and WFP
# at s = 0.5, 0.75 x radius (c), own files _s<s>_sb60:
#   INST=reactor_ode FRONTIER=1 sbatch --array=0-49 -J pf-ode --export=ALL,INST=reactor_ode,PER=2,FRONTIER=1 ...
# The grid's frontier (s = 0.25, 0.35, 0.5, 0.75) shares the redraw's run file, so it runs
# at the end of the grid task itself. (pricing2: every scale, eps = 0.1 and estimated
# sigma already ran under the protocol; eps = 0.05 is submit_eps05.sh, job 31603202.)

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
PER="${PER:-2}"
P="--budget 3600 --inter-limit 60 --mip-start"
for K in $(seq $(( PER * T )) $(( PER * T + PER - 1 ))); do
  case "${INST:?}" in
    reactor_ode|reactor_net)
      F="python experiments/probe_focp.py --stage f2 --arm ${INST#reactor_} --redraw $K --threads 1 --variants multi --no-attack $P"
      if [ "${FRONTIER:-0}" = 1 ]; then $F --r-scale 0.5; $F --r-scale 0.75; continue; fi
      $F
      $F --radius-eps 0.05
      $F --sigma-hat ;;
    wfp)
      F="python experiments/probe_wfp.py --stage focp --net cv --redraw $K --threads 1 $P"
      if [ "${FRONTIER:-0}" = 1 ]; then $F --r-scale 0.5; $F --r-scale 0.75; continue; fi
      $F
      $F --radius-eps 0.05
      $F --sigma-hat ;;
    grid)
      python experiments/probe_multi.py --inst grid --stage run --redraw "$K" --time-limit 3600 \
          --redo-limit-hit wrapper --scales --gap-scales
      F="python experiments/probe_multi.py --inst grid --stage run --redraw $K --skip-baselines --scales 1 --gap-scales $P"
      $F
      $F --radius-eps 0.05
      $F --sigma-hat
      python experiments/probe_multi.py --inst grid --stage run --redraw "$K" --skip-baselines           --scales 0.25 0.35 0.5 0.75 --gap-scales $P ;;
  esac
done
