#!/bin/bash
#SBATCH --job-name=protox
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/protox_%x_%A_%a.out
#SBATCH --error=logs/protox_%x_%A_%a.err

# The paper's other FO-CP numbers under the single protocol (2026-12-07; as
# submit_protocol.sh: 1 h on 6 cores, 60-s intermediate masters, MIP start, certified
# fallback; new files *_sb60, rows focp_gapsb60*):
#   MODE=gap   the gap-aware radius (c) at s = 1 (stored R_gap, no new draws):
#              reactor_ode, reactor_net, wfp, grid
#   MODE=bias  the reactor's model-bias additions: the out-of-fold residual margin
#              (--bias-margin) at s = 0.5, 0.75, 1 and OptiCL's convex-hull trust region
#              (--trust hull) at s = 1; reactor_ode, reactor_net
# PER redraws per task:
#   MODE=gap  INST=reactor_ode sbatch --array=0-1 -J xg-ode --export=ALL,MODE=gap,INST=reactor_ode,PER=50 experiments/submit_protocol_extra.sh
#   MODE=bias INST=reactor_ode sbatch --array=0-4 -J xb-ode --export=ALL,MODE=bias,INST=reactor_ode,PER=20 experiments/submit_protocol_extra.sh

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} mode ${MODE:-?} inst ${INST:-?} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=6
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS=6 FOCP_LTY=closed
T="${SLURM_ARRAY_TASK_ID:-0}"
PER="${PER:-20}"
P="--budget 3600 --inter-limit 60 --mip-start"
for K in $(seq $(( PER * T )) $(( PER * T + PER - 1 ))); do
  case "${MODE:?}:${INST:?}" in
    gap:reactor_ode|gap:reactor_net)
      python experiments/probe_focp.py --stage f2 --arm "${INST#reactor_}" --redraw "$K" --threads 1 \
          --variants multi --no-attack --r-scale 1 --radius gap $P ;;
    gap:wfp)
      python experiments/probe_wfp.py --stage focp --net cv --redraw "$K" --threads 1 --r-scale 1 --radius gap $P ;;
    gap:grid)
      python experiments/probe_multi.py --inst grid --stage run --redraw "$K" --skip-baselines --scales \
          --gap-scales 1 $P ;;
    bias:reactor_ode|bias:reactor_net)
      F="python experiments/probe_focp.py --stage f2 --arm ${INST#reactor_} --redraw $K --threads 1 --variants multi --no-attack $P"
      for S in 1 0.75 0.5; do $F --r-scale $S --bias-margin; done
      $F --r-scale 1 --trust hull ;;
    *) echo "unknown $MODE:$INST"; exit 1 ;;
  esac
done
