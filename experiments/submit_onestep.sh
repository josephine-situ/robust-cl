#!/bin/bash
#SBATCH --job-name=onestep
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/onestep_%x_%A_%a.out
#SBATCH --error=logs/onestep_%x_%A_%a.err

# Review ablation (2026-12-16): FO-CP with one-step separation (the linearized step
# from zero, backtracking, no warm or random starts) against the method's multistart
# separation, at the same prescribed radius (c) (eps = 0.1, known sigma) on the same
# redraws, stored fits and stored radius, under the same protocol as the paper's rows
# (1 hour on 6 cores per decision, 60-s intermediate masters, MIP start, no round cap,
# the cheapest certified decision reported). The paired multistart rows are the
# committed protocol runs. Output beside them, nothing overwritten:
#   reactor: f2_<arm>_r<k>_a1_sb60_one.json (variant "one")
#   wfp:     wfp_focp_r<k>_10x5_a3_sb60_one.json (rows focpsb60, focpsb60c)
#   grid, pricing2: rows focpsb60_one / focpsb60_onec in multi_<inst>_k<k>.json,
#            cuts multi_<inst>_k<k>_focpsb60_one_s1_cuts.npz
# PER redraws per task, checkpointed, resumable:
#   INST=reactor_ode sbatch --array=0-24 -J os-ode  --export=ALL,INST=reactor_ode experiments/submit_onestep.sh
#   INST=reactor_net sbatch --array=0-24 -J os-net  --export=ALL,INST=reactor_net experiments/submit_onestep.sh
#   INST=wfp         sbatch --array=0-24 -J os-wfp  --export=ALL,INST=wfp         experiments/submit_onestep.sh
#   INST=grid        sbatch --array=0-24 -J os-grid --export=ALL,INST=grid        experiments/submit_onestep.sh
#   INST=pricing2    sbatch --array=0-24 -J os-p2   --export=ALL,INST=pricing2    experiments/submit_onestep.sh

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
P="--budget 3600 --inter-limit 60 --mip-start"
for K in $(seq $(( PER * T )) $(( PER * T + PER - 1 ))); do
  case "${INST:?}" in
    reactor_ode|reactor_net)
      python experiments/probe_focp.py --stage f2 --arm "${INST#reactor_}" --redraw "$K" --threads 1 \
          --variants one --no-attack --suffix _one $P ;;
    wfp)
      python experiments/probe_wfp.py --stage focp --net cv --redraw "$K" --threads 1 \
          --sep one --suffix _one $P ;;
    grid|pricing2)
      python experiments/probe_multi.py --inst "$INST" --stage run --redraw "$K" --skip-baselines \
          --scales 1 --gap-scales --sep one $P ;;
  esac
done
