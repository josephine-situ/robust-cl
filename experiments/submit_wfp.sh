#!/bin/bash
#SBATCH --job-name=wfp
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=2-00:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/wfp_%x_%A_%a.out
#SBATCH --error=logs/wfp_%x_%A_%a.err

# WFP on Ovalle et al.'s design (experiments/probe_wfp.py). One script, three
# stages, chosen by STAGE (pass the array range on the command line):
#   STAGE=cv    sbatch --array=0-5  -J wfp-cv -p mit_quicktest -t 15:00 experiments/submit_wfp.sh
#               the network's L2 penalty, one alpha per task (CV_ALPHAS)
#   STAGE=trees sbatch --array=0-59 -J wfp-trees experiments/submit_wfp.sh
#               family {lineardt, rf, gbm}[T / 20] x variant {standard, honest}
#               [(T / 10) % 2] x chunk T % 10 of 10 redraws; HP=cv uses the tree_cv
#               choice (tags _cv), HP=ovalle (default) Ovalle et al.'s settings
#   STAGE=tree_screen sbatch --array=0-18 ...  the trees' MIO screen, one (family,
#               depth) per task (the list in the case below)
#   STAGE=tree_cv sbatch --array=0-5 --dependency=afterok:<tree_screen> ...  the
#               trees' hyperparameters by CV over the admissible configs:
#               family FAMS[T / 2] x variant VARS[T % 2]
#   Networks: experiments/submit_net_cv.sh (INSTANCE=wfp)
#   STAGE=focp  sbatch --array=0-99 -J wfp-focp --dependency=afterok:<cv job> ...
#               FO-CP and its network baselines, redraw T
#   STAGE=wrapper sbatch --array=0-99 -J wfp-wrap experiments/submit_wfp.sh
#               W2: OptiCL's wrapper (P = 20) on the CV network, redraw T, at TL
#               seconds (default 3600); needs stage focp --net cv's stored fits
#   STAGE=focp_sh sbatch --array=0-9 -J wfp-focpsh -c 6 --mem=24G -t 6:00:00 experiments/submit_wfp.sh
#               FO-CP with the method's sigma from 5-fold OOF residuals (tags _sh)
#   STAGE=focp_grid sbatch --array=0-9 -J wfp-focpgrid -c 6 --mem=24G -t 6:00:00 experiments/submit_wfp.sh
#               FO-CP at s x radius (c), s in SCALES (frontier, as on the reactor)
#   STAGE=wrap50 sbatch --array=0-9 -J wfp-wrap50 experiments/submit_wfp.sh
#               W3: the wrapper with P = 50 at a = 0 (first 20 fits reused from W2)
#   STAGE=conf1 sbatch --array=0-99 -J wfp-conf1 experiments/submit_wfp.sh
#               one-sided split conformal and C-MICL beside the two-sided, redraw T
# mit_preemptable with --requeue: fits are stored, rows and FO-CP cuts resume.
# (Jobs 30855038/40/45 were submitted to mit_normal and moved while pending;
# CV ran on mit_quicktest, about a minute per alpha.) ONE thread.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} stage ${STAGE:-?} on $(hostname) at $(date)"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS="${GRB_THREADS:-1}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore

T="${SLURM_ARRAY_TASK_ID:-0}"
case "${STAGE:?set STAGE=cv|tree_screen|tree_cv|trees|focp|focp_sh|focp_grid|focp_gap|wrapper|wrap50|conf1}" in
  cv)
    ALPHAS=(0.01 0.1 0.3 1 3 10)
    python experiments/probe_wfp.py --stage cv --alpha "${ALPHAS[$T]}" ;;
  trees)
    FAMS=(lineardt rf gbm); VARS=(standard honest)
    python experiments/probe_wfp.py --stage trees --family "${FAMS[$(( T / 20 ))]}" \
        --variant "${VARS[$(( (T / 10) % 2 ))]}" --hp "${HP:-ovalle}" --first $(( 10 * (T % 10) )) --n-redraws 10 ;;
  tree_screen)
    PAIRS=(rf:2 rf:3 rf:4 rf:5 rf:6 rf:8 gbm:2 gbm:3 gbm:4 gbm:5 gbm:6 gbm:8
           lineardt:1 lineardt:2 lineardt:3 lineardt:4 lineardt:5 lineardt:6 lineardt:8)
    P=${PAIRS[$T]}
    python experiments/probe_wfp.py --stage tree_screen --family "${P%%:*}" --depths "${P##*:}" ;;
  tree_cv)
    FAMS=(lineardt rf gbm); VARS=(standard honest)
    python experiments/probe_wfp.py --stage tree_cv --family "${FAMS[$(( T / 2 ))]}" --variant "${VARS[$(( T % 2 ))]}" ;;
  focp)
    python experiments/probe_wfp.py --stage focp --redraw "$T" --threads 1 --net "${NET:-fixed}" ${REDO_CMICL:+--redo-cmicl} ;;
  focp_sh)   # estimated sigma: 10 redraws per task (CHUNK), 6 parallel starts
    CHUNK="${CHUNK:-10}"
    export FOCP_WORKERS="${FOCP_WORKERS:-6}"
    for K in $(seq $(( T * CHUNK )) $(( T * CHUNK + CHUNK - 1 ))); do
        python experiments/probe_wfp.py --stage focp --redraw "$K" --threads 1 --net cv --sigma-hat
    done ;;
  wrapper)
    python experiments/probe_wfp.py --stage wrapper --redraw "$T" --threads 1 --time-limit "${TL:-3600}" ;;
  focp_grid)   # FO-CP frontier: radius scales SCALES (default "0.5 0.75"), 10 redraws per task
    CHUNK="${CHUNK:-10}"
    export FOCP_WORKERS="${FOCP_WORKERS:-6}"
    for K in $(seq $(( T * CHUNK )) $(( T * CHUNK + CHUNK - 1 ))); do
        for S in ${SCALES:-0.5 0.75}; do
            python experiments/probe_wfp.py --stage focp --redraw "$K" --threads 1 --net cv --r-scale "$S"
        done
    done ;;
  focp_gap)  # the gap-aware radius (JS, 2026-12-02): radius_gap once per redraw, then FO-CP at
             # s x R_gap for s in SCALES (default "0.5 0.75 1") under the 1-hour budget per decision
             #   STAGE=focp_gap GRB_THREADS=6 CHUNK=5 sbatch --array=0-19 -J wfp-gap -c 6 --mem=24G -t 12:00:00 ...
    CHUNK="${CHUNK:-10}"
    export FOCP_WORKERS="${FOCP_WORKERS:-6}"
    for K in $(seq $(( T * CHUNK )) $(( T * CHUNK + CHUNK - 1 ))); do
        for S in ${SCALES:-0.5 0.75 1}; do
            python experiments/probe_wfp.py --stage focp --redraw "$K" --threads 1 --net cv --radius gap                 --r-scale "$S" --budget 3600 --max-iter 500
        done
    done ;;
  wrap50)    # W3: P = 50 at a = 0, 10 redraws per task (CHUNK)
    CHUNK="${CHUNK:-10}"
    for K in $(seq $(( T * CHUNK )) $(( T * CHUNK + CHUNK - 1 ))); do
        python experiments/probe_wfp.py --stage wrapper --redraw "$K" --threads 1 --wrap-p 50 --time-limit "${TL:-3600}"
    done ;;
  conf1)
    python experiments/probe_wfp.py --stage conf1 --redraw "$T" --threads 1 ;;
esac
