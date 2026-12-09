#!/bin/bash
#SBATCH --job-name=firstorder
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=12:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/firstorder_%j.out
#SBATCH --error=logs/firstorder_%j.err

# probe_multi --stage firstorder (read-only) on the grid after the single-protocol runs
# (2026-12-07): FO-CP's slack at x* over R ||sigma s(x*)||, per output, for every FO-CP
# row with an attack (the protocol rows focpsb60*, focp_gapsb60*); written beside the
# old file as multi_grid_firstorder_proto.json.
#   sbatch --dependency=afterany:<grid gap job> experiments/submit_firstorder.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
python experiments/probe_multi.py --inst "${INST:-grid}" --stage firstorder --first 0 --n 100 --threads 1 --fo-suffix _proto
