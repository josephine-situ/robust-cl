#!/bin/bash
#SBATCH --job-name=focp-f2gap
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=6:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/focp_f2gap_%A_%a.out
#SBATCH --error=logs/focp_f2gap_%A_%a.err

# The reactor at the gap-aware radius (JS, 2026-12-02; paper/paper_plan.md
# "Rerun plan for the gap-aware radius"). Per (arm, redraw): radius_gap (the
# same 200 draws give R and R_gap on the STORED theta0, the one F2's frontier
# and its baselines use; the committed radius_c files came from an earlier
# theta0), then FO-CP at s x R_gap, s in {0.5, 0.75, 1}, with the fast
# settings (six starts in parallel, closed-form mixed derivative) and the
# 1-hour budget per decision (no round cap). Outputs radius_c_<arm>_r<k>_a1_gap.json
# and f2_<arm>_r<k>_a1_s<s>_gap.json. Resumable (draws, master iterations).
#   sbatch --array=0-99 experiments/submit_f2_gap.sh      # arm net
#   sbatch --array=100-199 experiments/submit_f2_gap.sh   # arm ode

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS="${GRB_THREADS:-6}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS="${FOCP_WORKERS:-6}" FOCP_LTY="${FOCP_LTY:-closed}"

T="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$T" -lt 100 ]; then ARM=net; else ARM=ode; fi
K=$(( T % 100 ))
python experiments/probe_focp.py --stage radius_gap --arm "$ARM" --redraw "$K" --threads 1
for S in 0.5 0.75 1.0; do
  python experiments/probe_focp.py --stage f2 --arm "$ARM" --redraw "$K" --threads 1 \
      --radius gap --r-scale "$S" --variants multi --budget 3600 --max-iter 500
done
