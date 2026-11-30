#!/bin/bash
#SBATCH --job-name=focp-f2gpu
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/focp_f2gpu_%j.out
#SBATCH --error=logs/focp_f2gpu_%j.err

# GPU test (paper/paper_plan.md, "Speed-ups"): F2's multistart loop at s = 1
# with the derivatives on the GPU (FOCP_DEVICE=cuda), six starts in parallel
# sharing it, retraining on the CPU; stored theta0, radius and cost vector;
# output tagged _gpu, paired with the CPU _fast runs (job 30997446). ONE job,
# REDRAWS (default 0-9) on both arms in sequence.
# Needs a CUDA torch: robcl_env's is CPU-only, so this uses the test venv
# ~/gpu_test/.venv (torch 2.15.0+cu132 with robcl_env's numpy, scipy,
# scikit-learn, pandas, gurobipy versions).
#   sbatch experiments/submit_f2_gpu.sh
#   SH=1 FIRST=0 LAST=49 sbatch experiments/submit_f2_gpu.sh   # estimated sigma (_sh),
#        after submit_radius_sh.sh; tags f2_*_sh_gpu.json
#   POL=1 FIRST=0 LAST=19 sbatch experiments/submit_f2_gpu.sh   # fix A paired check (f2_*_pol_gpu.json)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) (restart ${SLURM_RESTART_COUNT:-0})"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
PY=/home/jositu/gpu_test/.venv/bin/python
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore
export FOCP_WORKERS=6 FOCP_LTY=closed FOCP_DEVICE=cuda
export FOCP_POLISH="${POL:-0}"     # POL=1: saddle fix A on the stored theta0 (tags _pol)

for K in $(seq ${FIRST:-0} ${LAST:-9}); do
    for ARM in net ode; do
        $PY experiments/probe_focp.py --stage f2 --arm "$ARM" --redraw "$K" --threads 1 \
            --variants multi --suffix _gpu --no-attack ${SH:+--sigma-hat}
    done
done
