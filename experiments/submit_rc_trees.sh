#!/bin/bash
#SBATCH --job-name=rc-trees
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jositu@mit.edu
#SBATCH --partition=mit_preemptable
#SBATCH --requeue
#SBATCH --time=8:00:00
#SBATCH --mem=12G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-119
#SBATCH --output=logs/rc_trees_%A_%a.out
#SBATCH --error=logs/rc_trees_%A_%a.err

# The RC on tree surrogates (experiments/probe_rc_trees.py):
#   STAGE=screen sbatch --array=0-18 ...  MIO screen of the size grid, (family, depth)
#   STAGE=cv sbatch --array=0-11 --dependency=afterok:<screen> ...  CV over the
#                                         admissible configs, task T = combo T
#   HP=cv CHUNK=25 sbatch --array=0-47 --dependency=afterok:<cv job> ...
#   HP=ovalle (default) runs Ovalle et al.'s fixed settings
# By default:
# 3 families x 2 split variants x 2 SS1 arms x 10 chunks of 10 redraws.
#   task T: chunk T % (100/CHUNK) of CHUNK redraws; combo T / (100/CHUNK) over
#   family {lineardt, rf, gbm} x variant {standard, honest} x arm {ode, net}
# A chunk takes under an hour. Tree fits are seeded and deterministic, so a
# restart refits the same trees and mit_preemptable with --requeue is safe
# (the pending tasks of jobs 30850123 and 30852641 were moved there).
# Resumable per redraw. ONE thread; torch is imported for arm net's truth.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname) at $(date)"
source experiments/_activate_env.sh
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"   # torch vs conda libstdc++
export GRB_LICENSE_FILE=/orcd/software/community/001/pkg/gurobi/gurobi.lic
export GRB_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD"
export PYTHONWARNINGS=ignore

T="${SLURM_ARRAY_TASK_ID:-0}"
FAMS=(lineardt rf gbm); VARS=(standard honest); ARMS=(ode net)
if [ "${STAGE:-run}" = screen ]; then
  # one task per (family, depth): rf 0-5, gbm 6-11, lineardt 12-18 (arm ode)
  PAIRS=(rf:2 rf:3 rf:4 rf:5 rf:6 rf:8 gbm:2 gbm:3 gbm:4 gbm:5 gbm:6 gbm:8
         lineardt:1 lineardt:2 lineardt:3 lineardt:4 lineardt:5 lineardt:6 lineardt:8)
  P=${PAIRS[$T]}
  python experiments/probe_rc_trees.py --stage screen --family "${P%%:*}" --variant standard       --arm ode --depths "${P##*:}"
  exit 0
elif [ "${STAGE:-run}" = cv ]; then
  Q=$T
else
  CHUNK="${CHUNK:-10}"; NCH=$(( 100 / CHUNK ))
  C=$(( T % NCH )); Q=$(( T / NCH ))
fi
FAM=${FAMS[$(( Q / 4 ))]}; VAR=${VARS[$(( (Q / 2) % 2 ))]}; ARM=${ARMS[$(( Q % 2 ))]}
if [ "${STAGE:-run}" = cv ]; then
  python experiments/probe_rc_trees.py --stage cv --family "$FAM" --variant "$VAR" --arm "$ARM"
else
  python experiments/probe_rc_trees.py --family "$FAM" --variant "$VAR" --arm "$ARM" \
      --hp "${HP:-ovalle}" --first $(( CHUNK * C )) --n-redraws "$CHUNK"
fi
