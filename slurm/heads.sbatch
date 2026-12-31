#!/bin/bash
#SBATCH --job-name=redshift_heads
#SBATCH --account=priority-rci
#SBATCH --partition=gpupriority
#SBATCH --gres=gpu:a40:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/heads_%A_%a.out
# Tasks 0 to 4 train the squeezed-light head, one seed each. Task 5 trains the rest.
set -euo pipefail
PY=${PYTHON:-python}
if [ "$SLURM_ARRAY_TASK_ID" -lt 5 ]; then
  "$PY" train_head.py --kind squeezed_light --seed "$SLURM_ARRAY_TASK_ID"
else
  for seed in 0 1 2 3 4; do
    "$PY" train_head.py --kind classical --seed "$seed"
    "$PY" train_head.py --kind single_photons --seed "$seed"
  done
fi
