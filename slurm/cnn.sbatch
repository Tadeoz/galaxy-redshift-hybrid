#!/bin/bash
#SBATCH --job-name=redshift_cnn
#SBATCH --account=priority-rci
#SBATCH --partition=gpupriority
#SBATCH --gres=gpu:a40:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/cnn_%j.out
set -euo pipefail
PY=${PYTHON:-python}
"$PY" train_cnn.py --data "${DATA:-data}"
"$PY" train_linear.py
