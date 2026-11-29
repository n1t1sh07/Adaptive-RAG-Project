#!/bin/bash
#SBATCH --job-name=valsplit
#SBATCH --partition=small
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/data/divyasaxena_rs/DS3_Group9/logs/%x-%j.out
set -euo pipefail
BASE=/scratch/data/divyasaxena_rs/DS3_Group9
source /scratch/apps/packages/anaconda3/etc/profile.d/conda.sh
conda activate $BASE/envs/adaptiverag
python $BASE/my_pipeline/make_val_split.py
