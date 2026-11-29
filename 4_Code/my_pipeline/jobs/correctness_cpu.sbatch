#!/bin/bash
# Our correctness router: encoder with 3 sigmoid heads, P(correct | q, strategy), trained on dev-A outcomes.
#SBATCH --job-name=corr
#SBATCH --partition=small
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/data/divyasaxena_rs/DS3_Group9/logs/%x-%j.out
set -euo pipefail
BASE=/scratch/data/divyasaxena_rs/DS3_Group9
MP=$BASE/my_pipeline
source /scratch/apps/packages/anaconda3/etc/profile.d/conda.sh
conda activate $BASE/envs/adaptiverag
export HF_HOME=$BASE/.hf_cache
: "${TAG:?}" "${SEED:=42}" "${MODEL:=roberta-base}"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
echo "tag=$TAG seed=$SEED model=$MODEL host=$(hostname)"
python $MP/train_correctness_router.py --model $MODEL --seed $SEED \
  --train_file $MP/valdata/correct_devA.json --val_file $MP/valdata/correct_devB.json \
  --test_file $BASE/Adaptive-RAG/classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/predict.json \
  --out $MP/runs/$TAG
