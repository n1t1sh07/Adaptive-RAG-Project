#!/bin/bash
# Own classifier: encoder + softmax head. Set with --export: TAG, MODEL, EPOCHS, WEIGHTED (0|1), LABELS
#SBATCH --job-name=encclf
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/data/divyasaxena_rs/DS3_Group9/logs/%x-%j.out
set -euo pipefail

BASE=/scratch/data/divyasaxena_rs/DS3_Group9
REPO=$BASE/Adaptive-RAG
MP=$BASE/my_pipeline
source /scratch/apps/packages/anaconda3/etc/profile.d/conda.sh
conda activate $BASE/envs/adaptiverag
export HF_HOME=$BASE/.hf_cache

: "${TAG:?}" "${MODEL:=roberta-base}" "${EPOCHS:=10}" "${WEIGHTED:=0}" "${LABELS:=binary_silver}" "${SEED:=42}" "${TRAIN_FILE:=}" "${EXTRA:=}" "${SWEEP:=1}"
DATA=$REPO/classifier/data/musique_hotpot_wiki2_nq_tqa_sqd
case $LABELS in
  binary_silver) TRAIN=$DATA/flan_t5_xl/binary_silver/train.json ;;
  silver)        TRAIN=$DATA/flan_t5_xl/silver/train.json ;;
  binary)        TRAIN=$DATA/binary/total_data_train.json ;;
esac
[ -n "$TRAIN_FILE" ] && TRAIN=$TRAIN_FILE
OPTS="--seed $SEED"; [ "$WEIGHTED" = 1 ] && OPTS="$OPTS --class_weighted"
[ -n "$EXTRA" ] && OPTS="$OPTS --extra_predict_file $EXTRA --extra_out dev_probs.json"
echo "tag=$TAG model=$MODEL epochs=$EPOCHS weighted=$WEIGHTED labels=$LABELS seed=$SEED train=$TRAIN host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python $MP/train_encoder_clf.py --model $MODEL --epochs $EPOCHS $OPTS \
  --train_file $TRAIN --valid_file $DATA/flan_t5_xl/silver/valid.json \
  --predict_file $DATA/predict.json --out $MP/runs/$TAG

[ "$SWEEP" = 1 ] && python $MP/route_eval.py --name "$TAG" --group encoder --probs $MP/runs/$TAG/dict_id_pred_results.json --sweep
echo done
