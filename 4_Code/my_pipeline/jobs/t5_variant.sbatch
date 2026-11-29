#!/bin/bash
# One T5 classifier variant, trained with the authors' run_classifier.py, scored by route_eval.py.
# Set with --export: TAG, MODEL (t5-small|t5-base|t5-large), LABELS (binary_silver|silver|binary),
#                    EPOCHS, BS, ACC (grad-accum steps), GROUP (label for the results table)
#SBATCH --job-name=t5var
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/data/divyasaxena_rs/DS3_Group9/logs/%x-%j.out
set -euo pipefail

BASE=/scratch/data/divyasaxena_rs/DS3_Group9
REPO=$BASE/Adaptive-RAG
MP=$BASE/my_pipeline
source /scratch/apps/packages/anaconda3/etc/profile.d/conda.sh
conda activate $BASE/envs/adaptiverag
export HF_HOME=$BASE/.hf_cache

: "${TAG:?}" "${MODEL:=t5-base}" "${LABELS:=binary_silver}" "${EPOCHS:=25}" "${BS:=32}" "${ACC:=1}" "${GROUP:=t5}" "${SEED:=}"
SEEDARG=""; [ -n "$SEED" ] && SEEDARG="--seed $SEED"
DATA=$REPO/classifier/data/musique_hotpot_wiki2_nq_tqa_sqd
case $LABELS in
  binary_silver) TRAIN=$DATA/flan_t5_xl/binary_silver/train.json ;;
  silver)        TRAIN=$DATA/flan_t5_xl/silver/train.json ;;
  binary)        TRAIN=$DATA/binary/total_data_train.json ;;
esac
[ -n "${TRAIN_FILE:-}" ] && TRAIN=$TRAIN_FILE
OUT=$MP/runs/$TAG
mkdir -p $OUT/predict
echo "tag=$TAG model=$MODEL labels=$LABELS epochs=$EPOCHS bs=${BS}x${ACC} seed=${SEED:-none} host=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
START=$(date +%s)

cd $REPO/classifier
python run_classifier.py \
  --model_name_or_path $MODEL --train_file $TRAIN \
  --question_column question --answer_column answer \
  --learning_rate 3e-5 --max_seq_length 384 --doc_stride 128 \
  --per_device_train_batch_size $BS --gradient_accumulation_steps $ACC \
  --output_dir $OUT --overwrite_cache --train_column train \
  --do_train --num_train_epochs $EPOCHS $SEEDARG

python run_classifier.py \
  --model_name_or_path $OUT --validation_file $DATA/predict.json \
  --question_column question --answer_column answer \
  --max_seq_length 384 --doc_stride 128 --per_device_eval_batch_size 32 \
  --output_dir $OUT/predict --overwrite_cache --val_column validation --do_eval

echo "train+predict seconds: $(( $(date +%s) - START ))"
# keep the predictions, drop the large model weights
find $OUT -maxdepth 1 \( -name "*.bin" -o -name "*.safetensors" \) -delete
python $MP/route_eval.py --name "$TAG" --group "$GROUP" --labels $OUT/predict/dict_id_pred_results.json
