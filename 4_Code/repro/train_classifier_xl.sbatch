#!/bin/bash
# Reproduce Adaptive-RAG (Jeong et al., NAACL 2024) with FLAN-T5-XL:
#   1) train the T5-large query-complexity classifier on the authors' silver+binary labels
#   2) validate it on the silver valid set, predict complexity for the test queries
#   3) route each test query to no/single/multi-step predictions and score the result
# Uses the authors' released predictions (predictions.tar.gz) for the three strategies,
# so no Elasticsearch / LLM server is needed for this run.
#SBATCH --job-name=arag-clf-xl
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/data/divyasaxena_rs/DS3_Group9/logs/%x-%j.out

set -euo pipefail

BASE=/scratch/data/divyasaxena_rs/DS3_Group9
REPO=$BASE/Adaptive-RAG
source /scratch/apps/packages/anaconda3/etc/profile.d/conda.sh
conda activate $BASE/envs/adaptiverag
export HF_HOME=$BASE/.hf_cache
export PIP_CACHE_DIR=$BASE/.pip_cache

LLM_NAME=flan_t5_xl
EPOCH=25                      # epoch setting the authors used for their reported XL run
RUN=repro_${SLURM_JOB_ID}
DATA=./data/musique_hotpot_wiki2_nq_tqa_sqd
OUT=./outputs/musique_hotpot_wiki2_nq_tqa_sqd/model/t5-large/${LLM_NAME}/epoch/${EPOCH}/${RUN}

echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} run=$RUN"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

cd $REPO/classifier
mkdir -p $OUT/valid $OUT/predict

echo "=== [1/4] train $(date)"
# Paper uses batch 32. 8 x 4 gradient-accumulation steps = effective batch 32, fits a 24 GB A30.
python run_classifier.py \
  --model_name_or_path t5-large \
  --train_file $DATA/${LLM_NAME}/binary_silver/train.json \
  --question_column question --answer_column answer \
  --learning_rate 3e-5 --max_seq_length 384 --doc_stride 128 \
  --per_device_train_batch_size 8 --gradient_accumulation_steps 4 \
  --output_dir $OUT --overwrite_cache --train_column train \
  --do_train --num_train_epochs $EPOCH

echo "=== [2/4] validate $(date)"
python run_classifier.py \
  --model_name_or_path $OUT \
  --validation_file $DATA/${LLM_NAME}/silver/valid.json \
  --question_column question --answer_column answer \
  --max_seq_length 384 --doc_stride 128 --per_device_eval_batch_size 32 \
  --output_dir $OUT/valid --overwrite_cache --val_column validation --do_eval

echo "=== [3/4] predict test-query complexity $(date)"
python run_classifier.py \
  --model_name_or_path $OUT \
  --validation_file $DATA/predict.json \
  --question_column question --answer_column answer \
  --max_seq_length 384 --doc_stride 128 --per_device_eval_batch_size 32 \
  --output_dir $OUT/predict --overwrite_cache --val_column validation --do_eval

echo "=== [4/4] route queries + evaluate Adaptive-RAG $(date)"
cd $REPO
# The original scripts hard-code the authors' run folder; run copies pointed at this run instead
# (originals are left untouched).
CLF_FILE="./classifier/outputs/musique_hotpot_wiki2_nq_tqa_sqd/model/t5-large/${LLM_NAME}/epoch/${EPOCH}/${RUN}/predict/dict_id_pred_results.json"
PRED_DIR="./predictions/classifier/t5-large/${LLM_NAME}/epoch/${EPOCH}/${RUN}/"
sed "s#^classification_result_file = .*#classification_result_file = '${CLF_FILE}'#" \
  classifier/postprocess/predict_complexity_on_classification_results.py > repro_predict_complexity.py
sed "s#^base_pred_path = .*#base_pred_path = '${PRED_DIR}'#" \
  evaluate_final_acc.py > repro_evaluate_final_acc.py

python repro_predict_complexity.py $LLM_NAME
python repro_evaluate_final_acc.py

echo "=== results ($RUN)"
for d in nq trivia squad musique hotpotqa 2wikimultihopqa; do
  echo "--- $d"; cat ${PRED_DIR}${d}/eval_metic_result_acc.json; echo
done
echo "done $(date)"
