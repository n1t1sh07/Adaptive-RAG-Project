#!/bin/bash
# Step 4 of the reproduction: route test queries with the trained t5-large classifier and score
# with the authors' official evaluation (plus our common scorer). CPU only.
#SBATCH --job-name=repro-eval
#SBATCH --partition=small
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/data/divyasaxena_rs/DS3_Group9/logs/%x-%j.out
set -euo pipefail
: "${RUN:?set RUN=repro_<jobid>}"
BASE=/scratch/data/divyasaxena_rs/DS3_Group9
REPO=$BASE/Adaptive-RAG
source /scratch/apps/packages/anaconda3/etc/profile.d/conda.sh
conda activate $BASE/envs/adaptiverag
cd $REPO
export PYTHONPATH=$REPO/classifier/postprocess:$REPO

CLF="./classifier/outputs/musique_hotpot_wiki2_nq_tqa_sqd/model/t5-large/flan_t5_xl/epoch/25/${RUN}/predict/dict_id_pred_results.json"
PRED_DIR="./predictions/classifier/t5-large/flan_t5_xl/epoch/25/${RUN}/"
sed "s#^classification_result_file = .*#classification_result_file = '${CLF}'#" \
  classifier/postprocess/predict_complexity_on_classification_results.py > repro_predict_complexity.py
sed "s#^base_pred_path = .*#base_pred_path = '${PRED_DIR}'#" evaluate_final_acc.py > repro_evaluate_final_acc.py

python repro_predict_complexity.py flan_t5_xl
python repro_evaluate_final_acc.py

echo "=== official-scorer results ($RUN)"
for d in nq trivia squad musique hotpotqa 2wikimultihopqa; do
  echo "--- $d: $(cat ${PRED_DIR}${d}/eval_metic_result_acc.json | tr -d '\n ')"
done
python $BASE/my_pipeline/route_eval.py --name "t5-large_bs_25ep (paper setup, repro)" --group t5-size --labels "$CLF"
python $BASE/my_pipeline/route_eval.py --table
