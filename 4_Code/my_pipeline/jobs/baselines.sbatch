#!/bin/bash
# CPU-only: reference routers (always A/B/C, random, length rule, oracle) + scoring of the repro run.
#SBATCH --job-name=baselines
#SBATCH --partition=small
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/data/divyasaxena_rs/DS3_Group9/logs/%x-%j.out
set -euo pipefail
BASE=/scratch/data/divyasaxena_rs/DS3_Group9
source /scratch/apps/packages/anaconda3/etc/profile.d/conda.sh
conda activate $BASE/envs/adaptiverag
python $BASE/my_pipeline/route_eval.py --baselines
# Score any finished reproduction run with the same scorer, if present.
for f in $BASE/Adaptive-RAG/classifier/outputs/musique_hotpot_wiki2_nq_tqa_sqd/model/t5-large/flan_t5_xl/epoch/25/repro_*/predict/dict_id_pred_results.json; do
  [ -f "$f" ] && python $BASE/my_pipeline/route_eval.py --name "t5-large (paper setup, repro)" --group t5 --labels "$f"
done
python $BASE/my_pipeline/route_eval.py --table
