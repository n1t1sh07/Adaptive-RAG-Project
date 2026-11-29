#!/bin/bash
# Final batch: two GPU lanes (one job at a time per lane via --dependency=singleton).
set -euo pipefail
B=/scratch/data/divyasaxena_rs/DS3_Group9; MP=$B/my_pipeline; J=$MP/jobs; L=$B/logs; V=$MP/valdata
t5() { # lane tag model labels epochs seed [bs acc trainfile]
  sbatch --parsable --job-name=$1 --dependency=singleton --output=$L/final-$2-%j.out \
    --export=ALL,TAG=$2,MODEL=$3,LABELS=$4,EPOCHS=$5,SEED=$6,BS=${7:-32},ACC=${8:-1},TRAIN_FILE=${9:-},GROUP=seeds $J/t5_variant.sbatch; }
enc() { # lane tag seed trainfile extra sweep
  sbatch --parsable --job-name=$1 --dependency=singleton --output=$L/final-$2-%j.out \
    --export=ALL,TAG=$2,SEED=$3,TRAIN_FILE=${4:-},EXTRA=${5:-},SWEEP=${6:-1} $J/encoder.sbatch; }
corr() { sbatch --parsable --job-name=$1 --dependency=singleton --output=$L/final-$2-%j.out --export=ALL,TAG=$2,SEED=$3 $J/correctness.sbatch; }
# Lane B: new validated experiments first
for s in 42 43 44; do enc ds3B roberta-base_valsplit_s$s $s $V/train_binary_plus_silver_devA.json $V/dev_predict.json 0; done
for s in 42 43 44; do corr ds3B correctness_router_s$s $s; done
t5 ds3B t5-base_valsplit_s1 t5-base binary_silver 25 1 32 1 $V/train_binary_plus_silver_devA.json
enc ds3B roberta-base_softmax_s43 43; enc ds3B roberta-base_softmax_s44 44
t5 ds3B t5-base_binary-only_25ep_s1 t5-base binary 25 1; t5 ds3B t5-base_binary-only_25ep_s2 t5-base binary 25 2
t5 ds3B t5-base_bs_10ep_s1 t5-base binary_silver 10 1; t5 ds3B t5-base_bs_10ep_s2 t5-base binary_silver 10 2
t5 ds3B t5-small_bs_25ep_s2 t5-small binary_silver 25 2
t5 ds3B t5-large_bs_25ep_s2 t5-large binary_silver 25 2 8 4
# Lane A: seeds for the T5 ablations
t5 ds3A t5-base_bs_25ep_s1 t5-base binary_silver 25 1; t5 ds3A t5-base_bs_25ep_s2 t5-base binary_silver 25 2
t5 ds3A t5-base_silver-only_25ep_s1 t5-base silver 25 1; t5 ds3A t5-base_silver-only_25ep_s2 t5-base silver 25 2
t5 ds3A t5-small_bs_25ep_s1 t5-small binary_silver 25 1
t5 ds3A t5-base_bs_40ep_s1 t5-base binary_silver 40 1; t5 ds3A t5-base_bs_40ep_s2 t5-base binary_silver 40 2
t5 ds3A t5-large_bs_25ep_s1 t5-large binary_silver 25 1 8 4
squeue -u divyasaxena_rs -o "%.8i %.10j %.10P %.8T %.10M %R" | head -40
