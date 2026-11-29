# Adaptive-RAG: reproduction, audit and a correctness-based router

B.Tech project, IIT Jodhpur (DS3 Group 9)
**Team:** Nitish Gupta (B23CS1046), Devansh Saini (B23CS1013)
**Supervisor:** Prof. Divya Saxena

This project studies the query-complexity router of *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity* (Jeong et al., NAACL 2024; [paper](https://arxiv.org/abs/2403.14403), [official code](https://github.com/starsuzi/Adaptive-RAG)). The router decides, per question, whether to answer with no retrieval (A), single-step retrieval (B) or multi-step IRCoT retrieval (C).

We:

1. **Reproduce** the paper's router and results with the released code and FLAN-T5-XL predictions.
2. **Evaluate** every router on one consistent scorer against simple baselines and an oracle, with 3 seeds and paired-bootstrap 95% confidence intervals.
3. **Diagnose** what drives the router (model size, training labels, training length) in a controlled study of 21 T5 routers.
4. **Propose a correctness router** that predicts, for each strategy, the probability that it answers correctly (three sigmoid outputs) and routes by expected loss, `argmin_s (1 − p_s) + λ · cost_s`, with λ chosen on held-out data and the test set used once.

## Repository structure

| Path | Contents |
| --- | --- |
| `4_Code/my_pipeline/route_eval.py` | Consistent scorer (EM / F1 / Acc), routing evaluation and reference routers (always A/B/C, random, length rule, oracle) |
| `4_Code/my_pipeline/world.py` | Per-question view of each strategy's answer, score and retrieval cost for the test or dev split |
| `4_Code/my_pipeline/make_val_split.py` | Held-out protocol: dev split 50/50 into dev-A (training) and dev-B (model selection) |
| `4_Code/my_pipeline/train_encoder_clf.py` | Encoder + softmax router (RoBERTa / BERT), used as a comparison |
| `4_Code/my_pipeline/train_correctness_router.py` | Our correctness router: encoder with three sigmoid outputs, P(correct \| question, strategy) |
| `4_Code/my_pipeline/analysis.py` | All reported analyses: error anatomy, confusion matrices, bootstrap intervals, seed statistics, validated protocol, cost-adjusted gain |
| `4_Code/my_pipeline/demo_router_idea.py` | Small CPU-only demo of the decision rule on the saved dev-split outputs (runs in about a second) |
| `4_Code/my_pipeline/jobs/` | Slurm job scripts for every training run (`submit_final.sh` queues the final batch) |
| `4_Code/repro/` | Slurm scripts for reproducing the paper's T5-Large router and its official evaluation |
| `3_Results/RESULTS.md` | Full results write-up |
| `3_Results/analysis_out/` | `summary.json` (every reported number) and `report.md` |
| `3_Results/cluster_my_pipeline/runs/` | Per-run predictions, evaluation files and training logs |
| `3_Results/cluster_my_pipeline/valdata/` | dev-A / dev-B split, training files and per-strategy correctness labels |
| `3_Results/cluster_my_pipeline/results/results.jsonl` | Scorer output for every evaluated router |
| `3_Results/reproduction_official_scores/` | Official-scorer output of the reproduction |
| `1_Presentation/` | Final project presentation (.pptx and .pdf) |

## Running the code

All experiments ran on the IIT Jodhpur HPC cluster with Slurm, inside the conda environment of the [official Adaptive-RAG repository](https://github.com/starsuzi/Adaptive-RAG) (PyTorch, Hugging Face Transformers, NumPy). The scripts expect that repository and its released predictions under `AR_REPO`; cluster paths are set at the top of each job script.

```bash
# 1. Reproduce the paper's router (GPU)
sbatch 4_Code/repro/train_classifier_xl.sbatch
# 2. Reference routers with the consistent scorer (CPU)
sbatch 4_Code/my_pipeline/jobs/baselines.sbatch
# 3. Held-out dev-A / dev-B split (CPU)
sbatch 4_Code/my_pipeline/jobs/valsplit.sbatch
# 4. All final router runs: T5 study, encoder routers, correctness routers (3 seeds each)
bash 4_Code/my_pipeline/jobs/submit_final.sh
# 5. Analyses behind every reported number
AR_REPO=<Adaptive-RAG repo> AR_RUNS=<runs dir> AR_VAL=<valdata dir> python 4_Code/my_pipeline/analysis.py
```

The demo needs only this repository:

```bash
python3 4_Code/my_pipeline/demo_router_idea.py
```

## Key results

FLAN-T5-XL answers, 3,000 test questions (500 each from NQ, TriviaQA, SQuAD, MuSiQue, HotpotQA, 2WikiMultihopQA).

- **Reproduction (official scorer):** EM 37.13 / F1 47.09 / Acc 42.10 at 2.17 steps, against the paper's 37.17 / 46.94 / 42.10 / 2.17.
- **Reference points (consistent scorer):** always single-step F1 43.72 (1 step); always multi-step 48.14 (4.69 steps); the paper's T5-Large router 46.56 ± 0.30 (3 seeds, 2.17 steps); oracle 51.02 (0.60 steps). 50.2% of questions are answered by no strategy.
- **Training labels matter, model size does not:** binary-only minus silver-only labels +5.3 F1 (95% CI +4.3 to +6.3, every seed); T5-Large minus T5-small −0.2 F1 (not significant).
- **Label accuracy is misleading:** across 21 T5 routers, classifier accuracy and answer F1 correlate at r = −0.93.
- **Correctness router (ours):** F1 46.67 ± 0.53 at 2.03 steps with settings chosen on held-out dev-B, matching the paper's router while training on 1,500 questions; calibrated probabilities (Brier 6–12% below the base rate) and an adjustable cost (47.4 F1 at 2.54 steps).

33 router training runs in total; all comparisons use 2,000-sample paired bootstraps.
