# Adaptive-RAG — reproduction and classifier/routing experiments

LLM: FLAN-T5-XL (authors' released predictions for the 3 strategies). Test set: 500 questions
each from NQ, TriviaQA, SQuAD (single-hop) and MuSiQue, HotpotQA, 2WikiMultihopQA (multi-hop) = 3,000.
Steps = average retrieval steps per question (cost). Clf-acc = classifier accuracy on the
authors' silver validation labels. A/B/C = % of questions routed to no / single / multi-step.
Single seed per run in sections 1–4 (the first study). **Section 5 is the final study, with 3 seeds per setting, bootstrap confidence intervals and a held-out validation protocol; quote section 5 numbers.**

## 1. Reproduction (paper setup: T5-large, binary+silver labels, 25 epochs)

Authors' official scorer, averaged over the 6 datasets:

| | EM | F1 | Acc | Steps |
|---|---|---|---|---|
| Paper, Table 1 (Adaptive-RAG, FLAN-T5-XL) | 37.17 | 46.94 | 42.10 | 2.17 |
| Our reproduction | 37.13 | 47.09 | 42.10 | 2.17 |

Per dataset (EM / F1 / Acc): NQ 37.6/47.1/44.4 · TriviaQA 51.0/59.5/57.0 · SQuAD 27.2/38.8/33.0 ·
MuSiQue 24.2/32.8/27.0 · HotpotQA 41.8/54.0/44.4 · 2Wiki 41.0/50.3/46.8.
Only change from the paper: batch 32 done as 8 x 4 gradient-accumulation steps (A100 40 GB).

## 2. All experiments (common SQuAD-style scorer, so rows are comparable with each other)

| Experiment | What changed | EM | F1 | Acc | Steps | Clf-acc | A/B/C % |
|---|---|---|---|---|---|---|---|
| Always no retrieval | reference | 14.63 | 20.67 | 15.67 | 0.00 | – | 100/0/0 |
| Always single-step | reference | 34.23 | 43.72 | 38.20 | 1.00 | – | 0/100/0 |
| Always multi-step | reference | 38.17 | 48.14 | 42.90 | 4.69 | – | 0/0/100 |
| Random (train label prior) | reference | 33.40 | 42.69 | 37.47 | 2.31 | 35.9 | 12/50/39 |
| Length rule (<13 words B, else C) | 1-feature rule | 37.00 | 46.52 | 41.27 | 2.56 | 36.9 | 0/56/44 |
| Oracle (cheapest correct) | upper bound | 44.30 | 51.02 | 49.80 | 0.60 | 98.4 | 66/26/8 |
| **T5-large (paper setup)** | baseline | 36.27 | 46.36 | 41.27 | 2.17 | 53.9 | 9/54/37 |
| T5-base | classifier size | 36.53 | 46.52 | 41.53 | 2.34 | 51.0 | 8/50/42 |
| T5-small | classifier size | 36.67 | 46.71 | 41.77 | 2.38 | 48.8 | 6/52/42 |
| T5-base, silver labels only | training labels | 33.20 | 43.14 | 38.10 | 1.31 | 60.2 | 18/67/16 |
| T5-base, binary labels only | training labels | 38.33 | 48.43 | 43.37 | 2.93 | 39.8 | 0/44/56 |
| T5-base, 10 epochs | training length | 37.20 | 47.18 | 42.33 | 2.50 | 49.0 | 6/49/46 |
| T5-base, 40 epochs | training length | 36.03 | 45.96 | 40.93 | 2.21 | 53.2 | 11/50/39 |
| RoBERTa-base + softmax head | mechanism | 34.77 | 44.47 | 39.50 | 1.96 | 54.7 | 15/52/33 |
| BERT-base + softmax head | mechanism | 34.77 | 44.42 | 39.60 | 1.85 | 53.9 | 16/53/31 |
| RoBERTa + class-weighted loss | mechanism | 35.33 | 45.08 | 40.10 | 2.03 | 54.2 | 14/51/35 |
| RoBERTa, escalate if conf<0.7 | routing rule | 35.80 | 45.68 | 40.63 | 2.13 | 53.0 | 11/52/37 |
| RoBERTa, escalate if conf<0.8 | routing rule | 36.23 | 46.11 | 41.10 | 2.24 | 51.6 | 9/52/39 |
| RoBERTa, escalate if conf<0.9 | routing rule | 36.93 | 47.00 | 42.07 | 2.38 | 50.4 | 7/52/41 |
| RoBERTa, cost-aware lambda=0.1 | routing rule | 34.33 | 44.05 | 39.03 | 1.85 | 56.0 | 17/53/31 |

Full sweep (all thresholds / lambdas, BERT and weighted variants): `python route_eval.py --table`.

## 3. Observations

1. The reproduction matches the paper to within 0.15 points on every average metric.
2. Every classifier variant lands between always-single-step and always-multi-step, i.e. on an
   accuracy-vs-cost line; most "improvements" are moves along that line, not above it.
3. Higher classifier accuracy does not mean better QA. Silver-only has the best clf-acc (60.2) but
   the worst F1 (43.1), because it under-uses multi-step retrieval; binary-only has the worst
   clf-acc (39.8) but the best F1 (48.4), at 2.93 steps. Same pattern as the paper's Table 4.
4. Classifier size barely moves F1 here (46.4–46.7); the larger T5 is mainly cheaper (2.17 vs 2.38
   steps) and more accurate as a classifier.
5. Training longer makes routing cheaper and less accurate (10 → 25 → 40 epochs: F1 47.2 → 46.5 → 46.0,
   steps 2.50 → 2.34 → 2.21): the model fits the silver labels, which favour cheap strategies.
6. Encoder + softmax (own mechanism) is the cheapest learned router (1.85–2.0 steps) with the highest
   clf-acc among non-silver-only models, but lower F1 at argmax. Its probabilities make the
   router tunable: escalating low-confidence questions traces a smooth curve, and at 2.38 steps
   (conf<0.9) it reaches F1 47.0 — slightly above T5-small at the same cost (46.7), without retraining.
7. Cost-aware lambda routing mainly trades F1 for fewer steps; a weak lever compared with escalation.
8. A one-feature question-length rule (F1 46.5 at 2.56 steps) is close to the learned classifiers,
   while the oracle (F1 51.0 at 0.60 steps) shows large headroom: the classifier, not the
   retrieval strategies, is the bottleneck.

Caveats: one seed per run, so differences under ~1 F1 may be noise. Thresholds/lambdas were swept on
the test set and are reported as a curve, not as a tuned result. Clf-acc uses the authors'
silver-valid labels, which are derived from test-set predictions (as in the paper).

## 4. Added 7 Nov 2026 (read from the cluster)

**Scorer gap, verified per dataset** (same T5-Large routing, EM / F1 / Acc):

| Dataset | Our consistent scorer | Official scorer |
|---|---|---|
| NQ | 37.6 / 47.08 / 44.4 | 37.6 / 47.1 / 44.4 |
| TriviaQA | 51.0 / 59.49 / 57.0 | 51.0 / 59.5 / 57.0 |
| SQuAD | 27.2 / 38.82 / 33.0 | 27.2 / 38.8 / 33.0 |
| HotpotQA | 41.8 / 54.02 / 44.4 | 41.8 / 54.0 / 44.4 |
| MuSiQue | 21.6 / 31.48 / 23.6 | 24.2 / 32.8 / 27.0 |
| 2WikiMultiHopQA | 38.4 / 47.27 / 45.2 | 41.0 / 50.3 / 46.8 |

The whole gap is on MuSiQue and 2WikiMultiHopQA, whose official evaluation (in evaluate_final_acc.py) reads answer aliases from the raw files. Single-hop scoring uses the same gold answers as ours (answers_objects[0].spans).

**Authors' classifier training data** (classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/):

| File | Questions | A / B / C |
|---|---|---|
| flan_t5_xl/silver/train.json | 1,292 | 424 / 671 / 197 |
| binary/total_data_train.json | 2,400 (400 per dataset) | 0 / 1,200 / 1,200 |
| flan_t5_xl/binary_silver/train.json | 3,692 (union; no shared questions) | 424 / 1,871 / 1,397 |
| flan_t5_xl/silver/valid.json (classifier-accuracy labels) | 1,350 of the 3,000 test questions | 439 / 691 / 220 |

**Full routing-rule sweep (F1 at average steps):**

| Rule | RoBERTa | RoBERTa, class-weighted | BERT |
|---|---|---|---|
| argmax | 44.47 at 1.96 | 45.08 at 2.03 | 44.42 at 1.85 |
| escalate, τ = 0.5 | 44.59 at 1.97 | 45.11 at 2.05 | 44.56 at 1.87 |
| escalate, τ = 0.6 | 45.16 at 2.05 | 45.48 at 2.13 | 44.92 at 1.94 |
| escalate, τ = 0.7 | 45.68 at 2.13 | 45.62 at 2.19 | 45.30 at 2.01 |
| escalate, τ = 0.8 | 46.11 at 2.24 | 45.88 at 2.28 | 45.84 at 2.11 |
| escalate, τ = 0.9 | 47.00 at 2.38 | 46.72 at 2.46 | 46.41 at 2.24 |
| cost-aware, λ = −0.05 | 44.63 at 1.99 | 45.18 at 2.08 | 44.54 at 1.89 |
| cost-aware, λ = 0.02 | 44.39 at 1.95 | 44.96 at 2.01 | 44.31 at 1.83 |
| cost-aware, λ = 0.05 | 44.14 at 1.92 | 44.83 at 1.98 | 43.97 at 1.78 |
| cost-aware, λ = 0.1 | 44.05 at 1.85 | 44.49 at 1.93 | 43.72 at 1.72 |

All thresholds were explored on the test set (exploratory, one seed).

## 5. Final study (8 Nov 2026): seeds, confidence intervals and the validated router

This part collects every result in one place and says how to read it. All numbers: 3,000 test questions, consistent scorer (see section 4 for why it differs slightly from the official one). ± is the standard deviation over 3 seeds. A difference is called significant only when its 95% bootstrap interval excludes zero.

### G1. Master table

| Router | F1 | Steps | EM | Acc | Notes |
|---|---|---|---|---|---|
| Always A (no retrieval) | 20.67 | 0.00 | 14.63 | 15.67 | floor |
| Always B (single-step) | 43.72 | 1.00 | 34.23 | 38.20 | floor |
| Always C (multi-step) | 48.14 | 4.69 | 38.17 | 42.90 | most expensive |
| Length rule | 46.52 | 2.56 | 37.00 | 41.27 | one feature: word count |
| T5-Large, paper setup (reproduction) | 46.36 | 2.17 | 36.27 | 41.27 | the paper's router |
| Oracle | 51.02 | 0.60 | 44.30 | 49.80 | upper bound, uses answers |
| T5-small | 46.78 ± 0.09 | 2.40 ± 0.02 | 36.74 | 41.80 | size |
| T5-base | 46.43 ± 0.22 | 2.34 ± 0.02 | 36.40 | 41.39 | size |
| T5-Large | 46.56 ± 0.30 | 2.25 ± 0.08 | 36.52 | 41.51 | size, 3 seeds |
| T5-base silver-only | 43.02 ± 0.15 | 1.29 ± 0.02 | 33.04 | 37.92 | labels |
| T5-base binary-only | 48.36 ± 0.08 | 2.95 ± 0.03 | 38.29 | 43.36 | labels |
| T5-base 10 epochs | 47.26 ± 0.09 | 2.52 ± 0.04 | 37.32 | 42.47 | length |
| T5-base 40 epochs | 45.83 ± 0.17 | 2.23 ± 0.03 | 35.89 | 40.78 | length |
| RoBERTa (argmax) | 44.83 ± 0.31 | 1.98 |  |  | encoder, 3 seeds |
| T5-base, same data as ours | 47.87 | 2.65 | 37.80 | 42.90 | held-out protocol |
| RoBERTa, same data, τ on dev-B | 46.08 ± 0.09 | 2.25 |  |  | held-out protocol |
| **Correctness router (ours), paper's cost** | **46.67 ± 0.53** | **2.03** | 36.71 | 41.57 | held-out protocol |
| **Correctness router (ours), 2.65 budget** | **47.44 ± 0.46** | **2.54** | 37.39 | 42.33 | held-out protocol |
| **Correctness router, 3-seed ensemble** | **46.85** | **2.12** | 36.93 | 41.87 | held-out protocol |

**How to read it.** Every learned router sits between always-B and always-C. The question is never only "is F1 higher" but "is it higher for the steps it spends". That is what the gain over the random mix measures (G4).

### G2. Significance: the comparisons that matter

| Comparison | ΔF1 | 95% CI | Δ steps | Verdict |
|---|---|---|---|---|
| Oracle − T5-Large | +4.66 | +3.5 to +5.8 | −1.57 | significant |
| T5-Large − always B | +2.64 | +1.6 to +3.7 | +1.17 | significant |
| T5-Large − length rule | −0.16 | −1.1 to +0.8 | −0.39 | not significant |
| T5-Large − T5-small | −0.34 | −0.9 to +0.2 | −0.21 | not significant |
| T5-Large − T5-base | −0.16 | −0.7 to +0.3 | −0.17 | not significant |
| Binary-only − silver-only | +5.30 | +4.3 to +6.3 | +1.62 | significant |
| Binary-only − T5-Large | +2.07 | +1.4 to +2.8 | +0.76 | significant |
| Binary-only − always C | +0.30 | −0.4 to +1.1 | −1.76 | not significant |
| Silver-only − always B | −0.58 | −1.6 to +0.5 | +0.31 | not significant |
| 10 − 40 epochs | +1.22 | +0.5 to +1.9 | +0.29 | significant |
| RoBERTa τ0.9 − T5-small | +0.29 | −0.5 to +1.1 | −0.00 | not significant |
| Ours (seed 42) − T5-Large | +0.48 | −0.5 to +1.4 | −0.04 | not significant |
| Ours (seed 43) − T5-Large | −0.29 | −1.2 to +0.7 | −0.31 | not significant |
| Ours (seed 44) − T5-Large | +0.73 | −0.1 to +1.6 | −0.08 | not significant |
| Ours (seed 42) − T5-base same data | −1.03 | −1.8 to −0.2 | – | significant |

**Worked example of reading a CI.** "T5-Large − T5-small: −0.34, CI −0.9 to +0.2" means: if we redrew the 3,000 questions many times, the difference would usually fall in that range. The range includes 0, so we cannot say either router is better. "Binary-only − silver-only: +5.30, CI +4.3 to +6.3" excludes 0 by a wide margin, so that difference is real.

### G3. Where the errors are (error anatomy, % of 3,000 questions)

| Router | Right strategy | Too costly, still right | Too costly, lost | Too cheap, lost | No strategy can answer | Wasted steps / question |
|---|---|---|---|---|---|---|
| Silver-only | 30.7 | 7.4 | 2.5 | 9.2 | 50.2 | 0.90 |
| T5-Large | 27.5 | 13.7 | 3.6 | 4.9 | 50.2 | 1.58 |
| Binary-only | 21.0 | 22.3 | 4.9 | 1.6 | 50.2 | 2.23 |
| Length rule | 19.1 | 22.2 | 4.5 | 4.0 | 50.2 | 1.95 |
| Ours (seed 42) | 23.8 | 17.8 | 4.2 | 4.0 | 50.2 | 1.57 |

**Asymmetry (does not depend on any router).** When B is right, C is also right 88.1%; when A is right, B is also right 79.6% and C 81.1%. In the other direction: when C is right, B is right 78.5% and A only 29.6%; when B is right, A is right 32.6%.

### G4. Cost-adjusted gain (F1 above a random mix at the same cost)

| Router | Gain over mix | 95% CI |
|---|---|---|
| Silver-only | −0.95 | −1.9 to +0.0 |
| RoBERTa (paper data, argmax) | −0.39 | −1.4 to +0.6 |
| Length rule | +0.94 | +0.3 to +1.6 |
| T5-Large (paper setup) | +1.24 | +0.3 to +2.1 |
| Ours, seed 42, paper's cost | +1.77 | +1.1 to +2.4 |
| Ours, seed 42, matched budget | +1.86 | +1.2 to +2.5 |
| Ours, 3-seed ensemble | +1.79 | +1.1 to +2.4 |
| T5-base, same data as ours | +2.18 | +1.5 to +2.9 |
| Binary-only | +2.40 | +1.8 to +3.1 |

The random mix sends a fraction of questions to multi-step and the rest to single-step, so its F1 rises in a straight line from always-B (43.72 at 1 step) to always-C (48.14 at 4.69): 1.20 F1 per extra step. A router's gain is how far above that line it sits. A router below the line (silver-only) is worse than random mixing at its cost.

### G5. Per-dataset behaviour of the paper's router

T5-Large sends 69.6% of multi-hop questions and 4.7% of single-hop questions to multi-step. It loses 4.9% of multi-hop questions by under-routing (multi-step would have answered) and over-routes 2.7% of single-hop questions. Its confusion matrix against the silver labels matches the paper's Figure 3 within about 3 points in every cell.

### G6. What we can claim, and what we cannot

**We can claim:**

- The paper's main result reproduces within 0.15 F1 with its released code and data.
- Six documented differences between the release and the paper's text (see the study guide, Part E3).
- The kind of training label is the largest lever we found (+5.3 F1, consistent in every seed); router size has no measurable effect on F1.
- Label accuracy is a misleading guide: across 21 runs it correlates at r = −0.93 with F1.
- The mechanism: errors towards cheaper strategies lose answers far more often than errors towards costlier ones (measured, router-independent).
- Our correctness router, with every setting chosen on held-out data, matches the paper's router at its cost, with fewer training questions, calibrated probabilities and a cost dial.
- Routing is the bottleneck: a perfect router gains +4.7 F1 (CI +3.5 to +5.8) with 72% fewer steps.

**We cannot claim:**

- A new state of the art in question answering.
- That our router beats the paper's router (it is within noise).
- Wall-clock speed-ups: cost is counted in retrieval steps, not seconds.
- That the findings hold for other LLMs (we used FLAN-T5-XL only).
- Anything about live retrieval: we used the authors' released answers.
- That size never matters: three seeds can only rule out effects larger than about half a point.

### G7. Where everything is

- Full analysis output: `analysis_out/report.md` (all sections) and `analysis_out/summary.json` (every number used by the slides and the study guide).
- Run outputs and job scripts: `cluster_my_pipeline/` (per-run predictions, train logs, `valdata/` with the dev-A/dev-B split and correctness labels).
- Slurm logs of every job: `job_logs/` (the final batch is `final-*.out`).
- The experiments are described one by one in the study guide, Part F.
