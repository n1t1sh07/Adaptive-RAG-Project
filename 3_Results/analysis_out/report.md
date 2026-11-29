# Analysis report

## 0. Reference routers (consistent scorer, test, 3,000 questions)
- always A                           F1 20.67  EM 14.63  Acc 15.67  steps 0.00  mix {'A': 100.0, 'B': 0.0, 'C': 0.0}  clf-acc 32.5
- always B                           F1 43.72  EM 34.23  Acc 38.20  steps 1.00  mix {'A': 0.0, 'B': 100.0, 'C': 0.0}  clf-acc 51.2
- always C                           F1 48.14  EM 38.17  Acc 42.90  steps 4.69  mix {'A': 0.0, 'B': 0.0, 'C': 100.0}  clf-acc 16.3
- oracle                             F1 51.02  EM 44.30  Acc 49.80  steps 0.60  mix {'A': 65.9, 'B': 25.7, 'C': 8.4}  clf-acc 98.4
- T5-Large (paper setup)             F1 46.36  EM 36.27  Acc 41.27  steps 2.17  mix {'A': 8.7, 'B': 54.1, 'C': 37.2}  clf-acc 53.9
- T5-base                            F1 46.52  EM 36.53  Acc 41.53  steps 2.34  mix {'A': 8.0, 'B': 50.1, 'C': 41.9}  clf-acc 51.0
- T5-small                           F1 46.71  EM 36.67  Acc 41.77  steps 2.38  mix {'A': 5.9, 'B': 52.0, 'C': 42.1}  clf-acc 48.8
- T5-base silver-only                F1 43.14  EM 33.20  Acc 38.10  steps 1.31  mix {'A': 17.6, 'B': 66.5, 'C': 15.9}  clf-acc 60.2
- T5-base binary-only                F1 48.43  EM 38.33  Acc 43.37  steps 2.93  mix {'A': 0.0, 'B': 44.1, 'C': 55.9}  clf-acc 39.8
- T5-base 10ep                       F1 47.18  EM 37.20  Acc 42.33  steps 2.50  mix {'A': 5.5, 'B': 48.8, 'C': 45.7}  clf-acc 49.0
- T5-base 40ep                       F1 45.96  EM 36.03  Acc 40.93  steps 2.21  mix {'A': 11.2, 'B': 49.9, 'C': 38.9}  clf-acc 53.2
- RoBERTa argmax                     F1 44.47  EM 34.77  Acc 39.50  steps 1.96  mix {'A': 14.9, 'B': 52.1, 'C': 33.0}  clf-acc 54.7
- RoBERTa tau=0.9 (test-explored)    F1 47.00  EM 36.93  Acc 42.07  steps 2.38  mix {'A': 6.6, 'B': 51.9, 'C': 41.4}  clf-acc 50.4
- length rule                        F1 46.52  EM 37.00  Acc 41.27  steps 2.56  mix {'A': 0.0, 'B': 55.7, 'C': 44.3}  clf-acc 36.9

## 1. Error anatomy against the oracle (cheapest strategy whose answer contains the gold answer)
Answerable by at least one strategy: 1494 of 3000 (49.8%). Oracle labels among them: {'B': 772, 'A': 470, 'C': 252}
Router-independent asymmetry (when strategy X answers correctly, how often does Y also?):
  - A->B: 79.6% of 470 questions
  - A->C: 81.1% of 470 questions
  - B->C: 88.1% of 1146 questions
  - B->A: 32.6% of 1146 questions
  - C->A: 29.6% of 1287 questions
  - C->B: 78.5% of 1287 questions
- T5-Large (paper setup): no strategy answers 50.2%, over-routed, answer lost 3.6%, over-routed, still correct 13.7%, right strategy 27.5%, under-routed (answer lost) 4.9% | wasted steps/question 1.58 | F1 lost 7.43
- T5-base silver-only: no strategy answers 50.2%, over-routed, answer lost 2.5%, over-routed, still correct 7.4%, right strategy 30.7%, under-routed (answer lost) 9.2% | wasted steps/question 0.90 | F1 lost 10.42
- T5-base binary-only: no strategy answers 50.2%, over-routed, answer lost 4.9%, over-routed, still correct 22.3%, right strategy 21.0%, under-routed (answer lost) 1.6% | wasted steps/question 2.23 | F1 lost 5.47
- RoBERTa argmax: no strategy answers 50.2%, over-routed, answer lost 3.0%, over-routed, still correct 11.6%, right strategy 27.9%, under-routed (answer lost) 7.3% | wasted steps/question 1.43 | F1 lost 9.16
- length rule: no strategy answers 50.2%, over-routed, answer lost 4.5%, over-routed, still correct 22.2%, right strategy 19.1%, under-routed (answer lost) 4.0% | wasted steps/question 1.95 | F1 lost 7.07

## 2. Confusion matrices (rows = reference label, columns = predicted; row-normalised %)
T5-Large vs silver-valid labels (comparable to paper Fig. 3: A 31/47/22, B 10/66/23, C 3/31/65):
  true A (n=439): A 28.5  B 46.7  C 24.8
  true B (n=691): A 10.7  B 66.0  C 23.3
  true C (n=220): A 2.3  B 31.4  C 66.4
T5-Large vs oracle labels (answerable questions):
  oracle A (n=470): A 26.8  B 48.3  C 24.9
  oracle B (n=772): A 10.0  B 67.2  C 22.8
  oracle C (n=252): A 2.0  B 26.2  C 71.8

## 3. Paired bootstrap over the 3,000 test questions (2,000 resamples; 95% CI of the difference)
- T5-Large (paper setup) minus T5-small: F1 -0.34 [-0.89, +0.22] (not significant); steps -0.21 [-0.27, -0.14]
- T5-Large (paper setup) minus T5-base: F1 -0.16 [-0.70, +0.31] (not significant); steps -0.17 [-0.23, -0.11]
- T5-base binary-only minus always C: F1 +0.30 [-0.41, +1.07] (not significant); steps -1.76 [-1.86, -1.66]
- T5-base binary-only minus T5-Large (paper setup): F1 +2.07 [+1.38, +2.79] (significant); steps +0.76 [+0.69, +0.84]
- T5-base silver-only minus always B: F1 -0.58 [-1.64, +0.46] (not significant); steps +0.31 [+0.25, +0.37]
- RoBERTa tau=0.9 (test-explored) minus T5-small: F1 +0.29 [-0.52, +1.12] (not significant); steps -0.00 [-0.09, +0.08]
- T5-Large (paper setup) minus length rule: F1 -0.16 [-1.07, +0.76] (not significant); steps -0.39 [-0.48, -0.28]
- T5-Large (paper setup) minus always B: F1 +2.64 [+1.56, +3.68] (significant); steps +1.17 [+1.09, +1.26]
- oracle minus T5-Large (paper setup): F1 +4.66 [+3.54, +5.82] (significant); steps -1.57 [-1.66, -1.48]
- T5-base 10ep minus T5-base 40ep: F1 +1.22 [+0.54, +1.92] (significant); steps +0.29 [+0.22, +0.36]
- T5-base binary-only minus T5-base silver-only: F1 +5.30 [+4.26, +6.33] (significant); steps +1.62 [+1.53, +1.73]

## 4. Seed variation (three independent training runs per configuration)
- T5-small               n=3  F1 46.78 ± 0.09   steps 2.40 ± 0.02   clf-acc 49.2 ± 0.4
- T5-base                n=3  F1 46.43 ± 0.22   steps 2.34 ± 0.02   clf-acc 50.6 ± 0.3
- T5-Large               n=3  F1 46.56 ± 0.30   steps 2.25 ± 0.08   clf-acc 52.7 ± 1.1
- T5-base silver-only    n=3  F1 43.02 ± 0.15   steps 1.29 ± 0.02   clf-acc 60.3 ± 0.1
- T5-base binary-only    n=3  F1 48.36 ± 0.08   steps 2.95 ± 0.03   clf-acc 39.5 ± 0.5
- T5-base 10 epochs      n=3  F1 47.26 ± 0.09   steps 2.52 ± 0.04   clf-acc 48.4 ± 0.8
- T5-base 40 epochs      n=3  F1 45.83 ± 0.17   steps 2.23 ± 0.03   clf-acc 51.9 ± 1.1
- RoBERTa tau=0.0  n=3  F1 44.83 ± 0.31  steps 1.98 ± 0.02
- RoBERTa tau=0.7  n=3  F1 45.70 ± 0.12  steps 2.16 ± 0.03
- RoBERTa tau=0.8  n=3  F1 46.19 ± 0.25  steps 2.26 ± 0.02
- RoBERTa tau=0.9  n=3  F1 46.84 ± 0.28  steps 2.42 ± 0.04
- per-seed T5-base binary-only minus T5-base silver-only: F1 diffs [5.3, 5.49, 5.2]  steps diffs [1.62, 1.66, 1.69]
- per-seed T5-Large minus T5-small: F1 diffs [-0.34, 0.02, -0.34]  steps diffs [-0.21, -0.07, -0.15]
- per-seed T5-base 10 epochs minus T5-base 40 epochs: F1 diffs [1.22, 1.45, 1.62]  steps diffs [0.29, 0.34, 0.24]
- per-seed T5-base binary-only minus T5-base: F1 diffs [1.91, 2.17, 1.69]  steps diffs [0.59, 0.62, 0.63]
- per-seed T5-base minus T5-base silver-only: F1 diffs [3.38, 3.32, 3.52]  steps diffs [1.03, 1.04, 1.06]
- Classifier accuracy vs F1 across all 21 T5 runs: Pearson r = -0.93 (bootstrap 95% CI -0.97 to -0.87)

## 5. Per-dataset view
- always B: nq F1 47.3 (1.00 st, C 0.0%); trivia F1 62.4 (1.00 st, C 0.0%); squad F1 39.3 (1.00 st, C 0.0%); musique F1 21.5 (1.00 st, C 0.0%); hotpotqa F1 46.2 (1.00 st, C 0.0%); 2wikimultihopqa F1 45.7 (1.00 st, C 0.0%)
- always C: nq F1 47.8 (5.04 st, C 100.0%); trivia F1 62.4 (5.28 st, C 100.0%); squad F1 35.6 (4.52 st, C 100.0%); musique F1 30.6 (3.60 st, C 100.0%); hotpotqa F1 56.5 (5.53 st, C 100.0%); 2wikimultihopqa F1 55.8 (4.17 st, C 100.0%)
- T5-Large (paper setup): nq F1 47.1 (1.00 st, C 0.0%); trivia F1 59.5 (1.17 st, C 6.0%); squad F1 38.8 (1.25 st, C 8.2%); musique F1 31.5 (3.25 st, C 84.6%); hotpotqa F1 54.0 (3.78 st, C 64.0%); 2wikimultihopqa F1 47.3 (2.57 st, C 60.2%)
- T5-base binary-only: nq F1 47.3 (1.00 st, C 0.0%); trivia F1 62.0 (2.15 st, C 27.2%); squad F1 38.7 (1.70 st, C 21.2%); musique F1 30.7 (3.52 st, C 97.8%); hotpotqa F1 56.1 (5.09 st, C 90.0%); 2wikimultihopqa F1 55.9 (4.12 st, C 99.2%)
- oracle: nq F1 51.8 (0.58 st, C 4.4%); trivia F1 66.6 (0.49 st, C 2.8%); squad F1 39.1 (0.43 st, C 2.6%); musique F1 32.1 (0.54 st, C 13.0%); hotpotqa F1 57.4 (0.85 st, C 13.2%); 2wikimultihopqa F1 59.2 (0.71 st, C 14.4%)
T5-Large sends 69.6% of multi-hop and 4.7% of single-hop questions to multi-step. It loses 4.9% of multi-hop questions by under-routing (C would have answered) and over-routes 2.7% of single-hop questions.
Worked examples (T5-Large):
  [correct: easy question answered without retrieval] (nq) Q: is copper ii nitrate a compound or element | gold ['compound'] | routed A | correct A/B/C {'A': 1, 'B': 1, 'C': 1} | C steps 3
      answers: A='compound'  B='compound'  C='compound'
  [correct: multi-hop question sent to multi-step] (hotpotqa) Q: What county is Ron Teachworth from? | gold ['Oakland County'] | routed C | correct A/B/C {'A': 0, 'B': 0, 'C': 1} | C steps 4
      answers: A='Hertfordshire'  B='Michigan'  C='Oakland County'
  [under-routed: single-step failed, multi-step would have answered] (2wikimultihopqa) Q: Who is Walter Maule's paternal grandfather? | gold ['Sir William Maule'] | routed B | correct A/B/C {'A': 0, 'B': 0, 'C': 1} | C steps 5
      answers: A='John Maule'  B='Sir Henry Maule'  C='Sir William Maule'
  [over-routed: no-retrieval already correct, multi-step spent extra steps] (trivia) Q: The CAC40 is a main stock market index of? | gold ['La Republique francaise', 'Franciaország', 'La Republique française'] | routed C | correct A/B/C {'A': 1, 'B': 1, 'C': 1} | C steps 4
      answers: A='France'  B='France'  C='France'

## 6. Validated protocol: settings chosen on held-out dev-B (1,500 questions), test evaluated once
Budget for selection: 2.17 average steps (the paper's reported Adaptive-RAG cost).
- T5-base, same training data (argmax)                 n=1  test F1 47.87 ± 0.00   steps 2.65 ± 0.00
- RoBERTa, same data (argmax)                          n=3  test F1 46.08 ± 0.09   steps 2.25 ± 0.11
- RoBERTa + escalation, tau and T chosen on dev-B      n=3  test F1 46.08 ± 0.09   steps 2.25 ± 0.11
- Correctness router, lambda chosen on dev-B           n=3  test F1 46.67 ± 0.53   steps 2.03 ± 0.15
- Correctness router, 3-seed ensemble, lambda on dev-B n=1  test F1 46.85 ± 0.00   steps 2.12 ± 0.00
  RoBERTa seed 42: T=6.25 tau=0.30 (dev-B F1 45.08 at 2.24 steps); ECE dev-B 39.5->5.2, test 39.1->3.1
  RoBERTa seed 43: T=6.50 tau=0.30 (dev-B F1 44.49 at 2.31 steps); ECE dev-B 41.2->3.9, test 41.4->3.9
  RoBERTa seed 44: T=7.50 tau=0.30 (dev-B F1 45.06 at 2.40 steps); ECE dev-B 45.1->2.1, test 45.2->2.4
  Correctness seed 42: lambda=0.010 (dev-B F1 45.09 at 2.14 steps); test Brier A/B/C 0.117, 0.211, 0.229 vs base-rate 0.132, 0.236, 0.245
  Correctness seed 43: lambda=0.040 (dev-B F1 45.38 at 1.84 steps); test Brier A/B/C 0.116, 0.211, 0.227 vs base-rate 0.132, 0.236, 0.245
  Correctness seed 44: lambda=0.020 (dev-B F1 46.15 at 2.05 steps); test Brier A/B/C 0.119, 0.213, 0.231 vs base-rate 0.132, 0.236, 0.245
  correctness router s42 minus T5-Large: F1 +0.48 [-0.50, +1.43]; steps -0.04 [-0.14, +0.06]
  correctness router s42 minus T5-base (same data): F1 -1.03 [-1.83, -0.19]
  correctness router s43 minus T5-Large: F1 -0.29 [-1.21, +0.66]; steps -0.31 [-0.40, -0.22]
  correctness router s43 minus T5-base (same data): F1 -1.80 [-2.68, -0.89]
  correctness router s44 minus T5-Large: F1 +0.73 [-0.14, +1.60]; steps -0.08 [-0.17, +0.01]
  correctness router s44 minus T5-base (same data): F1 -0.78 [-1.57, +0.03]
  Correctness seed 42 at matched budget 2.65 (lambda 0.008 chosen on dev-B): test F1 47.37 at 2.50 steps
  Correctness seed 43 at matched budget 2.65 (lambda 0.031 chosen on dev-B): test F1 47.01 at 2.55 steps
  Correctness seed 44 at matched budget 2.65 (lambda 0.014 chosen on dev-B): test F1 47.93 at 2.58 steps
  Cost-adjusted gain over a random B/C mix at the same cost (F1 points, 95% CI):
    T5-Large (paper setup): +1.24 [+0.33, +2.12]
    T5-base (same training data): +2.18 [+1.49, +2.88]
    correctness router s42: +1.77 [+1.12, +2.39]
    correctness router s42 @ matched budget: +1.86 [+1.21, +2.52]
    correctness router, seed ensemble: +1.79 [+1.14, +2.44]
    T5-base binary-only: +2.40 [+1.81, +3.06]
    T5-base silver-only: -0.95 [-1.95, +0.05]
    length rule: +0.94 [+0.35, +1.57]
    RoBERTa argmax: -0.39 [-1.41, +0.59]
    correctness router s42 vs T5-Large (paper setup): +0.53 [-0.41, +1.46]
    correctness router s42 @ matched budget vs T5-base (same training data): -0.32 [-1.08, +0.47]
    correctness router, seed ensemble vs T5-Large (paper setup): +0.55 [-0.37, +1.42]
    T5-base (same training data) vs T5-Large (paper setup): +0.93 [+0.32, +1.58]
  Correctness router s42 anatomy: no strategy answers 50.2%, over-routed, answer lost 4.2%, over-routed, still correct 17.8%, right strategy 23.8%, under-routed (answer lost) 4.0%
