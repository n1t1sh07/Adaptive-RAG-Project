"""Per-question 'world' for any split: each strategy's answer, its EM/F1/Acc against gold, and its cost in steps.

IRCoT step counts are rebuilt from the reasoning-chain files: one step per retrieval
(a line 'A: [titles...]' that is not the final pid list). On the test split this rule
reproduces the authors' stepNum.json exactly (3,000 / 3,000 questions), so it is used for dev too.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from route_eval import DATASETS, LABELS, score, strategy_dir  # noqa: E402

TAG = {"test": ("test", "test_subsampled"), "dev": ("dev_500", "dev_500_subsampled")}


def chain_steps(path):
    out = {}
    for block in open(path).read().split("\n\n"):
        ls = [l for l in block.strip().split("\n") if l.strip()]
        if len(ls) < 2:
            continue
        out[ls[0].strip()] = sum(1 for l in ls[2:] if l.startswith("A: [") and "pid___" not in l)
    return out


def load_world(split="test", repo=None, llm="flan_t5_xl"):
    repo = repo or os.environ.get("AR_REPO", "/scratch/data/divyasaxena_rs/DS3_Group9/Adaptive-RAG")
    pdir, tag = TAG[split]
    world = {}
    for ds in DATASETS:
        rows = [json.loads(l) for l in open(f"{repo}/processed_data/{ds}/{tag}.jsonl")]
        preds = {lab: json.load(open(f"{repo}/predictions/{pdir}/{strategy_dir(lab, llm, ds)}/prediction__{ds}_to_{ds}__{tag}.json"))
                 for lab in LABELS}
        steps_c = chain_steps(f"{repo}/predictions/{pdir}/{strategy_dir('C', llm, ds)}/prediction__{ds}_to_{ds}__{tag}_chains.txt")
        for r in rows:
            q = r["question_id"]
            golds = r["answers_objects"][0]["spans"]
            world[q] = {
                "dataset": ds, "question": r["question_text"], "golds": golds,
                "answers": {lab: preds[lab][q] for lab in LABELS},
                "res": {lab: score(preds[lab][q], golds) for lab in LABELS},
                "steps": {"A": 0, "B": 1, "C": steps_c[q]},
            }
    return world
