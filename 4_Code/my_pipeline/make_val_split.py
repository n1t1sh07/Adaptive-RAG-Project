"""Held-out validation protocol (CPU, seconds).

The authors' dev set (500 questions x 6 datasets) has no overlap with the 3,000 test questions,
and is the pool their silver labels came from (all 1,292 silver training questions are dev questions).
We split dev 50/50 per dataset (seed 0):
  dev-A: used for training (silver labels of dev-A questions + all 2,400 binary labels;
         per-strategy correctness of dev-A questions for the correctness router)
  dev-B: never trained on; used only to choose thresholds, temperature and lambda.
The test set is then scored once with the settings chosen on dev-B.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import load_world  # noqa: E402
from route_eval import DATASETS, LABELS  # noqa: E402

BASE = "/scratch/data/divyasaxena_rs/DS3_Group9"
D = f"{BASE}/Adaptive-RAG/classifier/data/musique_hotpot_wiki2_nq_tqa_sqd"
OUT = f"{BASE}/my_pipeline/valdata"
os.makedirs(OUT, exist_ok=True)

dev = load_world("dev")
rng = random.Random(0)
split = {"A": [], "B": []}
for ds in DATASETS:
    ids = sorted(q for q, w in dev.items() if w["dataset"] == ds)
    rng.shuffle(ids)
    half = len(ids) // 2
    split["A"] += ids[:half]
    split["B"] += ids[half:]
json.dump(split, open(f"{OUT}/dev_split.json", "w"))

def rows(ids):
    return [{"id": q, "question": dev[q]["question"], "answer": "", "dataset_name": dev[q]["dataset"]} for q in ids]

json.dump(rows(split["A"] + split["B"]), open(f"{OUT}/dev_predict.json", "w"))

silver = json.load(open(f"{D}/flan_t5_xl/silver/train.json"))
binary = json.load(open(f"{D}/binary/total_data_train.json"))
A = set(split["A"])
train = binary + [x for x in silver if x["id"] in A]
json.dump(train, open(f"{OUT}/train_binary_plus_silver_devA.json", "w"))

def corr(ids):
    return [{"id": q, "question": dev[q]["question"], "dataset_name": dev[q]["dataset"],
             "y": [dev[q]["res"][l][2] for l in LABELS]} for q in ids]

json.dump(corr(split["A"]), open(f"{OUT}/correct_devA.json", "w"))
json.dump(corr(split["B"]), open(f"{OUT}/correct_devB.json", "w"))
from collections import Counter
print("dev-A", len(split["A"]), "dev-B", len(split["B"]), "train rows", len(train),
      "silver in dev-A", sum(1 for x in silver if x["id"] in A), "labels", dict(Counter(x["answer"] for x in train)))
for l in LABELS:
    print("dev correct rate", l, round(sum(w["res"][l][2] for w in dev.values()) / len(dev), 3))
print("dev avg C steps", round(sum(w["steps"]["C"] for w in dev.values()) / len(dev), 3))
