"""Routing + scoring harness for Adaptive-RAG style experiments.

Given a complexity label per test question (A = no retrieval, B = single-step, C = multi-step),
send each question to the matching strategy's answer (from the authors' released FLAN-T5
predictions) and score it. Every experiment goes through this one scorer, so the numbers are
directly comparable.

Usage
  python route_eval.py --name t5-base --labels runs/t5-base/predict/dict_id_pred_results.json
  python route_eval.py --name roberta --probs runs/roberta/dict_id_pred_results.json --sweep
  python route_eval.py --baselines
  python route_eval.py --table            # print every result collected so far
"""
import argparse
import json
import os
import random
import re
import string
from collections import Counter

BASE = "/scratch/data/divyasaxena_rs/DS3_Group9"
REPO = f"{BASE}/Adaptive-RAG"
RESULTS = f"{BASE}/my_pipeline/results/results.jsonl"

SINGLE = ["nq", "trivia", "squad"]
MULTI = ["musique", "hotpotqa", "2wikimultihopqa"]
DATASETS = SINGLE + MULTI
LABELS = ["A", "B", "C"]
NAMES = {"A": "no retrieval", "B": "single-step", "C": "multi-step"}


# ---------------------------------------------------------------- answer scoring (SQuAD-style)
def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract_answer(pred):
    """Same clean-up as the authors' evaluate_final_acc.py (strip quotes / CoT 'answer is')."""
    if isinstance(pred, list):
        pred = " ".join(str(p) for p in pred) if len(pred) != 1 else str(pred[0])
    pred = str(pred)
    if pred.strip().startswith("[") or pred.strip().endswith("]"):
        pred = pred.replace('"', "").replace("[", "").replace("]", "").split(",")[0]
    if pred.startswith('"') and pred.endswith('"'):
        pred = pred[1:-1]
    m = re.match(r".* answer is:? (.*)\.?", pred)
    if m:
        pred = m.group(1)
        if pred.endswith("."):
            pred = pred[:-1]
    return pred


def f1_score(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if not p or not g:
        return float(p == g)
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def score(pred, golds):
    pred = extract_answer(pred)
    em = max(float(normalize(pred) == normalize(g)) for g in golds)
    f1 = max(f1_score(pred, g) for g in golds)
    acc = float(any(normalize(g) in normalize(pred) for g in golds))
    return em, f1, acc


# ---------------------------------------------------------------- data loading
def strategy_dir(label, llm, ds):
    if label == "C":
        return f"ircot_qa_{llm}_{ds}____prompt_set_1___bm25_retrieval_count__6___distractor_count__1"
    if label == "B":
        return f"oner_qa_{llm}_{ds}____prompt_set_1___bm25_retrieval_count__15___distractor_count__1"
    return f"nor_qa_{llm}_{ds}____prompt_set_1"


def load_world(llm="flan_t5_xl"):
    """Per question: dataset, gold answers, and the (EM, F1, Acc, steps) of each strategy."""
    steps_c = json.load(open(f"{REPO}/predictions/test/ircot_qa_{llm}/total/stepNum.json"))
    world = {}
    for ds in DATASETS:
        golds = {}
        for line in open(f"{REPO}/processed_data/{ds}/test_subsampled.jsonl"):
            d = json.loads(line)
            golds[d["question_id"]] = d["answers_objects"][0]["spans"]
        preds = {
            lab: json.load(open(f"{REPO}/predictions/test/{strategy_dir(lab, llm, ds)}/prediction__{ds}_to_{ds}__test_subsampled.json"))
            for lab in LABELS
        }
        for qid, g in golds.items():
            world[qid] = {
                "dataset": ds,
                "res": {lab: score(preds[lab][qid], g) for lab in LABELS},
                "steps": {"A": 0, "B": 1, "C": steps_c[qid]},
            }
    return world


def load_silver_valid(llm="flan_t5_xl"):
    path = f"{REPO}/classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/{llm}/silver/valid.json"
    return {d["id"]: d["answer"] for d in json.load(open(path))}


def load_questions():
    path = f"{REPO}/classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/predict.json"
    return {d["id"]: d["question"] for d in json.load(open(path))}


# ---------------------------------------------------------------- evaluation
def evaluate(name, routing, world, silver, group="", extra=None):
    """routing: qid -> 'A'|'B'|'C'. Unknown/garbled labels fall back to B (single-step)."""
    per_ds = {ds: {"em": 0, "f1": 0, "acc": 0, "steps": 0, "n": 0, "mix": Counter()} for ds in DATASETS}
    for qid, w in world.items():
        lab = routing.get(qid, "B")
        lab = lab if lab in LABELS else "B"
        em, f1, acc = w["res"][lab]
        r = per_ds[w["dataset"]]
        r["em"] += em; r["f1"] += f1; r["acc"] += acc; r["steps"] += w["steps"][lab]; r["n"] += 1
        r["mix"][lab] += 1

    def agg(names):
        n = sum(per_ds[d]["n"] for d in names)
        out = {k: round(100 * sum(per_ds[d][k] for d in names) / n, 2) for k in ("em", "f1", "acc")}
        out["steps"] = round(sum(per_ds[d]["steps"] for d in names) / n, 3)
        return out

    hits = [routing.get(q) == lab for q, lab in silver.items() if q in routing]
    mix = Counter(routing.get(q, "B") for q in world)
    row = {
        "name": name, "group": group,
        "all": agg(DATASETS), "single": agg(SINGLE), "multi": agg(MULTI),
        "per_dataset": {d: agg([d]) for d in DATASETS},
        "clf_acc": round(100 * sum(hits) / len(hits), 2) if hits else None,
        "route_mix": {l: round(100 * mix[l] / len(world), 1) for l in LABELS},
    }
    if extra:
        row.update(extra)
    return row


def save(row):
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row) + "\n")
    a = row["all"]
    print(f"{row['name']:<38} EM {a['em']:6.2f}  F1 {a['f1']:6.2f}  Acc {a['acc']:6.2f}  "
          f"steps {a['steps']:5.2f}  clf-acc {row['clf_acc']}  mix {row['route_mix']}")


# ---------------------------------------------------------------- reference routers
def baselines(world, silver):
    rows = []
    for lab in LABELS:
        rows.append(evaluate(f"always {NAMES[lab]} ({lab})", {q: lab for q in world}, world, silver, "reference"))

    # Random router with the training-label distribution (what a classifier gets "for free").
    train = json.load(open(f"{REPO}/classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/flan_t5_xl/binary_silver/train.json"))
    dist = Counter(d["answer"] for d in train)
    rng = random.Random(0)
    rand = {q: rng.choices(LABELS, weights=[dist[l] for l in LABELS])[0] for q in sorted(world)}
    rows.append(evaluate("random (train label prior)", rand, world, silver, "reference"))

    # One-feature rule: question length, thresholds fitted on the silver+binary training labels.
    qs = load_questions()
    lens = {d["id"]: len(d["question"].split()) for d in train}
    best = max(
        ((t1, t2) for t1 in range(3, 25) for t2 in range(t1, 40)),
        key=lambda t: sum((("A" if lens[d["id"]] < t[0] else "B" if lens[d["id"]] < t[1] else "C") == d["answer"]) for d in train),
    )
    rule = {q: ("A" if len(qs[q].split()) < best[0] else "B" if len(qs[q].split()) < best[1] else "C") for q in world}
    rows.append(evaluate(f"length rule (<{best[0]} A, <{best[1]} B, else C)", rule, world, silver, "reference"))

    # Oracle: cheapest strategy that answers correctly (upper bound for any router).
    oracle = {}
    for q, w in world.items():
        ok = [l for l in LABELS if w["res"][l][2] == 1.0]
        oracle[q] = ok[0] if ok else "A"
    rows.append(evaluate("oracle (cheapest correct)", oracle, world, silver, "reference"))
    return rows


# ---------------------------------------------------------------- probability-based routing
ESCALATE = {"A": "B", "B": "C", "C": "C"}


def prob_routers(name, probs, world, silver, group):
    """probs: qid -> [pA, pB, pC]. Three routing rules on top of the same classifier."""
    rows = [evaluate(f"{name} | argmax", {q: LABELS[max(range(3), key=p.__getitem__)] for q, p in probs.items()},
                     world, silver, group, {"router": "argmax"})]
    for tau in (0.5, 0.6, 0.7, 0.8, 0.9):
        r = {}
        for q, p in probs.items():
            lab = LABELS[max(range(3), key=p.__getitem__)]
            r[q] = ESCALATE[lab] if max(p) < tau else lab
        rows.append(evaluate(f"{name} | escalate if conf<{tau}", r, world, silver, group, {"router": "escalate", "tau": tau}))
    # Expected-cost routing: pay lambda per retrieval step (C uses ~avg multi-step count).
    avg_c = sum(w["steps"]["C"] for w in world.values()) / len(world)
    cost = {"A": 0.0, "B": 1.0, "C": avg_c}
    for lam in (-0.05, 0.02, 0.05, 0.1):
        r = {q: min(LABELS, key=lambda l, p=p: -(p[LABELS.index(l)]) + lam * cost[l]) for q, p in probs.items()}
        rows.append(evaluate(f"{name} | cost-aware lambda={lam}", r, world, silver, group, {"router": "cost", "lambda": lam}))
    return rows


# ---------------------------------------------------------------- table
def table():
    rows = [json.loads(l) for l in open(RESULTS)]
    latest = {}
    for r in rows:
        latest[r["name"]] = r
    print(f"{'experiment':<46}{'group':<12}{'EM':>7}{'F1':>7}{'Acc':>7}{'Steps':>7}{'1hopF1':>8}{'mhopF1':>8}{'clfAcc':>8}  A/B/C %")
    for r in latest.values():
        a, s, m = r["all"], r["single"], r["multi"]
        mix = "/".join(str(r["route_mix"][l]) for l in LABELS)
        print(f"{r['name'][:45]:<46}{r['group'][:11]:<12}{a['em']:7.2f}{a['f1']:7.2f}{a['acc']:7.2f}{a['steps']:7.2f}"
              f"{s['f1']:8.2f}{m['f1']:8.2f}{str(r['clf_acc']):>8}  {mix}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--group", default="")
    ap.add_argument("--labels", help="dict_id_pred_results.json with a 'prediction' label per qid")
    ap.add_argument("--probs", help="dict_id_pred_results.json with 'probs' [pA,pB,pC] per qid")
    ap.add_argument("--sweep", action="store_true", help="also try escalation / cost-aware routing")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--llm", default="flan_t5_xl")
    a = ap.parse_args()

    if a.table:
        return table()
    world, silver = load_world(a.llm), load_silver_valid(a.llm)
    rows = []
    if a.baselines:
        rows += baselines(world, silver)
    if a.labels:
        d = json.load(open(a.labels))
        rows.append(evaluate(a.name, {q: str(v["prediction"]).strip() for q, v in d.items()}, world, silver, a.group))
    if a.probs:
        d = json.load(open(a.probs))
        probs = {q: v["probs"] for q, v in d.items()}
        rows += prob_routers(a.name, probs, world, silver, a.group) if a.sweep else [
            evaluate(a.name, {q: LABELS[max(range(3), key=p.__getitem__)] for q, p in probs.items()}, world, silver, a.group)]
    for r in rows:
        save(r)


if __name__ == "__main__":
    main()
