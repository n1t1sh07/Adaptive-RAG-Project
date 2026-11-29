"""Own query-complexity classifier: encoder + 3-way softmax head (instead of generative T5).

The paper's classifier is T5 generating the letter A/B/C. Here the question is encoded once
(BERT/RoBERTa style) and a linear head outputs p(A), p(B), p(C). Having real probabilities
lets the router use confidence (see route_eval.py --sweep).

Writes <out>/dict_id_pred_results.json: {qid: {prediction, probs:[pA,pB,pC], dataset_name}}
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

LABELS = ["A", "B", "C"]


def load(path):
    return json.load(open(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--valid_file", required=True)
    ap.add_argument("--predict_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--class_weighted", action="store_true", help="weight loss by inverse label frequency")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra_predict_file", default=None, help="also save probs for these questions (e.g. dev)")
    ap.add_argument("--extra_out", default="extra_probs.json")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3).to(dev)

    train, valid, pred = load(a.train_file), load(a.valid_file), load(a.predict_file)

    def collate(batch):
        enc = tok([b["question"] for b in batch], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([LABELS.index(b["answer"]) if b["answer"] in LABELS else -100 for b in batch])
        return enc

    tl = DataLoader(train, batch_size=a.bs, shuffle=True, collate_fn=collate)
    counts = np.bincount([LABELS.index(d["answer"]) for d in train], minlength=3)
    weight = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float, device=dev) if a.class_weighted else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = len(tl) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)

    @torch.no_grad()
    def predict(rows):
        model.eval()
        out = []
        for i in range(0, len(rows), 128):
            enc = collate(rows[i:i + 128]); enc.pop("labels")
            logits = model(**{k: v.to(dev) for k, v in enc.items()}).logits
            out.extend(torch.softmax(logits.float(), -1).cpu().tolist())
        model.train()
        return out

    def valid_acc():
        p = predict(valid)
        return float(np.mean([LABELS[int(np.argmax(x))] == d["answer"] for x, d in zip(p, valid)]))

    log = []
    t0 = time.time()
    model.train()
    for ep in range(a.epochs):
        tot = 0.0
        for batch in tl:
            batch = {k: v.to(dev) for k, v in batch.items()}
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            tot += loss.item()
        va = valid_acc()
        log.append({"epoch": ep + 1, "loss": tot / len(tl), "silver_valid_acc": va})
        print(json.dumps(log[-1]), flush=True)

    if a.extra_predict_file:
        extra = load(a.extra_predict_file)
        ep = predict(extra)
        json.dump({d["id"]: {"prediction": LABELS[int(np.argmax(p))], "probs": p, "dataset_name": d["dataset_name"]}
                   for d, p in zip(extra, ep)}, open(os.path.join(a.out, a.extra_out), "w"))
    probs = predict(pred)
    res = {d["id"]: {"prediction": LABELS[int(np.argmax(p))], "probs": p, "dataset_name": d["dataset_name"]}
           for d, p in zip(pred, probs)}
    json.dump(res, open(os.path.join(a.out, "dict_id_pred_results.json"), "w"))
    json.dump({"args": vars(a), "log": log, "train_seconds": time.time() - t0}, open(os.path.join(a.out, "train_log.json"), "w"), indent=2)
    print("saved", len(res), "predictions to", a.out)


if __name__ == "__main__":
    main()
