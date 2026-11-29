"""Correctness router (our method): predict, for each strategy, the chance it answers correctly.

Instead of learning 'which strategy was cheapest-correct' (silver labels), an encoder with three
sigmoid outputs learns P(correct | question, strategy) for A, B and C from per-strategy outcomes
(Acc = gold answer contained in the prediction). Questions no strategy answered are kept, so the model
also learns where every strategy is unlikely to work. Routing then picks
    argmin_s  (1 - P(correct | q, s)) + lambda * cost(s)
with lambda chosen on held-out dev-B only (see analysis.py).
Writes {id: {"p": [pA, pB, pC], "dataset_name": ...}} for dev-B and test.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--val_file", required=True)
    ap.add_argument("--test_file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3).to(dev)
    tr, va, te = (json.load(open(f)) for f in (a.train_file, a.val_file, a.test_file))

    def enc(batch):
        return tok([b["question"] for b in batch], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")

    loss_fn = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = (len(tr) + a.bs - 1) // a.bs * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    @torch.no_grad()
    def predict(rows):
        model.eval(); out = []
        for i in range(0, len(rows), 128):
            e = enc(rows[i:i + 128])
            out.extend(torch.sigmoid(model(**{k: v.to(dev) for k, v in e.items()}).logits.float()).cpu().tolist())
        model.train(); return out

    def val_bce():
        p = np.clip(np.array(predict(va)), 1e-6, 1 - 1e-6); y = np.array([r["y"] for r in va])
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    log, best, best_state, t0 = [], 1e9, None, time.time()
    model.train()
    for ep in range(a.epochs):
        random.shuffle(tr); tot = 0.0
        for i in range(0, len(tr), a.bs):
            b = tr[i:i + a.bs]; e = enc(b)
            y = torch.tensor([r["y"] for r in b], dtype=torch.float, device=dev)
            loss = loss_fn(model(**{k: v.to(dev) for k, v in e.items()}).logits, y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(); tot += loss.item()
        vb = val_bce(); log.append({"epoch": ep + 1, "train_bce": tot / max(1, len(tr) // a.bs), "devB_bce": vb})
        print(json.dumps(log[-1]), flush=True)
        if vb < best:
            best = vb; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    for name, rows in (("devB", va), ("test", te)):
        p = predict(rows)
        json.dump({r["id"]: {"p": pi, "dataset_name": r["dataset_name"]} for r, pi in zip(rows, p)},
                  open(os.path.join(a.out, f"{name}_p_correct.json"), "w"))
    json.dump({"args": vars(a), "log": log, "best_devB_bce": best, "train_seconds": time.time() - t0},
              open(os.path.join(a.out, "train_log.json"), "w"), indent=2)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
