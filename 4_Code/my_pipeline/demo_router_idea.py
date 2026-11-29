
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("AR_LOCAL", os.path.join(HERE, "..", "..", "3_Results", "cluster_my_pipeline"))
LABELS = ["A", "B", "C"]                      # A = no retrieval, B = one search, C = multi-step (IRCoT)
NAMES = {"A": "no search", "B": "one search", "C": "multi-step"}
COST = [0.0, 1.0, 4.67]                       # searches per strategy; C = dev-A average (analysis.py line 438-439)


def load(p):
    return json.load(open(os.path.join(DATA, p)))


def choose(p, lam):
    """Our rule: pick the strategy with the lowest expected loss (1 - p) + lambda * cost."""
    loss = [(1 - p[i]) + lam * COST[i] for i in range(3)]
    return LABELS[loss.index(min(loss))], loss


def oracle(y):
    for i, l in enumerate(LABELS):
        if y[i] == 1:
            return l
    return None

devA = load("valdata/correct_devA.json")
n = len(devA)
k = [sum(r["y"]) for r in devA]
none, one, many = sum(x == 0 for x in k), sum(x == 1 for x in k), sum(x >= 2 for x in k)
print(f"PART 1 - what one silver label keeps, on our {n} training questions (dev-A)")
print(f"  no strategy answers      {100 * none / n:5.1f}%  -> no silver label at all; the paper's router learns nothing here")
print(f"  two or more strategies   {100 * many / n:5.1f}%  -> the label keeps only the cheapest one")
print(f"  exactly one strategy     {100 * one / n:5.1f}%  -> the only case one label describes fully")
for s, other in (("A", "B"), ("A", "C"), ("B", "C")):
    i, j = LABELS.index(s), LABELS.index(other)
    base = [r for r in devA if oracle(r["y"]) == s]
    print(f"  when the label says {s} ({NAMES[s]}), {other} ({NAMES[other]}) also works {100 * sum(r['y'][j] for r in base) / len(base):.1f}% of the time")

# ---------------------------------------------------------------- Part 2
print("\nPART 2 - the decision rule on the slide-9 example (lambda = 0.02)")
lab, loss = choose([0.35, 0.80, 0.85], 0.02)
for i, l in enumerate(LABELS):
    print(f"  {l} ({NAMES[l]:<10}) p = {[0.35, 0.80, 0.85][i]:.2f}  cost {COST[i]:.2f}  expected loss = {loss[i]:.3f}")
print(f"  -> choose {lab} ({NAMES[lab]})")

# ---------------------------------------------------------------- Part 3
devB = load("valdata/correct_devB.json")
print("\nPART 3 - the guarantee: give the rule perfect predictions (p = what really happened) on dev-B")
for lam in (0.01, 0.02, 0.1, 0.2, 0.25):
    agree = sum(choose(r["y"], lam)[0] == (oracle(r["y"]) or "A") for r in devB)
    print(f"  lambda = {lam:<4}  our rule picks the oracle's strategy on {agree:4d} / {len(devB)} questions")
print(f"  (it must agree whenever lambda < 1 / {COST[2]} = {1 / COST[2]:.3f}: then losing an answer always costs more than any search)")

# ---------------------------------------------------------------- Part 4
pred = load("runs/correctness_router_s42/devB_p_correct.json")
qs = [r for r in devB if r["id"] in pred]
print(f"\nPART 4 - our trained router (seed 42) on the {len(qs)} held-out dev-B questions")
for i, l in enumerate(LABELS):
    brier = sum((pred[r["id"]]["p"][i] - r["y"][i]) ** 2 for r in qs) / len(qs)
    rate = sum(r["y"][i] for r in qs) / len(qs)
    print(f"  {l} ({NAMES[l]:<10}) Brier {brier:.4f}   vs always guessing the average rate: {rate * (1 - rate):.4f}")
mix = {l: 0 for l in LABELS}
kept = 0
for r in qs:
    lab, _ = choose(pred[r["id"]]["p"], 0.010)     # lambda chosen on dev-B for seed 42 (analysis.py, line 448)
    mix[lab] += 1
    kept += r["y"][LABELS.index(lab)]
print(f"  with lambda = 0.010 it routes A/B/C = {mix['A']}/{mix['B']}/{mix['C']} and answers {100 * kept / len(qs):.1f}% (Acc) of dev-B")
