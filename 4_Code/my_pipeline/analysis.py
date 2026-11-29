"""All post-hoc analyses for the final report (CPU, local; reads run outputs + released predictions).

  1. Error anatomy vs the oracle (under-/over-routing, router-independent asymmetry)
  2. Confusion matrices (vs oracle labels; vs silver-valid labels, comparable to paper Fig. 3)
  3. Paired bootstrap 95% CIs over questions for key comparisons
  4. Seed variation (mean +- std over 3 training runs per configuration)
  5. Per-dataset breakdown and worked examples
  6. Validated protocol on held-out dev-B: temperature calibration, tau and lambda selection under
     a fixed budget (2.17 steps, the paper's reported cost), then ONE evaluation on test
     - RoBERTa (trained on binary + silver[dev-A]) with escalation
     - T5-base on the same training data (argmax), for a like-for-like baseline
     - our correctness router (trained on dev-A per-strategy outcomes)
Writes analysis_out/summary.json and analysis_out/report.md.
"""
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from route_eval import DATASETS, LABELS, MULTI, SINGLE  # noqa: E402
from world import load_world  # noqa: E402

REPO = os.environ["AR_REPO"]
RUNS = os.environ["AR_RUNS"]
VAL = os.environ.get("AR_VAL", "")
OUT = os.environ.get("AR_OUT", os.path.join(HERE, "analysis_out"))
os.makedirs(OUT, exist_ok=True)
BUDGET = 2.17  # steps; Adaptive-RAG's reported cost (paper Table 1). Used as the fixed budget for validation-based selection.
COST_ORDER = {"A": 0, "B": 1, "C": 2}
rng = np.random.default_rng(0)

test = load_world("test", REPO)
QIDS = sorted(test)
DSI = np.array([DATASETS.index(test[q]["dataset"]) for q in QIDS])
D = f"{REPO}/classifier/data/musique_hotpot_wiki2_nq_tqa_sqd"
SILVER_VALID = {d["id"]: d["answer"] for d in json.load(open(f"{D}/flan_t5_xl/silver/valid.json"))}
report = []
summary = {}


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    report.append(s)


# ------------------------------------------------------------------ helpers
def oracle_label(w):
    ok = [l for l in LABELS if w["res"][l][2] == 1.0]
    return ok[0] if ok else None  # None = no strategy answers


def arrays(route, world=test, qids=QIDS):
    em = np.array([world[q]["res"][route[q]][0] for q in qids])
    f1 = np.array([world[q]["res"][route[q]][1] for q in qids])
    acc = np.array([world[q]["res"][route[q]][2] for q in qids])
    st = np.array([world[q]["steps"][route[q]] for q in qids], dtype=float)
    return em, f1, acc, st


def summ(route, world=test, qids=QIDS):
    em, f1, acc, st = arrays(route, world, qids)
    mix = Counter(route[q] for q in qids)
    hits = [route.get(q) == l for q, l in SILVER_VALID.items() if q in route] if world is test else []
    return {"em": 100 * em.mean(), "f1": 100 * f1.mean(), "acc": 100 * acc.mean(), "steps": st.mean(),
            "mix": {l: round(100 * mix[l] / len(qids), 1) for l in LABELS},
            "clf_acc": 100 * np.mean(hits) if hits else None}


def fmt(s):
    return f"F1 {s['f1']:.2f}  EM {s['em']:.2f}  Acc {s['acc']:.2f}  steps {s['steps']:.2f}  mix {s['mix']}" + (
        f"  clf-acc {s['clf_acc']:.1f}" if s.get("clf_acc") is not None else "")


def load_labels(tag):
    for p in (f"{RUNS}/{tag}/predict/dict_id_pred_results.json", f"{RUNS}/{tag}/dict_id_pred_results.json"):
        if os.path.exists(p):
            d = json.load(open(p))
            return {q: (str(v["prediction"]).strip() if str(v["prediction"]).strip() in LABELS else "B") for q, v in d.items()}
    return None


def load_probs(tag, name="dict_id_pred_results.json"):
    p = f"{RUNS}/{tag}/{name}"
    return {q: np.array(v["probs"]) for q, v in json.load(open(p)).items()} if os.path.exists(p) else None


def escalate(probs, tau, T=1.0):
    r = {}
    for q, p in probs.items():
        z = np.log(np.clip(p, 1e-9, 1)) / T
        pp = np.exp(z - z.max()); pp /= pp.sum()
        lab = LABELS[int(pp.argmax())]
        r[q] = {"A": "B", "B": "C", "C": "C"}[lab] if pp.max() < tau else lab
    return r


def boot_diff(r1, r2, key="f1", n=2000):
    a1 = dict(zip(("em", "f1", "acc", "steps"), arrays(r1)))[key]
    a2 = dict(zip(("em", "f1", "acc", "steps"), arrays(r2)))[key]
    d = a1 - a2
    idx = rng.integers(0, len(d), size=(n, len(d)))
    bs = d[idx].mean(1)
    scale = 100 if key != "steps" else 1
    lo, hi = np.percentile(bs, [2.5, 97.5]) * scale
    return {"diff": d.mean() * scale, "lo": lo, "hi": hi, "p_le0": float((bs <= 0).mean()), "p_ge0": float((bs >= 0).mean())}




def gain_boot(r1, r2=None, n=2000):
    """Cost-adjusted gain: F1 above a random B/C mix that spends the same average steps.
    gain(r) = F1(r) - [F1(B) + (steps(r) - 1) / (steps(C) - 1) * (F1(C) - F1(B))]. Paired bootstrap over questions."""
    def parts(r):
        _, f1, _, st = arrays(r)
        return f1, st
    f1B, _ = parts(always["B"]); f1C, stC = parts(always["C"])
    a1, s1 = parts(r1)
    a2, s2 = parts(r2) if r2 else (None, None)
    def g(idx, a, st):
        fb, fc, sc = f1B[idx].mean(), f1C[idx].mean(), stC[idx].mean()
        return 100 * (a[idx].mean() - (fb + (st[idx].mean() - 1) / (sc - 1) * (fc - fb)))
    full = np.arange(len(QIDS))
    point = g(full, a1, s1) - (g(full, a2, s2) if r2 else 0.0)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(QIDS), len(QIDS))
        bs.append(g(i, a1, s1) - (g(i, a2, s2) if r2 else 0.0))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"diff": float(point), "lo": float(lo), "hi": float(hi)}

always = {l: {q: l for q in QIDS} for l in LABELS}
oracle = {q: (oracle_label(test[q]) or "A") for q in QIDS}

# ------------------------------------------------------------------ 0. reference rows
P("# Analysis report\n")
P("## 0. Reference routers (consistent scorer, test, 3,000 questions)")
ROUTERS = {"always A": always["A"], "always B": always["B"], "always C": always["C"], "oracle": oracle}
for name, tag in [("T5-Large (paper setup)", "t5-large_bs_25ep"), ("T5-base", "t5-base_bs_25ep"), ("T5-small", "t5-small_bs_25ep"),
                  ("T5-base silver-only", "t5-base_silver-only_25ep"), ("T5-base binary-only", "t5-base_binary-only_25ep"),
                  ("T5-base 10ep", "t5-base_bs_10ep"), ("T5-base 40ep", "t5-base_bs_40ep")]:
    lab = load_labels(tag)
    if lab:
        ROUTERS[name] = lab
rp = load_probs("roberta-base_softmax")
if rp:
    ROUTERS["RoBERTa argmax"] = escalate(rp, 0.0)
    ROUTERS["RoBERTa tau=0.9 (test-explored)"] = escalate(rp, 0.9)
qlen = {q: len(test[q]["question"].split()) for q in QIDS}
ROUTERS["length rule"] = {q: ("A" if qlen[q] < 3 else "B" if qlen[q] < 13 else "C") for q in QIDS}
summary["routers"] = {}
for n, r in ROUTERS.items():
    s = summ(r)
    summary["routers"][n] = s
    P(f"- {n:<34} {fmt(s)}")

# ------------------------------------------------------------------ 1. error anatomy
P("\n## 1. Error anatomy against the oracle (cheapest strategy whose answer contains the gold answer)")
ans = [q for q in QIDS if oracle_label(test[q])]
P(f"Answerable by at least one strategy: {len(ans)} of {len(QIDS)} ({100*len(ans)/len(QIDS):.1f}%). "
  f"Oracle labels among them: {dict(Counter(oracle_label(test[q]) for q in ans))}")
# router-independent asymmetry
asym = {}
for cheap, exp in (("A", "B"), ("A", "C"), ("B", "C")):
    base = [q for q in QIDS if test[q]["res"][cheap][2] == 1]
    keep = np.mean([test[q]["res"][exp][2] for q in base])
    asym[f"{cheap}->{exp}"] = {"n": len(base), "still_correct": 100 * keep}
for exp, cheap in (("B", "A"), ("C", "A"), ("C", "B")):
    base = [q for q in QIDS if test[q]["res"][exp][2] == 1]
    keep = np.mean([test[q]["res"][cheap][2] for q in base])
    asym[f"{exp}->{cheap}"] = {"n": len(base), "still_correct": 100 * keep}
summary["asymmetry"] = asym
summary["answerable_pct"] = 100 * len(ans) / len(QIDS)
P("Router-independent asymmetry (when strategy X answers correctly, how often does Y also?):")
for k, v in asym.items():
    P(f"  - {k}: {v['still_correct']:.1f}% of {v['n']} questions")


def anatomy(route):
    cat = Counter(); wasted = 0.0; lostf1 = 0.0
    for q in QIDS:
        o = oracle_label(test[q]); r = route[q]
        if o is None:
            cat["no strategy answers"] += 1; wasted += test[q]["steps"][r]; continue
        if r == o:
            cat["right strategy"] += 1
        elif COST_ORDER[r] < COST_ORDER[o]:
            cat["under-routed (answer lost)"] += 1; lostf1 += test[q]["res"][o][1] - test[q]["res"][r][1]
        elif test[q]["res"][r][2] == 1:
            cat["over-routed, still correct"] += 1; wasted += test[q]["steps"][r] - test[q]["steps"][o]
        else:
            cat["over-routed, answer lost"] += 1; lostf1 += test[q]["res"][o][1] - test[q]["res"][r][1]
    return {k: 100 * v / len(QIDS) for k, v in cat.items()}, wasted / len(QIDS), 100 * lostf1 / len(QIDS)


summary["anatomy"] = {}
for n in ["T5-Large (paper setup)", "T5-base silver-only", "T5-base binary-only", "RoBERTa argmax", "length rule"]:
    if n in ROUTERS:
        cat, w, lf = anatomy(ROUTERS[n])
        summary["anatomy"][n] = {"cats": cat, "wasted_steps_per_q": w, "f1_lost_vs_oracle": lf}
        P(f"- {n}: " + ", ".join(f"{k} {v:.1f}%" for k, v in sorted(cat.items())) + f" | wasted steps/question {w:.2f} | F1 lost {lf:.2f}")

# ------------------------------------------------------------------ 2. confusion matrices
P("\n## 2. Confusion matrices (rows = reference label, columns = predicted; row-normalised %)")


def confusion(route, ref):
    m = np.zeros((3, 3))
    for q, l in ref.items():
        if l in LABELS and q in route:
            m[LABELS.index(l), LABELS.index(route[q])] += 1
    return (100 * m / np.maximum(m.sum(1, keepdims=True), 1)).round(1), m.sum(1).astype(int).tolist()


summary["confusion"] = {}
if "T5-Large (paper setup)" in ROUTERS:
    r = ROUTERS["T5-Large (paper setup)"]
    cs, ns = confusion(r, SILVER_VALID)
    co, no = confusion(r, {q: oracle_label(test[q]) for q in ans})
    summary["confusion"] = {"vs_silver": cs.tolist(), "n_silver": ns, "vs_oracle": co.tolist(), "n_oracle": no,
                            "paper_fig3": [[31, 47, 22], [10, 66, 23], [3, 31, 65]]}
    P("T5-Large vs silver-valid labels (comparable to paper Fig. 3: A 31/47/22, B 10/66/23, C 3/31/65):")
    for i, l in enumerate(LABELS):
        P(f"  true {l} (n={ns[i]}): A {cs[i][0]}  B {cs[i][1]}  C {cs[i][2]}")
    P("T5-Large vs oracle labels (answerable questions):")
    for i, l in enumerate(LABELS):
        P(f"  oracle {l} (n={no[i]}): A {co[i][0]}  B {co[i][1]}  C {co[i][2]}")

# ------------------------------------------------------------------ 3. bootstrap CIs
P("\n## 3. Paired bootstrap over the 3,000 test questions (2,000 resamples; 95% CI of the difference)")
pairs = [("T5-Large (paper setup)", "T5-small"), ("T5-Large (paper setup)", "T5-base"), ("T5-base binary-only", "always C"),
         ("T5-base binary-only", "T5-Large (paper setup)"), ("T5-base silver-only", "always B"),
         ("RoBERTa tau=0.9 (test-explored)", "T5-small"), ("T5-Large (paper setup)", "length rule"),
         ("T5-Large (paper setup)", "always B"), ("oracle", "T5-Large (paper setup)"), ("T5-base 10ep", "T5-base 40ep"),
         ("T5-base binary-only", "T5-base silver-only")]
summary["bootstrap"] = {}
for a, b in pairs:
    if a in ROUTERS and b in ROUTERS:
        f = boot_diff(ROUTERS[a], ROUTERS[b], "f1"); s = boot_diff(ROUTERS[a], ROUTERS[b], "steps")
        summary["bootstrap"][f"{a} vs {b}"] = {"f1": f, "steps": s}
        sig = "significant" if (f["lo"] > 0 or f["hi"] < 0) else "not significant"
        P(f"- {a} minus {b}: F1 {f['diff']:+.2f} [{f['lo']:+.2f}, {f['hi']:+.2f}] ({sig}); steps {s['diff']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]")

# ------------------------------------------------------------------ 4. seeds
P("\n## 4. Seed variation (three independent training runs per configuration)")
CONFIGS = {
    "T5-small": ["t5-small_bs_25ep", "t5-small_bs_25ep_s1", "t5-small_bs_25ep_s2"],
    "T5-base": ["t5-base_bs_25ep", "t5-base_bs_25ep_s1", "t5-base_bs_25ep_s2"],
    "T5-Large": ["t5-large_bs_25ep", "t5-large_bs_25ep_s1", "t5-large_bs_25ep_s2"],
    "T5-base silver-only": ["t5-base_silver-only_25ep", "t5-base_silver-only_25ep_s1", "t5-base_silver-only_25ep_s2"],
    "T5-base binary-only": ["t5-base_binary-only_25ep", "t5-base_binary-only_25ep_s1", "t5-base_binary-only_25ep_s2"],
    "T5-base 10 epochs": ["t5-base_bs_10ep", "t5-base_bs_10ep_s1", "t5-base_bs_10ep_s2"],
    "T5-base 40 epochs": ["t5-base_bs_40ep", "t5-base_bs_40ep_s1", "t5-base_bs_40ep_s2"],
}
summary["seeds"] = {}
runs_all = []
for name, tags in CONFIGS.items():
    ss = [summ(l) for l in (load_labels(t) for t in tags) if l]
    if not ss:
        continue
    agg = {k: (float(np.mean([s[k] for s in ss])), float(np.std([s[k] for s in ss], ddof=1)) if len(ss) > 1 else 0.0)
           for k in ("f1", "em", "acc", "steps", "clf_acc")}
    agg["n"] = len(ss)
    agg["runs"] = [{k: s[k] for k in ("f1", "steps", "clf_acc", "mix")} for s in ss]
    summary["seeds"][name] = agg
    runs_all += [(name, s["clf_acc"], s["f1"], s["steps"]) for s in ss]
    P(f"- {name:<22} n={len(ss)}  F1 {agg['f1'][0]:.2f} ± {agg['f1'][1]:.2f}   steps {agg['steps'][0]:.2f} ± {agg['steps'][1]:.2f}   clf-acc {agg['clf_acc'][0]:.1f} ± {agg['clf_acc'][1]:.1f}")
rob = [p for p in (load_probs(t) for t in ["roberta-base_softmax", "roberta-base_softmax_s43", "roberta-base_softmax_s44"]) if p]
if rob:
    curves = defaultdict(list)
    for p in rob:
        for tau in (0.0, 0.7, 0.8, 0.9):
            s = summ(escalate(p, tau)); curves[tau].append((s["f1"], s["steps"]))
    summary["seeds"]["RoBERTa escalation"] = {str(t): {"f1": (float(np.mean([a for a, _ in v])), float(np.std([a for a, _ in v], ddof=1)) if len(v) > 1 else 0.0),
                                                        "steps": (float(np.mean([b for _, b in v])), float(np.std([b for _, b in v], ddof=1)) if len(v) > 1 else 0.0), "n": len(v)}
                                             for t, v in curves.items()}
    for t, v in summary["seeds"]["RoBERTa escalation"].items():
        P(f"- RoBERTa tau={t:<4} n={v['n']}  F1 {v['f1'][0]:.2f} ± {v['f1'][1]:.2f}  steps {v['steps'][0]:.2f} ± {v['steps'][1]:.2f}")
# per-seed paired differences: does the direction hold in every seed?
summary["seed_pairs"] = {}
for a, b in [("T5-base binary-only", "T5-base silver-only"), ("T5-Large", "T5-small"), ("T5-base 10 epochs", "T5-base 40 epochs"),
             ("T5-base binary-only", "T5-base"), ("T5-base", "T5-base silver-only")]:
    if a in summary["seeds"] and b in summary["seeds"]:
        ra, rb = summary["seeds"][a]["runs"], summary["seeds"][b]["runs"]
        k = min(len(ra), len(rb))
        d = [ra[i]["f1"] - rb[i]["f1"] for i in range(k)]
        ds = [ra[i]["steps"] - rb[i]["steps"] for i in range(k)]
        summary["seed_pairs"][f"{a} vs {b}"] = {"f1_diffs": d, "steps_diffs": ds, "same_sign": all(x > 0 for x in d) or all(x < 0 for x in d)}
        P(f"- per-seed {a} minus {b}: F1 diffs {[round(float(x), 2) for x in d]}  steps diffs {[round(float(x), 2) for x in ds]}")
if len(runs_all) >= 4:
    x = np.array([r[1] for r in runs_all]); y = np.array([r[2] for r in runs_all])
    rr = float(np.corrcoef(x, y)[0, 1])
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            bs.append(np.corrcoef(x[i], y[i])[0, 1])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    summary["clfacc_f1_corr"] = {"r": rr, "lo": float(lo), "hi": float(hi), "n_runs": len(runs_all)}
    P(f"- Classifier accuracy vs F1 across all {len(runs_all)} T5 runs: Pearson r = {rr:.2f} (bootstrap 95% CI {lo:.2f} to {hi:.2f})")

# ------------------------------------------------------------------ 5. per dataset + examples
P("\n## 5. Per-dataset view")
summary["per_dataset"] = {}
for n in ["always B", "always C", "T5-Large (paper setup)", "T5-base binary-only", "oracle"]:
    if n not in ROUTERS:
        continue
    r = ROUTERS[n]; row = {}
    for ds in DATASETS:
        qs = [q for q in QIDS if test[q]["dataset"] == ds]
        s = summ(r, test, qs); row[ds] = {"f1": s["f1"], "steps": s["steps"], "mix": s["mix"]}
    summary["per_dataset"][n] = row
    P(f"- {n}: " + "; ".join(f"{ds} F1 {v['f1']:.1f} ({v['steps']:.2f} st, C {v['mix']['C']}%)" for ds, v in row.items()))
if "T5-Large (paper setup)" in ROUTERS:
    r = ROUTERS["T5-Large (paper setup)"]
    mh = [q for q in QIDS if test[q]["dataset"] in MULTI]
    sh = [q for q in QIDS if test[q]["dataset"] in SINGLE]
    under_mh = [q for q in mh if r[q] != "C" and test[q]["res"][r[q]][2] == 0 and test[q]["res"]["C"][2] == 1]
    over_sh = [q for q in sh if r[q] == "C" and (test[q]["res"]["A"][2] == 1 or test[q]["res"]["B"][2] == 1)]
    summary["t5large_patterns"] = {"multi_hop_sent_to_C_pct": 100 * np.mean([r[q] == "C" for q in mh]),
                                   "single_hop_sent_to_C_pct": 100 * np.mean([r[q] == "C" for q in sh]),
                                   "multi_hop_lost_by_under_routing_pct": 100 * len(under_mh) / len(mh),
                                   "single_hop_over_routed_pct": 100 * len(over_sh) / len(sh)}
    P(f"T5-Large sends {summary['t5large_patterns']['multi_hop_sent_to_C_pct']:.1f}% of multi-hop and "
      f"{summary['t5large_patterns']['single_hop_sent_to_C_pct']:.1f}% of single-hop questions to multi-step. "
      f"It loses {summary['t5large_patterns']['multi_hop_lost_by_under_routing_pct']:.1f}% of multi-hop questions by under-routing "
      f"(C would have answered) and over-routes {summary['t5large_patterns']['single_hop_over_routed_pct']:.1f}% of single-hop questions.")

    def short(x, n=90):
        x = x if isinstance(x, str) else json.dumps(x)
        return x if len(x) <= n else x[:n] + "..."

    def ex(q, why):
        w = test[q]
        return {"why": why, "id": q, "dataset": w["dataset"], "question": w["question"], "gold": w["golds"][:3],
                "routed": r[q], "answers": {l: short(w["answers"][l]) for l in LABELS},
                "correct": {l: int(w["res"][l][2]) for l in LABELS}, "steps": w["steps"]}

    def pick(cands):
        cands = sorted(cands, key=lambda q: (len(test[q]["question"]), q))
        return cands[0] if cands else None

    exs = []
    c1 = pick([q for q in under_mh if len(test[q]["question"].split()) <= 14 and test[q]["res"]["C"][0] == 1])
    c2 = pick([q for q in sh if r[q] == "C" and test[q]["res"]["A"][0] == 1 and test[q]["res"]["C"][0] == 1 and test[q]["steps"]["C"] >= 3])
    c3 = pick([q for q in QIDS if r[q] == "A" and test[q]["res"]["A"][0] == 1 and len(test[q]["question"].split()) <= 12 and len(test[q]["golds"]) <= 2])
    c4 = pick([q for q in mh if r[q] == "C" and test[q]["res"]["C"][0] == 1 and test[q]["res"]["B"][2] == 0 and len(test[q]["question"].split()) <= 14])
    for q, why in ((c3, "correct: easy question answered without retrieval"), (c4, "correct: multi-hop question sent to multi-step"),
                   (c1, "under-routed: single-step failed, multi-step would have answered"),
                   (c2, "over-routed: no-retrieval already correct, multi-step spent extra steps")):
        if q:
            exs.append(ex(q, why))
    summary["examples"] = exs
    P("Worked examples (T5-Large):")
    for e in exs:
        P(f"  [{e['why']}] ({e['dataset']}) Q: {e['question']} | gold {e['gold']} | routed {e['routed']} | correct A/B/C {e['correct']} | C steps {e['steps']['C']}")
        P(f"      answers: A={e['answers']['A']!r}  B={e['answers']['B']!r}  C={e['answers']['C']!r}")

# ------------------------------------------------------------------ 6. validated protocol (dev-B selection, test once)
if VAL and os.path.exists(f"{VAL}/dev_split.json"):
    P("\n## 6. Validated protocol: settings chosen on held-out dev-B (1,500 questions), test evaluated once")
    dev = load_world("dev", REPO)
    split = json.load(open(f"{VAL}/dev_split.json"))
    DB = sorted(split["B"])
    dev_oracle = {q: oracle_label(dev[q]) for q in DB}
    P(f"Budget for selection: {BUDGET} average steps (the paper's reported Adaptive-RAG cost).")
    summary["validated"] = {"budget": BUDGET}

    def ece(probs, ref, bins=10):
        conf, corr = [], []
        for q, l in ref.items():
            if l is None or q not in probs:
                continue
            p = probs[q]; conf.append(p.max()); corr.append(LABELS[int(p.argmax())] == l)
        conf, corr = np.array(conf), np.array(corr, float)
        e = 0.0
        for b in range(bins):
            m = (conf > b / bins) & (conf <= (b + 1) / bins)
            if m.any():
                e += m.mean() * abs(conf[m].mean() - corr[m].mean())
        return 100 * e

    def temp(probs, T):
        out = {}
        for q, p in probs.items():
            z = np.log(np.clip(p, 1e-9, 1)) / T; z = np.exp(z - z.max()); out[q] = z / z.sum()
        return out

    def fit_T(probs, ref):
        best = (1e9, 1.0)
        for T in np.concatenate([np.arange(0.5, 4.0, 0.05), np.arange(4.0, 20.01, 0.25)]):
            pt = temp(probs, T)
            nll = -np.mean([math.log(max(pt[q][LABELS.index(l)], 1e-9)) for q, l in ref.items() if l and q in pt])
            best = min(best, (nll, float(T)))
        return best[1]

    def select(curve_dev):
        ok = [c for c in curve_dev if c[2] <= BUDGET + 1e-9]
        return max(ok, key=lambda c: (c[1], -c[2])) if ok else min(curve_dev, key=lambda c: c[2])

    res = defaultdict(list)
    curves = defaultdict(list)
    for s in (42, 43, 44):
        tag = f"roberta-base_valsplit_s{s}"
        pdev, ptest = load_probs(tag, "dev_probs.json"), load_probs(tag, "dict_id_pred_results.json")
        if not (pdev and ptest):
            continue
        pdevB = {q: pdev[q] for q in DB}
        refB = {q: l for q, l in dev_oracle.items() if l}
        T = fit_T(pdevB, refB)
        e_before, e_after = ece(pdevB, refB), ece(temp(pdevB, T), refB)
        e_test_before, e_test_after = ece(ptest, SILVER_VALID), ece(temp(ptest, T), SILVER_VALID)
        grid = np.round(np.arange(0.30, 1.0, 0.01), 2)
        cd = []
        for tau in grid:
            sd = summ(escalate(pdevB, tau, T), dev, DB); cd.append((float(tau), sd["f1"], sd["steps"]))
        tau, f1d, std = select(cd)
        st_arg = summ(escalate(ptest, 0.0)); st_sel = summ(escalate(ptest, tau, T))
        res["roberta_argmax"].append(st_arg); res["roberta_escalate_dev_tau"].append(st_sel)
        res["roberta_meta"].append({"seed": s, "T": T, "tau": tau, "devB_f1": f1d, "devB_steps": std,
                                    "ece_devB_before": e_before, "ece_devB_after": e_after,
                                    "ece_test_before": e_test_before, "ece_test_after": e_test_after})
        curves["roberta"].append([(float(t), summ(escalate(ptest, t, T))["f1"], summ(escalate(ptest, t, T))["steps"]) for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)])
    ENS = []
    for s in (42, 43, 44):
        tag = f"correctness_router_s{s}"
        pv, pt = (f"{RUNS}/{tag}/devB_p_correct.json", f"{RUNS}/{tag}/test_p_correct.json")
        if not (os.path.exists(pv) and os.path.exists(pt)):
            continue
        pv = {q: np.array(v["p"]) for q, v in json.load(open(pv)).items()}
        pt = {q: np.array(v["p"]) for q, v in json.load(open(pt)).items()}
        avg_c = float(np.mean([dev[q]["steps"]["C"] for q in split["A"]]))
        cost = np.array([0.0, 1.0, avg_c])

        def route(pp, lam):
            return {q: LABELS[int(np.argmin((1 - p) + lam * cost))] for q, p in pp.items()}

        lams = np.round(np.arange(0.0, 0.301, 0.005), 3)
        cd = []
        for lam in lams:
            sd = summ(route(pv, lam), dev, DB); cd.append((float(lam), sd["f1"], sd["steps"]))
        lam, f1d, std = select(cd)
        st = summ(route(pt, lam))
        # calibration of P(correct): Brier + ECE per strategy on dev-B and test
        def brier(pp, world, qs):
            return {l: float(np.mean([(pp[q][i] - world[q]["res"][l][2]) ** 2 for q in qs])) for i, l in enumerate(LABELS)}
        res["corr"].append(st)
        res["corr_meta"].append({"seed": s, "lambda": lam, "devB_f1": f1d, "devB_steps": std,
                                 "brier_devB": brier(pv, dev, DB), "brier_test": brier(pt, test, QIDS),
                                 "base_rate_brier_test": {l: float(np.mean([test[q]['res'][l][2] for q in QIDS]) * (1 - np.mean([test[q]['res'][l][2] for q in QIDS]))) for l in LABELS}})
        curves["corr"].append([(float(l), summ(route(pt, l))["f1"], summ(route(pt, l))["steps"]) for l in np.round(np.arange(0.0, 0.0301, 0.001), 3)])
        ENS.append((pv, pt, cost, route))
        ROUTERS[f"correctness router s{s}"] = route(pt, lam)
    if len(ENS) >= 2:  # seed ensemble: average P(correct) over seeds, lambda chosen on dev-B as before
        pv = {q: np.mean([e[0][q] for e in ENS], 0) for q in ENS[0][0]}
        pt = {q: np.mean([e[1][q] for e in ENS], 0) for q in ENS[0][1]}
        cost, route = ENS[0][2], ENS[0][3]
        cd = [(float(l),) + tuple(summ(route(pv, l), dev, DB)[k] for k in ("f1", "steps")) for l in np.round(np.arange(0.0, 0.0501, 0.001), 3)]
        lam, f1d, std = select(cd)
        st = summ(route(pt, lam)); res["corr_ens"].append(st)
        res["corr_ens_meta"].append({"n_seeds": len(ENS), "lambda": lam, "devB_f1": f1d, "devB_steps": std})
        ROUTERS["correctness router, seed ensemble"] = route(pt, lam)
        curves["corr_ens"].append([(float(l), summ(route(pt, l))["f1"], summ(route(pt, l))["steps"]) for l in np.round(np.arange(0.0, 0.0301, 0.001), 3)])
    t5v = load_labels("t5-base_valsplit_s1")
    if t5v:
        res["t5base_valsplit"].append(summ(t5v)); ROUTERS["T5-base (same training data)"] = t5v

    def mstd(lst, k):
        v = [x[k] for x in lst]
        return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0), len(v)

    out = {}
    for k in ("t5base_valsplit", "roberta_argmax", "roberta_escalate_dev_tau", "corr", "corr_ens"):
        if res[k]:
            out[k] = {m: mstd(res[k], m) for m in ("f1", "em", "acc", "steps")}
            out[k]["mix"] = [x["mix"] for x in res[k]]
    out["roberta_meta"] = res["roberta_meta"]; out["corr_meta"] = res["corr_meta"]; out["corr_ens_meta"] = res["corr_ens_meta"]; out["curves"] = curves
    summary["validated"].update(out)
    names = {"t5base_valsplit": "T5-base, same training data (argmax)", "roberta_argmax": "RoBERTa, same data (argmax)",
             "roberta_escalate_dev_tau": "RoBERTa + escalation, tau and T chosen on dev-B", "corr": "Correctness router, lambda chosen on dev-B", "corr_ens": "Correctness router, 3-seed ensemble, lambda on dev-B"}
    for k, n in names.items():
        if k in out:
            f, s_ = out[k]["f1"], out[k]["steps"]
            P(f"- {n:<52} n={f[2]}  test F1 {f[0]:.2f} ± {f[1]:.2f}   steps {s_[0]:.2f} ± {s_[1]:.2f}")
    for m in res["roberta_meta"]:
        P(f"  RoBERTa seed {m['seed']}: T={m['T']:.2f} tau={m['tau']:.2f} (dev-B F1 {m['devB_f1']:.2f} at {m['devB_steps']:.2f} steps); "
          f"ECE dev-B {m['ece_devB_before']:.1f}->{m['ece_devB_after']:.1f}, test {m['ece_test_before']:.1f}->{m['ece_test_after']:.1f}")
    for m in res["corr_meta"]:
        P(f"  Correctness seed {m['seed']}: lambda={m['lambda']:.3f} (dev-B F1 {m['devB_f1']:.2f} at {m['devB_steps']:.2f} steps); "
          f"test Brier A/B/C {', '.join(f'{v:.3f}' for v in m['brier_test'].values())} vs base-rate {', '.join(f'{v:.3f}' for v in m['base_rate_brier_test'].values())}")
    # bootstrap of new router vs T5-Large, seed 42
    for s in (42, 43, 44):
        n = f"correctness router s{s}"
        if n in ROUTERS and "T5-Large (paper setup)" in ROUTERS:
            f = boot_diff(ROUTERS[n], ROUTERS["T5-Large (paper setup)"], "f1"); st = boot_diff(ROUTERS[n], ROUTERS["T5-Large (paper setup)"], "steps")
            summary.setdefault("bootstrap", {})[f"{n} vs T5-Large"] = {"f1": f, "steps": st}
            P(f"  {n} minus T5-Large: F1 {f['diff']:+.2f} [{f['lo']:+.2f}, {f['hi']:+.2f}]; steps {st['diff']:+.2f} [{st['lo']:+.2f}, {st['hi']:+.2f}]")
        if n in ROUTERS and "T5-base (same training data)" in ROUTERS:
            f = boot_diff(ROUTERS[n], ROUTERS["T5-base (same training data)"], "f1")
            summary["bootstrap"][f"{n} vs T5-base same data"] = {"f1": f}
            P(f"  {n} minus T5-base (same data): F1 {f['diff']:+.2f} [{f['lo']:+.2f}, {f['hi']:+.2f}]")
    # matched-cost check: choose lambda on dev-B under a second budget = the same-data T5-base's test cost
    if t5v and res["corr"]:
        B2 = summ(t5v)["steps"]
        summary["validated"]["matched_budget"] = B2
        mres = []
        for s in (42, 43, 44):
            tag = f"correctness_router_s{s}"
            pvp, ptp = f"{RUNS}/{tag}/devB_p_correct.json", f"{RUNS}/{tag}/test_p_correct.json"
            if not (os.path.exists(pvp) and os.path.exists(ptp)):
                continue
            pv = {q: np.array(v["p"]) for q, v in json.load(open(pvp)).items()}
            pt = {q: np.array(v["p"]) for q, v in json.load(open(ptp)).items()}
            avg_c = float(np.mean([dev[q]["steps"]["C"] for q in split["A"]])); cost = np.array([0.0, 1.0, avg_c])
            rt = lambda pp, lam: {q: LABELS[int(np.argmin((1 - p) + lam * cost))] for q, p in pp.items()}
            cd = [(float(l),) + tuple(summ(rt(pv, l), dev, DB)[k] for k in ("f1", "steps")) for l in np.round(np.arange(0.0, 0.0501, 0.001), 3)]
            ok = [c for c in cd if c[2] <= B2 + 1e-9]
            lam2 = max(ok, key=lambda c: (c[1], -c[2]))[0]
            st2 = summ(rt(pt, lam2)); mres.append(st2)
            ROUTERS[f"correctness router s{s} @ matched budget"] = rt(pt, lam2)
            P(f"  Correctness seed {s} at matched budget {B2:.2f} (lambda {lam2:.3f} chosen on dev-B): test F1 {st2['f1']:.2f} at {st2['steps']:.2f} steps")
        if mres:
            summary["validated"]["corr_matched"] = {m: mstd(mres, m) for m in ("f1", "em", "acc", "steps")}
    # cost-adjusted gain over a random B/C mix (router-agnostic way to compare routers that spend different amounts)
    summary["gain"] = {}
    for n in ("T5-Large (paper setup)", "T5-base (same training data)", "correctness router s42", "correctness router s42 @ matched budget", "correctness router, seed ensemble", "T5-base binary-only", "T5-base silver-only", "length rule", "RoBERTa argmax"):
        if n in ROUTERS:
            summary["gain"][n] = gain_boot(ROUTERS[n])
    for a, b in (("correctness router s42", "T5-Large (paper setup)"), ("correctness router s42 @ matched budget", "T5-base (same training data)"),
                 ("correctness router, seed ensemble", "T5-Large (paper setup)"),
                 ("T5-base (same training data)", "T5-Large (paper setup)")):
        if a in ROUTERS and b in ROUTERS:
            summary["gain"][f"{a} vs {b}"] = gain_boot(ROUTERS[a], ROUTERS[b])
    P("  Cost-adjusted gain over a random B/C mix at the same cost (F1 points, 95% CI):")
    for k, v in summary["gain"].items():
        P(f"    {k}: {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")
    if "correctness router s42" in ROUTERS:
        cat, w, lf = anatomy(ROUTERS["correctness router s42"])
        summary["anatomy"]["correctness router s42"] = {"cats": cat, "wasted_steps_per_q": w, "f1_lost_vs_oracle": lf}
        P("  Correctness router s42 anatomy: " + ", ".join(f"{k} {v:.1f}%" for k, v in sorted(cat.items())))

json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
open(f"{OUT}/report.md", "w").write("\n".join(report) + "\n")
print("\nwrote", OUT)
