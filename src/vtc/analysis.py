"""Offline analysis of eval outputs: decoding-time rules (TCD), per-dimension breakdown, answer-level
order sensitivity, paired bootstrap between two runs."""
import json, math, os, random
from collections import defaultdict
import numpy as np
from .benchmarks import metrics

HEAD = ["tempcompass/mc", "tempcompass/yn", "tempcompass/cm", "vinoground/text", "vinoground/video",
        "vinoground/group", "tomato/all"]
TEMPORAL_DIMS = {"direction", "order", "speed", "attribute_change"}


def load_run(d, frames=8, benches=("tempcompass", "vinoground", "tomato")):
    recs = []
    for b in benches:
        p = os.path.join(d, f"{b}_f{frames}.jsonl")
        if os.path.exists(p):
            recs += [json.loads(l) for l in open(p, encoding="utf-8")]
    return recs


def merge_runs(*dirs, frames=8):
    """Merge per-item score fields (s_*, first_*) of several eval dirs of the SAME model by qid."""
    base = load_run(dirs[0], frames)
    idx = {r["qid"]: r for r in base}
    for d in dirs[1:]:
        for r in load_run(d, frames):
            if r["qid"] in idx:
                for k, v in r.items():
                    if k.startswith("s_") or k.startswith("first_"):
                        idx[r["qid"]].setdefault(k, v)
    return base


def lsm(s):
    s = np.asarray(s, dtype=np.float64)
    return s - np.logaddexp.reduce(s)


def predict(recs, rule="orig", alpha=1.0, pert="rev"):
    """rule: orig | tcd (lp_o + alpha*(lp_o - lp_p)) ; writes r['p']"""
    for r in recs:
        o = lsm(r["s_orig"])
        parts = rule.split("+")
        base = o
        if "deb" in parts and "s_optrev" in r:   # option-order debiasing: average over original & reversed option order
            base = 0.5 * (o + lsm(r["s_optrev"]))
        s = base
        if "tcd" in parts:
            s = base + alpha * (o - lsm(r[f"s_{pert}"]))
        if not set(parts) <= {"orig", "tcd", "deb"}:
            raise ValueError(rule)
        r["p"] = int(np.argmax(s))
    return recs


def headline(recs, key="p"):
    m = metrics(recs, key)
    out = {k: m.get(k, float("nan")) for k in HEAD}
    out["macro"] = float(np.mean([out[k] for k in HEAD]))
    return out


def by_dim(recs, key="p"):
    """TempCompass accuracy per dimension (all subtasks pooled) + temporal vs static."""
    acc = defaultdict(list)
    for r in recs:
        if r["bench"] != "tempcompass":
            continue
        c = r[key] == r["gold"]
        acc[r["dim"]].append(c)
        acc["TEMPORAL" if r["dim"] in TEMPORAL_DIMS else "STATIC"].append(c)
    return {k: 100 * float(np.mean(v)) for k, v in sorted(acc.items())}


def order_sensitivity(recs, pert="rev"):
    """Answer-level sensitivity to video order: mean JS divergence between option distributions under
    original and perturbed video, and prediction flip rate. Split by temporal/static dims."""
    out = defaultdict(list)
    for r in recs:
        if f"s_{pert}" not in r:
            continue
        p, q = np.exp(lsm(r["s_orig"])), np.exp(lsm(r[f"s_{pert}"]))
        mm = 0.5 * (p + q)
        js = 0.5 * np.sum(p * (np.log(p + 1e-12) - np.log(mm))) + 0.5 * np.sum(q * (np.log(q + 1e-12) - np.log(mm)))
        flip = int(np.argmax(p) != np.argmax(q))
        g = r["bench"] + ("/" + ("T" if r["dim"] in TEMPORAL_DIMS else "S") if r["bench"] == "tempcompass" else "")
        out[g + "/js"].append(js); out[g + "/flip"].append(flip)
    return {k: float(np.mean(v)) for k, v in sorted(out.items())}


def format_validity(recs, pert="orig"):
    """Share of items whose unconstrained argmax first token is the first token of some option."""
    out = defaultdict(list)
    for r in recs:
        out[r["bench"] + "/" + r["sub"]].append(int(r[f"first_{pert}"] in r["opt_first_ids"]))
    return {k: 100 * float(np.mean(v)) for k, v in out.items()}


def _units(recs):
    """Resampling units: each non-Vinoground item is a unit; each Vinoground pair (4 items) is a unit."""
    units = defaultdict(list)
    for r in recs:
        key = ("vino", r["pair"]) if r["bench"] == "vinoground" else ("q", r["qid"])
        units[key].append(r)
    return units


def paired_bootstrap(recsA, recsB, keyA="p", keyB="p", n=2000, seed=0):
    """Paired bootstrap CI of (B - A) per headline metric and macro. Units: items, except Vinoground
    where a unit is a pair (its 4 questions), matching the pair-level metrics."""
    A = {r["qid"]: r for r in recsA}
    B = {r["qid"]: r for r in recsB}
    common = [A[q] for q in A if q in B]
    units = _units(common)
    M = {m: i for i, m in enumerate(HEAD)}
    U = len(units)
    Ca, Cb, Wt = np.zeros((U, len(HEAD))), np.zeros((U, len(HEAD))), np.zeros((U, len(HEAD)))
    for u, (k, rs) in enumerate(units.items()):
        if k[0] == "vino":
            p = k[1]
            for C, R, kk in ((Ca, A, keyA), (Cb, B, keyB)):
                o = {r["qid"]: R[r["qid"]][kk] == r["gold"] for r in rs}
                t = bool(o.get(f"t{p}_pos") and o.get(f"t{p}_neg"))
                v = bool(o.get(f"v{p}_pos") and o.get(f"v{p}_neg"))
                C[u, M["vinoground/text"]] = t; C[u, M["vinoground/video"]] = v; C[u, M["vinoground/group"]] = t and v
            for mm in ("vinoground/text", "vinoground/video", "vinoground/group"):
                Wt[u, M[mm]] = 1
        else:
            r = rs[0]; j = M[f"{r['bench']}/{r['sub']}"]
            Ca[u, j] = A[r["qid"]][keyA] == r["gold"]; Cb[u, j] = B[r["qid"]][keyB] == r["gold"]; Wt[u, j] = 1
    D = Cb - Ca
    point = 100 * D.sum(0) / Wt.sum(0)
    rng = np.random.default_rng(seed)
    out = []
    for b0 in range(0, n, 250):
        cnt = rng.multinomial(U, np.full(U, 1.0 / U), size=min(250, n - b0)).astype(np.float64)
        out.append(100 * (cnt @ D) / (cnt @ Wt))
    boot = np.concatenate(out, 0)
    res = {m: (float(point[M[m]]), float(np.percentile(boot[:, M[m]], 2.5)), float(np.percentile(boot[:, M[m]], 97.5))) for m in HEAD}
    mac = boot.mean(1)
    res["macro"] = (float(point.mean()), float(np.percentile(mac, 2.5)), float(np.percentile(mac, 97.5)))
    return res


def mcnemar(recsA, recsB, keyA="p", keyB="p", bench_sub=None):
    from math import comb
    A = {r["qid"]: r for r in recsA}
    b = c = 0
    for r in recsB:
        if r["qid"] not in A or (bench_sub and f"{r['bench']}/{r['sub']}" != bench_sub):
            continue
        ca, cb = A[r["qid"]][keyA] == r["gold"], r[keyB] == r["gold"]
        b += ca and not cb; c += cb and not ca
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return p, b, c


def load_sigma(path):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(path, encoding="utf-8")}


def predict_flip(recs, sig, pert="rev", deb=False, soft=False):
    """Time-reversal equivariant decoding ("flip test for time"):
    score(y) = log p(y|V) + log p(sigma(y)|R V); sigma inferred from the question text alone.
    soft: replace p(sigma(y)|RV) with sum_k P[y][k] p(k|RV). Items without sigma fall back to identity."""
    for r in recs:
        o = lsm(r["s_orig"])
        base = 0.5 * (o + lsm(r["s_optrev"])) if (deb and "s_optrev" in r) else o
        rv = lsm(r[f"s_{pert}"])
        n = len(o)
        s = sig.get(r["qid"])
        if s is not None and s.get("valid") is False:
            r["p"] = int(np.argmax(base)); continue      # no reliable sigma: original-only score
        if s is None:
            sigma = list(range(n)); P = None
        else:
            sigma = s["sigma"][:n] if len(s["sigma"]) >= n else list(range(n))
            P = s.get("P")
        if soft and P is not None and len(P) == n:
            pr = np.exp(rv)
            term = np.log(np.array([sum(P[y][k] * pr[k] for k in range(n)) for y in range(n)]) + 1e-12)
        else:
            term = np.array([rv[sigma[y]] for y in range(n)])
        r["p"] = int(np.argmax(base + term))
    return recs


def predict_hybrid(recs, sig, pert="rev", alpha=1.0, deb=False):
    """Flip test where sigma is a confident non-identity map; RCD (o + alpha (o - rv)) elsewhere.
    Rationale: wrongly treating a time-odd question as time-even (averaging) cancels the order signal,
    while wrongly subtracting only costs RCD-level noise."""
    for r in recs:
        o = lsm(r["s_orig"])
        base = 0.5 * (o + lsm(r["s_optrev"])) if (deb and "s_optrev" in r) else o
        rv = lsm(r[f"s_{pert}"])
        n = len(o)
        s = sig.get(r["qid"])
        if s is not None and s.get("valid", True) and s["sigma"] is not None and len(s["sigma"]) == n \
                and s["sigma"] != list(range(n)):
            sc = base + np.array([rv[s["sigma"][y]] for y in range(n)])
        else:
            sc = base + alpha * (o - rv)
        r["p"] = int(np.argmax(sc))
    return recs


def add_tsd(recs, tsd_path_dir, beta=1.0, frames=8):
    """Add Temporal-to-Static Decomposition scores to an existing prediction rule's scores.
    Requires r['_score'] (numpy array) set by a rule; options with no parsed pair get +0.
    yes/no: +beta*s/2 to yes, -beta*s/2 to no."""
    T = {}
    for b in ("tempcompass", "vinoground"):
        p = os.path.join(tsd_path_dir, f"{b}_f{frames}.jsonl")
        if os.path.exists(p):
            for l in open(p, encoding="utf-8"):
                x = json.loads(l); T[x["qid"]] = x
    n_used = 0
    for r in recs:
        sc = np.array(r["_score"], dtype=float)
        t = T.get(r["qid"])
        if t is not None:
            n_used += 1
            if r["sub"] == "yn":
                s = t["tsd"][0]
                sc = sc + np.array([beta * s / 2, -beta * s / 2])
            elif len(t["tsd"]) == len(sc):
                sc = sc + beta * np.array([0.0 if v is None else v for v in t["tsd"]])
        r["p"] = int(np.argmax(sc))
    return recs, n_used


def scores_rule(recs, rule, sig=None, alpha=1.0, pert="rev"):
    """Set r['_score'] for: orig | rcd | hybrid."""
    for r in recs:
        o = lsm(r["s_orig"]); n = len(o)
        if rule == "orig":
            sc = o
        elif rule == "rcd":
            sc = o + alpha * (o - lsm(r[f"s_{pert}"]))
        elif rule == "hybrid":
            rv = lsm(r[f"s_{pert}"]); s = sig.get(r["qid"]) if sig else None
            if s is not None and s.get("valid", True) and s["sigma"] is not None and len(s["sigma"]) == n \
                    and s["sigma"] != list(range(n)):
                sc = o + np.array([rv[s["sigma"][y]] for y in range(n)])
            else:
                sc = o + alpha * (o - rv)
        else:
            raise ValueError(rule)
        r["_score"] = sc.tolist(); r["p"] = int(np.argmax(sc))
    return recs


def equivariance(recs, sig, pert="rev"):
    """Research-question metric (single forward, no decoding tricks): on time-odd items (rule sigma is a
    non-identity map) the share whose reversed-video prediction equals sigma(original prediction); on
    time-even items the share whose prediction is unchanged. Vinoground video items are excluded."""
    odd, even = [], []
    for r in recs:
        s = sig.get(r["qid"])
        if not s or not s.get("valid", True) or s["sigma"] is None or f"s_{pert}" not in r:
            continue
        if r["bench"] == "vinoground" and r["sub"] == "video":
            continue
        n = len(r["s_orig"]); g = s["sigma"]
        if len(g) != n:
            continue
        po, pr = int(np.argmax(r["s_orig"])), int(np.argmax(r[f"s_{pert}"]))
        (odd if g != list(range(n)) else even).append(pr == g[po] if g != list(range(n)) else pr == po)
    return {"odd_flip": 100 * float(np.mean(odd)), "even_stay": 100 * float(np.mean(even)), "n_odd": len(odd), "n_even": len(even)}
